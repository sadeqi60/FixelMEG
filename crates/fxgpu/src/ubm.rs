//! WebGPU transformer of the Universal Brain Model (`fxcore::fm::ubm`): the
//! Llama-style blocks and the last RMSNorm run as compute shaders; the patch
//! CNN and the position embeddings stay on the CPU, where they are cheap.
//!
//! Weights and activations are f32 (`vec4` storage). Kernels: a 32x32-tiled
//! GEMM with an optional residual add, RMSNorm, the SwiGLU gate and an
//! online-softmax attention (one workgroup = 64 queries of one head).

use crate::{pipeline, GpuContext};
use fxcore::fm::ops::Linear;
use fxcore::fm::ubm::Ubm;
use wgpu::util::DeviceExt;

struct GBlock {
    attn_norm: wgpu::Buffer,
    wqkv: wgpu::Buffer,
    wo: wgpu::Buffer,
    ffn_norm: wgpu::Buffer,
    w13: wgpu::Buffer,
    w2: wgpu::Buffer,
}

/// Activation buffers and bind groups for one input size (rows, sequences).
struct Work {
    rows: usize,
    seqs: usize,
    x: wgpu::Buffer,
    y: wgpu::Buffer,
    /// per block: (pipeline index, bind group, workgroups)
    steps: Vec<Vec<(usize, wgpu::BindGroup, [u32; 3])>>,
}

/// The encoder blocks of one UBM, resident on the GPU.
pub struct UbmGpu {
    dim: usize,
    heads: usize,
    hidden: usize,
    blocks: Vec<GBlock>,
    norm: wgpu::Buffer,
    /// GEMM, GEMM + add, RMSNorm, SwiGLU, attention
    pl: [wgpu::ComputePipeline; 5],
    work: Option<Work>,
}

/// C = A W (+ C). A is m x k, W is k x n, all row-major with 4 values per vec4.
fn gemm_src(add: bool) -> String {
    let epi = if add { "c[(gm + i) * p.nq + gn] += acc[i];" } else { "c[(gm + i) * p.nq + gn] = acc[i];" };
    format!(
        r#"
struct P {{ m: u32, nq: u32, kq: u32, pad: u32 }};
@group(0) @binding(0) var<storage, read> a: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> w: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> c: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> p: P;
var<workgroup> As: array<vec4<f32>, 256>; // [row 32][k/4 8]
var<workgroup> Ws: array<vec4<f32>, 256>; // [k 32][col/4 8]
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(local_invocation_id) l: vec3<u32>, @builtin(workgroup_id) g: vec3<u32>) {{
  let gm = g.y * 32u + l.y * 4u;
  let gn = g.x * 8u + l.x;
  var acc: array<vec4<f32>, 4>;
  for (var k0 = 0u; k0 < p.kq; k0 += 8u) {{
    for (var i = 0u; i < 4u; i++) {{
      let r = l.y * 4u + i;
      var va = vec4<f32>(0.0); var vw = vec4<f32>(0.0);
      if (gm + i < p.m && k0 + l.x < p.kq) {{ va = a[(gm + i) * p.kq + k0 + l.x]; }}
      if (k0 * 4u + r < p.kq * 4u && gn < p.nq) {{ vw = w[(k0 * 4u + r) * p.nq + gn]; }}
      As[r * 8u + l.x] = va; Ws[r * 8u + l.x] = vw;
    }}
    workgroupBarrier();
    for (var q = 0u; q < 8u; q++) {{
      let w0 = Ws[q * 32u + l.x]; let w1 = Ws[q * 32u + 8u + l.x]; let w2 = Ws[q * 32u + 16u + l.x]; let w3 = Ws[q * 32u + 24u + l.x];
      for (var i = 0u; i < 4u; i++) {{
        let v = As[(l.y * 4u + i) * 8u + q];
        acc[i] += w0 * v.x + w1 * v.y + w2 * v.z + w3 * v.w;
      }}
    }}
    workgroupBarrier();
  }}
  if (gn >= p.nq) {{ return; }}
  for (var i = 0u; i < 4u; i++) {{
    if (gm + i < p.m) {{ {epi} }}
  }}
}}
"#
    )
}

/// y = x / rms(x) * w, one row per invocation.
fn norm_src(d: usize, eps: f32) -> String {
    format!(
        r#"
const Q: u32 = {q}u;
struct P {{ m: u32, nq: u32, kq: u32, pad: u32 }};
@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> w: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> y: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> p: P;
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
  if (g.x >= p.m) {{ return; }}
  let b = g.x * Q;
  var s = 0.0;
  for (var j = 0u; j < Q; j++) {{ let v = x[b + j]; s += dot(v, v); }}
  let r = inverseSqrt(s / {d}.0 + {eps:e});
  for (var j = 0u; j < Q; j++) {{ y[b + j] = x[b + j] * r * w[j]; }}
}}
"#,
        q = d / 4
    )
}

/// y[j] = silu(x[j]) * x[h + j], one row per invocation.
fn gate_src(h: usize) -> String {
    format!(
        r#"
const Q: u32 = {q}u;
struct P {{ m: u32, nq: u32, kq: u32, pad: u32 }};
@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> y: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> p: P;
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
  if (g.x >= p.m) {{ return; }}
  let b = g.x * Q;
  for (var j = 0u; j < Q; j++) {{
    let v = clamp(x[2u * b + j], vec4<f32>(-80.0), vec4<f32>(80.0));
    y[b + j] = x[2u * b + j] / (1.0 + exp(-v)) * x[2u * b + Q + j];
  }}
}}
"#,
        q = h / 4
    )
}

/// One workgroup = 64 queries of one head of one sequence; keys in tiles of 16.
/// `p.nq` holds the sequence length. The running maximum makes one pass over
/// the keys enough for the softmax.
fn att_src(d: usize, heads: usize) -> String {
    let hd = d / heads;
    format!(
        r#"
const DQ: u32 = {dq}u; const HQ: u32 = {hq}u; const KT: u32 = 16u;
struct P {{ m: u32, nq: u32, kq: u32, pad: u32 }};
@group(0) @binding(0) var<storage, read> qkv: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> o: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> p: P;
var<workgroup> Ks: array<vec4<f32>, {ks}>;
var<workgroup> Vs: array<vec4<f32>, {ks}>;
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(local_invocation_id) l: vec3<u32>, @builtin(workgroup_id) g: vec3<u32>) {{
  let N = p.nq;
  let h = g.y; let base = g.z * N;
  let qi = g.x * 64u + l.x;
  let valid = qi < N;
  var q: array<vec4<f32>, {hq}>;
  var acc: array<vec4<f32>, {hq}>;
  if (valid) {{
    let qb = (base + qi) * 3u * DQ + h * HQ;
    for (var j = 0u; j < HQ; j++) {{ q[j] = qkv[qb + j] * {scale:e}; }}
  }}
  var m = -1e30; var sum = 0.0;
  for (var k0 = 0u; k0 < N; k0 += KT) {{
    for (var e = l.x; e < KT * HQ; e += 64u) {{
      let kr = k0 + e / HQ; let j = e % HQ;
      if (kr < N) {{
        let kb = (base + kr) * 3u * DQ + DQ + h * HQ + j;
        Ks[e] = qkv[kb]; Vs[e] = qkv[kb + DQ];
      }}
    }}
    workgroupBarrier();
    if (valid) {{
      let nk = min(KT, N - k0);
      var s: array<f32, 16>;
      var tm = m;
      for (var k = 0u; k < nk; k++) {{
        var t = 0.0;
        for (var j = 0u; j < HQ; j++) {{ t += dot(q[j], Ks[k * HQ + j]); }}
        s[k] = t; tm = max(tm, t);
      }}
      if (tm > m) {{
        let f = exp(m - tm);
        sum *= f;
        for (var j = 0u; j < HQ; j++) {{ acc[j] *= f; }}
        m = tm;
      }}
      for (var k = 0u; k < nk; k++) {{
        let e = exp(s[k] - m);
        sum += e;
        for (var j = 0u; j < HQ; j++) {{ acc[j] += e * Vs[k * HQ + j]; }}
      }}
    }}
    workgroupBarrier();
  }}
  if (valid) {{
    let ob = (base + qi) * DQ + h * HQ;
    for (var j = 0u; j < HQ; j++) {{ o[ob + j] = acc[j] / sum; }}
  }}
}}
"#,
        dq = d / 4,
        hq = hd / 4,
        ks = 16 * hd / 4,
        scale = 1.0 / (hd as f32).sqrt(),
    )
}

fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// A result on its way back from the GPU.
pub struct Pending {
    staging: wgpu::Buffer,
    rx: futures_channel::oneshot::Receiver<Result<(), wgpu::BufferAsyncError>>,
}

impl Pending {
    pub async fn read(self, ctx: &GpuContext) -> Result<Vec<f32>, String> {
        #[cfg(not(target_arch = "wasm32"))]
        let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
        let _ = ctx;
        self.rx.await.map_err(|_| "the GPU stopped answering".to_string())?.map_err(|e| format!("GPU read: {e}"))?;
        let out = {
            let d = self.staging.slice(..).get_mapped_range().map_err(|e| format!("GPU read: {e}"))?;
            d.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
        };
        self.staging.unmap();
        Ok(out)
    }
}

impl UbmGpu {
    /// Upload the blocks of `m` and compile the kernels.
    pub fn new(ctx: &GpuContext, m: &Ubm) -> Result<UbmGpu, String> {
        let dev = &ctx.device;
        let (d, heads) = (m.dim, m.heads);
        let blocks = m.blocks();
        let hidden = blocks.first().ok_or("the model has no blocks")?.hidden;
        if d % 4 != 0 || hidden % 4 != 0 || (d / heads) % 4 != 0 {
            return Err("this model size does not fit the GPU kernels".into());
        }
        let buf = |v: &[f32]| dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("ubm-w"), contents: &bytes(v), usage: wgpu::BufferUsages::STORAGE });
        let lin = |l: &Linear| -> Result<wgpu::Buffer, String> {
            if (l.wt.len() * 4) as u64 > ctx.info.max_binding {
                return Err("a weight exceeds the GPU binding limit".into());
            }
            Ok(buf(&l.wt))
        };
        let mut gb = vec![];
        for b in blocks {
            gb.push(GBlock { attn_norm: buf(&b.attn_norm), wqkv: lin(&b.wqkv)?, wo: lin(&b.wo)?, ffn_norm: buf(&b.ffn_norm), w13: lin(&b.w13)?, w2: lin(&b.w2)? });
        }
        Ok(UbmGpu {
            dim: d,
            heads,
            hidden,
            blocks: gb,
            norm: buf(m.norm()),
            pl: [
                pipeline(dev, &gemm_src(false), "ubm-gemm"),
                pipeline(dev, &gemm_src(true), "ubm-gemm-add"),
                pipeline(dev, &norm_src(d, blocks[0].eps), "ubm-norm"),
                pipeline(dev, &gate_src(hidden), "ubm-gate"),
                pipeline(dev, &att_src(d, heads), "ubm-att"),
            ],
            work: None,
        })
    }

    /// Most rows (tokens x sequences) one pass can hold.
    pub fn max_rows(&self, ctx: &GpuContext) -> usize {
        let wide = (2 * self.hidden).max(3 * self.dim);
        ((ctx.info.max_binding as usize) / (4 * wide)).min(65535 * 32)
    }

    fn prepare(&mut self, ctx: &GpuContext, n: usize, seqs: usize) {
        let rows = n * seqs;
        if self.work.as_ref().is_some_and(|w| w.rows == rows && w.seqs == seqs) {
            return;
        }
        let dev = &ctx.device;
        let (d, h) = (self.dim, self.hidden);
        let st = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        let mk = |w: usize| dev.create_buffer(&wgpu::BufferDescriptor { label: Some("ubm-act"), size: (rows * w * 4) as u64, usage: st, mapped_at_creation: false });
        let (x, y, wide, narrow) = (mk(d), mk(d), mk((2 * h).max(3 * d)), mk(h.max(d)));
        let uni = |a: usize, b: usize| {
            let v = [rows as u32, a as u32, b as u32, 0];
            dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("ubm-p"), contents: &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>(), usage: wgpu::BufferUsages::UNIFORM })
        };
        let bind = |pl: usize, bufs: &[&wgpu::Buffer]| {
            let entries: Vec<wgpu::BindGroupEntry> = bufs.iter().enumerate().map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() }).collect();
            dev.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &self.pl[pl].get_bind_group_layout(0), entries: &entries })
        };
        let gemm = |add: bool, a: &wgpu::Buffer, w: &wgpu::Buffer, k: usize, nn: usize, c: &wgpu::Buffer| (add as usize, bind(add as usize, &[a, w, c, &uni(nn / 4, k / 4)]), [nn.div_ceil(32) as u32, rows.div_ceil(32) as u32, 1]);
        let norm = |w: &wgpu::Buffer| (2usize, bind(2, &[&x, w, &y, &uni(0, 0)]), [rows.div_ceil(64) as u32, 1, 1]);
        let mut steps = vec![];
        for b in &self.blocks {
            steps.push(vec![
                norm(&b.attn_norm),
                gemm(false, &y, &b.wqkv, d, 3 * d, &wide),
                (4, bind(4, &[&wide, &narrow, &uni(n, 0)]), [n.div_ceil(64) as u32, self.heads as u32, seqs as u32]),
                gemm(true, &narrow, &b.wo, d, d, &x),
                norm(&b.ffn_norm),
                gemm(false, &y, &b.w13, d, 2 * h, &wide),
                (3, bind(3, &[&wide, &narrow, &uni(0, 0)]), [rows.div_ceil(64) as u32, 1, 1]),
                gemm(true, &narrow, &b.w2, h, d, &x),
            ]);
        }
        steps.push(vec![norm(&self.norm)]);
        self.work = Some(Work { rows, seqs, x, y, steps });
    }

    /// Queue the blocks on `seqs` sequences of `n` tokens (seq: seqs*n x dim).
    pub fn submit(&mut self, ctx: &GpuContext, seq: &[f32], n: usize, seqs: usize) -> Result<Pending, String> {
        if seq.len() != n * seqs * self.dim {
            return Err("token array has the wrong size".into());
        }
        if n * seqs > self.max_rows(ctx) {
            return Err("the token sequence is too long for this GPU".into());
        }
        self.prepare(ctx, n, seqs);
        let w = self.work.as_ref().unwrap();
        ctx.queue.write_buffer(&w.x, 0, &bytes(seq));
        // one submission per block keeps each command buffer short
        for st in &w.steps {
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                for (pl, bg, g) in st {
                    pass.set_pipeline(&self.pl[*pl]);
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(g[0], g[1], g[2]);
                }
            }
            ctx.queue.submit(Some(enc.finish()));
        }
        let size = (seq.len() * 4) as u64;
        let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: Some("ubm-out"), size, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&w.y, 0, &staging, 0, size);
        ctx.queue.submit(Some(enc.finish()));
        let (tx, rx) = futures_channel::oneshot::channel();
        staging.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        Ok(Pending { staging, rx })
    }
}
