//! WebGPU SigLIP image encoder (MedSigLIP): the 27 transformer blocks, the
//! patch embedding and the pooling head's key/value projection run as compute
//! shaders; the single-query attention pooling stays on the CPU
//! (`fxcore::fm::siglip::Vision::pool_kv`).
//!
//! Weights live on the GPU as f16 (packed in pairs, `unpack2x16float`, core
//! WGSL) and are uploaded once; activations and accumulation are f32.
//! Kernels: a 64x64-tiled GEMM with fused bias / tanh-GELU / residual add, a
//! row LayerNorm and a tiled online-softmax attention.

use crate::{pipeline, read_buffer, GpuContext};
use fxcore::fm::siglip::{patchify, Config, Lin, Norm, Vision};
use wgpu::util::DeviceExt;

struct GLin {
    w: wgpu::Buffer,
    b: wgpu::Buffer,
    k: usize,
    n: usize,
}
struct GNorm {
    w: wgpu::Buffer,
    b: wgpu::Buffer,
}
struct GBlock {
    ln1: GNorm,
    qkv: GLin,
    o: GLin,
    ln2: GNorm,
    fc1: GLin,
    fc2: GLin,
}

/// The image encoder resident on the GPU.
pub struct VitGpu {
    pub cfg: Config,
    patch: GLin,
    pos: wgpu::Buffer,
    blocks: Vec<GBlock>,
    post: GNorm,
    head_kv: GLin,
    pl_gemm: [wgpu::ComputePipeline; 3],
    pl_ln: wgpu::ComputePipeline,
    pl_att: wgpu::ComputePipeline,
    pl_pos: wgpu::ComputePipeline,
    /// images per pass (activation buffers are sized for it)
    pub batch: usize,
    pub weight_bytes: u64,
}

const GEMM: &str = r#"
struct P { m: u32, n: u32, k: u32, pad: u32 };
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<u32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> c: array<f32>;
@group(0) @binding(4) var<uniform> p: P;
var<workgroup> As: array<f32, 1024>; // [16][64]  k-major
var<workgroup> Ws: array<f32, 1024>; // [16][64]
fn gelu(x: f32) -> f32 {
  let u = 0.7978845608 * (x + 0.044715 * x * x * x);
  let t = 1.0 - 2.0 / (exp(2.0 * clamp(u, -15.0, 15.0)) + 1.0);
  return 0.5 * x * (1.0 + t);
}
@compute @workgroup_size(16, 16, 1)
fn main(@builtin(local_invocation_id) l: vec3<u32>, @builtin(workgroup_id) g: vec3<u32>) {
  let tid = l.y * 16u + l.x;
  let m0 = g.y * 64u; let n0 = g.x * 64u;
  let hn = p.n / 2u;
  var acc: array<f32, 16>;
  for (var i = 0u; i < 16u; i++) { acc[i] = 0.0; }
  for (var k0 = 0u; k0 < p.k; k0 += 16u) {
    // A tile: 64 rows x 16 k, 4 per thread
    for (var r = 0u; r < 4u; r++) {
      let e = tid * 4u + r;
      let row = e / 16u; let kk = e % 16u;
      let gm = m0 + row; let gk = k0 + kk;
      var v = 0.0;
      if (gm < p.m && gk < p.k) { v = a[gm * p.k + gk]; }
      As[kk * 64u + row] = v;
    }
    // W tile: 16 k x 64 n = 512 packed pairs, 2 per thread
    for (var r = 0u; r < 2u; r++) {
      let e = tid * 2u + r;
      let kk = e / 32u; let pc = e % 32u;
      let gk = k0 + kk; let gn = n0 + pc * 2u;
      var v = vec2<f32>(0.0, 0.0);
      if (gk < p.k && gn < p.n) { v = unpack2x16float(w[gk * hn + gn / 2u]); }
      Ws[kk * 64u + pc * 2u] = v.x;
      Ws[kk * 64u + pc * 2u + 1u] = v.y;
    }
    workgroupBarrier();
    for (var kk = 0u; kk < 16u; kk++) {
      var av: array<f32, 4>; var wv: array<f32, 4>;
      for (var i = 0u; i < 4u; i++) { av[i] = As[kk * 64u + l.y * 4u + i]; wv[i] = Ws[kk * 64u + l.x * 4u + i]; }
      for (var i = 0u; i < 4u; i++) { for (var j = 0u; j < 4u; j++) { acc[i * 4u + j] += av[i] * wv[j]; } }
    }
    workgroupBarrier();
  }
  for (var i = 0u; i < 4u; i++) {
    let gm = m0 + l.y * 4u + i;
    if (gm >= p.m) { continue; }
    for (var j = 0u; j < 4u; j++) {
      let gn = n0 + l.x * 4u + j;
      if (gn >= p.n) { continue; }
      let v = acc[i * 4u + j] + bias[gn];
      EPILOGUE
    }
  }
}
"#;

fn gemm_src(mode: usize) -> String {
    let epi = match mode {
        0 => "c[gm * p.n + gn] = v;",
        1 => "c[gm * p.n + gn] = gelu(v);",
        _ => "c[gm * p.n + gn] = c[gm * p.n + gn] + v;",
    };
    GEMM.replace("EPILOGUE", epi)
}

fn ln_src(d: usize, eps: f32) -> String {
    format!(
        r#"
const D: u32 = {d}u;
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256, 1, 1)
fn main(@builtin(local_invocation_id) l: vec3<u32>, @builtin(workgroup_id) g: vec3<u32>) {{
  let row = g.x + g.y * 65535u;
  let base = row * D;
  var s = 0.0;
  for (var j = l.x; j < D; j += 256u) {{ s += x[base + j]; }}
  red[l.x] = s; workgroupBarrier();
  for (var st = 128u; st > 0u; st >>= 1u) {{ if (l.x < st) {{ red[l.x] += red[l.x + st]; }} workgroupBarrier(); }}
  let mean = red[0] / f32(D);
  workgroupBarrier();
  var q = 0.0;
  for (var j = l.x; j < D; j += 256u) {{ let t = x[base + j] - mean; q += t * t; }}
  red[l.x] = q; workgroupBarrier();
  for (var st = 128u; st > 0u; st >>= 1u) {{ if (l.x < st) {{ red[l.x] += red[l.x + st]; }} workgroupBarrier(); }}
  let r = inverseSqrt(red[0] / f32(D) + {eps:e});
  for (var j = l.x; j < D; j += 256u) {{ y[base + j] = (x[base + j] - mean) * r * w[j] + b[j]; }}
}}
"#
    )
}

/// One workgroup = 64 queries of one head of one image; keys in tiles of 16.
fn att_src(n: usize, d: usize, heads: usize) -> String {
    let hd = d / heads;
    let scale = 1.0 / (hd as f32).sqrt();
    format!(
        r#"
const N: u32 = {n}u; const D: u32 = {d}u; const HD: u32 = {hd}u; const KT: u32 = 16u;
@group(0) @binding(0) var<storage, read> qkv: array<f32>;
@group(0) @binding(1) var<storage, read_write> o: array<f32>;
var<workgroup> Ks: array<f32, {kts}>;
var<workgroup> Vs: array<f32, {kts}>;
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(local_invocation_id) l: vec3<u32>, @builtin(workgroup_id) g: vec3<u32>) {{
  let h = g.y; let img = g.z;
  let qi = g.x * 64u + l.x;
  let valid = qi < N;
  let rowbase = img * N;
  var q: array<f32, {hd}>;
  var acc: array<f32, {hd}>;
  if (valid) {{
    let qb = (rowbase + qi) * 3u * D + h * HD;
    for (var j = 0u; j < HD; j++) {{ q[j] = qkv[qb + j] * {scale:e}; acc[j] = 0.0; }}
  }}
  var m = -1e30; var lsum = 0.0;
  for (var k0 = 0u; k0 < N; k0 += KT) {{
    for (var e = l.x; e < KT * HD; e += 64u) {{
      let kk = e / HD; let j = e % HD;
      let kr = k0 + kk;
      var kv = 0.0; var vv = 0.0;
      if (kr < N) {{
        let kb = (rowbase + kr) * 3u * D + h * HD + j;
        kv = qkv[kb + D]; vv = qkv[kb + 2u * D];
      }}
      Ks[e] = kv; Vs[e] = vv;
    }}
    workgroupBarrier();
    if (valid) {{
      var s: array<f32, 16>;
      var tm = m;
      for (var kk = 0u; kk < KT; kk++) {{
        var t = -1e30;
        if (k0 + kk < N) {{
          t = 0.0;
          for (var j = 0u; j < HD; j++) {{ t += q[j] * Ks[kk * HD + j]; }}
        }}
        s[kk] = t; tm = max(tm, t);
      }}
      let corr = exp(m - tm);
      lsum *= corr;
      for (var j = 0u; j < HD; j++) {{ acc[j] *= corr; }}
      for (var kk = 0u; kk < KT; kk++) {{
        let pk = exp(s[kk] - tm);
        lsum += pk;
        for (var j = 0u; j < HD; j++) {{ acc[j] += pk * Vs[kk * HD + j]; }}
      }}
      m = tm;
    }}
    workgroupBarrier();
  }}
  if (valid) {{
    let ob = (rowbase + qi) * D + h * HD;
    let inv = 1.0 / lsum;
    for (var j = 0u; j < HD; j++) {{ o[ob + j] = acc[j] * inv; }}
  }}
}}
"#,
        kts = 16 * hd
    )
}

/// x[img, t, :] = pos[t, :] (before the patch GEMM adds into it).
fn pos_src(nd: usize) -> String {
    format!(
        r#"
@group(0) @binding(0) var<storage, read> pos: array<f32>;
@group(0) @binding(1) var<storage, read_write> x: array<f32>;
@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
  let i = g.x + g.y * 65535u * 256u;
  if (i >= arrayLength(&x)) {{ return; }}
  x[i] = pos[i % {nd}u];
}}
"#
    )
}

fn f32b(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

impl VitGpu {
    /// Upload the image encoder (f16 weights) and build the kernels.
    /// `batch` = images per pass.
    pub fn new(ctx: &GpuContext, v: &Vision, cfg: &Config, batch: usize) -> Result<VitGpu, String> {
        let dev = &ctx.device;
        let mut bytes = 0u64;
        let st = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let mut buf = |data: &[u8], label: &str| {
            bytes += data.len() as u64;
            dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents: data, usage: st })
        };
        let mut lin = |l: &Lin, label: &str| -> Result<GLin, String> {
            if l.d_out % 2 != 0 {
                return Err(format!("{label}: odd output size"));
            }
            let bits = l.wt.f16_bits();
            let wb: Vec<u8> = bits.iter().flat_map(|x| x.to_le_bytes()).collect();
            if wb.len() as u64 > ctx.info.max_binding {
                return Err(format!("{label}: weight exceeds the GPU binding limit"));
            }
            Ok(GLin { w: buf(&wb, label), b: buf(&f32b(&l.b), label), k: l.d_in, n: l.d_out })
        };
        let patch = lin(&v.patch, "msl-patch")?;
        let head_kv = lin(&v.head_kv, "msl-head-kv")?;
        let mut blocks_l = Vec::new();
        for (i, b) in v.blocks.iter().enumerate() {
            let l = format!("msl-{i}");
            blocks_l.push((lin(&b.qkv, &l)?, lin(&b.o, &l)?, lin(&b.fc1, &l)?, lin(&b.fc2, &l)?));
        }
        let mut norm = |n: &Norm, label: &str| GNorm { w: buf(&f32b(&n.w), label), b: buf(&f32b(&n.b), label) };
        let mut blocks = Vec::new();
        for (b, (qkv, o, fc1, fc2)) in v.blocks.iter().zip(blocks_l) {
            blocks.push(GBlock { ln1: norm(&b.ln1, "msl-ln1"), qkv, o, ln2: norm(&b.ln2, "msl-ln2"), fc1, fc2 });
        }
        let post = norm(&v.post, "msl-post");
        let pos = buf(&f32b(&v.pos), "msl-pos");
        let d = cfg.vision.hidden;
        let n = cfg.tokens();
        // largest activation: B*N x inter (f32) must fit one binding
        let max_b = (ctx.info.max_binding as usize / (n * cfg.vision.inter.max(3 * d) * 4)).max(1);
        Ok(VitGpu {
            cfg: cfg.clone(),
            patch,
            pos,
            blocks,
            post,
            head_kv,
            pl_gemm: [pipeline(dev, &gemm_src(0), "msl-gemm"), pipeline(dev, &gemm_src(1), "msl-gemm-gelu"), pipeline(dev, &gemm_src(2), "msl-gemm-add")],
            pl_ln: pipeline(dev, &ln_src(d, cfg.vision.eps), "msl-ln"),
            pl_att: pipeline(dev, &att_src(n, d, cfg.vision.heads), "msl-att"),
            pl_pos: pipeline(dev, &pos_src(n * d), "msl-pos"),
            batch: batch.clamp(1, max_b),
            weight_bytes: bytes,
        })
    }

    fn bind(ctx: &GpuContext, pl: &wgpu::ComputePipeline, bufs: &[wgpu::BindingResource]) -> wgpu::BindGroup {
        let layout = pl.get_bind_group_layout(0);
        let entries: Vec<wgpu::BindGroupEntry> = bufs.iter().enumerate().map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.clone() }).collect();
        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &layout, entries: &entries })
    }

    /// Keys/values of the pooling head (B*N x 2D) for `b` images of
    /// normalised pixels (B, 3, S, S). `progress(layer)` after each block.
    pub async fn head_kv(&self, ctx: &GpuContext, pix: &[f32], b: usize, progress: &mut dyn FnMut(usize)) -> Result<Vec<f32>, String> {
        let cfg = &self.cfg;
        let (n, d, inter) = (cfg.tokens(), cfg.vision.hidden, cfg.vision.inter);
        let rows = b * n;
        let dev = &ctx.device;
        let st = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        let mk = |sz: usize, l: &str| dev.create_buffer(&wgpu::BufferDescriptor { label: Some(l), size: (sz * 4) as u64, usage: st, mapped_at_creation: false });
        let pt = patchify(pix, b, cfg.image_size, cfg.patch);
        let pbuf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("msl-patches"), contents: &f32b(&pt), usage: st });
        let x = mk(rows * d, "msl-x");
        let h = mk(rows * d, "msl-h");
        let big = mk(rows * inter.max(3 * d), "msl-big");
        let att = mk(rows * d, "msl-att");
        let kv = mk(rows * 2 * d, "msl-kv");
        let ub = |m: usize, nn: usize, k: usize| {
            let v: [u32; 4] = [m as u32, nn as u32, k as u32, 0];
            dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("msl-p"), contents: &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>(), usage: wgpu::BufferUsages::UNIFORM })
        };
        let gemm = |enc: &mut wgpu::CommandEncoder, mode: usize, a: &wgpu::Buffer, l: &GLin, c: &wgpu::Buffer| {
            let u = ub(rows, l.n, l.k);
            let pl = &self.pl_gemm[mode];
            let bg = Self::bind(ctx, pl, &[a.as_entire_binding(), l.w.as_entire_binding(), l.b.as_entire_binding(), c.as_entire_binding(), u.as_entire_binding()]);
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(pl);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(l.n.div_ceil(64) as u32, rows.div_ceil(64) as u32, 1);
        };
        let ln = |enc: &mut wgpu::CommandEncoder, a: &wgpu::Buffer, nm: &GNorm, y: &wgpu::Buffer| {
            let bg = Self::bind(ctx, &self.pl_ln, &[a.as_entire_binding(), nm.w.as_entire_binding(), nm.b.as_entire_binding(), y.as_entire_binding()]);
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pl_ln);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(rows.min(65535) as u32, rows.div_ceil(65535) as u32, 1);
        };
        // embeddings
        let mut enc = dev.create_command_encoder(&Default::default());
        {
            let bg = Self::bind(ctx, &self.pl_pos, &[self.pos.as_entire_binding(), x.as_entire_binding()]);
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pl_pos);
            pass.set_bind_group(0, &bg, &[]);
            let groups = (rows * d).div_ceil(256);
            pass.dispatch_workgroups(groups.min(65535) as u32, groups.div_ceil(65535) as u32, 1);
        }
        gemm(&mut enc, 2, &pbuf, &self.patch, &x);
        ctx.queue.submit(Some(enc.finish()));
        for (li, bl) in self.blocks.iter().enumerate() {
            let mut enc = dev.create_command_encoder(&Default::default());
            ln(&mut enc, &x, &bl.ln1, &h);
            gemm(&mut enc, 0, &h, &bl.qkv, &big);
            {
                let bg = Self::bind(ctx, &self.pl_att, &[big.as_entire_binding(), att.as_entire_binding()]);
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.pl_att);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(n.div_ceil(64) as u32, cfg.vision.heads as u32, b as u32);
            }
            gemm(&mut enc, 2, &att, &bl.o, &x);
            ln(&mut enc, &x, &bl.ln2, &h);
            gemm(&mut enc, 1, &h, &bl.fc1, &big);
            gemm(&mut enc, 2, &big, &bl.fc2, &x);
            ctx.queue.submit(Some(enc.finish()));
            // wait per layer so progress is real and the browser stays responsive
            if li % 3 == 2 || li + 1 == self.blocks.len() {
                let _ = read_buffer(ctx, &att, 4).await;
            }
            progress(li + 1);
        }
        let mut enc = dev.create_command_encoder(&Default::default());
        ln(&mut enc, &x, &self.post, &h);
        gemm(&mut enc, 0, &h, &self.head_kv, &kv);
        ctx.queue.submit(Some(enc.finish()));
        let out = read_buffer(ctx, &kv, (rows * 2 * d * 4) as u64).await;
        Ok(out.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
    }

    /// Pooled, L2-normalised image embeddings (B, D).
    pub async fn embed(&self, ctx: &GpuContext, v: &Vision, pix: &[f32], b: usize, progress: &mut dyn FnMut(usize, usize)) -> Result<Vec<f32>, String> {
        let per = 3 * self.cfg.image_size * self.cfg.image_size;
        let d = self.cfg.vision.hidden;
        let mut out = Vec::with_capacity(b * d);
        let mut i0 = 0;
        while i0 < b {
            let nb = self.batch.min(b - i0);
            let nl = self.blocks.len();
            let kv = self.head_kv(ctx, &pix[i0 * per..(i0 + nb) * per], nb, &mut |l| progress(i0 * nl + l * nb, b * nl)).await?;
            let mut e = v.pool_kv(&kv, nb, &self.cfg);
            fxcore::fm::siglip::l2norm(&mut e, d);
            out.extend(e);
            i0 += nb;
        }
        Ok(out)
    }
}
