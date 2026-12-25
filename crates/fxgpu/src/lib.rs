//! WebGPU (wgpu) MeshNet inference for brainchop models.
//!
//! Activations are stored as packed f16 pairs (`pack2x16float`, core WGSL, no
//! extension needed) and computed in f32.  Large activation volumes are split
//! into z-chunks so every storage binding stays within the device limits
//! (the default 128 MiB limit works with 7 chunks for 24-channel models).
//! Instance-norm statistics are reduced on the GPU per z-slice and folded in f64
//! on the host, exactly like the CPU reference.

pub mod hmm;
pub mod ubm;
pub mod vit;
use fxcore::meshnet::{normalize_input, Gelu, MeshNet, DIM, NVOX};
use wgpu::util::DeviceExt;

pub struct GpuInfo {
    pub adapter: String,
    pub backend: String,
    pub chunks: usize,
    pub max_binding: u64,
}

pub struct GpuContext {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub info: GpuInfo,
    max_binding: u64,
    max_storage_buffers: u32,
    failed: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

impl GpuContext {
    pub async fn new() -> Result<Self, String> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: None,
                apply_limit_buckets: false,
            })
            .await
            .map_err(|e| format!("no WebGPU adapter: {e}"))?;
        let al = adapter.limits();
        let mut limits = wgpu::Limits::default();
        limits.max_storage_buffer_binding_size = al.max_storage_buffer_binding_size.min(1 << 30);
        limits.max_buffer_size = al.max_buffer_size.min(1 << 30);
        limits.max_storage_buffers_per_shader_stage = al.max_storage_buffers_per_shader_stage.min(10);
        limits.max_compute_workgroups_per_dimension = al.max_compute_workgroups_per_dimension;
        let ai = adapter.get_info();
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("fixelfellow"),
                required_features: wgpu::Features::empty(),
                required_limits: limits.clone(),
                ..Default::default()
            })
            .await
            .map_err(|e| format!("request_device failed: {e}"))?;
        // report errors to the caller, which can fall back to the CPU, instead of panicking
        let failed = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = failed.clone();
        device.on_uncaptured_error(std::sync::Arc::new(move |_| flag.store(true, std::sync::atomic::Ordering::Relaxed)));
        let max_binding = (limits.max_storage_buffer_binding_size as u64).min(limits.max_buffer_size);
        Ok(GpuContext {
            device,
            queue,
            info: GpuInfo { adapter: ai.name.clone(), backend: format!("{:?}", ai.backend), chunks: 0, max_binding },
            max_binding,
            max_storage_buffers: limits.max_storage_buffers_per_shader_stage,
            failed,
        })
    }

    /// True once any command on this device was rejected.
    pub fn failed(&self) -> bool {
        self.failed.load(std::sync::atomic::Ordering::Relaxed)
    }
}

fn padded_channels(c: usize) -> usize {
    (c + 3) / 4 * 4
}

/// Choose number of z-chunks so each chunk binding fits the limit.
fn choose_chunks(cs: usize, max_binding: u64, max_storage: u32) -> Option<usize> {
    let bytes_per_slice = (DIM * DIM * cs / 2 * 4) as u64;
    for k in 1..=8usize {
        let zc = (DIM + k - 1) / k;
        if zc as u64 * bytes_per_slice <= max_binding && (k as u32 + 1) <= max_storage {
            return Some(k);
        }
    }
    None
}

fn gelu_wgsl(g: Gelu) -> &'static str {
    match g {
        Gelu::Exp2Sigmoid => {
            r#"
fn fast_exp2(x0: f32) -> f32 {
    var x = x0;
    if (!(x > -126.0)) { x = -126.0; }
    if (x > 126.0) { x = 126.0; }
    let f = floor(x);
    let r = x - f;
    var p = 0.000216128448;
    p = p * r + 0.00124678648;
    p = p * r + 0.0096754498;
    p = p * r + 0.0554852814;
    p = p * r + 0.240229305;
    p = p * r + 0.693147044;
    p = p * r + 1.0;
    let s = bitcast<f32>(u32(i32(f) + 127) << 23u);
    return p * s;
}
fn gelu(x: f32) -> f32 {
    let u = x + 0.044715 * x * x * x;
    return x / (1.0 + fast_exp2(-2.302208198144325 * u));
}
"#
        }
        Gelu::TanhRational => {
            r#"
fn tanh_r(x0: f32) -> f32 {
    let x = clamp(x0, -9.0, 9.0);
    let u = x * x;
    var p = -8.29118133e-14;
    p = p * u + 5.19263868e-11;
    p = p * u - 2.00294448e-08;
    p = p * u + 1.11017944e-05;
    p = p * u + 0.00309865153;
    p = p * u + 0.130791619;
    p = p * u + 0.99999994;
    var q = 0.000253859733;
    q = q * u + 0.024473751;
    q = q * u + 0.464124829;
    q = q * u + 1.0;
    return x * p / q;
}
fn gelu(x: f32) -> f32 {
    let u = 0.797884583 * (x + 0.044715 * (x * x * x));
    return (0.5 * x) * (1.0 + tanh_r(u));
}
"#
        }
    }
}

struct Shaders {
    conv_first: wgpu::ComputePipeline,
    conv_hidden: wgpu::ComputePipeline,
    stats: wgpu::ComputePipeline,
    apply: wgpu::ComputePipeline,
    classify: wgpu::ComputePipeline,
}

fn header(cs: usize, k: usize, zc: usize) -> String {
    format!(
        "const D: u32 = {}u;\nconst CS: u32 = {}u;\nconst CP: u32 = {}u;\nconst CQ: u32 = {}u;\nconst K: u32 = {}u;\nconst ZC: u32 = {}u;\n",
        DIM,
        cs,
        cs / 2,
        cs / 4,
        k,
        zc
    )
}

fn conv_hidden_src(cs: usize, k: usize, zc: usize) -> String {
    let mut s = header(cs, k, zc);
    s += &format!("@group(0) @binding(0) var<uniform> W: array<vec4<f32>, {}>;\n", 27 * cs * cs / 4);
    s += "struct P { dil: i32, z0: u32, z1: u32, pad: u32 };\n@group(0) @binding(1) var<uniform> prm: P;\n";
    for i in 0..k {
        s += &format!("@group(0) @binding({}) var<storage, read> in{}: array<u32>;\n", 2 + i, i);
    }
    s += &format!("@group(0) @binding({}) var<storage, read_write> outb: array<u32>;\n", 2 + k);
    s += "fn ld(c: u32, idx: u32) -> u32 {\n  switch c {\n";
    for i in 0..k {
        s += &format!("    case {}u: {{ return in{}[idx]; }}\n", i, i);
    }
    s += "    default: { return 0u; }\n  }\n}\n";
    s += r#"
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let x = g.x; let y = g.y; let z = g.z + prm.z0;
    if (x >= D || y >= D || z >= prm.z1) { return; }
    var acc: array<vec4<f32>, CQ>;
    for (var q = 0u; q < CQ; q++) { acc[q] = vec4<f32>(0.0); }
    let d = prm.dil;
    for (var tz = 0; tz < 3; tz++) {
        let zz = i32(z) + (tz - 1) * d;
        if (zz < 0 || zz >= i32(D)) { continue; }
        let c = u32(zz) / ZC;
        let zl = u32(zz) - c * ZC;
        for (var ty = 0; ty < 3; ty++) {
            let yy = i32(y) + (ty - 1) * d;
            if (yy < 0 || yy >= i32(D)) { continue; }
            for (var tx = 0; tx < 3; tx++) {
                let xx = i32(x) + (tx - 1) * d;
                if (xx < 0 || xx >= i32(D)) { continue; }
                let tap = u32(tz * 9 + ty * 3 + tx);
                let base = ((zl * D + u32(yy)) * D + u32(xx)) * CP;
                for (var j = 0u; j < CP; j++) {
                    let v = unpack2x16float(ld(c, base + j));
                    let w0 = (tap * CS + 2u * j) * CQ;
                    let w1 = w0 + CQ;
                    for (var q = 0u; q < CQ; q++) {
                        acc[q] = acc[q] + v.x * W[w0 + q] + v.y * W[w1 + q];
                    }
                }
            }
        }
    }
    let ob = (((z - prm.z0) * D + y) * D + x) * CP;
    for (var q = 0u; q < CQ; q++) {
        outb[ob + 2u * q] = pack2x16float(acc[q].xy);
        outb[ob + 2u * q + 1u] = pack2x16float(acc[q].zw);
    }
}
"#;
    s
}

fn conv_first_src(cs: usize, k: usize, zc: usize) -> String {
    let mut s = header(cs, k, zc);
    s += &format!("@group(0) @binding(0) var<uniform> W: array<vec4<f32>, {}>;\n", 27 * cs / 4);
    s += "struct P { dil: i32, z0: u32, z1: u32, pad: u32 };\n@group(0) @binding(1) var<uniform> prm: P;\n";
    s += "@group(0) @binding(2) var<storage, read> inp: array<f32>;\n@group(0) @binding(3) var<storage, read_write> outb: array<u32>;\n";
    s += r#"
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let x = g.x; let y = g.y; let z = g.z + prm.z0;
    if (x >= D || y >= D || z >= prm.z1) { return; }
    var acc: array<vec4<f32>, CQ>;
    for (var q = 0u; q < CQ; q++) { acc[q] = vec4<f32>(0.0); }
    let d = prm.dil;
    for (var tz = 0; tz < 3; tz++) {
        let zz = i32(z) + (tz - 1) * d;
        if (zz < 0 || zz >= i32(D)) { continue; }
        for (var ty = 0; ty < 3; ty++) {
            let yy = i32(y) + (ty - 1) * d;
            if (yy < 0 || yy >= i32(D)) { continue; }
            for (var tx = 0; tx < 3; tx++) {
                let xx = i32(x) + (tx - 1) * d;
                if (xx < 0 || xx >= i32(D)) { continue; }
                let tap = u32(tz * 9 + ty * 3 + tx);
                let v = inp[(u32(zz) * D + u32(yy)) * D + u32(xx)];
                for (var q = 0u; q < CQ; q++) {
                    acc[q] = acc[q] + v * W[tap * CQ + q];
                }
            }
        }
    }
    let ob = (((z - prm.z0) * D + y) * D + x) * CP;
    for (var q = 0u; q < CQ; q++) {
        outb[ob + 2u * q] = pack2x16float(acc[q].xy);
        outb[ob + 2u * q + 1u] = pack2x16float(acc[q].zw);
    }
}
"#;
    s
}

fn stats_src(cs: usize, k: usize, zc: usize) -> String {
    let mut s = header(cs, k, zc);
    s += "@group(0) @binding(0) var<storage, read> buf: array<u32>;\n@group(0) @binding(1) var<storage, read_write> part: array<f32>;\n";
    s += "struct P { z0: u32, nz: u32, a: u32, b: u32 };\n@group(0) @binding(2) var<uniform> prm: P;\n";
    s += r#"
var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256, 1, 1)
fn main(@builtin(local_invocation_id) l: vec3<u32>, @builtin(workgroup_id) wg: vec3<u32>) {
    let x = l.x;
    let zl = wg.x;
    var sm: array<f32, CS>;
    var sq: array<f32, CS>;
    for (var c = 0u; c < CS; c++) { sm[c] = 0.0; sq[c] = 0.0; }
    for (var y = 0u; y < D; y++) {
        let base = ((zl * D + y) * D + x) * CP;
        for (var j = 0u; j < CP; j++) {
            let v = unpack2x16float(buf[base + j]);
            sm[2u * j] += v.x; sq[2u * j] += v.x * v.x;
            sm[2u * j + 1u] += v.y; sq[2u * j + 1u] += v.y * v.y;
        }
    }
    let zg = zl + prm.z0;
    for (var c = 0u; c < CS; c++) {
        for (var w = 0u; w < 2u; w++) {
            if (w == 0u) { red[x] = sm[c]; } else { red[x] = sq[c]; }
            workgroupBarrier();
            var st = 128u;
            loop {
                if (x < st) { red[x] = red[x] + red[x + st]; }
                workgroupBarrier();
                if (st == 1u) { break; }
                st = st / 2u;
            }
            if (x == 0u) { part[(zg * CS + c) * 2u + w] = red[0]; }
            workgroupBarrier();
        }
    }
}
"#;
    s
}

fn apply_src(cs: usize, k: usize, zc: usize, gelu: Gelu) -> String {
    let mut s = header(cs, k, zc);
    s += gelu_wgsl(gelu);
    s += "@group(0) @binding(0) var<storage, read_write> buf: array<u32>;\n";
    s += "@group(0) @binding(1) var<uniform> nrm: array<vec4<f32>, CS>;\n"; // per channel: (mean, invstd, scale, bias)
    s += "struct P { nvox: u32, a: u32, b: u32, c: u32 };\n@group(0) @binding(2) var<uniform> prm: P;\n";
    s += r#"
@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x + g.y * 65535u * 256u;
    if (i >= prm.nvox) { return; }
    for (var j = 0u; j < CP; j++) {
        let v = unpack2x16float(buf[i * CP + j]);
        let a = nrm[2u * j];
        let b = nrm[2u * j + 1u];
        let r0 = gelu((v.x - a.x) * a.y * a.z + a.w);
        let r1 = gelu((v.y - b.x) * b.y * b.z + b.w);
        buf[i * CP + j] = pack2x16float(vec2<f32>(r0, r1));
    }
}
"#;
    s
}

fn classify_src(cs: usize, k: usize, zc: usize, nclass: usize) -> String {
    let nq = (nclass + 3) / 4;
    let mut s = header(cs, k, zc);
    s += &format!("const NQ: u32 = {}u;\nconst NC: u32 = {}u;\n", nq, nclass);
    s += &format!("@group(0) @binding(0) var<uniform> Wc: array<vec4<f32>, {}>;\n", cs * nq + nq);
    s += "@group(0) @binding(1) var<storage, read> buf: array<u32>;\n@group(0) @binding(2) var<storage, read_write> labels: array<u32>;\n";
    s += "struct P { nvox: u32, off: u32, b: u32, c: u32 };\n@group(0) @binding(3) var<uniform> prm: P;\n";
    s += r#"
@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x + g.y * 65535u * 256u;
    if (i >= prm.nvox) { return; }
    var lg: array<vec4<f32>, NQ>;
    for (var q = 0u; q < NQ; q++) { lg[q] = Wc[CS * NQ + q]; }
    for (var j = 0u; j < CS / 2u; j++) {
        let v = unpack2x16float(buf[i * (CS / 2u) + j]);
        for (var q = 0u; q < NQ; q++) {
            lg[q] = lg[q] + v.x * Wc[(2u * j) * NQ + q] + v.y * Wc[(2u * j + 1u) * NQ + q];
        }
    }
    var best = 0u;
    var bv = -3.4e38;
    for (var c = 0u; c < NC; c++) {
        let val = lg[c / 4u][c % 4u];
        if (val > bv) { bv = val; best = c; }
    }
    labels[prm.off + i] = best;
}
"#;
    s
}

pub(crate) fn pipeline(device: &wgpu::Device, src: &str, label: &str) -> wgpu::ComputePipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(label), source: wgpu::ShaderSource::Wgsl(src.into()) });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    })
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub(crate) async fn read_buffer(ctx: &GpuContext, buf: &wgpu::Buffer, size: u64) -> Vec<u8> {
    let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("staging"),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(buf, 0, &staging, 0, size);
    ctx.queue.submit(Some(enc.finish()));
    let slice = staging.slice(..);
    let (tx, rx) = futures_channel::oneshot::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
    }
    rx.await.unwrap().unwrap();
    let data = slice.get_mapped_range().expect("map").to_vec();
    staging.unmap();
    data
}

/// Run MeshNet on the GPU. `progress(layer, total)`.
pub async fn infer_gpu(ctx: &mut GpuContext, net: &MeshNet, conformed: &[u8], progress: &dyn Fn(usize, usize)) -> Result<Vec<u8>, String> {
    let c = net.spec.chan;
    let cs = padded_channels(c);
    let k = choose_chunks(cs, ctx.max_binding, ctx.max_storage_buffers).ok_or("GPU storage limits too small for this model")?;
    ctx.info.chunks = k;
    let zc = (DIM + k - 1) / k;
    let dev = &ctx.device;
    let sh = Shaders {
        conv_first: pipeline(dev, &conv_first_src(cs, k, zc), "conv_first"),
        conv_hidden: pipeline(dev, &conv_hidden_src(cs, k, zc), "conv_hidden"),
        stats: pipeline(dev, &stats_src(cs, k, zc), "stats"),
        apply: pipeline(dev, &apply_src(cs, k, zc, net.spec.gelu), "apply"),
        classify: pipeline(dev, &classify_src(cs, k, zc, net.spec.nclass), "classify"),
    };
    // buffers
    let chunk_z: Vec<(usize, usize)> = (0..k).map(|i| (i * zc, ((i + 1) * zc).min(DIM))).collect();
    let mk_chunks = |label: &str| -> Vec<wgpu::Buffer> {
        chunk_z
            .iter()
            .map(|&(z0, z1)| {
                dev.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size: ((z1 - z0) * DIM * DIM * cs / 2 * 4).max(4) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            })
            .collect()
    };
    let bufs = [mk_chunks("actA"), mk_chunks("actB")];
    let input = normalize_input(conformed, &net.spec.norm);
    let in_buf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("input"), contents: &f32_bytes(&input), usage: wgpu::BufferUsages::STORAGE });
    drop(input);
    let part_size = (DIM * cs * 2 * 4) as u64;
    let part_buf = dev.create_buffer(&wgpu::BufferDescriptor { label: Some("partials"), size: part_size, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
    let labels_buf = dev.create_buffer(&wgpu::BufferDescriptor { label: Some("labels"), size: (NVOX * 4) as u64, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
    // weights per layer, padded to cs channels
    let nl = net.layers.len();
    let mut wbufs = vec![];
    for layer in &net.layers {
        let cin_p = if layer.cin == 1 { 1 } else { cs };
        let mut w = vec![0f32; 27 * cin_p * cs];
        for tap in 0..27 {
            for ci in 0..layer.cin {
                for co in 0..c {
                    w[(tap * cin_p + ci) * cs + co] = layer.kernel[(tap * layer.cin + ci) * c + co];
                }
            }
        }
        wbufs.push(dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("w"), contents: &f32_bytes(&w), usage: wgpu::BufferUsages::UNIFORM }));
    }
    let uni = |data: &[u8]| dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("u"), contents: data, usage: wgpu::BufferUsages::UNIFORM });
    let i32u = |a: i32, b: u32, c_: u32, d: u32| -> Vec<u8> { [a.to_le_bytes(), b.to_le_bytes(), c_.to_le_bytes(), d.to_le_bytes()].concat() };
    let u4 = |a: u32, b: u32, c_: u32, d: u32| -> Vec<u8> { [a.to_le_bytes(), b.to_le_bytes(), c_.to_le_bytes(), d.to_le_bytes()].concat() };

    let mut cur = 0usize; // which bufs set holds the latest activation
    for (li, layer) in net.layers.iter().enumerate() {
        let out_set = if li == 0 { 0 } else { 1 - cur };
        let mut enc = dev.create_command_encoder(&Default::default());
        for (ci_, &(z0, z1)) in chunk_z.iter().enumerate() {
            let prm = uni(&i32u(layer.dilation as i32, z0 as u32, z1 as u32, 0));
            let bg = if li == 0 {
                let layout = sh.conv_first.get_bind_group_layout(0);
                dev.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: wbufs[li].as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: prm.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: in_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: bufs[out_set][ci_].as_entire_binding() },
                    ],
                })
            } else {
                let layout = sh.conv_hidden.get_bind_group_layout(0);
                let mut entries = vec![
                    wgpu::BindGroupEntry { binding: 0, resource: wbufs[li].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: prm.as_entire_binding() },
                ];
                for i in 0..k {
                    entries.push(wgpu::BindGroupEntry { binding: 2 + i as u32, resource: bufs[cur][i].as_entire_binding() });
                }
                entries.push(wgpu::BindGroupEntry { binding: 2 + k as u32, resource: bufs[out_set][ci_].as_entire_binding() });
                dev.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &layout, entries: &entries })
            };
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(if li == 0 { &sh.conv_first } else { &sh.conv_hidden });
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups((DIM / 64) as u32, DIM as u32, (z1 - z0) as u32);
            drop(pass);
            // stats for this chunk
            let sprm = uni(&u4(z0 as u32, (z1 - z0) as u32, 0, 0));
            let layout = sh.stats.get_bind_group_layout(0);
            let sbg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: bufs[out_set][ci_].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: part_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: sprm.as_entire_binding() },
                ],
            });
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&sh.stats);
            pass.set_bind_group(0, &sbg, &[]);
            pass.dispatch_workgroups((z1 - z0) as u32, 1, 1);
        }
        ctx.queue.submit(Some(enc.finish()));
        // fold statistics in f64
        let raw = read_buffer(ctx, &part_buf, part_size).await;
        let part: Vec<f32> = raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        let mut nrm = vec![0f32; cs * 4];
        for ch in 0..cs {
            let (mut s, mut q) = (0f64, 0f64);
            for z in 0..DIM {
                s += part[(z * cs + ch) * 2] as f64;
                q += part[(z * cs + ch) * 2 + 1] as f64;
            }
            let m = s / NVOX as f64;
            let mut var = q / NVOX as f64 - m * m;
            if !(var > 0.0) {
                var = 0.0;
            }
            let (sc, bi) = if ch < c { (layer.scale[ch], layer.bias[ch]) } else { (0.0, 0.0) };
            nrm[ch * 4] = m as f32;
            nrm[ch * 4 + 1] = (1.0 / (var + 1e-5).sqrt()) as f32;
            nrm[ch * 4 + 2] = sc;
            nrm[ch * 4 + 3] = bi;
        }
        let nrm_buf = uni(&f32_bytes(&nrm));
        let mut enc = dev.create_command_encoder(&Default::default());
        for (ci_, &(z0, z1)) in chunk_z.iter().enumerate() {
            let nv = ((z1 - z0) * DIM * DIM) as u32;
            let aprm = uni(&u4(nv, 0, 0, 0));
            let layout = sh.apply.get_bind_group_layout(0);
            let bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: bufs[out_set][ci_].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: nrm_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: aprm.as_entire_binding() },
                ],
            });
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&sh.apply);
            pass.set_bind_group(0, &bg, &[]);
            let groups = (nv + 255) / 256;
            pass.dispatch_workgroups(groups.min(65535), (groups + 65534) / 65535, 1);
        }
        ctx.queue.submit(Some(enc.finish()));
        cur = out_set;
        progress(li + 1, nl + 1);
    }
    // classifier
    let nq = (net.spec.nclass + 3) / 4;
    let mut wc = vec![0f32; (cs * nq + nq) * 4];
    for ch in 0..c {
        for cl in 0..net.spec.nclass {
            wc[ch * nq * 4 + cl] = net.cls_w[ch * net.spec.nclass + cl];
        }
    }
    for cl in 0..nq * 4 {
        wc[cs * nq * 4 + cl] = if cl < net.spec.nclass { net.cls_b[cl] } else { -3.0e38 };
    }
    let wc_buf = uni(&f32_bytes(&wc));
    let mut enc = dev.create_command_encoder(&Default::default());
    for (ci_, &(z0, z1)) in chunk_z.iter().enumerate() {
        let nv = ((z1 - z0) * DIM * DIM) as u32;
        let cprm = uni(&u4(nv, (z0 * DIM * DIM) as u32, 0, 0));
        let layout = sh.classify.get_bind_group_layout(0);
        let bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wc_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: bufs[cur][ci_].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: labels_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: cprm.as_entire_binding() },
            ],
        });
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&sh.classify);
        pass.set_bind_group(0, &bg, &[]);
        let groups = (nv + 255) / 256;
        pass.dispatch_workgroups(groups.min(65535), (groups + 65534) / 65535, 1);
    }
    ctx.queue.submit(Some(enc.finish()));
    let raw = read_buffer(ctx, &labels_buf, (NVOX * 4) as u64).await;
    progress(nl + 1, nl + 1);
    Ok(raw.chunks_exact(4).map(|b| b[0]).collect())
}
