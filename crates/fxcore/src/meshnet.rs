//! Brainchop MeshNet inference in pure Rust (CPU, multi-threaded).
//!
//! Architecture (identical to brainchop-core's reference `meshnet_cpu.c`):
//! quantile-normalized uint8 input -> N x [dilated 3x3x3 conv (no bias) ->
//! instance (group) norm -> optional per-channel affine -> GELU] -> 1x1x1
//! classifier -> argmax.  Weights are the unmodified brainchop `model.bin`.

use rayon::prelude::*;

pub const DIM: usize = 256;
pub const NVOX: usize = DIM * DIM * DIM;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Gelu {
    Exp2Sigmoid,
    TanhRational,
}

#[derive(Clone, Copy, Debug)]
pub struct NormSpec {
    pub q_low: f64,
    pub q_high: f64,
    pub denom_eps: f32,
    pub clamp: bool,
    pub linear_quantile: bool,
}

#[derive(Clone, Debug)]
pub struct ModelSpec {
    pub name: &'static str,
    pub chan: usize,
    pub nclass: usize,
    pub dilations: Vec<usize>,
    pub affine: bool,
    pub gelu: Gelu,
    pub norm: NormSpec,
}

pub fn model_spec(name: &str) -> Option<ModelSpec> {
    let ladder = vec![1, 3, 5, 7, 13, 19, 31, 19, 13, 7, 5, 3, 1];
    let rank_norm = NormSpec { q_low: 0.05, q_high: 0.95, denom_eps: 0.0, clamp: false, linear_quantile: false };
    match name {
        "mindsnap" => Some(ModelSpec { name: "mindsnap", chan: 24, nclass: 104, dilations: ladder, affine: true, gelu: Gelu::Exp2Sigmoid, norm: rank_norm }),
        "mindmap" => Some(ModelSpec { name: "mindmap", chan: 24, nclass: 18, dilations: ladder, affine: true, gelu: Gelu::Exp2Sigmoid, norm: rank_norm }),
        "mindmap-fast" | "model16chan18cls" => Some(ModelSpec { name: "mindmap-fast", chan: 16, nclass: 18, dilations: ladder, affine: true, gelu: Gelu::Exp2Sigmoid, norm: rank_norm }),
        "mindgrab" => Some(ModelSpec {
            name: "mindgrab",
            chan: 15,
            nclass: 2,
            dilations: [16, 8, 4, 2, 1].repeat(5),
            affine: false,
            gelu: Gelu::TanhRational,
            norm: NormSpec { q_low: 0.02, q_high: 0.98, denom_eps: 0.001, clamp: true, linear_quantile: true },
        }),
        _ => None,
    }
}

pub struct Layer {
    /// packed [27 taps][cin][cout], taps ordered (dz,dy,dx) with dx fastest
    pub kernel: Vec<f32>,
    pub cin: usize,
    pub dilation: usize,
    pub scale: Vec<f32>,
    pub bias: Vec<f32>,
}

pub struct MeshNet {
    pub spec: ModelSpec,
    pub layers: Vec<Layer>,
    pub cls_w: Vec<f32>, // [chan][nclass]
    pub cls_b: Vec<f32>,
}

impl MeshNet {
    pub fn load(spec: ModelSpec, bin: &[u8]) -> Result<Self, String> {
        let w: Vec<f32> = bin.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let c = spec.chan;
        let mut off = 0usize;
        let mut layers = vec![];
        for (l, &dil) in spec.dilations.iter().enumerate() {
            let cin = if l == 0 { 1 } else { c };
            let n = 27 * cin * c;
            if off + n > w.len() {
                return Err("model weights truncated".into());
            }
            let src = &w[off..off + n];
            let mut packed = vec![0f32; n];
            for dz in 0..3 {
                for dy in 0..3 {
                    for dx in 0..3 {
                        let dst_tap = dz * 9 + dy * 3 + dx;
                        let src_tap = dx * 9 + dy * 3 + dz; // TFJS [D,H,W] -> NIfTI [x,y,z]
                        for ic in 0..cin {
                            let s = (src_tap * cin + ic) * c;
                            let d = (dst_tap * cin + ic) * c;
                            packed[d..d + c].copy_from_slice(&src[s..s + c]);
                        }
                    }
                }
            }
            off += n;
            let (scale, bias) = if spec.affine {
                let a = &w[off..off + c * c];
                off += c * c;
                let b = w[off..off + c].to_vec();
                off += c;
                ((0..c).map(|i| a[i * c + i]).collect(), b)
            } else {
                (vec![1.0; c], vec![0.0; c])
            };
            layers.push(Layer { kernel: packed, cin, dilation: dil, scale, bias });
        }
        let cls_w = w[off..off + c * spec.nclass].to_vec();
        off += c * spec.nclass;
        let cls_b = w[off..off + spec.nclass].to_vec();
        off += spec.nclass;
        if off != w.len() {
            return Err(format!("weight layout mismatch: used {} of {} floats", off, w.len()));
        }
        Ok(MeshNet { spec, layers, cls_w, cls_b })
    }
}

// ------------------------------------------------------------------ GELU
#[inline(always)]
fn fast_exp2(x: f32) -> f32 {
    let mut x = x;
    if !(x > -126.0) {
        x = -126.0;
    }
    if x > 126.0 {
        x = 126.0;
    }
    let f = x.floor();
    let r = x - f;
    let mut p = 0.000216128448f32;
    p = p * r + 0.00124678648;
    p = p * r + 0.0096754498;
    p = p * r + 0.0554852814;
    p = p * r + 0.240229305;
    p = p * r + 0.693147044;
    p = p * r + 1.0;
    let scale = f32::from_bits((((f as i32) + 127) << 23) as u32);
    p * scale
}

#[inline(always)]
fn gelu_exp2(x: f32) -> f32 {
    let u = x + 0.044715 * x * x * x;
    x / (1.0 + fast_exp2(-2.302208198144325 * u))
}

#[inline(always)]
fn tanh_rational(x: f32) -> f32 {
    let x = x.clamp(-9.0, 9.0);
    let u = x * x;
    let mut p = -8.29118133e-14f32;
    p = p * u + 5.19263868e-11;
    p = p * u - 2.00294448e-08;
    p = p * u + 1.11017944e-05;
    p = p * u + 0.00309865153;
    p = p * u + 0.130791619;
    p = p * u + 0.99999994;
    let mut q = 0.000253859733f32;
    q = q * u + 0.024473751;
    q = q * u + 0.464124829;
    q = q * u + 1.0;
    x * p / q
}

#[inline(always)]
fn gelu_tanh(x: f32) -> f32 {
    let u = 0.797884583 * (x + 0.044715 * (x * x * x));
    (0.5 * x) * (1.0 + tanh_rational(u))
}

// ---------------------------------------------------------- normalization
fn quantile(cum: &[i64; 256], count: usize, q: f64, upper: bool, linear: bool) -> f64 {
    if linear {
        let rank = q * (count as f64 - 1.0);
        let base = rank.floor();
        let t = rank - base;
        let i = base as i64;
        let mut a = 0usize;
        while a < 255 && cum[a] <= i {
            a += 1;
        }
        let mut b = a;
        while b < 255 && cum[b] <= i + 1 {
            b += 1;
        }
        if t < 0.5 {
            a as f64 + (b as f64 - a as f64) * t
        } else {
            b as f64 - (b as f64 - a as f64) * (1.0 - t)
        }
    } else {
        let raw = if upper { (count as f64 * q).ceil() } else { count as f64 * q };
        let mut rank = if upper { if raw > 0.0 { raw as usize - 1 } else { 0 } } else { raw as usize };
        if rank >= count {
            rank = count - 1;
        }
        let mut bin = 0usize;
        while bin < 255 && cum[bin] <= rank as i64 {
            bin += 1;
        }
        bin as f64
    }
}

pub fn normalize_input(src: &[u8], spec: &NormSpec) -> Vec<f32> {
    let mut hist = [0i64; 256];
    for &v in src {
        hist[v as usize] += 1;
    }
    let mut cum = [0i64; 256];
    let mut run = 0;
    for i in 0..256 {
        run += hist[i];
        cum[i] = run;
    }
    let count = src.len();
    let mut low = quantile(&cum, count, spec.q_low, false, spec.linear_quantile) as f32;
    let mut high = quantile(&cum, count, spec.q_high, true, spec.linear_quantile) as f32;
    if high <= low && cum[0] < count as i64 {
        let mut fg = [0i64; 256];
        for i in 1..256 {
            fg[i] = cum[i] - cum[0];
        }
        let n = count - cum[0] as usize;
        low = quantile(&fg, n, spec.q_low, false, spec.linear_quantile) as f32;
        high = quantile(&fg, n, spec.q_high, true, spec.linear_quantile) as f32;
        if high <= low && high > 0.0 {
            low = 0.0;
        }
    }
    let mut den = high - low + spec.denom_eps;
    if !(den > 0.0) {
        den = 1.0;
    }
    src.par_iter()
        .map(|&v| {
            let mut x = (v as f32 - low) / den;
            if spec.clamp {
                if !(x > 0.0) {
                    x = 0.0;
                }
                if x > 1.0 {
                    x = 1.0;
                }
            }
            x
        })
        .collect()
}

// ------------------------------------------------------------- storage
/// Activation storage: f32 natively; f16 halves memory (used in the browser,
/// where a 24-channel 256^3 model would otherwise need 3.2 GB).
pub trait Act: Copy + Send + Sync + Default + 'static {
    fn ld(self) -> f32;
    fn st(v: f32) -> Self;
}
impl Act for f32 {
    #[inline(always)]
    fn ld(self) -> f32 {
        self
    }
    #[inline(always)]
    fn st(v: f32) -> Self {
        v
    }
}
impl Act for half::f16 {
    #[inline(always)]
    fn ld(self) -> f32 {
        self.to_f32()
    }
    #[inline(always)]
    fn st(v: f32) -> Self {
        half::f16::from_f32(v)
    }
}

// ------------------------------------------------------------- convolution
/// Dilated 3x3x3 'same' convolution with zero padding (register-blocked: 4 output
/// voxels x COUT channels are accumulated over all taps before one store).
/// src: NVOX * CIN, dst: NVOX * COUT (voxel-major, channel-minor).
fn conv3d<const CIN: usize, const COUT: usize, I: Act, O: Act>(src: &[I], dst: &mut [O], w: &[f32], dil: usize) {
    let d = dil as isize;
    let n = DIM as isize;
    dst.par_chunks_mut(DIM * COUT).enumerate().for_each(|(row, orow)| {
        let z = (row / DIM) as isize;
        let y = (row % DIM) as isize;
        // valid (tz,ty) rows
        let mut row_off = [0usize; 9];
        let mut row_tap = [0usize; 9];
        let mut nrows = 0;
        for tz in 0..3isize {
            let zz = z + (tz - 1) * d;
            if zz < 0 || zz >= n {
                continue;
            }
            for ty in 0..3isize {
                let yy = y + (ty - 1) * d;
                if yy < 0 || yy >= n {
                    continue;
                }
                row_off[nrows] = ((zz * n + yy) * n) as usize;
                row_tap[nrows] = (tz * 3 + ty) as usize * 3;
                nrows += 1;
            }
        }
        let segs: [(isize, isize, usize, usize); 3] = if n > 2 * d {
            [(0, d, 1, 2), (d, n - d, 0, 2), (n - d, n, 0, 1)]
        } else {
            [(0, n, 0, 2), (0, 0, 0, 0), (0, 0, 0, 0)]
        };
        let simple = n <= 2 * d;
        for &(xs, xe, txl, txh) in segs.iter() {
            if xs >= xe {
                continue;
            }
            // gather taps for this segment: (input voxel offset relative to x, weight ptr)
            let mut taps: [(isize, isize, usize); 27] = [(0, 0, 0); 27];
            let mut nt = 0;
            for r in 0..nrows {
                for tx in txl..=txh {
                    taps[nt] = (row_off[r] as isize, (tx as isize - 1) * d, (row_tap[r] + tx) * CIN * COUT);
                    nt += 1;
                }
            }
            let mut x = xs;
            while x + 4 <= xe && !simple {
                let mut acc = [[0f32; COUT]; 4];
                for t in 0..nt {
                    let (ro, dx, wo) = taps[t];
                    let base = (ro + x + dx) as usize * CIN;
                    let mut inp = [[0f32; CIN]; 4];
                    for b in 0..4 {
                        for ci in 0..CIN {
                            inp[b][ci] = src[base + b * CIN + ci].ld();
                        }
                    }
                    let wt = &w[wo..wo + CIN * COUT];
                    for ci in 0..CIN {
                        let wr: &[f32; COUT] = (&wt[ci * COUT..(ci + 1) * COUT]).try_into().unwrap();
                        let v0 = inp[0][ci];
                        let v1 = inp[1][ci];
                        let v2 = inp[2][ci];
                        let v3 = inp[3][ci];
                        for co in 0..COUT {
                            acc[0][co] += v0 * wr[co];
                            acc[1][co] += v1 * wr[co];
                            acc[2][co] += v2 * wr[co];
                            acc[3][co] += v3 * wr[co];
                        }
                    }
                }
                for b in 0..4 {
                    for co in 0..COUT {
                        orow[(x as usize + b) * COUT + co] = O::st(acc[b][co]);
                    }
                }
                x += 4;
            }
            while x < xe {
                let mut acc = [0f32; COUT];
                for t in 0..nt {
                    let (ro, dx, wo) = taps[t];
                    let xin = x + dx;
                    if xin < 0 || xin >= n {
                        continue;
                    }
                    let base = (ro + xin) as usize * CIN;
                    let wt = &w[wo..wo + CIN * COUT];
                    for ci in 0..CIN {
                        let v = src[base + ci].ld();
                        let wr: &[f32; COUT] = (&wt[ci * COUT..(ci + 1) * COUT]).try_into().unwrap();
                        for co in 0..COUT {
                            acc[co] += v * wr[co];
                        }
                    }
                }
                for co in 0..COUT {
                    orow[x as usize * COUT + co] = O::st(acc[co]);
                }
                x += 1;
            }
        }
    });
}

fn norm_gelu<const C: usize, S: Act>(buf: &mut [S], scale: &[f32], bias: &[f32], gelu: Gelu) {
    // per-z partial sums (double), folded serially -> independent of thread count
    let partial: Vec<([f64; C], [f64; C])> = buf
        .par_chunks(DIM * DIM * C)
        .map(|slab| {
            let mut s = [0.0f64; C];
            let mut q = [0.0f64; C];
            for v in slab.chunks_exact(C) {
                for c in 0..C {
                    let x = v[c].ld() as f64;
                    s[c] += x;
                    q[c] += x * x;
                }
            }
            (s, q)
        })
        .collect();
    let mut mean = [0f32; C];
    let mut invstd = [0f32; C];
    for c in 0..C {
        let mut s = 0.0;
        let mut q = 0.0;
        for p in &partial {
            s += p.0[c];
            q += p.1[c];
        }
        let m = s / NVOX as f64;
        let mut var = q / NVOX as f64 - m * m;
        if !(var > 0.0) {
            var = 0.0;
        }
        mean[c] = m as f32;
        invstd[c] = (1.0 / (var + 1e-5).sqrt()) as f32;
    }
    buf.par_chunks_mut(DIM * C).for_each(|row| {
        for v in row.chunks_exact_mut(C) {
            for c in 0..C {
                let nrm = (v[c].ld() - mean[c]) * invstd[c] * scale[c] + bias[c];
                v[c] = S::st(match gelu {
                    Gelu::Exp2Sigmoid => gelu_exp2(nrm),
                    Gelu::TanhRational => gelu_tanh(nrm),
                });
            }
        }
    });
}

fn classify<const C: usize, S: Act>(buf: &[S], w: &[f32], b: &[f32], nclass: usize) -> Vec<u8> {
    let mut labels = vec![0u8; NVOX];
    labels.par_chunks_mut(DIM).enumerate().for_each(|(r, lrow)| {
        let mut logit = vec![0f32; nclass];
        for x in 0..DIM {
            let v = &buf[(r * DIM + x) * C..(r * DIM + x + 1) * C];
            logit.copy_from_slice(b);
            for c in 0..C {
                let vc = v[c].ld();
                let wr = &w[c * nclass..(c + 1) * nclass];
                for k in 0..nclass {
                    logit[k] += vc * wr[k];
                }
            }
            let mut best = 0usize;
            let mut bv = f32::NEG_INFINITY;
            for k in 0..nclass {
                if logit[k] > bv {
                    bv = logit[k];
                    best = k;
                }
            }
            lrow[x] = best as u8;
        }
    });
    labels
}

/// Progress callback: (layer_index, total_layers)
pub type Progress<'a> = &'a (dyn Fn(usize, usize) + Sync);

fn run_typed<const C: usize, S: Act>(net: &MeshNet, input: Vec<f32>, progress: Progress) -> Vec<u8> {
    let mut a = vec![S::default(); NVOX * C];
    let mut b = vec![S::default(); NVOX * C];
    let nl = net.layers.len();
    conv3d::<1, C, f32, S>(&input, &mut a, &net.layers[0].kernel, net.layers[0].dilation);
    drop(input);
    norm_gelu::<C, S>(&mut a, &net.layers[0].scale, &net.layers[0].bias, net.spec.gelu);
    progress(1, nl + 1);
    for l in 1..nl {
        let layer = &net.layers[l];
        if l % 2 == 1 {
            conv3d::<C, C, S, S>(&a, &mut b, &layer.kernel, layer.dilation);
            norm_gelu::<C, S>(&mut b, &layer.scale, &layer.bias, net.spec.gelu);
        } else {
            conv3d::<C, C, S, S>(&b, &mut a, &layer.kernel, layer.dilation);
            norm_gelu::<C, S>(&mut a, &layer.scale, &layer.bias, net.spec.gelu);
        }
        progress(l + 1, nl + 1);
    }
    let last = if (nl - 1) % 2 == 1 { &b } else { &a };
    let out = classify::<C, S>(last, &net.cls_w, &net.cls_b, net.spec.nclass);
    progress(nl + 1, nl + 1);
    out
}

/// Run the network on a conformed 256^3 uint8 volume. Returns raw labels (before cleanup).
pub fn infer(net: &MeshNet, conformed: &[u8], progress: Progress) -> Vec<u8> {
    // half-precision storage on wasm32 (4 GB address space), or when FX_F16 is set
    let f16 = cfg!(target_arch = "wasm32") || std::env::var("FX_F16").is_ok();
    if f16 {
        infer_typed::<half::f16>(net, conformed, progress)
    } else {
        infer_typed::<f32>(net, conformed, progress)
    }
}

pub fn infer_typed<S: Act>(net: &MeshNet, conformed: &[u8], progress: Progress) -> Vec<u8> {
    let input = normalize_input(conformed, &net.spec.norm);
    match net.spec.chan {
        15 => run_typed::<15, S>(net, input, progress),
        16 => run_typed::<16, S>(net, input, progress),
        24 => run_typed::<24, S>(net, input, progress),
        c => panic!("unsupported channel count {}", c),
    }
}
