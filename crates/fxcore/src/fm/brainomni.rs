//! BrainOmni (Xiao et al., NeurIPS 2025; OpenTSLab/BrainOmni, MIT): a
//! foundation model for EEG and MEG together.
//!
//! * BrainTokenizer: each 2 s channel window (512 samples at 256 Hz) goes
//!   through a SEANet convolutional encoder (+ LSTM) to 8 tokens; a
//!   cross-attention "backward solution" maps the channels onto 16 latent
//!   sources ("neurons") using learned sensor embeddings (position,
//!   orientation, sensor type); a 4-level residual VQ quantises them; the
//!   decoder's "forward solution" projects the sources back onto any set of
//!   sensors and a SEANet decoder rebuilds each channel's waveform.
//! * BrainOmni: 12 spatial-temporal transformer blocks over the source
//!   tokens; `encode` returns the L2-normalised output of the first 11.
//!
//! The decoder can rebuild a channel the encoder never saw, which gives
//! reconstruction-based bad-channel scores, imputation of bad channels and a
//! denoised (codebook-constrained) copy of the data.

use super::ops::{gemm_serial, rms_norm, Linear};
use super::st::Weights;
use super::ubm::{design_notch_mne, resample_mne};
use crate::signal;
use rayon::prelude::*;
use serde_json::Value;

pub const SFREQ: f64 = 256.0;
pub const WIN: usize = 512;
pub const SEGMENT_S: f64 = 10.0;
pub const SENSOR_EEG: usize = 0;
pub const SENSOR_MAG: usize = 1;
pub const SENSOR_GRAD: usize = 2;

fn elu(x: f32) -> f32 {
    if x > 0.0 {
        x
    } else {
        x.exp_m1()
    }
}
fn selu(x: f32) -> f32 {
    const A: f32 = 1.673_263_2;
    const S: f32 = 1.050_701;
    if x > 0.0 {
        S * x
    } else {
        S * A * x.exp_m1()
    }
}

// ------------------------------------------------------------ preprocessing

/// Preprocess like BrainOmni's pretraining pipeline (factory/utils.py):
/// MNE FIR notch at 50 and 60 Hz, FFT resampling to 256 Hz, then the default
/// MNE FIR band-pass 0.1–96 Hz. Returns (channels x samples at 256 Hz).
pub fn preprocess(data: &[f32], n_ch: usize, n_times: usize, sfreq: f64) -> (Vec<f32>, usize) {
    let mut rows: Vec<Vec<f64>> = (0..n_ch).map(|c| data[c * n_times..(c + 1) * n_times].iter().map(|&v| v as f64).collect()).collect();
    let nyq = sfreq / 2.0;
    let fr: Vec<f64> = [50.0, 60.0].into_iter().filter(|f| f * 1.0025 + 0.5 < nyq).collect();
    if let Some(nf) = design_notch_mne(sfreq, &fr) {
        rows.par_iter_mut().for_each(|r| signal::fir_zero_phase_f64(r, &nf));
    }
    resample_mne(&mut rows, sfreq, SFREQ);
    if let Some(bf) = signal::design_filter(SFREQ, Some(0.1), Some(96.0)) {
        rows.par_iter_mut().for_each(|r| signal::fir_zero_phase_f64(r, &bf));
    }
    let nt = rows.first().map_or(0, |r| r.len());
    let mut out = vec![0f32; n_ch * nt];
    out.par_chunks_mut(nt.max(1)).zip(rows.par_iter()).for_each(|(o, r)| o.iter_mut().zip(r).for_each(|(a, b)| *a = *b as f32));
    (out, nt)
}

/// Per-segment normalisation (`sensortype_wise_normalize`): for each sensor
/// type, subtract the mean across channels at each sample (a common
/// reference), then divide by the standard deviation over all channels and
/// samples of that type. `x` is (channels x len), modified in place.
/// Returns the (type -> std) scales used.
pub fn normalize_segment(x: &mut [f32], len: usize, types: &[usize]) -> [f64; 3] {
    normalize_segment_masked(x, len, types, None)
}

/// As [`normalize_segment`], with the reference and scale computed from the
/// channels where `good` is true only (bad channels would distort both);
/// every channel of the type is then normalised with them.
pub fn normalize_segment_masked(x: &mut [f32], len: usize, types: &[usize], good: Option<&[bool]>) -> [f64; 3] {
    let mut scale = [1.0f64; 3];
    for (ty, eps) in [(SENSOR_EEG, 1e-5), (SENSOR_MAG, 1e-13), (SENSOR_GRAD, 1e-13)] {
        let all: Vec<usize> = (0..types.len()).filter(|&c| types[c] == ty).collect();
        let idx: Vec<usize> = all.iter().copied().filter(|&c| good.is_none_or(|g| g[c])).collect();
        if idx.is_empty() {
            continue;
        }
        let mut mean = vec![0f64; len];
        for &c in &idx {
            for t in 0..len {
                mean[t] += x[c * len + t] as f64;
            }
        }
        mean.iter_mut().for_each(|m| *m /= idx.len() as f64);
        let mut s = 0f64;
        let mut s2 = 0f64;
        let mut buf = vec![0f64; idx.len() * len];
        for (k, &c) in idx.iter().enumerate() {
            for t in 0..len {
                let v = x[c * len + t] as f64 - mean[t];
                buf[k * len + t] = v;
                s += v;
                s2 += v * v;
            }
        }
        let n = (idx.len() * len) as f64;
        let mu = s / n;
        let sd = ((s2 / n - mu * mu).max(0.0)).sqrt() + eps;
        for (k, &c) in idx.iter().enumerate() {
            for t in 0..len {
                x[c * len + t] = (buf[k * len + t] / sd) as f32;
            }
        }
        for &c in all.iter().filter(|c| !idx.contains(c)) {
            for t in 0..len {
                x[c * len + t] = ((x[c * len + t] as f64 - mean[t]) / sd) as f32;
            }
        }
        scale[ty] = sd;
    }
    scale
}

/// Channel description: MNE `loc` (position, ex, ey, ez) and sensor type.
#[derive(Clone, Debug)]
pub struct Sensor {
    pub loc: [f64; 12],
    pub kind: usize,
}

/// Sensor features (`extract_pos_sensor_type` + `normalize_pos`): position
/// and orientation (ex for planar gradiometers, ez for magnetometers and
/// axial gradiometers, zeros for EEG); positions are centred and scaled per
/// modality (EEG, MEG) to unit RMS radius / sqrt(3). Rows of 6 values.
pub fn sensor_features(s: &[Sensor]) -> Vec<f32> {
    let mut pos: Vec<[f64; 6]> = s
        .iter()
        .map(|c| {
            let l = &c.loc;
            match c.kind {
                SENSOR_EEG => [l[0], l[1], l[2], 0.0, 0.0, 0.0],
                SENSOR_GRAD => [l[0], l[1], l[2], l[3], l[4], l[5]],
                _ => [l[0], l[1], l[2], l[9], l[10], l[11]],
            }
        })
        .collect();
    for meg in [false, true] {
        let idx: Vec<usize> = (0..s.len()).filter(|&i| (s[i].kind != SENSOR_EEG) == meg).collect();
        if idx.is_empty() {
            continue;
        }
        // numpy does this in float32 (pos is cast before normalisation)
        let mut m = [0f64; 3];
        for &i in &idx {
            for d in 0..3 {
                m[d] += pos[i][d];
            }
        }
        m.iter_mut().for_each(|v| *v /= idx.len() as f64);
        let mut ss = 0f64;
        for &i in &idx {
            for d in 0..3 {
                pos[i][d] -= m[d];
                ss += pos[i][d] * pos[i][d];
            }
        }
        let sc = (3.0 * ss / idx.len() as f64).sqrt();
        for &i in &idx {
            for d in 0..3 {
                pos[i][d] /= sc;
            }
        }
    }
    pos.iter().flat_map(|p| p.iter().map(|&v| v as f32)).collect()
}

// ------------------------------------------------------------------ layers

/// Reflect padding as in Encodec's `pad1d` (zero-extends inputs that are
/// shorter than the padding first). x: time-major (len x ch).
fn pad_reflect(x: &[f32], len: usize, ch: usize, left: usize, right: usize) -> (Vec<f32>, usize) {
    let maxp = left.max(right);
    let (src, l2, extra) = if len <= maxp {
        let e = maxp - len + 1;
        let mut v = x[..len * ch].to_vec();
        v.resize((len + e) * ch, 0.0);
        (v, len + e, e)
    } else {
        (x[..len * ch].to_vec(), len, 0)
    };
    let n = l2 + left + right - extra;
    let mut out = vec![0f32; n * ch];
    for t in 0..n {
        let i = t as isize - left as isize;
        let j = if i < 0 {
            (-i) as usize
        } else if (i as usize) >= l2 {
            2 * (l2 - 1) - i as usize
        } else {
            i as usize
        };
        out[t * ch..(t + 1) * ch].copy_from_slice(&src[j * ch..(j + 1) * ch]);
    }
    (out, n)
}

/// Weight-normalised Conv1d with Encodec "same" reflect padding.
struct SConv {
    w: Vec<f32>, // (k*c_in) x c_out, row = kk*c_in + ci
    b: Vec<f32>,
    c_in: usize,
    c_out: usize,
    k: usize,
    stride: usize,
}

fn weight_norm(ws: &Weights, name: &str) -> Result<(Vec<f32>, Vec<usize>), String> {
    let v = ws.get(&format!("{name}.weight_v"))?;
    let g = ws.vec(&format!("{name}.weight_g"))?;
    let d0 = v.shape[0];
    let per = v.data.len() / d0;
    let mut w = v.data.clone();
    for o in 0..d0 {
        let r = &mut w[o * per..(o + 1) * per];
        let n = r.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>().sqrt() as f32;
        let s = g[o] / n;
        r.iter_mut().for_each(|x| *x *= s);
    }
    Ok((w, v.shape.clone()))
}

impl SConv {
    fn from(ws: &Weights, name: &str, stride: usize) -> Result<SConv, String> {
        let (w, sh) = weight_norm(ws, &format!("{name}.conv.conv"))?;
        let (c_out, c_in, k) = (sh[0], sh[1], sh[2]);
        let mut p = vec![0f32; k * c_in * c_out];
        for o in 0..c_out {
            for i in 0..c_in {
                for kk in 0..k {
                    p[(kk * c_in + i) * c_out + o] = w[(o * c_in + i) * k + kk];
                }
            }
        }
        Ok(SConv { w: p, b: ws.vec(&format!("{name}.conv.conv.bias"))?, c_in, c_out, k, stride })
    }
    /// x: (len x c_in) -> (len' x c_out)
    fn fwd(&self, x: &[f32], len: usize) -> (Vec<f32>, usize) {
        let (k, s) = (self.k, self.stride);
        let total = (k - 1) as isize - (s as isize - 1);
        let total = total.max(0) as usize;
        let nf = (len as f64 - k as f64 + total as f64) / s as f64 + 1.0;
        let ideal = (nf.ceil() as isize - 1) * s as isize + (k as isize - total as isize);
        let extra = (ideal - len as isize).max(0) as usize;
        let right = total / 2;
        let left = total - right;
        let (xp, lp) = pad_reflect(x, len, self.c_in, left, right + extra);
        let lo = (lp - k) / s + 1;
        let ck = k * self.c_in;
        let mut col = vec![0f32; lo * ck];
        for t in 0..lo {
            col[t * ck..(t + 1) * ck].copy_from_slice(&xp[t * s * self.c_in..(t * s + k) * self.c_in]);
        }
        let mut y = vec![0f32; lo * self.c_out];
        gemm_serial(&col, &self.w, &mut y, lo, ck, self.c_out);
        for r in y.chunks_mut(self.c_out) {
            r.iter_mut().zip(&self.b).for_each(|(a, b)| *a += b);
        }
        (y, lo)
    }
}

/// Weight-normalised ConvTranspose1d, trimmed symmetrically (non-causal).
struct SConvT {
    w: Vec<f32>, // c_in x (k*c_out), col = kk*c_out + co
    b: Vec<f32>,
    c_in: usize,
    c_out: usize,
    k: usize,
    stride: usize,
}

impl SConvT {
    fn from(ws: &Weights, name: &str, stride: usize) -> Result<SConvT, String> {
        let (w, sh) = weight_norm(ws, &format!("{name}.convtr.convtr"))?;
        let (c_in, c_out, k) = (sh[0], sh[1], sh[2]);
        let mut p = vec![0f32; c_in * k * c_out];
        for i in 0..c_in {
            for o in 0..c_out {
                for kk in 0..k {
                    p[i * k * c_out + kk * c_out + o] = w[(i * c_out + o) * k + kk];
                }
            }
        }
        Ok(SConvT { w: p, b: ws.vec(&format!("{name}.convtr.convtr.bias"))?, c_in, c_out, k, stride })
    }
    fn fwd(&self, x: &[f32], len: usize) -> (Vec<f32>, usize) {
        let (k, s, co) = (self.k, self.stride, self.c_out);
        let mut y = vec![0f32; len * k * co];
        gemm_serial(x, &self.w, &mut y, len, self.c_in, k * co);
        let full = (len - 1) * s + k;
        let mut o = vec![0f32; full * co];
        for t in 0..len {
            for kk in 0..k {
                let dst = &mut o[(t * s + kk) * co..(t * s + kk + 1) * co];
                let src = &y[(t * k + kk) * co..(t * k + kk + 1) * co];
                dst.iter_mut().zip(src).for_each(|(a, b)| *a += b);
            }
        }
        let total = k - s;
        let right = total / 2;
        let left = total - right;
        let n = full - left - right;
        let mut out = o[left * co..(left + n) * co].to_vec();
        for r in out.chunks_mut(co) {
            r.iter_mut().zip(&self.b).for_each(|(a, b)| *a += b);
        }
        (out, n)
    }
}

struct ResBlock {
    c1: SConv,
    c2: SConv,
    sc: SConv,
}

impl ResBlock {
    fn from(ws: &Weights, name: &str) -> Result<ResBlock, String> {
        Ok(ResBlock { c1: SConv::from(ws, &format!("{name}.block.1"), 1)?, c2: SConv::from(ws, &format!("{name}.block.3"), 1)?, sc: SConv::from(ws, &format!("{name}.shortcut"), 1)? })
    }
    fn fwd(&self, x: &[f32], len: usize) -> Vec<f32> {
        let a: Vec<f32> = x.iter().map(|&v| elu(v)).collect();
        let (h, _) = self.c1.fwd(&a, len);
        let h: Vec<f32> = h.iter().map(|&v| elu(v)).collect();
        let (h, _) = self.c2.fwd(&h, len);
        let (s, _) = self.sc.fwd(x, len);
        s.iter().zip(&h).map(|(a, b)| a + b).collect()
    }
}

/// 2-layer unidirectional LSTM with a skip connection (Encodec SLSTM).
struct Lstm {
    layers: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)>, // (W_ih^T d x 4d, W_hh^T d x 4d, b_ih + b_hh)
    d: usize,
}

impl Lstm {
    fn from(ws: &Weights, name: &str, n: usize) -> Result<Lstm, String> {
        let mut layers = vec![];
        let mut d = 0;
        for l in 0..n {
            let wi = ws.get(&format!("{name}.lstm.weight_ih_l{l}"))?;
            let wh = ws.get(&format!("{name}.lstm.weight_hh_l{l}"))?;
            d = wi.shape[1];
            let bi = ws.vec(&format!("{name}.lstm.bias_ih_l{l}"))?;
            let bh = ws.vec(&format!("{name}.lstm.bias_hh_l{l}"))?;
            let b: Vec<f32> = bi.iter().zip(&bh).map(|(a, b)| a + b).collect();
            layers.push((super::ops::transpose(&wi.data, 4 * d, d), super::ops::transpose(&wh.data, 4 * d, d), b));
        }
        Ok(Lstm { layers, d })
    }
    fn fwd(&self, x: &[f32], len: usize) -> Vec<f32> {
        let d = self.d;
        let mut h_in = x.to_vec();
        for (wi, wh, b) in &self.layers {
            let mut g = vec![0f32; len * 4 * d];
            gemm_serial(&h_in, wi, &mut g, len, d, 4 * d);
            let mut h = vec![0f32; d];
            let mut c = vec![0f32; d];
            let mut out = vec![0f32; len * d];
            let mut gh = vec![0f32; 4 * d];
            for t in 0..len {
                gemm_serial(&h, wh, &mut gh, 1, d, 4 * d);
                let gt = &g[t * 4 * d..(t + 1) * 4 * d];
                for j in 0..d {
                    let i = sigmoid(gt[j] + gh[j] + b[j]);
                    let f = sigmoid(gt[d + j] + gh[d + j] + b[d + j]);
                    let gg = (gt[2 * d + j] + gh[2 * d + j] + b[2 * d + j]).tanh();
                    let o = sigmoid(gt[3 * d + j] + gh[3 * d + j] + b[3 * d + j]);
                    c[j] = f * c[j] + i * gg;
                    h[j] = o * c[j].tanh();
                }
                out[t * d..(t + 1) * d].copy_from_slice(&h);
            }
            h_in = out;
        }
        h_in.iter().zip(x).map(|(a, b)| a + b).collect()
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

enum Layer {
    Conv(SConv),
    ConvT(SConvT),
    Res(ResBlock),
    Lstm(Lstm),
    Elu,
}

struct SeaNet(Vec<Layer>);

impl SeaNet {
    fn fwd(&self, x: &[f32], len: usize) -> (Vec<f32>, usize) {
        let (mut h, mut l) = (x.to_vec(), len);
        for layer in &self.0 {
            match layer {
                Layer::Conv(c) => (h, l) = c.fwd(&h, l),
                Layer::ConvT(c) => (h, l) = c.fwd(&h, l),
                Layer::Res(r) => h = r.fwd(&h, l),
                Layer::Lstm(m) => h = m.fwd(&h, l),
                Layer::Elu => h.iter_mut().for_each(|v| *v = elu(*v)),
            }
        }
        (h, l)
    }
    fn encoder(ws: &Weights, p: &str, ratios: &[usize]) -> Result<SeaNet, String> {
        // conv, [res, elu, down conv] per reversed ratio, lstm, elu, conv
        let mut v = vec![Layer::Conv(SConv::from(ws, &format!("{p}.model.0"), 1)?)];
        let mut i = 1;
        for &r in ratios.iter().rev() {
            v.push(Layer::Res(ResBlock::from(ws, &format!("{p}.model.{i}"))?));
            v.push(Layer::Elu);
            v.push(Layer::Conv(SConv::from(ws, &format!("{p}.model.{}", i + 2), r)?));
            i += 3;
        }
        v.push(Layer::Lstm(Lstm::from(ws, &format!("{p}.model.{i}"), 2)?));
        v.push(Layer::Elu);
        v.push(Layer::Conv(SConv::from(ws, &format!("{p}.model.{}", i + 2), 1)?));
        Ok(SeaNet(v))
    }
    fn decoder(ws: &Weights, p: &str, ratios: &[usize]) -> Result<SeaNet, String> {
        let mut v = vec![Layer::Conv(SConv::from(ws, &format!("{p}.model.0"), 1)?), Layer::Lstm(Lstm::from(ws, &format!("{p}.model.1"), 2)?)];
        let mut i = 2;
        for &r in ratios {
            v.push(Layer::Elu);
            v.push(Layer::ConvT(SConvT::from(ws, &format!("{p}.model.{}", i + 1), r)?));
            v.push(Layer::Res(ResBlock::from(ws, &format!("{p}.model.{}", i + 2))?));
            i += 3;
        }
        v.push(Layer::Elu);
        v.push(Layer::Conv(SConv::from(ws, &format!("{p}.model.{}", i + 1), 1)?));
        Ok(SeaNet(v))
    }
}

/// Cross-attention of `q` (nq x d) over keys/values (nk x d), `heads` heads.
fn xattn(q: &[f32], k: &[f32], v: &[f32], nq: usize, nk: usize, d: usize, heads: usize) -> Vec<f32> {
    let hd = d / heads;
    let sc = 1.0 / (hd as f32).sqrt();
    let mut out = vec![0f32; nq * d];
    let mut s = vec![0f32; nk];
    for h in 0..heads {
        for i in 0..nq {
            let qi = &q[i * d + h * hd..i * d + (h + 1) * hd];
            let mut m = f32::NEG_INFINITY;
            for j in 0..nk {
                let kj = &k[j * d + h * hd..j * d + (h + 1) * hd];
                let mut a = 0f32;
                for e in 0..hd {
                    a += qi[e] * kj[e];
                }
                s[j] = a * sc;
                m = m.max(s[j]);
            }
            let mut t = 0f32;
            for x in s.iter_mut() {
                *x = (*x - m).exp();
                t += *x;
            }
            let o = &mut out[i * d + h * hd..i * d + (h + 1) * hd];
            for j in 0..nk {
                let w = s[j] / t;
                let vj = &v[j * d + h * hd..j * d + (h + 1) * hd];
                for e in 0..hd {
                    o[e] += w * vj[e];
                }
            }
        }
    }
    out
}

/// Two-layer MLP with SELU (the model's FeedForward).
struct Ff {
    a: Linear,
    b: Linear,
}
impl Ff {
    fn from(ws: &Weights, p: &str) -> Result<Ff, String> {
        Ok(Ff { a: Linear::from(ws, &format!("{p}.layer.0"), true)?, b: Linear::from(ws, &format!("{p}.layer.2"), true)? })
    }
    fn fwd(&self, x: &[f32], rows: usize) -> Vec<f32> {
        let mut h = self.a.forward(x, rows);
        h.par_iter_mut().for_each(|v| *v = selu(*v));
        self.b.forward(&h, rows)
    }
}

// ---------------------------------------------------------------- tokenizer

pub struct Tokenizer {
    pub dim: usize,
    pub n_neuro: usize,
    pub heads: usize,
    pub hop: usize,
    pos1: Linear,
    pos2: Linear,
    type_emb: Vec<f32>,
    agg: Ff,
    snorm: Vec<f32>,
    enc: SeaNet,
    neuros: Vec<f32>,
    k_proj: Linear,
    bw_v: Linear,
    bw_proj: Linear,
    codebooks: Vec<(Vec<f32>, Vec<f32>)>, // (embed K x D, |e|^2)
    fw_kv: Option<Linear>,
    fw_proj: Option<Linear>,
    dec: Option<SeaNet>,
    pub n_params: usize,
}

/// Tokenizer output for one batch of windows.
pub struct TokOut {
    /// quantised source tokens: (n_neuro x n_tok x dim), n_tok = windows * 8
    pub feat: Vec<f32>,
    /// RVQ codebook indices: (n_neuro x n_tok x n_quantizers)
    pub idx: Vec<u16>,
    pub n_tok: usize,
}

impl Tokenizer {
    /// `ws` holds the tokenizer tensors without a prefix. The decoder is
    /// optional (BrainOmni's own copy is used for tokens only).
    pub fn new(cfg: &Value, ws: &Weights, with_decoder: bool) -> Result<Tokenizer, String> {
        let gi = |k: &str, d: usize| cfg.get(k).and_then(|v| v.as_u64()).map_or(d, |v| v as usize);
        let dim = gi("n_dim", 256);
        let heads = gi("n_head", 4);
        let ratios: Vec<usize> = cfg.get("ratios").and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|x| x.as_u64().map(|x| x as usize)).collect()).unwrap_or(vec![8, 4, 2]);
        let nq = gi("num_quantizers", 4);
        let neuros = ws.vec("encoder.neuros")?;
        let mut codebooks = vec![];
        for q in 0..nq {
            let e = ws.vec(&format!("quantizer.rvq.layers.{q}._codebook.embed"))?;
            let n2 = e.chunks(dim).map(|r| r.iter().map(|v| v * v).sum::<f32>()).collect();
            codebooks.push((e, n2));
        }
        let (fw_kv, fw_proj, dec) = if with_decoder {
            (Some(Linear::from(ws, "decoder.forwardsolution.kv", true)?), Some(Linear::from(ws, "decoder.forwardsolution.proj", true)?), Some(SeaNet::decoder(ws, "decoder.seanet_decoder", &ratios)?))
        } else {
            (None, None, None)
        };
        Ok(Tokenizer {
            dim,
            n_neuro: neuros.len() / dim,
            heads,
            hop: ratios.iter().product(),
            pos1: Linear::from(ws, "sensor_embed.pos_embedding_layer.0", true)?,
            pos2: Linear::from(ws, "sensor_embed.pos_embedding_layer.2", true)?,
            type_emb: ws.vec("sensor_embed.sensor_embedding_layer.weight")?,
            agg: Ff::from(ws, "sensor_embed.aggregate_mlp")?,
            snorm: ws.vec("sensor_embed.norm.weight")?,
            enc: SeaNet::encoder(ws, "encoder.seanet_encoder", &ratios)?,
            neuros,
            k_proj: Linear::from(ws, "encoder.k_proj", true)?,
            bw_v: Linear::from(ws, "encoder.backwardsolution.v", true)?,
            bw_proj: Linear::from(ws, "encoder.backwardsolution.proj", true)?,
            codebooks,
            fw_kv,
            fw_proj,
            dec,
            n_params: ws.t.iter().filter(|(k, _)| with_decoder || !k.starts_with("decoder.")).map(|(_, t)| t.numel()).sum(),
        })
    }

    pub fn has_decoder(&self) -> bool {
        self.dec.is_some()
    }

    /// Sensor embeddings (n_ch x dim) from features (n_ch x 6) and types.
    pub fn sensor_embed(&self, pos: &[f32], types: &[usize]) -> Vec<f32> {
        let n = types.len();
        let d = self.dim;
        let mut h = self.pos1.forward(pos, n);
        h.iter_mut().for_each(|v| *v = selu(*v));
        let mut x = self.pos2.forward(&h, n);
        for c in 0..n {
            let e = &self.type_emb[types[c] * d..(types[c] + 1) * d];
            x[c * d..(c + 1) * d].iter_mut().zip(e).for_each(|(a, b)| *a += b);
        }
        let f = self.agg.fwd(&x, n);
        x.iter_mut().zip(&f).for_each(|(a, b)| *a += b);
        rms_norm(&x, &self.snorm, d, 1e-6)
    }

    /// SEANet features of channel windows: x is (n_seq x 512) -> (n_seq x 8 x dim).
    pub fn conv_features(&self, x: &[f32], n_seq: usize) -> Vec<f32> {
        let t = WIN / self.hop;
        let d = self.dim;
        let mut out = vec![0f32; n_seq * t * d];
        out.par_chunks_mut(t * d).enumerate().for_each(|(i, o)| {
            let (y, _) = self.enc.fwd(&x[i * WIN..(i + 1) * WIN], WIN);
            o.copy_from_slice(&y[..t * d]);
        });
        out
    }

    /// Encode windows to source tokens and quantise them.
    /// `x`: (n_ch x n_win x 512) channel windows, `semb`: (n_ch x dim);
    /// `keep`: channels the encoder sees (others are masked out).
    pub fn encode(&self, x: &[f32], _n_ch: usize, n_win: usize, semb: &[f32], keep: &[usize]) -> TokOut {
        let nk = keep.len();
        let mut xs = vec![0f32; nk * n_win * WIN];
        for (j, &c) in keep.iter().enumerate() {
            xs[j * n_win * WIN..(j + 1) * n_win * WIN].copy_from_slice(&x[c * n_win * WIN..(c + 1) * n_win * WIN]);
        }
        let f = self.conv_features(&xs, nk * n_win);
        let rows: Vec<usize> = (0..nk).collect();
        self.encode_conv(&f, n_win, &rows, keep, semb)
    }

    /// Backward solution + quantisation from precomputed conv features
    /// `f` (rows x n_win*8 x dim): `rows[j]` is the row of the j-th kept
    /// channel in `f`, `chans[j]` its index in `semb`. Lets several channel
    /// masks share one pass of the convolutional encoder.
    pub fn encode_conv(&self, f: &[f32], n_win: usize, rows: &[usize], chans: &[usize], semb: &[f32]) -> TokOut {
        let d = self.dim;
        let t = WIN / self.hop;
        let nk = rows.len();
        let w = n_win * t;
        let mut xw = vec![0f32; w * nk * d];
        let mut xk = vec![0f32; w * nk * d];
        for j in 0..nk {
            let se = &semb[chans[j] * d..(chans[j] + 1) * d];
            for s in 0..w {
                let src = &f[(rows[j] * w + s) * d..(rows[j] * w + s + 1) * d];
                xw[(s * nk + j) * d..(s * nk + j + 1) * d].copy_from_slice(src);
                for e in 0..d {
                    xk[(s * nk + j) * d + e] = src[e] + se[e];
                }
            }
        }
        let k = self.k_proj.forward(&xk, w * nk);
        let v = self.bw_v.forward(&xw, w * nk);
        let nn = self.n_neuro;
        let mut att = vec![0f32; w * nn * d];
        att.par_chunks_mut(nn * d).enumerate().for_each(|(s, o)| {
            let r = xattn(&self.neuros, &k[s * nk * d..(s + 1) * nk * d], &v[s * nk * d..(s + 1) * nk * d], nn, nk, d, self.heads);
            o.copy_from_slice(&r);
        });
        let z = self.bw_proj.forward(&att, w * nn); // (W, nn, d)
        // quantise (L2-normalised), reorder to (nn, W, d)
        let nq = self.codebooks.len();
        let mut feat = vec![0f32; nn * w * d];
        let mut idx = vec![0u16; nn * w * nq];
        let rows: Vec<(Vec<f32>, Vec<u16>)> = (0..w * nn)
            .into_par_iter()
            .map(|r| {
                let zr = &z[r * d..(r + 1) * d];
                let n = zr.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
                let mut res: Vec<f32> = zr.iter().map(|v| v / n).collect();
                let mut q = vec![0f32; d];
                let mut ids = vec![0u16; nq];
                for (qi, (e, e2)) in self.codebooks.iter().enumerate() {
                    let r2: f32 = res.iter().map(|v| v * v).sum();
                    let mut best = (f32::INFINITY, 0usize);
                    for (ci, er) in e.chunks(d).enumerate() {
                        let mut dot = 0f32;
                        for j in 0..d {
                            dot += res[j] * er[j];
                        }
                        let dist = r2 - 2.0 * dot + e2[ci];
                        if dist < best.0 {
                            best = (dist, ci);
                        }
                    }
                    let er = &e[best.1 * d..(best.1 + 1) * d];
                    for j in 0..d {
                        res[j] -= er[j];
                        q[j] += er[j];
                    }
                    ids[qi] = best.1 as u16;
                }
                (q, ids)
            })
            .collect();
        for s in 0..w {
            for c in 0..nn {
                let (q, ids) = &rows[s * nn + c];
                feat[(c * w + s) * d..(c * w + s + 1) * d].copy_from_slice(q);
                idx[(c * w + s) * nq..(c * w + s + 1) * nq].copy_from_slice(ids);
            }
        }
        TokOut { feat, idx, n_tok: w }
    }

    /// Rebuild channel windows from source tokens (n_neuro x W x dim) for
    /// the channels whose embeddings are `semb` (n_out x dim). Output is
    /// (n_out x n_win x 512), in units of each window's z-score.
    pub fn decode(&self, feat: &[f32], n_tok: usize, semb: &[f32], n_out: usize) -> Vec<f32> {
        let (kv, proj, dec) = (self.fw_kv.as_ref().unwrap(), self.fw_proj.as_ref().unwrap(), self.dec.as_ref().unwrap());
        let d = self.dim;
        let nn = self.n_neuro;
        let t = WIN / self.hop;
        let n_win = n_tok / t;
        // per slot: neurons (nn x d) -> kv
        let mut nw = vec![0f32; n_tok * nn * d];
        for c in 0..nn {
            for s in 0..n_tok {
                nw[(s * nn + c) * d..(s * nn + c + 1) * d].copy_from_slice(&feat[(c * n_tok + s) * d..(c * n_tok + s + 1) * d]);
            }
        }
        let kvs = kv.forward(&nw, n_tok * nn); // (slot, nn, 2d)
        let mut att = vec![0f32; n_tok * n_out * d];
        att.par_chunks_mut(n_out * d).enumerate().for_each(|(s, o)| {
            let blk = &kvs[s * nn * 2 * d..(s + 1) * nn * 2 * d];
            let mut k = vec![0f32; nn * d];
            let mut v = vec![0f32; nn * d];
            for j in 0..nn {
                k[j * d..(j + 1) * d].copy_from_slice(&blk[j * 2 * d..j * 2 * d + d]);
                v[j * d..(j + 1) * d].copy_from_slice(&blk[j * 2 * d + d..(j + 1) * 2 * d]);
            }
            o.copy_from_slice(&xattn(semb, &k, &v, n_out, nn, d, self.heads));
        });
        let y = proj.forward(&att, n_tok * n_out); // (slot, ch, d)
        let mut out = vec![0f32; n_out * n_win * WIN];
        out.par_chunks_mut(WIN).enumerate().for_each(|(i, o)| {
            let (c, wi) = (i / n_win, i % n_win);
            let mut seq = vec![0f32; t * d];
            for tt in 0..t {
                let s = wi * t + tt;
                seq[tt * d..(tt + 1) * d].copy_from_slice(&y[(s * n_out + c) * d..(s * n_out + c + 1) * d]);
            }
            let (r, _) = dec.fwd(&seq, t);
            o.copy_from_slice(&r[..WIN]);
        });
        out
    }
}

/// Split (n_ch x len) into windows of 512 with the given stride, zero-padding
/// the end as `BrainTokenizer.unfold` does. Returns (n_ch x n_win x 512).
pub fn unfold(x: &[f32], n_ch: usize, len: usize, overlap: f64) -> (Vec<f32>, usize) {
    let stride = (WIN as f64 * (1.0 - overlap)) as usize;
    let mut l = len.max(WIN);
    if overlap > 0.0 {
        let rem = (l - WIN) % stride;
        if rem > 0 {
            l += stride - rem;
        }
    }
    let nw = (l - WIN) / stride + 1;
    let mut out = vec![0f32; n_ch * nw * WIN];
    for c in 0..n_ch {
        for w in 0..nw {
            for i in 0..WIN {
                let t = w * stride + i;
                if t < len {
                    out[(c * nw + w) * WIN + i] = x[c * len + t];
                }
            }
        }
    }
    (out, nw)
}

/// Per-window z-score as BrainTokenizer's `norm_target` (unbiased std).
pub fn norm_target(x: &mut [f32]) {
    x.par_chunks_mut(WIN).for_each(|r| {
        let n = r.len() as f64;
        let m = r.iter().map(|&v| v as f64).sum::<f64>() / n;
        let var = r.iter().map(|&v| (v as f64 - m).powi(2)).sum::<f64>() / (n - 1.0);
        let s = var.sqrt() + 1e-6;
        r.iter_mut().for_each(|v| *v = ((*v as f64 - m) / s) as f32);
    });
}

// -------------------------------------------------------------- BrainOmni LM

struct Attn {
    qkv: Linear,
    proj: Linear,
    heads: usize,
    rope: bool,
    /// RoPE frequencies and cached rotation table (t x d/2 complex) as
    /// stored in the checkpoint; the reference model uses the stored table
    /// for t < its length and recomputes beyond it from `freqs`.
    freqs: Vec<f32>,
    table: Vec<f32>,
    table_cplx: bool,
}

impl Attn {
    /// x: (n_seq x len x d) -> same
    fn fwd(&self, x: &[f32], n_seq: usize, len: usize, d: usize) -> Vec<f32> {
        let qkv = self.qkv.forward(x, n_seq * len);
        let hd = d / self.heads;
        // rope angles for this length: head h, pair j uses freq index h*hd/2 + j over d/2
        let rot: Vec<(f32, f32)> = if self.rope {
            let half = d / 2;
            // the released checkpoints store the table as real values (the
            // imaginary part was lost in a bf16 cast); PyTorch loads it back
            // into the complex buffer with a zero imaginary part
            let real_only = !self.table_cplx;
            let cached = if real_only { self.table.len() / half } else { self.table.len() / (2 * half) };
            let mut v = Vec::with_capacity(len * half);
            if len > cached || self.freqs.len() != half {
                // PyTorch rebuilds the whole table when the sequence outgrows it
                for t in 0..len {
                    for j in 0..half {
                        let f = self.freqs.get(j).copied().unwrap_or_else(|| 1.0f32 / 10000f32.powf((2 * j) as f32 / d as f32));
                        let a = (t as f32) * f;
                        v.push((a.cos(), a.sin()));
                    }
                }
            } else {
                for t in 0..len {
                    for j in 0..half {
                        if real_only {
                            v.push((self.table[t * half + j], 0.0));
                        } else {
                            let o = 2 * (t * half + j);
                            v.push((self.table[o], self.table[o + 1]));
                        }
                    }
                }
            }
            v
        } else {
            vec![]
        };
        let mut out = vec![0f32; n_seq * len * d];
        out.par_chunks_mut(len * d).enumerate().for_each(|(s, o)| {
            let blk = &qkv[s * len * 3 * d..(s + 1) * len * 3 * d];
            let mut q = vec![0f32; len * d];
            let mut k = vec![0f32; len * d];
            let mut v = vec![0f32; len * d];
            for t in 0..len {
                q[t * d..(t + 1) * d].copy_from_slice(&blk[t * 3 * d..t * 3 * d + d]);
                k[t * d..(t + 1) * d].copy_from_slice(&blk[t * 3 * d + d..t * 3 * d + 2 * d]);
                v[t * d..(t + 1) * d].copy_from_slice(&blk[t * 3 * d + 2 * d..(t + 1) * 3 * d]);
            }
            if self.rope {
                let half = d / 2;
                for t in 0..len {
                    for p in 0..half {
                        let (c, sn) = rot[t * half + p];
                        for m in [&mut q, &mut k] {
                            let (a, b) = (m[t * d + 2 * p], m[t * d + 2 * p + 1]);
                            m[t * d + 2 * p] = a * c - b * sn;
                            m[t * d + 2 * p + 1] = a * sn + b * c;
                        }
                    }
                }
            }
            let _ = hd;
            o.copy_from_slice(&xattn(&q, &k, &v, len, len, d, self.heads));
        });
        self.proj.forward(&out, n_seq * len)
    }
}

struct StBlock {
    n1: Vec<f32>,
    n2: Vec<f32>,
    time: Attn,
    space: Attn,
    ff: Ff,
}

pub struct BrainOmni {
    pub tok: Tokenizer,
    pub dim: usize,
    pub overlap: f64,
    projection: Option<Linear>,
    blocks: Vec<StBlock>,
    pub n_params: usize,
}

impl BrainOmni {
    pub fn new(cfg: &Value, ws: &Weights) -> Result<BrainOmni, String> {
        let gi = |k: &str, d: usize| cfg.get(k).and_then(|v| v.as_u64()).map_or(d, |v| v as usize);
        let tok = Tokenizer::new(cfg, &ws.sub("tokenizer"), false)?;
        let dim = gi("lm_dim", 256);
        let projection = if dim != tok.dim { Some(Linear::from(ws, "projection", true)?) } else { None };
        let heads = gi("lm_head", 8);
        let depth = gi("lm_depth", 12);
        let mut blocks = vec![];
        for b in 0..depth.saturating_sub(1) {
            let p = format!("blocks.{b}");
            let at = |n: &str, rope: bool| -> Result<Attn, String> {
                let rp = format!("{p}.{n}.rope_embedding_layer");
                Ok(Attn {
                    qkv: Linear::from(ws, &format!("{p}.{n}.qkv"), true)?,
                    proj: Linear::from(ws, &format!("{p}.{n}.proj"), true)?,
                    heads: heads / 2,
                    rope,
                    freqs: ws.vec(&format!("{rp}.freqs")).unwrap_or_default(),
                    table: ws.vec(&format!("{rp}.rotate")).unwrap_or_default(),
                    table_cplx: ws.get(&format!("{rp}.rotate")).is_ok_and(|t| t.shape.len() == 3),
                })
            };
            blocks.push(StBlock { n1: ws.vec(&format!("{p}.pre_attn_norm.weight"))?, n2: ws.vec(&format!("{p}.pre_ff_norm.weight"))?, time: at("time_attn", true)?, space: at("spatial_attn", false)?, ff: Ff::from(ws, &format!("{p}.ff"))? });
        }
        let overlap = cfg.get("overlap_ratio").and_then(|v| v.as_f64()).unwrap_or(0.25);
        let n_params = tok.n_params + ws.t.iter().filter(|(k, _)| k.starts_with("blocks.") && !k.contains(&format!("blocks.{}.", depth - 1)) && !k.contains("rope")).map(|(_, t)| t.numel()).sum::<usize>();
        let n_params = n_params + projection.as_ref().map_or(0, |p| p.d_in * p.d_out + p.d_out);
        Ok(BrainOmni { tok, dim, overlap, projection, blocks, n_params })
    }

    /// Encode a normalised segment (n_ch x len at 256 Hz) to
    /// (n_neuro x W x dim) L2-normalised features (BrainOmni.encode).
    pub fn encode(&self, x: &[f32], n_ch: usize, len: usize, semb: &[f32]) -> (Vec<f32>, usize) {
        let (xu, nw) = unfold(x, n_ch, len, self.overlap);
        let keep: Vec<usize> = (0..n_ch).collect();
        let t = self.tok.encode(&xu, n_ch, nw, semb, &keep);
        let (nn, w, d0, d) = (self.tok.n_neuro, t.n_tok, self.tok.dim, self.dim);
        let mut h = t.feat;
        for c in 0..nn {
            let ne = &self.tok.neuros[c * d0..(c + 1) * d0];
            for s in 0..w {
                h[(c * w + s) * d0..(c * w + s + 1) * d0].iter_mut().zip(ne).for_each(|(a, b)| *a += b);
            }
        }
        if let Some(p) = &self.projection {
            h = p.forward(&h, nn * w);
        }
        let half = d / 2;
        let dbg = std::env::var("FX_BO_DEBUG").ok();
        if let Some(p) = &dbg {
            std::fs::write(format!("{p}_h0.f32"), h.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).ok();
        }
        for (bi, b) in self.blocks.iter().enumerate() {
            let z = rms_norm(&h, &b.n1, d, 1e-6);
            // time attention on the first half (per neuron over W)
            let mut xt = vec![0f32; nn * w * half];
            // spatial attention on the second half (per slot over neurons)
            let mut xs = vec![0f32; w * nn * half];
            for c in 0..nn {
                for s in 0..w {
                    let r = &z[(c * w + s) * d..(c * w + s + 1) * d];
                    xt[(c * w + s) * half..(c * w + s + 1) * half].copy_from_slice(&r[..half]);
                    xs[(s * nn + c) * half..(s * nn + c + 1) * half].copy_from_slice(&r[half..]);
                }
            }
            let ot = b.time.fwd(&xt, nn, w, half);
            let os = b.space.fwd(&xs, w, nn, half);
            if let (Some(p), 0) = (&dbg, bi) {
                std::fs::write(format!("{p}_ot.f32"), ot.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).ok();
                std::fs::write(format!("{p}_os.f32"), os.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).ok();
            }
            for c in 0..nn {
                for s in 0..w {
                    let r = &mut h[(c * w + s) * d..(c * w + s + 1) * d];
                    let a = &os[(s * nn + c) * half..(s * nn + c + 1) * half];
                    let bb = &ot[(c * w + s) * half..(c * w + s + 1) * half];
                    for j in 0..half {
                        r[j] += a[j];
                        r[half + j] += bb[j];
                    }
                }
            }
            let z = rms_norm(&h, &b.n2, d, 1e-6);
            let f = b.ff.fwd(&z, nn * w);
            h.iter_mut().zip(&f).for_each(|(a, b)| *a += b);
            if let (Some(p), 0) = (&dbg, bi) {
                std::fs::write(format!("{p}_h1.f32"), h.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).ok();
            }
        }
        h.par_chunks_mut(d).for_each(|r| {
            let n = r.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
            r.iter_mut().for_each(|v| *v /= n);
        });
        (h, w)
    }
}

/// Pearson correlation of two equal-length rows.
pub fn corr(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len() as f64;
    let (ma, mb) = (a.iter().map(|&v| v as f64).sum::<f64>() / n, b.iter().map(|&v| v as f64).sum::<f64>() / n);
    let (mut sab, mut saa, mut sbb) = (0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        let (x, y) = (*x as f64 - ma, *y as f64 - mb);
        sab += x * y;
        saa += x * x;
        sbb += y * y;
    }
    if saa <= 0.0 || sbb <= 0.0 {
        0.0
    } else {
        sab / (saa * sbb).sqrt()
    }
}

