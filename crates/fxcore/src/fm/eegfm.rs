//! EEG foundation models, ported from their braindecode implementations
//! (braindecode 2.1, weights on the Hugging Face Hub under `braindecode/`,
//! BSD-3-Clause) and validated against them in validation/val_eegfm.py:
//!
//! * LaBraM (Jiang et al., ICLR 2024): temporal-conv patch tokens per channel
//!   and 1 s patch, learned channel and time embeddings, 12 ViT blocks with
//!   QK-LayerNorm and layer scale.
//! * CBraMod (Wang et al., ICLR 2025): conv + spectral patch embedding, a
//!   depthwise convolutional positional encoding over (channel, patch) and 12
//!   criss-cross blocks (spatial attention on half the features, temporal on
//!   the other half). Its pretraining head (`proj_out`) rebuilds masked
//!   patches, which the app uses for reconstruction-based artifact detection.
//! * EEGPT (Wang et al., NeurIPS 2024): 64-sample patches (stride 32) per
//!   channel with channel embeddings; per patch, 8 blocks mix the channels
//!   with 4 summary tokens, which are the output.
//! * BIOT (Yang et al., NeurIPS 2023): per-channel STFT magnitude frames
//!   embedded linearly, channel tokens and sinusoidal positions, 4 linear-
//!   attention blocks over the whole channel x time sequence.
//!
//! Input is one window (channels x samples) already preprocessed for the
//! model (see [`Spec`]); channels are given as indices into the model's
//! channel vocabulary.

use super::ops::{self, gelu, layer_norm, transpose, Conv1d, Linear};
use super::st::Weights;
use rayon::prelude::*;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Labram,
    Cbramod,
    Eegpt,
    Biot,
}

impl Kind {
    pub fn parse(s: &str) -> Result<Kind, String> {
        Ok(match s {
            "labram" => Kind::Labram,
            "cbramod" => Kind::Cbramod,
            "eegpt" => Kind::Eegpt,
            "biot" => Kind::Biot,
            _ => return Err(format!("unknown EEG foundation model {s}")),
        })
    }
    pub fn name(&self) -> &'static str {
        match self {
            Kind::Labram => "labram",
            Kind::Cbramod => "cbramod",
            Kind::Eegpt => "eegpt",
            Kind::Biot => "biot",
        }
    }
    pub fn spec(&self) -> Spec {
        match self {
            // LaBraM: 200 Hz, 0.1–75 Hz, unit 0.1 mV (paper §3, braindecode card)
            Kind::Labram => Spec { sfreq: 200.0, band: (Some(0.1), Some(75.0)), scale: Scale::Factor(1e4), patch: 200, win_default: 4.0, win_min: 1.0, win_max: 16.0, win_fixed: false, avg_ref: false },
            // CBraMod: 200 Hz, 0.3–75 Hz, unit 100 µV, 30 s pretraining samples
            Kind::Cbramod => Spec { sfreq: 200.0, band: (Some(0.3), Some(75.0)), scale: Scale::Factor(1e4), patch: 200, win_default: 10.0, win_min: 1.0, win_max: 30.0, win_fixed: false, avg_ref: false },
            // EEGPT: 256 Hz, average reference, mV; pretrained on 4 s windows, but
            // it has no time embedding, so any multiple of the 32-sample stride works
            Kind::Eegpt => Spec { sfreq: 256.0, band: (None, None), scale: Scale::Factor(1e3), patch: 32, win_default: 4.0, win_min: 0.5, win_max: 30.0, win_fixed: false, avg_ref: true },
            // BIOT: 200 Hz, 0.1–75 Hz, bipolar banana montage, each channel
            // divided by its 95th percentile of |x| (BIOT utils, TUAB loader)
            Kind::Biot => Spec { sfreq: 200.0, band: (Some(0.1), Some(75.0)), scale: Scale::Quantile95, patch: 100, win_default: 10.0, win_min: 1.0, win_max: 30.0, win_fixed: false, avg_ref: false },
        }
    }
    /// Channel vocabulary: the names the model knows, in its embedding order.
    pub fn vocab(&self) -> Vec<&'static str> {
        match self {
            Kind::Labram => LABRAM_CHANNELS.to_vec(),
            Kind::Cbramod => CBRAMOD_CHANNELS.to_vec(),
            Kind::Eegpt => EEGPT_CHANNELS.to_vec(),
            Kind::Biot => BIOT_CHANNELS.iter().map(|p| p.0).collect(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Scale {
    /// multiply volts by this factor
    Factor(f64),
    /// per window and channel, divide by the 95th percentile of |x|
    Quantile95,
}

/// Preprocessing and windowing a model expects.
#[derive(Clone, Copy, Debug)]
pub struct Spec {
    pub sfreq: f64,
    pub band: (Option<f64>, Option<f64>),
    pub scale: Scale,
    /// window lengths are multiples of this many samples
    pub patch: usize,
    pub win_default: f64,
    pub win_min: f64,
    pub win_max: f64,
    pub win_fixed: bool,
    pub avg_ref: bool,
}

/// LaBraM's channel order (rows 1.. of `position_embedding`).
pub const LABRAM_CHANNELS: [&str; 128] = [
    "FP1", "FPZ", "FP2", "AF9", "AF7", "AF5", "AF3", "AF1", "AFZ", "AF2", "AF4", "AF6", "AF8", "AF10", "F9", "F7", "F5", "F3", "F1", "FZ", "F2", "F4", "F6", "F8", "F10", "FT9", "FT7", "FC5", "FC3", "FC1", "FCZ", "FC2", "FC4", "FC6", "FT8", "FT10", "T9", "T7", "C5", "C3", "C1", "CZ", "C2", "C4", "C6", "T8", "T10", "TP9",
    "TP7", "CP5", "CP3", "CP1", "CPZ", "CP2", "CP4", "CP6", "TP8", "TP10", "P9", "P7", "P5", "P3", "P1", "PZ", "P2", "P4", "P6", "P8", "P10", "PO9", "PO7", "PO5", "PO3", "PO1", "POZ", "PO2", "PO4", "PO6", "PO8", "PO10", "O1", "OZ", "O2", "O9", "CB1", "CB2", "IZ", "O10", "T3", "T5", "T4", "T6", "M1", "M2", "A1", "A2", "CFC1", "CFC2",
    "CFC3", "CFC4", "CFC5", "CFC6", "CFC7", "CFC8", "CCP1", "CCP2", "CCP3", "CCP4", "CCP5", "CCP6", "CCP7", "CCP8", "T1", "T2", "FTT9H", "TTP7H", "TPP9H", "FTT10H", "TPP8H", "TPP10H", "FP1-F7", "F7-T7", "T7-P7", "P7-O1", "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
];

/// The 19 TUEG channels CBraMod was pretrained on, in their order (the
/// positional convolution reads neighbouring rows).
pub const CBRAMOD_CHANNELS: [&str; 19] = ["FP1", "FP2", "F7", "F3", "FZ", "F4", "F8", "T7", "C3", "CZ", "C4", "T8", "P7", "P3", "PZ", "P4", "P8", "O1", "O2"];

/// EEGPT's channel vocabulary (rows of `chan_embed`, CHANNEL_DICT order).
pub const EEGPT_CHANNELS: [&str; 62] = [
    "FP1", "FPZ", "FP2", "AF7", "AF3", "AF4", "AF8", "F7", "F5", "F3", "F1", "FZ", "F2", "F4", "F6", "F8", "FT7", "FC5", "FC3", "FC1", "FCZ", "FC2", "FC4", "FC6", "FT8", "T7", "C5", "C3", "C1", "CZ", "C2", "C4", "C6", "T8", "TP7", "CP5", "CP3", "CP1", "CPZ", "CP2", "CP4", "CP6", "TP8", "P7", "P5", "P3", "P1", "PZ", "P2", "P4", "P6", "P8", "PO7",
    "PO5", "PO3", "POZ", "PO4", "PO6", "PO8", "O1", "OZ", "O2",
];

/// BIOT's 18 bipolar channels (rows of `channel_tokens`): the 16-channel
/// banana montage plus C3-A2 and C4-A1 (BIOT README).
pub const BIOT_CHANNELS: [(&str, &str, &str); 18] = [
    ("FP1-F7", "FP1", "F7"),
    ("F7-T7", "F7", "T7"),
    ("T7-P7", "T7", "P7"),
    ("P7-O1", "P7", "O1"),
    ("FP2-F8", "FP2", "F8"),
    ("F8-T8", "F8", "T8"),
    ("T8-P8", "T8", "P8"),
    ("P8-O2", "P8", "O2"),
    ("FP1-F3", "FP1", "F3"),
    ("F3-C3", "F3", "C3"),
    ("C3-P3", "C3", "P3"),
    ("P3-O1", "P3", "O1"),
    ("FP2-F4", "FP2", "F4"),
    ("F4-C4", "F4", "C4"),
    ("C4-P4", "C4", "P4"),
    ("P4-O2", "P4", "O2"),
    ("C3-A2", "C3", "A2"),
    ("C4-A1", "C4", "A1"),
];

/// Electrodes the BIOT montage needs.
pub const BIOT_ELECTRODES: [&str; 18] = ["FP1", "F7", "T7", "P7", "O1", "FP2", "F8", "T8", "P8", "O2", "F3", "C3", "P3", "F4", "C4", "P4", "A1", "A2"];

/// Encoder output for one window.
pub struct EegOut {
    /// tokens, (rows x n_patch x dim): rows are channels (LaBraM, CBraMod,
    /// BIOT) or the 4 summary tokens (EEGPT)
    pub tokens: Vec<f32>,
    pub rows: usize,
    pub n_patch: usize,
    /// window feature (dim): the model's own pooling
    pub pooled: Vec<f32>,
}

// ------------------------------------------------------------------ helpers

fn conv_from4(ws: &Weights, name: &str, stride: usize, pad: usize) -> Result<Conv1d, String> {
    // a Conv2d with kernel (1, k) used as a Conv1d along time
    let w = ws.get(&format!("{name}.weight"))?;
    let (c_out, c_in, k) = (w.shape[0], w.shape[1], *w.shape.last().unwrap());
    Ok(Conv1d { wt: transpose(&w.data, c_out, c_in * k), b: Some(ws.vec(&format!("{name}.bias"))?), c_in, c_out, k, stride, pad })
}

/// GroupNorm of a Conv2d output laid out as (rows, C, W), i.e. a (1, C, rows,
/// W) tensor: each group's statistics run over all rows.
fn group_norm_rows(x: &mut [f32], rows: usize, c: usize, w: usize, groups: usize, gw: &[f32], gb: &[f32], eps: f64) {
    let cg = c / groups;
    for g in 0..groups {
        let (s, s2) = (0..rows)
            .into_par_iter()
            .map(|r| {
                let mut a = 0f64;
                let mut b = 0f64;
                for ci in g * cg..(g + 1) * cg {
                    for &v in &x[(r * c + ci) * w..(r * c + ci + 1) * w] {
                        a += v as f64;
                        b += v as f64 * v as f64;
                    }
                }
                (a, b)
            })
            .reduce(|| (0.0, 0.0), |p, q| (p.0 + q.0, p.1 + q.1));
        let n = (rows * cg * w) as f64;
        let m = s / n;
        let var = (s2 / n - m * m).max(0.0);
        let r = 1.0 / (var + eps).sqrt();
        x.par_chunks_mut(c * w).for_each(|row| {
            for ci in g * cg..(g + 1) * cg {
                let (a, b) = (gw[ci], gb[ci]);
                for v in &mut row[ci * w..(ci + 1) * w] {
                    *v = ((*v as f64 - m) * r) as f32 * a + b;
                }
            }
        });
    }
}

fn gelu_inplace(x: &mut [f32]) {
    x.par_iter_mut().for_each(|v| *v = gelu(*v));
}

/// Multi-head softmax attention over many short sequences at once.
/// q, k, v: (nseq, n, heads*hd); returns the same shape.
fn mha_many(q: &[f32], k: &[f32], v: &[f32], nseq: usize, n: usize, heads: usize, hd: usize) -> Vec<f32> {
    let d = heads * hd;
    let scale = 1.0 / (hd as f32).sqrt();
    let mut out = vec![0f32; nseq * n * d];
    out.par_chunks_mut(n * d).enumerate().for_each(|(s, o)| {
        let base = s * n * d;
        let mut sc = vec![0f32; n];
        for h in 0..heads {
            for i in 0..n {
                let qi = &q[base + i * d + h * hd..base + i * d + (h + 1) * hd];
                let mut mx = f32::NEG_INFINITY;
                for j in 0..n {
                    let kj = &k[base + j * d + h * hd..base + j * d + (h + 1) * hd];
                    let mut t = 0f32;
                    for e in 0..hd {
                        t += qi[e] * kj[e];
                    }
                    sc[j] = t * scale;
                    mx = mx.max(sc[j]);
                }
                let mut z = 0f32;
                for x in sc.iter_mut() {
                    *x = (*x - mx).exp();
                    z += *x;
                }
                let oi = &mut o[i * d + h * hd..i * d + (h + 1) * hd];
                for j in 0..n {
                    let p = sc[j] / z;
                    let vj = &v[base + j * d + h * hd..base + j * d + (h + 1) * hd];
                    for e in 0..hd {
                        oi[e] += p * vj[e];
                    }
                }
            }
        }
    });
    out
}

fn add_inplace(x: &mut [f32], y: &[f32]) {
    x.par_iter_mut().zip(y.par_iter()).for_each(|(a, b)| *a += b);
}

fn add_scaled(x: &mut [f32], y: &[f32], g: &[f32]) {
    let d = g.len();
    x.par_chunks_mut(d).zip(y.par_chunks(d)).for_each(|(a, b)| {
        for j in 0..d {
            a[j] += g[j] * b[j];
        }
    });
}

struct Norm {
    w: Vec<f32>,
    b: Vec<f32>,
    eps: f32,
}
impl Norm {
    fn from(ws: &Weights, name: &str, eps: f32) -> Result<Norm, String> {
        Ok(Norm { w: ws.vec(&format!("{name}.weight"))?, b: ws.vec(&format!("{name}.bias"))?, eps })
    }
    fn fwd(&self, x: &[f32]) -> Vec<f32> {
        layer_norm(x, Some(&self.w), Some(&self.b), self.w.len(), self.eps)
    }
}

struct Mlp {
    fc1: Linear,
    fc2: Linear,
}
impl Mlp {
    fn fwd(&self, x: &[f32], rows: usize) -> Vec<f32> {
        let mut h = self.fc1.forward(x, rows);
        gelu_inplace(&mut h);
        self.fc2.forward(&h, rows)
    }
}

/// Mean over rows of a (rows x d) matrix.
fn mean_rows(x: &[f32], d: usize) -> Vec<f32> {
    let n = x.len() / d;
    let mut m = vec![0f64; d];
    for r in x.chunks(d) {
        for j in 0..d {
            m[j] += r[j] as f64;
        }
    }
    m.iter().map(|v| (v / n as f64) as f32).collect()
}

// ------------------------------------------------------------------- LaBraM

struct LabramBlock {
    n1: Norm,
    qkv: Linear,
    qn: Norm,
    kn: Norm,
    proj: Linear,
    g1: Vec<f32>,
    n2: Norm,
    mlp: Mlp,
    g2: Vec<f32>,
}

pub struct Labram {
    convs: Vec<(Conv1d, Norm)>,
    cls: Vec<f32>,
    pos: Vec<f32>,
    time: Vec<f32>,
    n_time: usize,
    blocks: Vec<LabramBlock>,
    heads: usize,
}

impl Labram {
    fn new(ws: &Weights) -> Result<Labram, String> {
        let p = "patch_embed.temporal_conv";
        let convs = vec![
            (conv_from4(ws, &format!("{p}.conv1"), 8, 7)?, Norm::from(ws, &format!("{p}.norm1"), 1e-5)?),
            (conv_from4(ws, &format!("{p}.conv2"), 1, 1)?, Norm::from(ws, &format!("{p}.norm2"), 1e-5)?),
            (conv_from4(ws, &format!("{p}.conv3"), 1, 1)?, Norm::from(ws, &format!("{p}.norm3"), 1e-5)?),
        ];
        let mut blocks = vec![];
        let mut i = 0;
        while ws.has(&format!("blocks.{i}.norm1.weight")) {
            let b = format!("blocks.{i}");
            blocks.push(LabramBlock {
                n1: Norm::from(ws, &format!("{b}.norm1"), 1e-6)?,
                qkv: Linear::from(ws, &format!("{b}.attn.qkv"), false)?,
                qn: Norm::from(ws, &format!("{b}.attn.q_norm"), 1e-6)?,
                kn: Norm::from(ws, &format!("{b}.attn.k_norm"), 1e-6)?,
                proj: Linear::from(ws, &format!("{b}.attn.proj"), true)?,
                g1: ws.vec(&format!("{b}.gamma_1"))?,
                n2: Norm::from(ws, &format!("{b}.norm2"), 1e-6)?,
                mlp: Mlp { fc1: Linear::from(ws, &format!("{b}.mlp.0"), true)?, fc2: Linear::from(ws, &format!("{b}.mlp.2"), true)? },
                g2: ws.vec(&format!("{b}.gamma_2"))?,
            });
            i += 1;
        }
        let time = ws.get("temporal_embedding")?;
        Ok(Labram { convs, cls: ws.vec("cls_token")?, pos: ws.vec("position_embedding")?, n_time: time.shape[1], time: time.data.clone(), blocks, heads: 10 })
    }

    fn encode(&self, x: &[f32], n_ch: usize, len: usize, ids: &[usize]) -> EegOut {
        const P: usize = 200;
        let np = len / P;
        assert!(np >= 1 && np <= self.n_time, "LaBraM: window must be 1–{} s", self.n_time);
        let rows = n_ch * np;
        // temporal conv over each patch (rows of (C, W))
        let mut h: Vec<f32> = x[..rows * P].to_vec();
        let mut w = P;
        let mut c = 1;
        for (cv, nm) in &self.convs {
            let mut y = cv.forward(&h, rows, w);
            w = cv.out_len(w);
            c = cv.c_out;
            group_norm_rows(&mut y, rows, c, w, 4, &nm.w, &nm.b, nm.eps as f64);
            gelu_inplace(&mut y);
            h = y;
        }
        // token feature index t*C + c
        let d = c * w;
        let n = rows + 1;
        let mut t = vec![0f32; n * d];
        t[..d].copy_from_slice(&self.cls);
        t[d..].par_chunks_mut(d).enumerate().for_each(|(r, o)| {
            for ci in 0..c {
                for ti in 0..w {
                    o[ti * c + ci] = h[(r * c + ci) * w + ti];
                }
            }
        });
        // channel position (row 0 = [CLS]) and time slot embeddings
        for j in 0..d {
            t[j] += self.pos[j];
        }
        t[d..].par_chunks_mut(d).enumerate().for_each(|(r, o)| {
            let (ch, p) = (r / np, r % np);
            let pr = &self.pos[(ids[ch] + 1) * d..(ids[ch] + 2) * d];
            let tr = &self.time[p * d..(p + 1) * d];
            for j in 0..d {
                o[j] += pr[j] + tr[j];
            }
        });
        let hd = d / self.heads;
        for b in &self.blocks {
            let a = b.n1.fwd(&t);
            let qkv = b.qkv.forward(&a, n);
            let (mut q, mut k, mut v) = (vec![0f32; n * d], vec![0f32; n * d], vec![0f32; n * d]);
            for i in 0..n {
                q[i * d..(i + 1) * d].copy_from_slice(&qkv[i * 3 * d..i * 3 * d + d]);
                k[i * d..(i + 1) * d].copy_from_slice(&qkv[i * 3 * d + d..i * 3 * d + 2 * d]);
                v[i * d..(i + 1) * d].copy_from_slice(&qkv[i * 3 * d + 2 * d..(i + 1) * 3 * d]);
            }
            // per-head LayerNorm of q and k
            q = layer_norm(&q, Some(&b.qn.w), Some(&b.qn.b), hd, b.qn.eps);
            k = layer_norm(&k, Some(&b.kn.w), Some(&b.kn.b), hd, b.kn.eps);
            let o = ops::attention(&q, &k, &v, n, self.heads, hd);
            let y = b.proj.forward(&o, n);
            add_scaled(&mut t, &y, &b.g1);
            let a = b.n2.fwd(&t);
            let y = b.mlp.fwd(&a, n);
            add_scaled(&mut t, &y, &b.g2);
        }
        // braindecode: mean-pooling head; fc_norm is a fresh LayerNorm (unit
        // affine, eps 1e-6) applied to the pooled vector and to the tokens
        let pooled = layer_norm(&mean_rows(&t[d..], d), None, None, d, 1e-6);
        let tokens = layer_norm(&t[d..], None, None, d, 1e-6);
        EegOut { tokens, rows: n_ch, n_patch: np, pooled }
    }
}

// ------------------------------------------------------------------ CBraMod

struct CrissBlock {
    n1: Norm,
    s_in: Linear,
    s_out: Linear,
    t_in: Linear,
    t_out: Linear,
    n2: Norm,
    mlp: Mlp,
}

pub struct Cbramod {
    convs: Vec<(Conv1d, Norm)>,
    spec: Linear,
    pos_w: Vec<f32>, // (d, 19, 7) depthwise
    pos_b: Vec<f32>,
    mask: Vec<f32>,
    blocks: Vec<CrissBlock>,
    proj_out: Linear,
    heads: usize,
}

impl Cbramod {
    fn new(ws: &Weights) -> Result<Cbramod, String> {
        let p = "patch_embedding.proj_in";
        let convs = vec![
            (conv_from4(ws, &format!("{p}.0"), 25, 24)?, Norm::from(ws, &format!("{p}.1"), 1e-5)?),
            (conv_from4(ws, &format!("{p}.3"), 1, 1)?, Norm::from(ws, &format!("{p}.4"), 1e-5)?),
            (conv_from4(ws, &format!("{p}.6"), 1, 1)?, Norm::from(ws, &format!("{p}.7"), 1e-5)?),
        ];
        let mut blocks = vec![];
        let mut i = 0;
        while ws.has(&format!("encoder.layers.{i}.norm1.weight")) {
            let b = format!("encoder.layers.{i}");
            let ip = |n: &str| -> Result<Linear, String> {
                let w = ws.get(&format!("{b}.{n}.in_proj_weight"))?;
                Ok(Linear::new(&w.data, Some(ws.vec(&format!("{b}.{n}.in_proj_bias"))?), w.shape[0], w.shape[1]))
            };
            blocks.push(CrissBlock {
                n1: Norm::from(ws, &format!("{b}.norm1"), 1e-5)?,
                s_in: ip("self_attn_s")?,
                s_out: Linear::from(ws, &format!("{b}.self_attn_s.out_proj"), true)?,
                t_in: ip("self_attn_t")?,
                t_out: Linear::from(ws, &format!("{b}.self_attn_t.out_proj"), true)?,
                n2: Norm::from(ws, &format!("{b}.norm2"), 1e-5)?,
                mlp: Mlp { fc1: Linear::from(ws, &format!("{b}.linear1"), true)?, fc2: Linear::from(ws, &format!("{b}.linear2"), true)? },
            });
            i += 1;
        }
        Ok(Cbramod {
            convs,
            spec: Linear::from(ws, "patch_embedding.spectral_proj.0", true)?,
            pos_w: ws.vec("patch_embedding.positional_encoding.0.weight")?,
            pos_b: ws.vec("patch_embedding.positional_encoding.0.bias")?,
            mask: ws.vec("patch_embedding.mask_encoding")?,
            blocks,
            proj_out: Linear::from(ws, "proj_out.0", true)?,
            heads: 4,
        })
    }

    /// Patch embedding + encoder. `mask` (n_ch x np), when given, replaces
    /// those patches with the mask encoding (masked-patch reconstruction).
    fn features(&self, x: &[f32], n_ch: usize, len: usize, mask: Option<&[bool]>) -> (Vec<f32>, usize, usize) {
        const P: usize = 200;
        let np = len / P;
        let rows = n_ch * np;
        let mut xin: Vec<f32> = x[..rows * P].to_vec();
        if let Some(m) = mask {
            for r in 0..rows {
                if m[r] {
                    xin[r * P..(r + 1) * P].copy_from_slice(&self.mask);
                }
            }
        }
        let mut h = xin.clone();
        let mut w = P;
        let mut c = 1;
        for (cv, nm) in &self.convs {
            let mut y = cv.forward(&h, rows, w);
            w = cv.out_len(w);
            c = cv.c_out;
            group_norm_rows(&mut y, rows, c, w, 5, &nm.w, &nm.b, nm.eps as f64);
            gelu_inplace(&mut y);
            h = y;
        }
        let d = c * w; // feature index ci*W + t
        // spectral embedding: |rfft(patch)| / P
        let nf = P / 2 + 1;
        let mut spec = vec![0f32; rows * nf];
        let tw: Vec<(f64, f64)> = (0..P).map(|t| { let a = -2.0 * std::f64::consts::PI * t as f64 / P as f64; (a.cos(), a.sin()) }).collect();
        spec.par_chunks_mut(nf).enumerate().for_each(|(r, o)| {
            let s = &xin[r * P..(r + 1) * P];
            for f in 0..nf {
                let (mut re, mut im) = (0f64, 0f64);
                for t in 0..P {
                    let (c_, s_) = tw[(f * t) % P];
                    re += s[t] as f64 * c_;
                    im += s[t] as f64 * s_;
                }
                o[f] = ((re * re + im * im).sqrt() / P as f64) as f32;
            }
        });
        let mut e = self.spec.forward(&spec, rows);
        add_inplace(&mut e, &h); // h is already (rows, C, W) = (rows, d)
        // depthwise conv over (channel, patch), kernel 19 x 7, padding 9 x 3
        let (kh, kw) = (19usize, 7usize);
        let mut pe = vec![0f32; rows * d];
        pe.par_chunks_mut(d).enumerate().for_each(|(r, o)| {
            let (ch, p) = ((r / np) as isize, (r % np) as isize);
            for j in 0..d {
                let mut s = self.pos_b[j];
                for a in 0..kh {
                    let cc = ch + a as isize - 9;
                    if cc < 0 || cc >= n_ch as isize {
                        continue;
                    }
                    for b in 0..kw {
                        let pp = p + b as isize - 3;
                        if pp < 0 || pp >= np as isize {
                            continue;
                        }
                        s += self.pos_w[(j * kh + a) * kw + b] * e[(cc as usize * np + pp as usize) * d + j];
                    }
                }
                o[j] = s;
            }
        });
        add_inplace(&mut e, &pe);
        let hf = d / 2;
        let hd = hf / self.heads;
        for b in &self.blocks {
            let a = b.n1.fwd(&e);
            // spatial half: sequences over channels for each patch
            let mut xs = vec![0f32; rows * hf];
            let mut xt = vec![0f32; rows * hf];
            for ch in 0..n_ch {
                for p in 0..np {
                    let src = &a[(ch * np + p) * d..(ch * np + p + 1) * d];
                    xs[(p * n_ch + ch) * hf..(p * n_ch + ch + 1) * hf].copy_from_slice(&src[..hf]);
                    xt[(ch * np + p) * hf..(ch * np + p + 1) * hf].copy_from_slice(&src[hf..]);
                }
            }
            let ys = self_attn(&b.s_in, &b.s_out, &xs, np, n_ch, self.heads, hd);
            let yt = self_attn(&b.t_in, &b.t_out, &xt, n_ch, np, self.heads, hd);
            e.par_chunks_mut(d).enumerate().for_each(|(r, o)| {
                let (ch, p) = (r / np, r % np);
                let s = &ys[(p * n_ch + ch) * hf..(p * n_ch + ch + 1) * hf];
                let t = &yt[r * hf..(r + 1) * hf];
                for j in 0..hf {
                    o[j] += s[j];
                    o[hf + j] += t[j];
                }
            });
            let a = b.n2.fwd(&e);
            let y = b.mlp.fwd(&a, rows);
            add_inplace(&mut e, &y);
        }
        (e, np, d)
    }

    fn encode(&self, x: &[f32], n_ch: usize, len: usize) -> EegOut {
        let (e, np, d) = self.features(x, n_ch, len, None);
        let pooled = mean_rows(&e, d);
        EegOut { tokens: e, rows: n_ch, n_patch: np, pooled }
    }

    /// Rebuild the patches where `mask` is set from the others (pretraining
    /// task). Returns the reconstruction, (n_ch x len), in the input unit.
    pub fn reconstruct(&self, x: &[f32], n_ch: usize, len: usize, mask: &[bool]) -> Vec<f32> {
        let (e, np, _) = self.features(x, n_ch, len, Some(mask));
        let y = self.proj_out.forward(&e, n_ch * np);
        y[..n_ch * len].to_vec()
    }
}

/// nn.MultiheadAttention (batch_first, packed in_proj) over `nseq` sequences
/// of `n` tokens.
fn self_attn(inp: &Linear, out: &Linear, x: &[f32], nseq: usize, n: usize, heads: usize, hd: usize) -> Vec<f32> {
    let d = heads * hd;
    let rows = nseq * n;
    let qkv = inp.forward(x, rows);
    let (mut q, mut k, mut v) = (vec![0f32; rows * d], vec![0f32; rows * d], vec![0f32; rows * d]);
    for i in 0..rows {
        q[i * d..(i + 1) * d].copy_from_slice(&qkv[i * 3 * d..i * 3 * d + d]);
        k[i * d..(i + 1) * d].copy_from_slice(&qkv[i * 3 * d + d..i * 3 * d + 2 * d]);
        v[i * d..(i + 1) * d].copy_from_slice(&qkv[i * 3 * d + 2 * d..(i + 1) * 3 * d]);
    }
    let o = mha_many(&q, &k, &v, nseq, n, heads, hd);
    out.forward(&o, rows)
}

// -------------------------------------------------------------------- EEGPT

struct VitBlock {
    n1: Norm,
    qkv: Linear,
    proj: Linear,
    n2: Norm,
    mlp: Mlp,
}

pub struct Eegpt {
    patch: Conv1d,
    chan: Vec<f32>,
    summary: Vec<f32>,
    n_sum: usize,
    blocks: Vec<VitBlock>,
    norm: Norm,
    heads: usize,
}

impl Eegpt {
    fn new(ws: &Weights) -> Result<Eegpt, String> {
        let ws = ws.sub("target_encoder");
        let mut blocks = vec![];
        let mut i = 0;
        while ws.has(&format!("blocks.{i}.norm1.weight")) {
            let b = format!("blocks.{i}");
            blocks.push(VitBlock {
                n1: Norm::from(&ws, &format!("{b}.norm1"), 1e-6)?,
                qkv: Linear::from(&ws, &format!("{b}.attn.qkv"), true)?,
                proj: Linear::from(&ws, &format!("{b}.attn.proj"), true)?,
                n2: Norm::from(&ws, &format!("{b}.norm2"), 1e-6)?,
                mlp: Mlp { fc1: Linear::from(&ws, &format!("{b}.mlp.fc1"), true)?, fc2: Linear::from(&ws, &format!("{b}.mlp.fc2"), true)? },
            });
            i += 1;
        }
        let s = ws.get("summary_token")?;
        Ok(Eegpt { patch: conv_from4(&ws, "patch_embed.proj", 32, 0)?, chan: ws.vec("chan_embed.weight")?, n_sum: s.shape[1], summary: s.data.clone(), blocks, norm: Norm::from(&ws, "norm", 1e-6)?, heads: 8 })
    }

    fn encode(&self, x: &[f32], n_ch: usize, len: usize, ids: &[usize]) -> EegOut {
        let d = self.patch.c_out;
        let y = self.patch.forward(x, n_ch, len); // (n_ch, d, np)
        let np = self.patch.out_len(len);
        let ns = self.n_sum;
        let n = n_ch + ns;
        // sequences: one per patch, channel tokens then summary tokens
        let mut t = vec![0f32; np * n * d];
        t.par_chunks_mut(n * d).enumerate().for_each(|(p, o)| {
            for c in 0..n_ch {
                let ce = &self.chan[ids[c] * d..(ids[c] + 1) * d];
                for j in 0..d {
                    o[c * d + j] = y[(c * d + j) * np + p] + ce[j];
                }
            }
            o[n_ch * d..].copy_from_slice(&self.summary);
        });
        let rows = np * n;
        let hd = d / self.heads;
        for b in &self.blocks {
            let a = b.n1.fwd(&t);
            let qkv = b.qkv.forward(&a, rows);
            let (mut q, mut k, mut v) = (vec![0f32; rows * d], vec![0f32; rows * d], vec![0f32; rows * d]);
            for i in 0..rows {
                q[i * d..(i + 1) * d].copy_from_slice(&qkv[i * 3 * d..i * 3 * d + d]);
                k[i * d..(i + 1) * d].copy_from_slice(&qkv[i * 3 * d + d..i * 3 * d + 2 * d]);
                v[i * d..(i + 1) * d].copy_from_slice(&qkv[i * 3 * d + 2 * d..(i + 1) * 3 * d]);
            }
            let o = mha_many(&q, &k, &v, np, n, self.heads, hd);
            let y = b.proj.forward(&o, rows);
            add_inplace(&mut t, &y);
            let a = b.n2.fwd(&t);
            let y = b.mlp.fwd(&a, rows);
            add_inplace(&mut t, &y);
        }
        // summary tokens, normed, as (summary row, patch, d)
        let mut s = vec![0f32; ns * np * d];
        for p in 0..np {
            for r in 0..ns {
                let src = &t[(p * n + n_ch + r) * d..(p * n + n_ch + r + 1) * d];
                s[(r * np + p) * d..(r * np + p + 1) * d].copy_from_slice(src);
            }
        }
        let tokens = self.norm.fwd(&s);
        let pooled = mean_rows(&tokens, d);
        EegOut { tokens, rows: ns, n_patch: np, pooled }
    }
}

// --------------------------------------------------------------------- BIOT

struct LinBlock {
    n1: Norm,
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    n2: Norm,
    mlp: Mlp,
}

pub struct Biot {
    embed: Linear,
    chan: Vec<f32>,
    pe: Vec<f32>,
    max_len: usize,
    blocks: Vec<LinBlock>,
    heads: usize,
}

impl Biot {
    fn new(ws: &Weights) -> Result<Biot, String> {
        let ws = ws.sub("encoder");
        let mut blocks = vec![];
        let mut i = 0;
        let lp = "transformer.layers.layers";
        while ws.has(&format!("{lp}.{i}.0.norm.weight")) {
            let a = format!("{lp}.{i}.0");
            let f = format!("{lp}.{i}.1");
            blocks.push(LinBlock {
                n1: Norm::from(&ws, &format!("{a}.norm"), 1e-5)?,
                q: Linear::from(&ws, &format!("{a}.fn.to_q"), false)?,
                k: Linear::from(&ws, &format!("{a}.fn.to_k"), false)?,
                v: Linear::from(&ws, &format!("{a}.fn.to_v"), false)?,
                out: Linear::from(&ws, &format!("{a}.fn.to_out"), true)?,
                n2: Norm::from(&ws, &format!("{f}.norm"), 1e-5)?,
                mlp: Mlp { fc1: Linear::from(&ws, &format!("{f}.fn.fn.w1"), true)?, fc2: Linear::from(&ws, &format!("{f}.fn.fn.w2"), true)? },
            });
            i += 1;
        }
        let pe = ws.get("positional_encoding.pe")?;
        Ok(Biot { embed: Linear::from(&ws, "patch_embedding.projection", true)?, chan: ws.vec("channel_tokens.weight")?, max_len: pe.shape[1], pe: pe.data.clone(), blocks, heads: 8 })
    }

    fn encode(&self, x: &[f32], n_ch: usize, len: usize, ids: &[usize]) -> EegOut {
        const NFFT: usize = 200;
        const HOP: usize = 100;
        let nf = NFFT / 2 + 1;
        let nt = (len - NFFT) / HOP + 1;
        assert!(nt <= self.max_len);
        // |STFT|, rectangular window, center=False -> (n_ch, nt, nf)
        let tw: Vec<(f64, f64)> = (0..NFFT).map(|t| { let a = -2.0 * std::f64::consts::PI * t as f64 / NFFT as f64; (a.cos(), a.sin()) }).collect();
        let mut spec = vec![0f32; n_ch * nt * nf];
        spec.par_chunks_mut(nf).enumerate().for_each(|(r, o)| {
            let (c, f0) = (r / nt, r % nt);
            let s = &x[c * len + f0 * HOP..c * len + f0 * HOP + NFFT];
            for f in 0..nf {
                let (mut re, mut im) = (0f64, 0f64);
                for t in 0..NFFT {
                    let (c_, s_) = tw[(f * t) % NFFT];
                    re += s[t] as f64 * c_;
                    im += s[t] as f64 * s_;
                }
                o[f] = (re * re + im * im).sqrt() as f32;
            }
        });
        let n = n_ch * nt;
        let mut t = self.embed.forward(&spec, n);
        let d = self.embed.d_out;
        t.par_chunks_mut(d).enumerate().for_each(|(r, o)| {
            let (c, f0) = (r / nt, r % nt);
            let ce = &self.chan[ids[c] * d..(ids[c] + 1) * d];
            let pe = &self.pe[f0 * d..(f0 + 1) * d];
            for j in 0..d {
                o[j] += ce[j] + pe[j];
            }
        });
        let hd = d / self.heads;
        for b in &self.blocks {
            let a = b.n1.fwd(&t);
            let q = b.q.forward(&a, n);
            let k = b.k.forward(&a, n);
            let v = b.v.forward(&a, n);
            let o = linear_attention(&q, &k, &v, n, self.heads, hd);
            let y = b.out.forward(&o, n);
            add_inplace(&mut t, &y);
            let a = b.n2.fwd(&t);
            let y = b.mlp.fwd(&a, n);
            add_inplace(&mut t, &y);
        }
        let pooled = mean_rows(&t, d);
        EegOut { tokens: t, rows: n_ch, n_patch: nt, pooled }
    }
}

/// Global linear attention (Shen et al.; linear_attention_transformer):
/// softmax of q over features (times hd^-1/2), softmax of k over tokens,
/// out = q (k^T v).
fn linear_attention(q: &[f32], k: &[f32], v: &[f32], n: usize, heads: usize, hd: usize) -> Vec<f32> {
    let d = heads * hd;
    let mut out = vec![0f32; n * d];
    let per_head: Vec<Vec<f32>> = (0..heads)
        .into_par_iter()
        .map(|h| {
            // softmax of k over tokens, per feature
            let mut ks = vec![0f32; n * hd];
            for e in 0..hd {
                let mx = (0..n).map(|i| k[i * d + h * hd + e]).fold(f32::NEG_INFINITY, f32::max);
                let mut z = 0f32;
                for i in 0..n {
                    let val = (k[i * d + h * hd + e] - mx).exp();
                    ks[i * hd + e] = val;
                    z += val;
                }
                for i in 0..n {
                    ks[i * hd + e] /= z;
                }
            }
            // context (hd x hd) = ks^T v
            let mut ctx = vec![0f32; hd * hd];
            for i in 0..n {
                for a in 0..hd {
                    let ka = ks[i * hd + a];
                    for b in 0..hd {
                        ctx[a * hd + b] += ka * v[i * d + h * hd + b];
                    }
                }
            }
            let sc = 1.0 / (hd as f32).sqrt();
            let mut o = vec![0f32; n * hd];
            let mut qs = vec![0f32; hd];
            for i in 0..n {
                let qi = &q[i * d + h * hd..i * d + (h + 1) * hd];
                let mx = qi.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut z = 0f32;
                for e in 0..hd {
                    qs[e] = (qi[e] - mx).exp();
                    z += qs[e];
                }
                for e in 0..hd {
                    qs[e] = qs[e] / z * sc;
                }
                for a in 0..hd {
                    let qa = qs[a];
                    for b in 0..hd {
                        o[i * hd + b] += qa * ctx[a * hd + b];
                    }
                }
            }
            o
        })
        .collect();
    for (h, o) in per_head.iter().enumerate() {
        for i in 0..n {
            out[i * d + h * hd..i * d + (h + 1) * hd].copy_from_slice(&o[i * hd..(i + 1) * hd]);
        }
    }
    out
}

// -------------------------------------------------------------------- model

pub enum Net {
    Labram(Labram),
    Cbramod(Cbramod),
    Eegpt(Eegpt),
    Biot(Biot),
}

pub struct EegFm {
    pub kind: Kind,
    pub dim: usize,
    pub layers: usize,
    pub n_params: usize,
    pub net: Net,
}

impl EegFm {
    pub fn new(kind: Kind, ws: &Weights) -> Result<EegFm, String> {
        let n_params = ws.n_params();
        let (net, dim, layers) = match kind {
            Kind::Labram => {
                let m = Labram::new(ws)?;
                let l = m.blocks.len();
                (Net::Labram(m), 200, l)
            }
            Kind::Cbramod => {
                let m = Cbramod::new(ws)?;
                let l = m.blocks.len();
                (Net::Cbramod(m), 200, l)
            }
            Kind::Eegpt => {
                let m = Eegpt::new(ws)?;
                let (l, d) = (m.blocks.len(), m.patch.c_out);
                (Net::Eegpt(m), d, l)
            }
            Kind::Biot => {
                let m = Biot::new(ws)?;
                let (l, d) = (m.blocks.len(), m.embed.d_out);
                (Net::Biot(m), d, l)
            }
        };
        if layers == 0 {
            return Err(format!("{}: no transformer blocks found in the weights", kind.name()));
        }
        Ok(EegFm { kind, dim, layers, n_params, net })
    }

    /// Encode one preprocessed window (n_ch x len); `ids` index the model's
    /// channel vocabulary (ignored by CBraMod, which reads the row order).
    pub fn encode(&self, x: &[f32], n_ch: usize, len: usize, ids: &[usize]) -> EegOut {
        match &self.net {
            Net::Labram(m) => m.encode(x, n_ch, len, ids),
            Net::Cbramod(m) => m.encode(x, n_ch, len),
            Net::Eegpt(m) => m.encode(x, n_ch, len, ids),
            Net::Biot(m) => m.encode(x, n_ch, len, ids),
        }
    }

    pub fn cbramod(&self) -> Option<&Cbramod> {
        match &self.net {
            Net::Cbramod(m) => Some(m),
            _ => None,
        }
    }
}

/// Scale a window in place as the model expects (input in volts).
pub fn scale_window(x: &mut [f32], len: usize, scale: Scale) {
    match scale {
        Scale::Factor(f) => x.iter_mut().for_each(|v| *v = (*v as f64 * f) as f32),
        Scale::Quantile95 => {
            for r in x.chunks_mut(len) {
                let mut a: Vec<f64> = r.iter().map(|v| (*v as f64).abs()).collect();
                a.sort_by(|p, q| p.partial_cmp(q).unwrap());
                // numpy quantile, method "linear"
                let pos = 0.95 * (a.len() - 1) as f64;
                let lo = pos.floor() as usize;
                let hi = (lo + 1).min(a.len() - 1);
                let q = a[lo] + (pos - lo as f64) * (a[hi] - a[lo]);
                let s = 1.0 / (q + 1e-8);
                r.iter_mut().for_each(|v| *v = (*v as f64 * s) as f32);
            }
        }
    }
}
