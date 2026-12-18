//! SleepFM (Thapa et al., Nature Medicine 2026), the multimodal
//! polysomnography foundation model, with its released sleep-staging head.
//! Ported from braindecode's `SleepFMStager` (weights `braindecode/SleepFMStager`
//! on the Hugging Face Hub, CC BY-NC 4.0, the upstream checkpoints
//! `model_base/best.pt` + `model_sleep_staging/best.pth` with renamed keys) and
//! validated against it in validation/val_sleepfm.py.
//!
//! * Input: 128 Hz signals, each standardised over the night, cut into 5 s
//!   patches (640 samples). Channels are grouped into four modalities: BAS
//!   (EEG and EOG), RESP (respiration, SpO2, snore), EKG and EMG.
//! * Encoder (shared by the modalities): six stride-2 conv blocks
//!   (Conv1d, BatchNorm, ELU, LayerNorm over channels x time) reduce each
//!   patch of each channel to a 128-d token; a post-norm Transformer layer
//!   pools the channels of a modality (masked mean after self-attention; a
//!   single channel is passed through); sinusoidal positions, LayerNorm and
//!   six pre-norm Transformer layers run over 5-minute chunks (60 patches,
//!   positions restart in every chunk; a shorter last chunk is kept).
//! * Staging head: the same pooling over the (up to four) modalities,
//!   positions, LayerNorm, one pre-norm Transformer layer over the whole
//!   night, a bidirectional LSTM and a 5-class linear layer (Wake, N1, N2,
//!   N3, REM), one prediction per 5 s patch.

use super::ops::{gemm, layer_norm, transpose, Conv1d, Linear};
use super::st::Weights;
use rayon::prelude::*;

pub const SFREQ: f64 = 128.0;
pub const PATCH: usize = 640;
pub const CHUNK: usize = 60;
pub const EMBED: usize = 128;
pub const MODALITIES: [&str; 4] = ["BAS", "RESP", "EKG", "EMG"];
pub const STAGES: [&str; 5] = ["W", "N1", "N2", "N3", "REM"];

/// torch.nn.TransformerEncoderLayer (ReLU, eps 1e-5), pre- or post-norm.
struct TLayer {
    qkv: Linear,
    out: Linear,
    l1: Linear,
    l2: Linear,
    n1: (Vec<f32>, Vec<f32>),
    n2: (Vec<f32>, Vec<f32>),
    heads: usize,
    norm_first: bool,
}

impl TLayer {
    fn from(ws: &Weights, p: &str, heads: usize, norm_first: bool) -> Result<TLayer, String> {
        let w = ws.get(&format!("{p}.self_attn.in_proj_weight"))?;
        let d = w.shape[1];
        Ok(TLayer {
            qkv: Linear::new(&w.data, Some(ws.vec(&format!("{p}.self_attn.in_proj_bias"))?), 3 * d, d),
            out: Linear::from(ws, &format!("{p}.self_attn.out_proj"), true)?,
            l1: Linear::from(ws, &format!("{p}.linear1"), true)?,
            l2: Linear::from(ws, &format!("{p}.linear2"), true)?,
            n1: (ws.vec(&format!("{p}.norm1.weight"))?, ws.vec(&format!("{p}.norm1.bias"))?),
            n2: (ws.vec(&format!("{p}.norm2.weight"))?, ws.vec(&format!("{p}.norm2.bias"))?),
            heads,
            norm_first,
        })
    }

    fn sa(&self, x: &[f32], nseq: usize, n: usize, pad: Option<&[bool]>) -> Vec<f32> {
        let qkv = self.qkv.forward(x, nseq * n);
        let o = masked_mha(&qkv, nseq, n, self.heads, EMBED / self.heads, pad);
        self.out.forward(&o, nseq * n)
    }

    fn ff(&self, x: &[f32], rows: usize) -> Vec<f32> {
        let mut h = self.l1.forward(x, rows);
        h.par_iter_mut().for_each(|v| *v = v.max(0.0));
        self.l2.forward(&h, rows)
    }

    /// x: (nseq, n, EMBED); pad: (nseq, n), true for keys to ignore.
    fn forward(&self, x: &mut Vec<f32>, nseq: usize, n: usize, pad: Option<&[bool]>) {
        let rows = nseq * n;
        let ln = |x: &[f32], p: &(Vec<f32>, Vec<f32>)| layer_norm(x, Some(&p.0), Some(&p.1), EMBED, 1e-5);
        if self.norm_first {
            let a = self.sa(&ln(x, &self.n1), nseq, n, pad);
            add(x, &a);
            let f = self.ff(&ln(x, &self.n2), rows);
            add(x, &f);
        } else {
            let a = self.sa(x, nseq, n, pad);
            add(x, &a);
            *x = ln(x, &self.n1);
            let f = self.ff(x, rows);
            add(x, &f);
            *x = ln(x, &self.n2);
        }
    }
}

fn add(x: &mut [f32], y: &[f32]) {
    x.par_iter_mut().zip(y.par_iter()).for_each(|(a, b)| *a += b);
}

/// Softmax attention from a packed (rows, 3*d) q|k|v buffer, parallel over
/// (sequence, head, block of queries); `pad` marks keys that are ignored.
fn masked_mha(qkv: &[f32], nseq: usize, n: usize, heads: usize, hd: usize, pad: Option<&[bool]>) -> Vec<f32> {
    let d = heads * hd;
    let scale = 1.0 / (hd as f32).sqrt();
    const QB: usize = 32;
    let nqb = n.div_ceil(QB);
    // per (seq, head, query block): output rows
    let parts: Vec<(usize, usize, usize, Vec<f32>)> = (0..nseq * heads * nqb)
        .into_par_iter()
        .map(|t| {
            let s = t / (heads * nqb);
            let h = (t / nqb) % heads;
            let qb = t % nqb;
            let q0 = qb * QB;
            let q1 = (q0 + QB).min(n);
            let base = s * n;
            let pm = pad.map(|p| &p[base..base + n]);
            let mut sc = vec![0f32; n];
            let mut out = vec![0f32; (q1 - q0) * hd];
            for i in q0..q1 {
                let qi = &qkv[(base + i) * 3 * d + h * hd..(base + i) * 3 * d + (h + 1) * hd];
                let mut mx = f32::NEG_INFINITY;
                for j in 0..n {
                    if pm.is_some_and(|p| p[j]) {
                        sc[j] = f32::NEG_INFINITY;
                        continue;
                    }
                    let kj = &qkv[(base + j) * 3 * d + d + h * hd..(base + j) * 3 * d + d + (h + 1) * hd];
                    let mut acc = 0f32;
                    for e in 0..hd {
                        acc += qi[e] * kj[e];
                    }
                    sc[j] = acc * scale;
                    mx = mx.max(sc[j]);
                }
                let mut z = 0f32;
                for v in sc.iter_mut() {
                    *v = if v.is_finite() { (*v - mx).exp() } else { 0.0 };
                    z += *v;
                }
                let o = &mut out[(i - q0) * hd..(i - q0 + 1) * hd];
                for j in 0..n {
                    if sc[j] == 0.0 {
                        continue;
                    }
                    let p = sc[j] / z;
                    let vj = &qkv[(base + j) * 3 * d + 2 * d + h * hd..(base + j) * 3 * d + 2 * d + (h + 1) * hd];
                    for e in 0..hd {
                        o[e] += p * vj[e];
                    }
                }
            }
            (s, h, q0, out)
        })
        .collect();
    let mut o = vec![0f32; nseq * n * d];
    for (s, h, q0, part) in parts {
        for (r, row) in part.chunks(hd).enumerate() {
            let at = (s * n + q0 + r) * d + h * hd;
            o[at..at + hd].copy_from_slice(row);
        }
    }
    o
}

/// Channel or modality pooling: self-attention over the set, then the mean of
/// the real items; a set of one item is returned as is (as in the release).
struct Pool {
    layer: TLayer,
}

impl Pool {
    /// x: (nseq, n, EMBED); real: (nseq, n). Rows with no real item give zeros.
    fn forward(&self, x: &[f32], nseq: usize, n: usize, real: &[bool]) -> Vec<f32> {
        if n == 1 {
            return x.to_vec();
        }
        let pad: Vec<bool> = real.iter().map(|r| !r).collect();
        let mut h = x.to_vec();
        self.layer.forward(&mut h, nseq, n, Some(&pad));
        let mut out = vec![0f32; nseq * EMBED];
        out.par_chunks_mut(EMBED).enumerate().for_each(|(s, o)| {
            let k = (0..n).filter(|&i| real[s * n + i]).count();
            if k == 0 {
                return;
            }
            for i in (0..n).filter(|&i| real[s * n + i]) {
                for e in 0..EMBED {
                    o[e] += h[(s * n + i) * EMBED + e];
                }
            }
            o.iter_mut().for_each(|v| *v /= k as f32);
        });
        out
    }
}

struct ConvBlock {
    conv: Conv1d,
    bn_scale: Vec<f32>,
    bn_shift: Vec<f32>,
    ln_w: Vec<f32>,
    ln_b: Vec<f32>,
}

pub struct SleepFm {
    blocks: Vec<ConvBlock>,
    tok_out: Linear,
    pool: Pool,
    pe: Vec<f32>,
    ln: (Vec<f32>, Vec<f32>),
    layers: Vec<TLayer>,
    h_pool: Pool,
    h_pe: Vec<f32>,
    h_pe_len: usize,
    h_ln: (Vec<f32>, Vec<f32>),
    h_layers: Vec<TLayer>,
    lstm: [Lstm; 2],
    fc: Linear,
    pub n_params: usize,
}

struct Lstm {
    wih: Vec<f32>, // (EMBED) x (4*H), transposed
    whh: Vec<f32>, // (H) x (4*H), transposed
    b: Vec<f32>,
}
const H: usize = EMBED / 2;

impl Lstm {
    fn from(ws: &Weights, sfx: &str) -> Result<Lstm, String> {
        let p = "staging_head.lstm";
        let wih = ws.get(&format!("{p}.weight_ih_l0{sfx}"))?;
        let whh = ws.get(&format!("{p}.weight_hh_l0{sfx}"))?;
        let bi = ws.vec(&format!("{p}.bias_ih_l0{sfx}"))?;
        let bh = ws.vec(&format!("{p}.bias_hh_l0{sfx}"))?;
        Ok(Lstm { wih: transpose(&wih.data, 4 * H, EMBED), whh: transpose(&whh.data, 4 * H, H), b: bi.iter().zip(&bh).map(|(a, b)| a + b).collect() })
    }
    /// Hidden states (n, H) over x (n, EMBED), forward or reversed in time.
    fn run(&self, x: &[f32], n: usize, reverse: bool) -> Vec<f32> {
        let mut gx = vec![0f32; n * 4 * H];
        gemm(x, &self.wih, &mut gx, n, EMBED, 4 * H, false);
        let mut h = vec![0f32; H];
        let mut c = vec![0f32; H];
        let mut out = vec![0f32; n * H];
        let sig = |v: f32| 1.0 / (1.0 + (-v).exp());
        for step in 0..n {
            let t = if reverse { n - 1 - step } else { step };
            let mut g: Vec<f32> = (0..4 * H).map(|j| gx[t * 4 * H + j] + self.b[j]).collect();
            for k in 0..H {
                let hk = h[k];
                if hk == 0.0 {
                    continue;
                }
                let row = &self.whh[k * 4 * H..(k + 1) * 4 * H];
                for j in 0..4 * H {
                    g[j] += hk * row[j];
                }
            }
            for k in 0..H {
                let (i, f, gg, o) = (sig(g[k]), sig(g[H + k]), g[2 * H + k].tanh(), sig(g[3 * H + k]));
                c[k] = f * c[k] + i * gg;
                h[k] = o * c[k].tanh();
            }
            out[t * H..(t + 1) * H].copy_from_slice(&h);
        }
        out
    }
}

/// Output of [`SleepFm::stage`].
pub struct StageOut {
    /// logits (n_patches, 5)
    pub logits: Vec<f32>,
    /// modality embeddings (4, n_patches, EMBED), zero for missing modalities
    pub emb: Vec<f32>,
    /// staging features after the LSTM (n_patches, EMBED)
    pub features: Vec<f32>,
    pub n_patches: usize,
}

impl SleepFm {
    pub fn new(ws: &Weights) -> Result<SleepFm, String> {
        let mut blocks = vec![];
        let mut len = PATCH;
        for (b, &c_out) in [4usize, 8, 16, 32, 64, 128].iter().enumerate() {
            let i = 4 * b;
            let conv = Conv1d::from(ws, &format!("patch_embedding.tokenizer.{i}"), 2, 2, true)?;
            let p = format!("patch_embedding.tokenizer.{}", i + 1);
            let (w, bb, rm, rv) = (ws.vec(&format!("{p}.weight"))?, ws.vec(&format!("{p}.bias"))?, ws.vec(&format!("{p}.running_mean"))?, ws.vec(&format!("{p}.running_var"))?);
            let bn_scale: Vec<f32> = (0..c_out).map(|c| w[c] / (rv[c] + 1e-5).sqrt()).collect();
            let bn_shift: Vec<f32> = (0..c_out).map(|c| bb[c] - rm[c] * bn_scale[c]).collect();
            len /= 2;
            let q = format!("patch_embedding.tokenizer.{}", i + 3);
            let ln_w = ws.vec(&format!("{q}.weight"))?;
            if ln_w.len() != c_out * len {
                return Err("SleepFM: unexpected tokenizer LayerNorm shape".into());
            }
            blocks.push(ConvBlock { conv, bn_scale, bn_shift, ln_w, ln_b: ws.vec(&format!("{q}.bias"))? });
        }
        let pool = |p: &str, heads| -> Result<Pool, String> { Ok(Pool { layer: TLayer::from(ws, &format!("{p}spatial_pooling.transformer_layer"), heads, false)? }) };
        let n_enc = (0..).take_while(|i| ws.has(&format!("transformer_encoder.layers.{i}.linear1.weight"))).count();
        let n_head = (0..).take_while(|i| ws.has(&format!("staging_head.transformer_encoder.layers.{i}.linear1.weight"))).count();
        if n_enc == 0 || n_head == 0 {
            return Err("SleepFM: the checkpoint is not the SleepFM stager".into());
        }
        let h_pe_t = ws.get("staging_head.positional_encoding")?;
        Ok(SleepFm {
            blocks,
            tok_out: Linear::from(ws, "patch_embedding.tokenizer.26", true)?,
            pool: pool("", 8)?,
            pe: ws.vec("positional_encoding")?,
            ln: (ws.vec("layer_norm.weight")?, ws.vec("layer_norm.bias")?),
            layers: (0..n_enc).map(|i| TLayer::from(ws, &format!("transformer_encoder.layers.{i}"), 8, true)).collect::<Result<_, _>>()?,
            h_pool: pool("staging_head.", 4)?,
            h_pe_len: h_pe_t.shape[1],
            h_pe: h_pe_t.data.clone(),
            h_ln: (ws.vec("staging_head.layer_norm.weight")?, ws.vec("staging_head.layer_norm.bias")?),
            h_layers: (0..n_head).map(|i| TLayer::from(ws, &format!("staging_head.transformer_encoder.layers.{i}"), 4, true)).collect::<Result<_, _>>()?,
            lstm: [Lstm::from(ws, "")?, Lstm::from(ws, "_reverse")?],
            fc: Linear::from(ws, "final_layer", true)?,
            n_params: ws.n_params(),
        })
    }

    /// Longest night the staging head takes, in patches.
    pub fn max_patches(&self) -> usize {
        self.h_pe_len
    }

    /// Tokens (n, EMBED) of n patches (n, PATCH).
    fn tokenize(&self, x: &[f32], n: usize) -> Vec<f32> {
        let mut out = vec![0f32; n * EMBED];
        const B: usize = 256;
        for (bi, ob) in out.chunks_mut(B * EMBED).enumerate() {
            let nb = ob.len() / EMBED;
            let mut h = x[bi * B * PATCH..(bi * B + nb) * PATCH].to_vec();
            let mut len = PATCH;
            for blk in &self.blocks {
                h = blk.conv.forward(&h, nb, len);
                len = blk.conv.out_len(len);
                let c = blk.conv.c_out;
                let cl = c * len;
                let (sc, sh, lw, lb) = (&blk.bn_scale, &blk.bn_shift, &blk.ln_w, &blk.ln_b);
                h.par_chunks_mut(cl).for_each(|s| {
                    for ci in 0..c {
                        for t in 0..len {
                            let v = s[ci * len + t] * sc[ci] + sh[ci];
                            s[ci * len + t] = if v > 0.0 { v } else { v.exp_m1() };
                        }
                    }
                    let m = s.iter().map(|&v| v as f64).sum::<f64>() / cl as f64;
                    let var = s.iter().map(|&v| (v as f64 - m) * (v as f64 - m)).sum::<f64>() / cl as f64;
                    let r = 1.0 / (var + 1e-5).sqrt();
                    for k in 0..cl {
                        s[k] = ((s[k] as f64 - m) * r) as f32 * lw[k] + lb[k];
                    }
                });
            }
            // average over time, then the output Linear
            let c = 128;
            let pooled: Vec<f32> = h.chunks(c * len).flat_map(|s| (0..c).map(move |ci| s[ci * len..(ci + 1) * len].iter().sum::<f32>() / len as f32)).collect();
            ob.copy_from_slice(&self.tok_out.forward(&pooled, nb));
        }
        out
    }

    /// Embeddings (n_patches, EMBED) of one modality from its channels
    /// (n_ch, n_patches * PATCH), preprocessed (128 Hz, standardised).
    pub fn encode_modality(&self, x: &[f32], n_ch: usize, n_patches: usize, progress: &mut dyn FnMut(f64)) -> Vec<f32> {
        // tokens (patch, channel, EMBED)
        let mut tok = vec![0f32; n_patches * n_ch * EMBED];
        let step = 512usize;
        let mut done = 0;
        while done < n_patches {
            let n = step.min(n_patches - done);
            let mut buf = vec![0f32; n * n_ch * PATCH];
            for p in 0..n {
                for c in 0..n_ch {
                    let src = &x[c * n_patches * PATCH + (done + p) * PATCH..c * n_patches * PATCH + (done + p + 1) * PATCH];
                    buf[(p * n_ch + c) * PATCH..(p * n_ch + c + 1) * PATCH].copy_from_slice(src);
                }
            }
            let t = self.tokenize(&buf, n * n_ch);
            tok[done * n_ch * EMBED..(done + n) * n_ch * EMBED].copy_from_slice(&t);
            done += n;
            progress(0.7 * done as f64 / n_patches as f64);
        }
        let real = vec![true; n_patches * n_ch];
        let pooled = self.pool.forward(&tok, n_patches, n_ch, &real);
        drop(tok);
        // 5-minute chunks
        let mut out = vec![0f32; n_patches * EMBED];
        let n_full = n_patches / CHUNK;
        let mut segs = vec![];
        if n_full > 0 {
            segs.push((0, n_full * CHUNK, n_full, CHUNK));
        }
        if n_patches > n_full * CHUNK {
            segs.push((n_full * CHUNK, n_patches, 1, n_patches - n_full * CHUNK));
        }
        for (a, b, nseq, n) in segs {
            let mut h = pooled[a * EMBED..b * EMBED].to_vec();
            h.par_chunks_mut(n * EMBED).for_each(|s| {
                for (i, r) in s.chunks_mut(EMBED).enumerate() {
                    for e in 0..EMBED {
                        r[e] += self.pe[i * EMBED + e];
                    }
                }
            });
            h = layer_norm(&h, Some(&self.ln.0), Some(&self.ln.1), EMBED, 1e-5);
            for l in &self.layers {
                l.forward(&mut h, nseq, n, None);
            }
            out[a * EMBED..b * EMBED].copy_from_slice(&h);
        }
        progress(1.0);
        out
    }

    /// Stage a night from its modality embeddings (4, n_patches, EMBED) and
    /// which modalities are present.
    pub fn stage(&self, emb: Vec<f32>, present: [bool; 4], n_patches: usize) -> Result<StageOut, String> {
        if n_patches > self.h_pe_len {
            return Err(format!("the staging head takes at most {} patches ({:.1} h)", self.h_pe_len, self.h_pe_len as f64 * 5.0 / 3600.0));
        }
        // (patch, modality, EMBED)
        let mut x = vec![0f32; n_patches * 4 * EMBED];
        for m in 0..4 {
            for p in 0..n_patches {
                x[(p * 4 + m) * EMBED..(p * 4 + m + 1) * EMBED].copy_from_slice(&emb[(m * n_patches + p) * EMBED..(m * n_patches + p + 1) * EMBED]);
            }
        }
        let real: Vec<bool> = (0..n_patches).flat_map(|_| present).collect();
        let mut h = self.h_pool.forward(&x, n_patches, 4, &real);
        drop(x);
        h.par_chunks_mut(EMBED).enumerate().for_each(|(i, r)| {
            for e in 0..EMBED {
                r[e] += self.h_pe[i * EMBED + e];
            }
        });
        h = layer_norm(&h, Some(&self.h_ln.0), Some(&self.h_ln.1), EMBED, 1e-5);
        for l in &self.h_layers {
            l.forward(&mut h, 1, n_patches, None);
        }
        let (f, b) = rayon::join(|| self.lstm[0].run(&h, n_patches, false), || self.lstm[1].run(&h, n_patches, true));
        let mut feat = vec![0f32; n_patches * EMBED];
        for p in 0..n_patches {
            feat[p * EMBED..p * EMBED + H].copy_from_slice(&f[p * H..(p + 1) * H]);
            feat[p * EMBED + H..(p + 1) * EMBED].copy_from_slice(&b[p * H..(p + 1) * H]);
        }
        let logits = self.fc.forward(&feat, n_patches);
        Ok(StageOut { logits, emb, features: feat, n_patches })
    }
}

/// Modality of a channel from its name and type, following the channel
/// families of the SleepFM release (EEG and EOG are BAS; respiration effort,
/// airflow, snore, SpO2 and pulse are RESP). None: not used.
pub fn guess_modality(name: &str, kind: &str) -> Option<usize> {
    let n = name.to_ascii_uppercase();
    let has = |k: &[&str]| k.iter().any(|s| n.contains(s));
    if has(&["ECG", "EKG"]) || kind == "ecg" {
        return Some(2);
    }
    if has(&["EMG", "CHIN", "LEG", "ARM", "MASSET", "TIBIA", "FOOT"]) || kind == "emg" {
        return Some(3);
    }
    if has(&["THOR", "CHEST", "ABD", "AIRFLOW", "NASAL", "THERM", "FLOW", "SNOR", "SPO2", "SAO2", "PLETH", "PULSE", "PPG", "RIP", "RESP", "EFFORT", "PRESS"]) || kind == "resp" {
        return Some(1);
    }
    if kind == "eeg" || kind == "eog" || has(&["EEG", "EOG", "LOC", "ROC", "E1", "E2"]) {
        return Some(0);
    }
    None
}

/// The release's preprocessing of one channel: zero-phase 4th-order
/// Butterworth low-pass at 64 Hz when the rate is above 128 Hz (scipy
/// `filtfilt`), linear interpolation to 128 Hz on the original time grid
/// (`np.interp`), then standardisation over the whole recording.
pub fn preprocess(x: &[f64], sfreq: f64) -> Result<Vec<f32>, String> {
    let n = x.len();
    let filt = if sfreq > SFREQ {
        let sos = crate::fmri::butter_sos(4, None, Some(SFREQ / 2.0), sfreq);
        crate::fmri::sosfiltfilt(&sos, x)?
    } else {
        x.to_vec()
    };
    let dur = n as f64 / sfreq;
    let m = (dur * SFREQ) as usize;
    let mut y = vec![0f64; m];
    for (k, v) in y.iter_mut().enumerate() {
        // new time k*dur/m on the old grid i*dur/n
        let t = k as f64 * dur / m as f64;
        let pos = t / (dur / n as f64);
        let i = pos.floor() as usize;
        if i + 1 >= n {
            *v = filt[n - 1];
        } else {
            let fr = pos - i as f64;
            *v = filt[i] + (filt[i + 1] - filt[i]) * fr;
        }
    }
    let mean = y.iter().sum::<f64>() / m as f64;
    let sd = (y.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / m as f64).sqrt();
    Ok(y.iter().map(|v| ((v - mean) / if sd > 0.0 { sd } else { 1.0 }) as f32).collect())
}
