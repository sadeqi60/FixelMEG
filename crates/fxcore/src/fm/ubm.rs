//! Meta's Universal Brain Model (UBM; Banville et al., 2026), MEG and EEG
//! encoders, reimplemented from `facebookresearch/universal-brain`
//! (neuraltrain / neuralset) and checked against it (validation/val_ubm.py).
//!
//! Pipeline, as the reference processor:
//! 1. MEG: magnetometers + gradiometers (bad channels kept); EEG: EEG channels.
//! 2. notch at the 50 and 60 Hz harmonics below Nyquist (MNE FIR notch),
//!    band-pass 0.1–75 Hz (MNE default FIR), FFT resampling to 200 Hz.
//! 3. per-channel RobustScaler (median, IQR) over the whole recording,
//!    clipping to ±20 (the processor keeps float32 in memory; only the
//!    pretraining cache stored float16).
//! 4. 8 s windows; each channel is cut into 0.5 s patches (100 samples) that a
//!    small CNN turns into tokens; Fourier embeddings of the sensor position
//!    in MNI305 (fsaverage head-to-MNI transform), a learned embedding of the
//!    MEG coil direction and class, a sinusoidal embedding of the token time
//!    and a modality embedding are added; four register tokens are appended
//!    and a Llama-style transformer encodes the sequence.
//!
//! The model weights (CC BY-NC 4.0) are not bundled: the browser downloads
//! the tensors of one device from `facebook/universal-brain-<size>`.

use super::ops::*;
use super::st::Weights;
use crate::signal;
use rayon::prelude::*;
use rustfft::{num_complex::Complex64, FftPlanner};
use serde_json::Value;

pub const SFREQ: f64 = 200.0;
pub const WINDOW_S: f64 = 8.0;

/// MNE's `fsaverage-trans.fif`: head frame to MNI305 (meters).
pub const HEAD_TO_MNI: [[f64; 4]; 4] = [
    [0.9999938011169434, -0.003557611256837845, -5.701684813175234e-07, 0.0018733639735728502],
    [0.0035518724471330643, 0.9983890652656555, -0.05662653595209122, -0.028795761987566948],
    [0.0002020396786974743, 0.056625932455062866, 0.9983953833580017, -0.04129410162568092],
    [0.0, 0.0, 0.0, 1.0],
];

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Device {
    Meg,
    Eeg,
    Fmri,
}

impl Device {
    pub fn name(&self) -> &'static str {
        match self {
            Device::Meg => "meg",
            Device::Eeg => "eeg",
            Device::Fmri => "fmri",
        }
    }
    pub fn parse(s: &str) -> Result<Device, String> {
        match s {
            "meg" => Ok(Device::Meg),
            "eeg" => Ok(Device::Eeg),
            "fmri" => Ok(Device::Fmri),
            d => Err(format!("UBM: unsupported device {d} (meg, eeg or fmri)")),
        }
    }
}

/// Weight-name prefixes a device needs (the browser fetches only these).
pub fn tensor_prefixes(dev: Device) -> Vec<String> {
    vec![format!("tokenizers.{}.", dev.name()), "encoder.".into(), "register_tokens".into()]
}

// ------------------------------------------------------------ preprocessing

/// MNE `notch_filter(freqs, method="fir")` with default widths (f / 200) and
/// 1 Hz transition bandwidth (0.5 Hz on each side of the stop band).
pub fn design_notch_mne(sfreq: f64, freqs: &[f64]) -> Option<signal::FirFilter> {
    if freqs.is_empty() {
        return None;
    }
    let nyq = sfreq / 2.0;
    let tb2 = 0.5;
    let mut pts: Vec<(f64, f64)> = Vec::new();
    for &f in freqs {
        let w = f / 200.0;
        pts.push((f - w / 2.0 - tb2, 1.0));
        pts.push((f - w / 2.0, 0.0));
        pts.push((f + w / 2.0, 0.0));
        pts.push((f + w / 2.0 + tb2, 1.0));
    }
    pts.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let (mut freq, mut gain): (Vec<f64>, Vec<f64>) = pts.into_iter().unzip();
    if freq[0] != 0.0 {
        freq.insert(0, 0.0);
        gain.insert(0, 1.0);
    }
    if *freq.last().unwrap() != nyq {
        freq.push(nyq);
        gain.push(1.0);
    }
    let mut n = (3.3 / tb2 * sfreq).ceil() as usize;
    n += (n - 1) % 2;
    let fnorm: Vec<f64> = freq.iter().map(|f| f / nyq).collect();
    Some(signal::FirFilter { h: signal::firwin_design(n, &fnorm, &gain) })
}

/// Harmonics of 50 and 60 Hz that neuralset notches at `sfreq`.
pub fn notch_freqs(sfreq: f64) -> Vec<f64> {
    let nyq = sfreq / 2.0;
    let mut out = Vec::new();
    for base in [50.0, 60.0] {
        let mut f: f64 = base;
        while f < nyq.min(301.0) {
            if f * 1.0025 + 0.5 < nyq {
                out.push(f);
            }
            f += base;
        }
    }
    out
}

/// MNE `Raw.resample(sfreq)` (FFT method, npad="auto", boxcar window,
/// reflect-limited padding), row by row, in f64.
pub fn resample_mne(rows: &mut Vec<Vec<f64>>, from: f64, to: f64) {
    if (from - to).abs() < 1e-9 || rows.is_empty() {
        return;
    }
    let ratio = to / from;
    let x_len = rows[0].len();
    let final_len = ((ratio * x_len as f64).round() as usize).max(1);
    let min_add = (x_len / 8).min(100) * 2;
    let total = (2f64).powi(((x_len + min_add) as f64).log2().ceil() as i32) as usize - x_len;
    let npads = [total / 2, total / 2 + total % 2];
    let orig_len = x_len + npads[0] + npads[1];
    let new_len = ((ratio * orig_len as f64).round() as usize).max(1);
    let rm0 = (ratio * npads[0] as f64).round() as usize;
    let w = new_len as f64 / orig_len as f64;
    let shorter = new_len < orig_len;
    let use_len = if shorter { new_len } else { orig_len };
    let mut planner = FftPlanner::<f64>::new();
    let fwd = planner.plan_fft_forward(orig_len);
    let inv = planner.plan_fft_inverse(new_len);
    rows.par_iter_mut().for_each(|row| {
        let x = &row[..];
        let n = x.len();
        let mut buf = vec![Complex64::new(0.0, 0.0); orig_len];
        // reflect-limited padding (zeros beyond the signal length)
        let lz = npads[0].saturating_sub(n - 1);
        for k in 0..npads[0] - lz {
            // 2 x[0] - x[npads0 - lz - k ... 1]
            let src = npads[0] - lz - k;
            buf[lz + k].re = 2.0 * x[0] - x[src];
        }
        for k in 0..n {
            buf[npads[0] + k].re = x[k];
        }
        let rlen = npads[1].min(n - 1);
        for k in 0..rlen {
            buf[npads[0] + n + k].re = 2.0 * x[n - 1] - x[n - 2 - k];
        }
        fwd.process(&mut buf);
        // rfft bins 0..=orig_len/2
        let nr = orig_len / 2 + 1;
        let mut spec: Vec<Complex64> = buf[..nr].to_vec();
        if use_len % 2 == 0 {
            let nyq = use_len / 2;
            if nyq < spec.len() {
                spec[nyq] *= if shorter { 2.0 } else { 0.5 };
            }
        }
        spec.iter_mut().for_each(|c| *c *= w);
        // numpy irfft(spec, new_len): first new_len/2+1 bins (zero-padded),
        // Hermitian completion, imaginary part of DC/Nyquist dropped
        let m = new_len / 2 + 1;
        let mut full = vec![Complex64::new(0.0, 0.0); new_len];
        for k in 0..m.min(spec.len()) {
            full[k] = spec[k];
        }
        full[0].im = 0.0;
        if new_len % 2 == 0 {
            full[m - 1].im = 0.0;
        }
        for k in 1..new_len - m + 1 {
            full[new_len - k] = full[k].conj();
        }
        inv.process(&mut full);
        let s = 1.0 / new_len as f64;
        *row = (0..final_len).map(|k| full[rm0 + k].re * s).collect();
    });
}

/// Percentile with numpy's default linear interpolation.
fn percentile(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let pos = q / 100.0 * (n - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(n - 1);
    let frac = pos - lo as f64;
    sorted[lo] + (sorted[hi] - sorted[lo]) * frac
}

/// The reference preprocessing of one recording: rows are the picked
/// channels at `sfreq`; returns (channels x samples at 200 Hz, robust-scaled
/// and clipped to ±20) and the per-channel (median, IQR).
pub fn preprocess(data: &[f32], n_ch: usize, n_times: usize, sfreq: f64) -> (Vec<f32>, usize, Vec<(f64, f64)>) {
    let mut rows: Vec<Vec<f64>> = (0..n_ch).map(|c| data[c * n_times..(c + 1) * n_times].iter().map(|&v| v as f64).collect()).collect();
    if let Some(nf) = design_notch_mne(sfreq, &notch_freqs(sfreq)) {
        rows.par_iter_mut().for_each(|r| signal::fir_zero_phase_f64(r, &nf));
    }
    let nyq = sfreq / 2.0;
    let h = if 75.0 >= nyq { None } else { Some(75.0) };
    if let Some(bf) = signal::design_filter(sfreq, Some(0.1), h) {
        rows.par_iter_mut().for_each(|r| signal::fir_zero_phase_f64(r, &bf));
    }
    resample_mne(&mut rows, sfreq, SFREQ);
    let nt = rows[0].len();
    let stats: Vec<(f64, f64)> = rows
        .par_iter_mut()
        .map(|r| {
            let mut s = r.clone();
            s.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med = percentile(&s, 50.0);
            let mut iqr = percentile(&s, 75.0) - percentile(&s, 25.0);
            if iqr == 0.0 {
                iqr = 1.0;
            }
            for v in r.iter_mut() {
                *v = (*v - med) / iqr;
            }
            (med, iqr)
        })
        .collect();
    let mut out = vec![0f32; n_ch * nt];
    out.par_chunks_mut(nt).zip(rows.par_iter()).for_each(|(o, r)| {
        for (a, b) in o.iter_mut().zip(r) {
            *a = b.clamp(-20.0, 20.0) as f32;
        }
    });
    (out, nt, stats)
}

// ----------------------------------------------------------------- positions

fn apply(m: &[[f64; 4]; 4], p: [f64; 3], mv: bool) -> [f64; 3] {
    let t = if mv { 1.0 } else { 0.0 };
    let mut o = [0.0; 3];
    for r in 0..3 {
        o[r] = m[r][0] * p[0] + m[r][1] * p[1] + m[r][2] * p[2] + m[r][3] * t;
    }
    o
}

/// One channel's description for the tokenizer.
#[derive(Clone, Debug)]
pub struct ChanDesc {
    /// MNE `loc` (12 values): position, then ex, ey, ez of the coil
    pub loc: [f64; 12],
    pub is_grad: bool,
}

/// Channel position features: MEG rows are
/// [x, y, z, direction (3), mag, grad] (8 values), EEG rows [x, y, z].
/// Positions are in MNI305 meters; `None` marks a channel without a
/// position in a recording where others have one (dropped, as padding).
pub fn channel_features(dev: Device, chans: &[ChanDesc], dev_head: Option<&[[f64; 4]; 4]>) -> Vec<Option<Vec<f32>>> {
    let known: Vec<bool> = chans.iter().map(|c| !(c.loc[0] == 0.0 && c.loc[1] == 0.0 && c.loc[2] == 0.0)).collect();
    let any = known.iter().any(|&k| k);
    chans
        .iter()
        .zip(&known)
        .map(|(c, &k)| {
            let nf = if dev == Device::Meg { 8 } else { 3 };
            let mut f = vec![0f32; nf];
            if !any {
                // a recording without positions: "unknown" (zeros), coil class kept
                if dev == Device::Meg {
                    f[if c.is_grad { 7 } else { 6 }] = 1.0;
                }
                return Some(f);
            }
            if !k {
                return None;
            }
            let mut pos = [c.loc[0], c.loc[1], c.loc[2]];
            let mut ex = [c.loc[3], c.loc[4], c.loc[5]];
            let mut ez = [c.loc[9], c.loc[10], c.loc[11]];
            if dev == Device::Meg {
                if let Some(t) = dev_head {
                    pos = apply(t, pos, true);
                    ex = apply(t, ex, false);
                    ez = apply(t, ez, false);
                }
                ex = apply(&HEAD_TO_MNI, ex, false);
                ez = apply(&HEAD_TO_MNI, ez, false);
            }
            pos = apply(&HEAD_TO_MNI, pos, true);
            for i in 0..3 {
                f[i] = pos[i] as f32;
            }
            if dev == Device::Meg {
                let d = if c.is_grad { ex } else { ez };
                for i in 0..3 {
                    f[3 + i] = d[i] as f32;
                }
                f[if c.is_grad { 7 } else { 6 }] = 1.0;
            }
            Some(f)
        })
        .collect()
}

// --------------------------------------------------------------------- model

struct ConvBlock {
    conv: Conv1d,
    gn_w: Vec<f32>,
    gn_b: Vec<f32>,
    groups: usize,
}

/// A UBM encoder for one device.
pub struct Ubm {
    pub dev: Device,
    pub dim: usize,
    pub heads: usize,
    pub patch: usize,
    /// sampling rate of the device's input (200 Hz, fMRI 1 Hz)
    pub sfreq: f64,
    convs: Vec<ConvBlock>,
    proj: Option<Linear>,
    /// fMRI: one low-rank projection per surface patch (PatchLayers,
    /// shared second stage): w (patches x in x rank), b (patches x rank), up
    patch_w: Vec<f32>,
    patch_b: Vec<f32>,
    patch_in: usize,
    patch_rank: usize,
    pub n_patch: usize,
    up: Option<Linear>,
    pos_freqs: Vec<f32>,
    pos_scale: f32,
    unknown: Vec<f32>,
    sensor_proj: Option<Linear>,
    omega: Vec<f32>,
    token_hz: f32,
    token_offset: f32,
    modality: Vec<f32>,
    registers: Vec<f32>,
    n_reg: usize,
    blocks: Vec<LlamaBlock>,
    norm: Vec<f32>,
    pub n_params: usize,
}

/// Encoder output for one window.
pub struct UbmOut {
    /// tokens (channels x time patches x dim); rows of dropped channels are zero
    pub tokens: Vec<f32>,
    pub n_ch: usize,
    pub n_t: usize,
    /// register tokens (n_reg x dim)
    pub registers: Vec<f32>,
}

impl Ubm {
    /// Build from the release `config.json` and the device's tensors.
    pub fn new(config: &Value, ws: &mut Weights, dev: Device) -> Result<Ubm, String> {
        let bm = &config["brain_model_config"];
        let dim = bm["encoder_dim"].as_u64().ok_or("UBM config: encoder_dim")? as usize;
        let heads = bm["encoder"]["heads"].as_u64().ok_or("UBM config: encoder.heads")? as usize;
        let depth = bm["encoder"]["depth"].as_u64().ok_or("UBM config: encoder.depth")? as usize;
        let n_reg = bm["n_register_tokens"].as_u64().unwrap_or(0) as usize;
        if bm["encoder"]["pos_embed"].as_str().unwrap_or("none") != "none" {
            return Err("UBM config: only pos_embed=none encoders are supported".into());
        }
        let tk = &bm["tokenizers"][dev.name()];
        let patch = tk["patchifiers"]["time"]["patch_size"].as_u64().ok_or("UBM config: time patch_size")? as usize;
        let tpe = &tk["patchifiers"]["time"]["pos_embed"];
        let spe = &tk["patchifiers"]["space"]["pos_embed"];
        let ip = &tk["input_proj"];
        let p = format!("tokenizers.{}", dev.name());
        let sfreq = if dev == Device::Fmri { tk["extractor"]["frequency"].as_f64().unwrap_or(1.0) } else { SFREQ };
        let (mut patch_w, mut patch_b, mut patch_in, mut patch_rank, mut n_patch, mut up) = (vec![], vec![], 0, 0, 0, None);
        let mut proj = None;
        let arr = |v: &Value| -> Vec<usize> { v.as_array().map(|a| a.iter().map(|x| x.as_u64().unwrap_or(0) as usize).collect()).unwrap_or_default() };
        let (chs, strides, pads) = (arr(&ip["channels"]), arr(&ip["strides"]), arr(&ip["paddings"]));
        let groups = ip["groups"].as_u64().unwrap_or(8) as usize;
        match ip["name"].as_str() {
            Some("ConvStackPatchCnn") if dev != Device::Fmri => {
                proj = Some(Linear::from(ws, &format!("{p}.input_proj.module.proj"), true)?);
            }
            Some("PatchLayers") if dev == Device::Fmri => {
                if ip["shared_stage"].as_str() != Some("second") || ip["n_subjects"].as_u64().is_some() {
                    return Err("UBM config: unsupported fMRI projection".into());
                }
                let key = format!("{p}.input_proj.module.weight");
                let w = ws.t.get_mut(&key).ok_or_else(|| format!("weights: missing tensor {key}"))?;
                if w.shape.len() != 3 {
                    return Err("UBM: fMRI projection weight is not 3-D".into());
                }
                (n_patch, patch_in, patch_rank) = (w.shape[0], w.shape[1], w.shape[2]);
                // the largest tensor (175 MB): moved, not copied
                patch_w = std::mem::take(&mut w.data);
                patch_b = ws.vec(&format!("{p}.input_proj.module.bias"))?;
                up = Some(Linear::from(ws, &format!("{p}.input_proj.module.up"), false)?);
            }
            _ => return Err("UBM config: unsupported input projection".into()),
        }
        let mut convs = Vec::new();
        let chs = if dev == Device::Fmri { vec![] } else { chs };
        for (i, &c) in chs.iter().enumerate() {
            let conv = Conv1d::from(ws, &format!("{p}.input_proj.module.layers.{}", 3 * i), strides[i], pads[i], true)?;
            let g = gcd(groups, c);
            convs.push(ConvBlock {
                conv,
                gn_w: ws.vec(&format!("{p}.input_proj.module.layers.{}.weight", 3 * i + 1))?,
                gn_b: ws.vec(&format!("{p}.input_proj.module.layers.{}.bias", 3 * i + 1))?,
                groups: g,
            });
        }
        let (pos_freqs, unknown, sensor_proj) = match dev {
            Device::Meg => (
                ws.vec(&format!("{p}.encoder_pos_embeds.space.positions.frequencies"))?,
                ws.vec(&format!("{p}.encoder_pos_embeds.space.positions.unknown"))?,
                Some(Linear::from(ws, &format!("{p}.encoder_pos_embeds.space.sensor_proj"), false)?),
            ),
            Device::Eeg | Device::Fmri => (ws.vec(&format!("{p}.encoder_pos_embeds.space.frequencies"))?, ws.vec(&format!("{p}.encoder_pos_embeds.space.unknown"))?, None),
        };
        let pos_scale = spe["coordinate_scale"].as_f64().unwrap_or(10.0) as f32;
        let omega = ws.vec(&format!("{p}.encoder_pos_embeds.time.omega"))?;
        let token_hz = (sfreq / patch as f64) as f32;
        let token_offset = match tpe["token_time"].as_str().unwrap_or("start") {
            "center" => ((patch - 1) as f64 / (2.0 * sfreq)) as f32,
            _ => 0.0,
        } + tpe["start_seconds"].as_f64().unwrap_or(0.0) as f32;
        let mut blocks = Vec::new();
        for i in 0..depth {
            blocks.push(LlamaBlock::from(ws, &format!("encoder.layers.{i}"), heads, 1e-5)?);
        }
        let registers = if n_reg > 0 { ws.vec("register_tokens")? } else { vec![] };
        let mut ub = Ubm {
            dev,
            dim,
            heads,
            patch,
            sfreq,
            convs,
            proj,
            patch_w,
            patch_b,
            patch_in,
            patch_rank,
            n_patch,
            up,
            pos_freqs,
            pos_scale,
            unknown,
            sensor_proj,
            omega,
            token_hz,
            token_offset,
            modality: ws.vec(&format!("{p}.encoder_modality_embed"))?,
            registers,
            n_reg,
            blocks,
            norm: ws.vec("encoder.norm.weight")?,
            n_params: 0,
        };
        ub.n_params = ws.t.iter().filter(|(k, _)| k.starts_with(&p) || k.starts_with("encoder.") || k.starts_with("register")).map(|(_, v)| v.numel()).sum();
        Ok(ub)
    }

    /// Patch tokens: x (n x patch) -> (n x dim).
    fn patch_tokens(&self, x: &[f32], n: usize) -> Vec<f32> {
        let mut h = x.to_vec();
        let mut len = self.patch;
        let mut cin = 1;
        for cb in &self.convs {
            let lo = cb.conv.out_len(len);
            let mut y = cb.conv.forward(&h, n, len);
            group_norm(&mut y, n, cb.conv.c_out, lo, cb.groups, &cb.gn_w, &cb.gn_b, 1e-5);
            gelu_slice(&mut y);
            h = y;
            len = lo;
            cin = cb.conv.c_out;
        }
        let _ = cin;
        self.proj.as_ref().expect("UBM: convolutional projection").forward(&h, n)
    }

    fn space_embedding(&self, f: &[f32]) -> Vec<f32> {
        let d = self.dim;
        let mut e = vec![0f32; d];
        if f[..3].iter().all(|&v| v == 0.0) {
            e.copy_from_slice(&self.unknown);
        } else {
            // [sin(2 pi s x f_j)..., cos(...)...] per coordinate, cut or padded to dim
            let nf = self.pos_freqs.len();
            let mut v = Vec::with_capacity(6 * nf);
            for c in 0..3 {
                let a: Vec<f32> = self.pos_freqs.iter().map(|fr| 2.0 * std::f32::consts::PI * self.pos_scale * f[c] * fr).collect();
                v.extend(a.iter().map(|x| x.sin()));
                v.extend(a.iter().map(|x| x.cos()));
            }
            for (k, x) in v.into_iter().take(d).enumerate() {
                e[k] = x;
            }
        }
        if let Some(sp) = &self.sensor_proj {
            let s = sp.forward(&f[3..8], 1);
            for j in 0..d {
                e[j] += s[j];
            }
        }
        e
    }

    fn time_embedding(&self, t: usize) -> Vec<f32> {
        let c = t as f32 / self.token_hz + self.token_offset;
        let h = self.omega.len();
        let mut e = vec![0f32; 2 * h];
        for i in 0..h {
            let a = c * self.omega[i];
            e[i] = a.sin();
            e[h + i] = a.cos();
        }
        e
    }

    pub fn blocks(&self) -> &[LlamaBlock] {
        &self.blocks
    }
    /// Scale of the RMSNorm after the last block.
    pub fn norm(&self) -> &[f32] {
        &self.norm
    }

    /// Encode one window: x (channels x samples, preprocessed), feats per
    /// channel from [`channel_features`] (None = dropped).
    pub fn encode(&self, x: &[f32], n_samp: usize, feats: &[Option<Vec<f32>>]) -> UbmOut {
        let (mut seq, n) = self.embed(x, n_samp, feats);
        for b in &self.blocks {
            b.forward(&mut seq, n);
        }
        self.collect(&rms_norm(&seq, &self.norm, self.dim, 1e-5), n_samp, feats)
    }

    /// Input tokens of the transformer for one window (kept channels x time
    /// patches, then the register tokens) and their number.
    pub fn embed(&self, x: &[f32], n_samp: usize, feats: &[Option<Vec<f32>>]) -> (Vec<f32>, usize) {
        let d = self.dim;
        let n_t = n_samp.div_ceil(self.patch);
        let keep: Vec<usize> = (0..feats.len()).filter(|&c| feats[c].is_some()).collect();
        let nk = keep.len();
        // patches of the kept channels, zero-padded at the end
        let mut patches = vec![0f32; nk * n_t * self.patch];
        for (i, &c) in keep.iter().enumerate() {
            let at = i * n_t * self.patch;
            patches[at..at + n_samp].copy_from_slice(&x[c * n_samp..(c + 1) * n_samp]);
        }
        let mut seq = self.patch_tokens(&patches, nk * n_t);
        let temb: Vec<Vec<f32>> = (0..n_t).map(|t| self.time_embedding(t)).collect();
        seq.par_chunks_mut(n_t * d).zip(&keep).for_each(|(rows, &c)| {
            let se = self.space_embedding(feats[c].as_ref().unwrap());
            for (row, te) in rows.chunks_mut(d).zip(&temb) {
                for j in 0..d {
                    row[j] += se[j];
                    row[j] += te[j];
                    row[j] += self.modality[j];
                }
            }
        });
        seq.extend_from_slice(&self.registers);
        (seq, nk * n_t + self.n_reg)
    }

    /// Put the transformer's normalised output back on the channels.
    pub fn collect(&self, out: &[f32], n_samp: usize, feats: &[Option<Vec<f32>>]) -> UbmOut {
        let d = self.dim;
        let n_ch = feats.len();
        let n_t = n_samp.div_ceil(self.patch);
        let mut tokens = vec![0f32; n_ch * n_t * d];
        let mut i = 0;
        for c in 0..n_ch {
            if feats[c].is_some() {
                tokens[c * n_t * d..(c + 1) * n_t * d].copy_from_slice(&out[i * n_t * d..(i + 1) * n_t * d]);
                i += 1;
            }
        }
        UbmOut { tokens, n_ch, n_t, registers: out[i * n_t * d..].to_vec() }
    }
}

impl Ubm {
    /// Encode one fMRI window: `x` (grayordinates x samples at 1 Hz, cleaned),
    /// cut into the surface patches of `idx` (n_patch x width, padded with
    /// an index past the end, which reads zero) with their `centroids`
    /// (metres). Subcortical patches (index >= `n_cortex`) that read only
    /// zeros are left out, as the reference marks them missing. Tokens are
    /// patch-major (patch x time token x dim); rows of left-out patches are zero.
    pub fn encode_fmri(&self, x: &[f32], n_samp: usize, idx: &[u32], width: usize, centroids: &[[f32; 3]], n_cortex: usize) -> UbmOut {
        let d = self.dim;
        let np = self.n_patch;
        let pt = self.patch;
        let n_t = n_samp.div_ceil(pt);
        let pin = self.patch_in;
        let r = self.patch_rank;
        assert_eq!(pin, width * pt, "UBM fMRI: patch width does not match the projection");
        assert_eq!(idx.len(), np * width, "UBM fMRI: layout and model differ in patch count");
        let n_gray = x.len() / n_samp;
        // per patch: (n_t x rank) low-rank codes, and whether it reads anything
        let codes: Vec<(Vec<f32>, bool)> = (0..np)
            .into_par_iter()
            .map(|p| {
                let mut a = vec![0f32; n_t * pin];
                for v in 0..width {
                    let g = idx[p * width + v] as usize;
                    if g >= n_gray {
                        continue;
                    }
                    let row = &x[g * n_samp..(g + 1) * n_samp];
                    for (s, &val) in row.iter().enumerate() {
                        let (t, k) = (s / pt, s % pt);
                        a[t * pin + v * pt + k] = val;
                    }
                }
                let present = a.iter().any(|&v| v != 0.0);
                let mut h = vec![0f32; n_t * r];
                gemm_serial(&a, &self.patch_w[p * pin * r..(p + 1) * pin * r], &mut h, n_t, pin, r);
                for t in 0..n_t {
                    for j in 0..r {
                        h[t * r + j] += self.patch_b[p * r + j];
                    }
                }
                (h, present)
            })
            .collect();
        let keep: Vec<usize> = (0..np).filter(|&p| p < n_cortex || codes[p].1).collect();
        let nk = keep.len();
        let mut hk = Vec::with_capacity(nk * n_t * r);
        for &p in &keep {
            hk.extend_from_slice(&codes[p].0);
        }
        let mut seq = self.up.as_ref().expect("UBM fMRI: up projection").forward(&hk, nk * n_t);
        let temb: Vec<Vec<f32>> = (0..n_t).map(|t| self.time_embedding(t)).collect();
        for (i, &p) in keep.iter().enumerate() {
            let se = self.space_embedding(&centroids[p]);
            for t in 0..n_t {
                let row = &mut seq[(i * n_t + t) * d..(i * n_t + t + 1) * d];
                for j in 0..d {
                    row[j] += se[j] + temb[t][j] + self.modality[j];
                }
            }
        }
        seq.extend_from_slice(&self.registers);
        let n = nk * n_t + self.n_reg;
        for b in &self.blocks {
            b.forward(&mut seq, n);
        }
        let out = rms_norm(&seq, &self.norm, d, 1e-5);
        let mut tokens = vec![0f32; np * n_t * d];
        for (i, &p) in keep.iter().enumerate() {
            tokens[p * n_t * d..(p + 1) * n_t * d].copy_from_slice(&out[i * n_t * d..(i + 1) * n_t * d]);
        }
        UbmOut { tokens, n_ch: np, n_t, registers: out[nk * n_t * d..].to_vec() }
    }
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}
