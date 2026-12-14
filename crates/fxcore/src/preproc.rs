//! Epoching, averaging, artifact rejection and ICA (FastICA) with automatic
//! EOG/ECG component detection.

use crate::linalg::{eigh, Mat};
use crate::signal;
use rayon::prelude::*;
use serde::Serialize;

// ------------------------------------------------------------------ epochs
#[derive(Clone, Debug, Serialize)]
pub struct EpochParams {
    pub tmin: f64,
    pub tmax: f64,
    pub baseline: Option<(f64, f64)>,
    /// peak-to-peak rejection thresholds per type: grad (T/m), mag (T), eeg (V), eog (V)
    pub reject: [Option<f64>; 4],
}

impl Default for EpochParams {
    fn default() -> Self {
        EpochParams { tmin: -0.2, tmax: 0.5, baseline: Some((-0.2, 0.0)), reject: [Some(4000e-13), Some(4e-12), None, None] }
    }
}

/// Epochs for one condition: data[e][ch * n_times + t]
pub struct Epochs {
    pub data: Vec<Vec<f32>>,
    pub n_ch: usize,
    pub n_times: usize,
    pub tmin: f64,
    pub sfreq: f64,
    pub n_rejected: usize,
    pub kept_events: Vec<usize>,
}

/// types: per channel 0 grad, 1 mag, 2 eeg, 3 eog, 255 other
pub fn make_epochs(raw: &[f32], n_ch: usize, n_raw: usize, sfreq: f64, first_samp: i64, events: &[i64], types: &[u8], p: &EpochParams) -> Epochs {
    let s0 = (p.tmin * sfreq).round() as i64;
    let s1 = (p.tmax * sfreq).round() as i64;
    let nt = (s1 - s0 + 1) as usize;
    let (b0, b1) = match p.baseline {
        Some((a, b)) => ((((a - p.tmin) * sfreq).round().max(0.0)) as usize, ((((b - p.tmin) * sfreq).round() as usize) + 1).min(nt)),
        None => (0, 0),
    };
    let res: Vec<Option<(usize, Vec<f32>)>> = events
        .par_iter()
        .enumerate()
        .map(|(ei, &ev)| {
            let start = ev - first_samp + s0;
            if start < 0 || start as usize + nt > n_raw {
                return None;
            }
            let start = start as usize;
            let mut ep = vec![0f32; n_ch * nt];
            for c in 0..n_ch {
                let src = &raw[c * n_raw + start..c * n_raw + start + nt];
                let dst = &mut ep[c * nt..(c + 1) * nt];
                dst.copy_from_slice(src);
                if b1 > b0 {
                    let m = dst[b0..b1].iter().map(|&v| v as f64).sum::<f64>() / (b1 - b0) as f64;
                    for v in dst.iter_mut() {
                        *v -= m as f32;
                    }
                }
                let ty = types[c] as usize;
                if ty < 4 {
                    if let Some(th) = p.reject[ty] {
                        let (mn, mx) = dst.iter().fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
                        if (mx - mn) as f64 > th {
                            if std::env::var("FX_DEBUG").is_ok() { eprintln!("reject ev {} ch {} type {} ptp {:e}", ei, c, ty, mx - mn); }
                            return Some((usize::MAX, vec![]));
                        }
                    }
                }
            }
            Some((ei, ep))
        })
        .collect();
    let mut data = vec![];
    let mut kept = vec![];
    let mut rej = 0;
    for r in res.into_iter().flatten() {
        if r.0 == usize::MAX {
            rej += 1;
        } else {
            kept.push(r.0);
            data.push(r.1);
        }
    }
    Epochs { data, n_ch, n_times: nt, tmin: s0 as f64 / sfreq, sfreq, n_rejected: rej, kept_events: kept }
}

impl Epochs {
    pub fn average(&self) -> Vec<f32> {
        let n = self.n_ch * self.n_times;
        let mut acc = vec![0f64; n];
        for e in &self.data {
            for i in 0..n {
                acc[i] += e[i] as f64;
            }
        }
        let k = self.data.len().max(1) as f64;
        acc.iter().map(|v| (v / k) as f32).collect()
    }
    /// samples within [t0, t1] of every epoch as (slice, n_times) segments of
    /// channel-major data, for covariance estimation
    pub fn segments(&self, t0: f64, t1: f64) -> Vec<Vec<f32>> {
        let a = (((t0 - self.tmin) * self.sfreq).round().max(0.0)) as usize;
        let b = ((((t1 - self.tmin) * self.sfreq).round() as usize) + 1).min(self.n_times);
        self.data
            .iter()
            .map(|e| {
                let mut out = Vec::with_capacity(self.n_ch * (b - a));
                for c in 0..self.n_ch {
                    out.extend_from_slice(&e[c * self.n_times + a..c * self.n_times + b]);
                }
                out
            })
            .collect()
    }
}

// --------------------------------------------------------------------- ICA
#[derive(Clone, Debug)]
pub struct Ica {
    /// channel indices (into the full raw) used
    pub picks: Vec<usize>,
    /// per-pick scaling (1/std of type) applied before PCA
    pub scale: Vec<f64>,
    pub mean: Vec<f64>,
    /// unmixing (n_comp x n_pick), applied to centred, scaled data
    pub unmix: Mat,
    /// mixing (n_pick x n_comp)
    pub mix: Mat,
    pub n_comp: usize,
    pub iterations: usize,
    pub explained_var: Vec<f64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct IcaScores {
    pub eog: Vec<f64>,
    pub ecg: Vec<f64>,
    pub exclude: Vec<usize>,
    pub kurtosis: Vec<f64>,
}

fn sym_decorrelate(w: &Mat) -> Mat {
    // (W W^T)^{-1/2} W
    let g = w.matmul_t(w);
    let (ev, v) = eigh(&g);
    let n = g.rows;
    let mut s = Mat::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            let mut acc = 0.0;
            for k in 0..n {
                acc += v.at(i, k) * v.at(j, k) / ev[k].max(1e-300).sqrt();
            }
            s.set(i, j, acc);
        }
    }
    s.matmul(w)
}

/// Fit FastICA (logcosh, symmetric) on data[picks] (channel-major, n_times),
/// using every `decim`-th sample.
pub fn ica_fit(data: &[f32], n_times: usize, picks: &[usize], ch_scale: &[f64], n_comp: usize, decim: usize, max_iter: usize, seed: u64) -> Ica {
    let np = picks.len();
    let idx: Vec<usize> = (0..n_times).step_by(decim.max(1)).collect();
    let ns = idx.len();
    // scaled, centred matrix X (np x ns)
    let mut x = Mat::zeros(np, ns);
    let mut mean = vec![0.0; np];
    x.data.par_chunks_mut(ns).enumerate().for_each(|(i, row)| {
        let ch = picks[i];
        let s = ch_scale[i];
        for (k, &t) in idx.iter().enumerate() {
            row[k] = data[ch * n_times + t] as f64 * s;
        }
    });
    for i in 0..np {
        let r = x.row_mut(i);
        let m = r.iter().sum::<f64>() / ns as f64;
        mean[i] = m;
        r.iter_mut().for_each(|v| *v -= m);
    }
    // PCA
    let mut c = x.gram_rows();
    c.data.iter_mut().for_each(|v| *v /= ns as f64);
    let (ev, v) = eigh(&c);
    let total: f64 = ev.iter().map(|e| e.max(0.0)).sum();
    let nc = n_comp.min(np);
    // whitening K (nc x np): rows = top eigvecs / sqrt(eig)
    let mut k = Mat::zeros(nc, np);
    let mut expl = vec![];
    for i in 0..nc {
        let e = np - 1 - i;
        expl.push(ev[e] / total);
        for j in 0..np {
            k.set(i, j, v.at(j, e) / ev[e].max(1e-300).sqrt());
        }
    }
    let z = k.matmul(&x); // nc x ns
    // random init
    let mut st = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let mut rnd = || {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((st >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    };
    let mut w = Mat::from_vec(nc, nc, (0..nc * nc).map(|_| rnd()).collect());
    w = sym_decorrelate(&w);
    let mut it = 0;
    for i in 0..max_iter {
        it = i + 1;
        let y = w.matmul(&z); // nc x ns
        // g = tanh(y), g' = 1 - tanh^2
        let rows: Vec<(Vec<f64>, f64)> = (0..nc)
            .into_par_iter()
            .map(|r| {
                let yr = y.row(r);
                let mut gx = vec![0.0; nc];
                let mut gp = 0.0;
                for t in 0..ns {
                    let g = yr[t].tanh();
                    gp += 1.0 - g * g;
                    for c in 0..nc {
                        gx[c] += g * z.data[c * ns + t];
                    }
                }
                (gx.iter().map(|v| v / ns as f64).collect(), gp / ns as f64)
            })
            .collect();
        let mut w1 = Mat::zeros(nc, nc);
        for r in 0..nc {
            for c in 0..nc {
                w1.set(r, c, rows[r].0[c] - rows[r].1 * w.at(r, c));
            }
        }
        let w1 = sym_decorrelate(&w1);
        // convergence: max |abs(diag(W1 W^T)) - 1|
        let d = w1.matmul_t(&w);
        let lim = (0..nc).map(|i| (d.at(i, i).abs() - 1.0).abs()).fold(0.0, f64::max);
        w = w1;
        if lim < 1e-4 {
            break;
        }
    }
    let unmix = w.matmul(&k); // nc x np
    // mixing = pinv(unmix): K^+ W^T with K^+ = V sqrt(e)
    let mut kp = Mat::zeros(np, nc);
    for i in 0..nc {
        let e = np - 1 - i;
        for j in 0..np {
            kp.set(j, i, v.at(j, e) * ev[e].max(0.0).sqrt());
        }
    }
    let mix = kp.matmul(&w.t());
    Ica { picks: picks.to_vec(), scale: ch_scale.to_vec(), mean, unmix, mix, n_comp: nc, iterations: it, explained_var: expl }
}

impl Ica {
    /// Component time courses (n_comp x n_times)
    pub fn sources(&self, data: &[f32], n_times: usize) -> Vec<f32> {
        let np = self.picks.len();
        let mut out = vec![0f32; self.n_comp * n_times];
        out.par_chunks_mut(n_times).enumerate().for_each(|(c, row)| {
            let w = self.unmix.row(c);
            for j in 0..np {
                let ch = self.picks[j];
                let f = w[j] * self.scale[j];
                let off = w[j] * self.mean[j];
                let src = &data[ch * n_times..(ch + 1) * n_times];
                for t in 0..n_times {
                    row[t] += (f * src[t] as f64 - off) as f32;
                }
            }
        });
        out
    }
    /// Remove components in-place from data (channel-major, full channel set).
    pub fn apply(&self, data: &mut [f32], n_times: usize, exclude: &[usize]) {
        if exclude.is_empty() {
            return;
        }
        let src = self.sources(data, n_times);
        let np = self.picks.len();
        let rows: Vec<(usize, Vec<f32>)> = (0..np)
            .into_par_iter()
            .map(|j| {
                let mut d = vec![0f32; n_times];
                for &c in exclude {
                    let m = self.mix.at(j, c) / self.scale[j];
                    let s = &src[c * n_times..(c + 1) * n_times];
                    for t in 0..n_times {
                        d[t] += (m * s[t] as f64) as f32;
                    }
                }
                (self.picks[j], d)
            })
            .collect();
        for (ch, d) in rows {
            let row = &mut data[ch * n_times..(ch + 1) * n_times];
            for t in 0..n_times {
                row[t] -= d[t];
            }
        }
    }
    /// Topography of a component (per pick, in original units)
    pub fn topo(&self, c: usize) -> Vec<f64> {
        (0..self.picks.len()).map(|j| self.mix.at(j, c) / self.scale[j]).collect()
    }
}

fn pearson(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len() as f64;
    let (ma, mb) = (a.iter().map(|&v| v as f64).sum::<f64>() / n, b.iter().map(|&v| v as f64).sum::<f64>() / n);
    let (mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0);
    for i in 0..a.len() {
        let (x, y) = (a[i] as f64 - ma, b[i] as f64 - mb);
        sab += x * y;
        saa += x * x;
        sbb += y * y;
    }
    sab / (saa * sbb).sqrt().max(1e-300)
}

fn bandpass(x: &[f32], sfreq: f64, l: f64, h: f64) -> Vec<f32> {
    let mut y = x.to_vec();
    if let Some(f) = signal::design_filter(sfreq, Some(l), Some(h)) {
        signal::apply_fir_zero_phase(&mut y, x.len(), &f);
    }
    y
}

fn zscore(v: &[f64]) -> Vec<f64> {
    let n = v.len() as f64;
    let m = v.iter().sum::<f64>() / n;
    let s = (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / n).sqrt().max(1e-12);
    v.iter().map(|x| (x - m) / s).collect()
}

/// Score components against EOG / ECG reference signals (bandpassed like MNE:
/// EOG 1-10 Hz, ECG 8-16 Hz), flag |r| outliers (adaptive z-score > 3 and |r| > 0.25).
/// If no ECG channel exists, a synthetic ECG is built from the mean of magnetometers.
pub fn ica_detect(ica: &Ica, data: &[f32], n_times: usize, sfreq: f64, eog_chs: &[usize], ecg_ch: Option<usize>, mag_chs: &[usize]) -> IcaScores {
    let src = ica.sources(data, n_times);
    let nc = ica.n_comp;
    let comp = |c: usize| &src[c * n_times..(c + 1) * n_times];
    let mut exclude = vec![];
    let mut eog_scores: Vec<f64> = vec![0.0; nc];
    for &e in eog_chs {
        let r = bandpass(&data[e * n_times..(e + 1) * n_times], sfreq, 1.0, 10.0);
        let sc: Vec<f64> = (0..nc).into_par_iter().map(|c| pearson(&bandpass(comp(c), sfreq, 1.0, 10.0), &r)).collect();
        for c in 0..nc {
            if sc[c].abs() > eog_scores[c].abs() {
                eog_scores[c] = sc[c];
            }
        }
    }
    let ecg_ref: Option<Vec<f32>> = match ecg_ch {
        Some(e) => Some(data[e * n_times..(e + 1) * n_times].to_vec()),
        None if !mag_chs.is_empty() => {
            let mut m = vec![0f32; n_times];
            for &c in mag_chs {
                for t in 0..n_times {
                    m[t] += data[c * n_times + t] / mag_chs.len() as f32;
                }
            }
            Some(m)
        }
        None => None,
    };
    let mut ecg_scores = vec![0.0; nc];
    if let Some(r) = ecg_ref {
        let r = bandpass(&r, sfreq, 8.0, 16.0);
        ecg_scores = (0..nc).into_par_iter().map(|c| pearson(&bandpass(comp(c), sfreq, 8.0, 16.0), &r)).collect();
    }
    for sc in [&eog_scores, &ecg_scores] {
        if sc.iter().all(|v| *v == 0.0) {
            continue;
        }
        let a: Vec<f64> = sc.iter().map(|v| v.abs()).collect();
        let z = zscore(&a);
        for c in 0..nc {
            if z[c] > 3.0 && a[c] > 0.25 && !exclude.contains(&c) {
                exclude.push(c);
            }
        }
    }
    let kurtosis: Vec<f64> = (0..nc)
        .map(|c| {
            let x = comp(c);
            let n = x.len() as f64;
            let m = x.iter().map(|&v| v as f64).sum::<f64>() / n;
            let v2 = x.iter().map(|&v| (v as f64 - m).powi(2)).sum::<f64>() / n;
            let v4 = x.iter().map(|&v| (v as f64 - m).powi(4)).sum::<f64>() / n;
            v4 / (v2 * v2).max(1e-300) - 3.0
        })
        .collect();
    exclude.sort();
    IcaScores { eog: eog_scores, ecg: ecg_scores, exclude, kurtosis }
}
