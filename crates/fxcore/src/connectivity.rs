//! Functional connectivity between label (parcel) time series:
//! spectral (coherence, imaginary coherence, PLV, PLI, wPLI, debiased wPLI²),
//! amplitude (AEC and orthogonalized AEC), directed (MVAR PDC / DTF, pairwise
//! Granger), sliding-window dynamics, and graph metrics.

use crate::linalg::{eigh, Mat};
use crate::signal;
use rayon::prelude::*;
use rustfft::{num_complex::Complex64, FftPlanner};
use serde::Serialize;

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub enum ConnMethod {
    Coh,
    ImCoh,
    Plv,
    Pli,
    Wpli,
    Wpli2Debiased,
    Aec,
    AecOrth,
    Pdc,
    Dtf,
    Granger,
    Corr,
}

impl ConnMethod {
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s.to_lowercase().as_str() {
            "coh" => Self::Coh,
            "imcoh" => Self::ImCoh,
            "plv" => Self::Plv,
            "pli" => Self::Pli,
            "wpli" => Self::Wpli,
            "wpli2_debiased" | "dwpli" => Self::Wpli2Debiased,
            "aec" => Self::Aec,
            "aec_orth" | "oaec" => Self::AecOrth,
            "pdc" => Self::Pdc,
            "dtf" => Self::Dtf,
            "granger" | "gc" => Self::Granger,
            "corr" => Self::Corr,
            _ => return None,
        })
    }
    pub fn directed(&self) -> bool {
        matches!(self, Self::Pdc | Self::Dtf | Self::Granger)
    }
}

/// Label-space signals as epochs: data[e][label * n_times + t]
pub struct LabelData<'a> {
    pub epochs: Vec<&'a [f32]>,
    pub n_labels: usize,
    pub n_times: usize,
    pub sfreq: f64,
}

/// Split a continuous signal (n_labels x n_times) into non-overlapping segments.
pub fn segment(data: &[f32], n_labels: usize, n_times: usize, seg_len: usize) -> Vec<Vec<f32>> {
    let nseg = n_times / seg_len;
    (0..nseg)
        .map(|s| {
            let mut out = Vec::with_capacity(n_labels * seg_len);
            for l in 0..n_labels {
                out.extend_from_slice(&data[l * n_times + s * seg_len..l * n_times + (s + 1) * seg_len]);
            }
            out
        })
        .collect()
}

/// Square matrix n x n, row-major. For directed measures, m[i][j] = influence j -> i.
#[derive(Clone, Debug, Serialize)]
pub struct ConnMatrix {
    pub n: usize,
    pub data: Vec<f64>,
    pub directed: bool,
}

// ------------------------------------------------------------- spectral
fn hann(n: usize) -> Vec<f64> {
    // symmetric Hann (numpy.hanning), as used by MNE-Connectivity "fourier" mode
    (0..n).map(|i| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / (n - 1).max(1) as f64).cos()).collect()
}

/// Multitaper-free spectral connectivity with a Hann window per epoch,
/// averaged over epochs, then over frequency bins in [fmin, fmax] (MNE faverage).
pub fn spectral(d: &LabelData, method: ConnMethod, fmin: f64, fmax: f64) -> ConnMatrix {
    let n = d.n_labels;
    let nt = d.n_times;
    let nfft = nt;
    let freqs: Vec<usize> = (0..=nfft / 2).filter(|&k| {
        let f = k as f64 * d.sfreq / nfft as f64;
        f >= fmin && f <= fmax
    }).collect();
    let nf = freqs.len().max(1);
    let win = hann(nt);
    // FFT every epoch/label at the selected bins: spec[e][l * nf + k]
    let specs: Vec<Vec<Complex64>> = d
        .epochs
        .par_iter()
        .map(|ep| {
            let mut planner = FftPlanner::<f64>::new();
            let fft = planner.plan_fft_forward(nfft);
            let mut out = vec![Complex64::new(0.0, 0.0); n * nf];
            let mut buf = vec![Complex64::new(0.0, 0.0); nfft];
            for l in 0..n {
                let x = &ep[l * nt..(l + 1) * nt];
                let m = x.iter().map(|&v| v as f64).sum::<f64>() / nt as f64;
                for t in 0..nt {
                    buf[t] = Complex64::new((x[t] as f64 - m) * win[t], 0.0);
                }
                fft.process(&mut buf);
                for (k, &fi) in freqs.iter().enumerate() {
                    out[l * nf + k] = buf[fi];
                }
            }
            out
        })
        .collect();
    let ne = specs.len() as f64;
    // auto spectra per label/freq
    let mut psd = vec![0.0; n * nf];
    for s in &specs {
        for i in 0..n * nf {
            psd[i] += s[i].norm_sqr() / ne;
        }
    }
    let mut out = vec![0.0; n * n];
    let rows: Vec<Vec<f64>> = (0..n)
        .into_par_iter()
        .map(|i| {
            let mut row = vec![0.0; n];
            for j in 0..i {
                let mut acc = 0.0;
                for k in 0..nf {
                    let (mut sxy, mut sphase, mut ssign, mut sim, mut sabsim, mut sim2) =
                        (Complex64::new(0.0, 0.0), Complex64::new(0.0, 0.0), 0.0, 0.0, 0.0, 0.0);
                    for s in &specs {
                        let c = s[i * nf + k] * s[j * nf + k].conj();
                        sxy += c;
                        let a = c.norm();
                        if a > 0.0 {
                            sphase += c / a;
                        }
                        ssign += c.im.signum();
                        sim += c.im;
                        sabsim += c.im.abs();
                        sim2 += c.im * c.im;
                    }
                    let v = match method {
                        ConnMethod::Coh => (sxy / ne).norm() / (psd[i * nf + k] * psd[j * nf + k]).sqrt(),
                        ConnMethod::ImCoh => (sxy / ne).im / (psd[i * nf + k] * psd[j * nf + k]).sqrt(),
                        ConnMethod::Plv => (sphase / ne).norm(),
                        ConnMethod::Pli => (ssign / ne).abs(),
                        ConnMethod::Wpli => if sabsim > 0.0 { sim.abs() / sabsim } else { 0.0 },
                        ConnMethod::Wpli2Debiased => {
                            let den = sabsim * sabsim - sim2;
                            if den > 0.0 { (sim * sim - sim2) / den } else { 0.0 }
                        }
                        _ => 0.0,
                    };
                    acc += v;
                }
                row[j] = if method == ConnMethod::ImCoh { (acc / nf as f64).abs() } else { acc / nf as f64 };
            }
            row
        })
        .collect();
    for i in 0..n {
        for j in 0..i {
            out[i * n + j] = rows[i][j];
            out[j * n + i] = rows[i][j];
        }
    }
    ConnMatrix { n, data: out, directed: false }
}

// ------------------------------------------------------------ amplitude
/// Band-limited analytic signals of a continuous label signal (n x nt).
pub fn analytic(data: &[f32], n: usize, nt: usize, sfreq: f64, fmin: f64, fmax: f64) -> Vec<Vec<Complex64>> {
    let filt = signal::design_filter(sfreq, Some(fmin), Some(fmax));
    (0..n)
        .into_par_iter()
        .map(|l| {
            let mut x = data[l * nt..(l + 1) * nt].to_vec();
            if let Some(f) = &filt {
                signal::apply_fir_zero_phase(&mut x, nt, f);
            }
            let xf: Vec<f64> = x.iter().map(|&v| v as f64).collect();
            let mut planner = FftPlanner::<f64>::new();
            signal::hilbert(&xf, &mut planner)
        })
        .collect()
}

fn corr(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len() as f64;
    let ma = a.iter().sum::<f64>() / n;
    let mb = b.iter().sum::<f64>() / n;
    let (mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0);
    for i in 0..a.len() {
        let (x, y) = (a[i] - ma, b[i] - mb);
        sab += x * y;
        saa += x * x;
        sbb += y * y;
    }
    sab / (saa * sbb).sqrt().max(1e-300)
}

/// Amplitude envelope correlation; `orth` = pairwise orthogonalization
/// (Hipp et al. 2012, symmetrized as in MNE-Connectivity envelope_correlation).
pub fn aec(an: &[Vec<Complex64>], orth: bool, decim: usize) -> ConnMatrix {
    let n = an.len();
    let decim = decim.max(1);
    let env: Vec<Vec<f64>> = an.iter().map(|z| z.iter().step_by(decim).map(|c| c.norm()).collect()).collect();
    let rows: Vec<Vec<f64>> = (0..n)
        .into_par_iter()
        .map(|i| {
            let mut row = vec![0.0; n];
            for j in 0..n {
                if i == j {
                    continue;
                }
                row[j] = if orth {
                    // orthogonalize j with respect to i: Im(y * conj(x)/|x|)
                    let yo: Vec<f64> = an[j]
                        .iter()
                        .zip(an[i].iter())
                        .step_by(decim)
                        .map(|(y, x)| {
                            let a = x.norm();
                            if a > 0.0 { (y * x.conj() / a).im.abs() } else { 0.0 }
                        })
                        .collect();
                    corr(&env[i], &yo)
                } else {
                    corr(&env[i], &env[j])
                };
            }
            row
        })
        .collect();
    let mut out = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            if i != j {
                out[i * n + j] = if orth { 0.5 * (rows[i][j].abs() + rows[j][i].abs()) } else { rows[i][j] };
            }
        }
    }
    ConnMatrix { n, data: out, directed: false }
}

/// Zero-lag Pearson correlation of raw signals.
pub fn correlation(data: &[f32], n: usize, nt: usize) -> ConnMatrix {
    let x: Vec<Vec<f64>> = (0..n).map(|l| data[l * nt..(l + 1) * nt].iter().map(|&v| v as f64).collect()).collect();
    let mut out = vec![0.0; n * n];
    let rows: Vec<Vec<f64>> = (0..n).into_par_iter().map(|i| (0..n).map(|j| if i == j { 0.0 } else { corr(&x[i], &x[j]) }).collect()).collect();
    for i in 0..n {
        out[i * n..(i + 1) * n].copy_from_slice(&rows[i]);
    }
    ConnMatrix { n, data: out, directed: false }
}

// ------------------------------------------------------------- MVAR
/// Least-squares VAR(p) fit over epochs. Returns (A as p matrices n x n, noise cov).
pub fn fit_var(d: &LabelData, p: usize) -> (Vec<Mat>, Mat) {
    let n = d.n_labels;
    let nt = d.n_times;
    let np = n * p;
    // normalize each label (z-score over all epochs) for conditioning
    let mut mean = vec![0.0; n];
    let mut sd = vec![0.0; n];
    for l in 0..n {
        let mut s = 0.0;
        let mut s2 = 0.0;
        let mut c = 0.0;
        for e in &d.epochs {
            for t in 0..nt {
                let v = e[l * nt + t] as f64;
                s += v;
                s2 += v * v;
                c += 1.0;
            }
        }
        mean[l] = s / c;
        sd[l] = (s2 / c - mean[l] * mean[l]).max(1e-300).sqrt();
    }
    let x = |e: &[f32], l: usize, t: usize| (e[l * nt + t] as f64 - mean[l]) / sd[l];
    // normal equations: R (np x np) = sum z z^T, Q (n x np) = sum y z^T
    let parts: Vec<(Mat, Mat, Mat, f64)> = d
        .epochs
        .par_iter()
        .map(|e| {
            let mut r = Mat::zeros(np, np);
            let mut q = Mat::zeros(n, np);
            let mut yy = Mat::zeros(n, n);
            let mut z = vec![0.0; np];
            let mut y = vec![0.0; n];
            let mut cnt = 0.0;
            for t in p..nt {
                for k in 0..p {
                    for l in 0..n {
                        z[k * n + l] = x(e, l, t - 1 - k);
                    }
                }
                for l in 0..n {
                    y[l] = x(e, l, t);
                }
                for a in 0..np {
                    let za = z[a];
                    let row = &mut r.data[a * np..(a + 1) * np];
                    for b in 0..np {
                        row[b] += za * z[b];
                    }
                }
                for a in 0..n {
                    for b in 0..np {
                        q.data[a * np + b] += y[a] * z[b];
                    }
                    for b in 0..n {
                        yy.data[a * n + b] += y[a] * y[b];
                    }
                }
                cnt += 1.0;
            }
            (r, q, yy, cnt)
        })
        .collect();
    let mut r = Mat::zeros(np, np);
    let mut q = Mat::zeros(n, np);
    let mut yy = Mat::zeros(n, n);
    let mut cnt = 0.0;
    for (a, b, c, k) in parts {
        r.data.iter_mut().zip(a.data.iter()).for_each(|(x, y)| *x += y);
        q.data.iter_mut().zip(b.data.iter()).for_each(|(x, y)| *x += y);
        yy.data.iter_mut().zip(c.data.iter()).for_each(|(x, y)| *x += y);
        cnt += k;
    }
    // ridge for stability
    let tr = r.trace() / np as f64;
    for i in 0..np {
        r.data[i * np + i] += 1e-6 * tr;
    }
    let rinv = crate::linalg::pinv_sym(&r, 1e-12);
    let a = q.matmul(&rinv); // n x np
    // residual covariance: (YY - A Q^T)/cnt
    let aq = a.matmul_t(&q);
    let mut sigma = Mat::zeros(n, n);
    for i in 0..n * n {
        sigma.data[i] = (yy.data[i] - aq.data[i]) / cnt;
    }
    let mats = (0..p)
        .map(|k| {
            let mut m = Mat::zeros(n, n);
            for i in 0..n {
                for j in 0..n {
                    m.data[i * n + j] = a.data[i * np + k * n + j];
                }
            }
            m
        })
        .collect();
    (mats, sigma)
}

/// Complex n x n inverse via Gauss-Jordan.
fn cinv(a: &[Complex64], n: usize) -> Vec<Complex64> {
    let mut m = a.to_vec();
    let mut inv = vec![Complex64::new(0.0, 0.0); n * n];
    for i in 0..n {
        inv[i * n + i] = Complex64::new(1.0, 0.0);
    }
    for c in 0..n {
        let piv = (c..n).max_by(|&x, &y| m[x * n + c].norm().partial_cmp(&m[y * n + c].norm()).unwrap()).unwrap();
        if piv != c {
            for k in 0..n {
                m.swap(c * n + k, piv * n + k);
                inv.swap(c * n + k, piv * n + k);
            }
        }
        let d = m[c * n + c];
        for k in 0..n {
            m[c * n + k] /= d;
            inv[c * n + k] /= d;
        }
        for r in 0..n {
            if r != c {
                let f = m[r * n + c];
                if f.norm() == 0.0 {
                    continue;
                }
                for k in 0..n {
                    let a = m[c * n + k];
                    let b = inv[c * n + k];
                    m[r * n + k] -= f * a;
                    inv[r * n + k] -= f * b;
                }
            }
        }
    }
    inv
}

/// PDC (Baccalá & Sameshima) or DTF (Kamiński) averaged over [fmin, fmax].
/// Output m[i][j] = flow j -> i.
pub fn pdc_dtf(d: &LabelData, p: usize, fmin: f64, fmax: f64, dtf: bool) -> ConnMatrix {
    let n = d.n_labels;
    let (a, _) = fit_var(d, p);
    let nfreq = 32;
    let freqs: Vec<f64> = (0..nfreq).map(|k| fmin + (fmax - fmin) * k as f64 / (nfreq - 1).max(1) as f64).collect();
    let mats: Vec<Vec<f64>> = freqs
        .par_iter()
        .map(|&f| {
            // A(f) = I - sum_k A_k e^{-i 2 pi f k / fs}
            let mut af = vec![Complex64::new(0.0, 0.0); n * n];
            for i in 0..n {
                af[i * n + i] = Complex64::new(1.0, 0.0);
            }
            for (k, ak) in a.iter().enumerate() {
                let w = -2.0 * std::f64::consts::PI * f * (k + 1) as f64 / d.sfreq;
                let e = Complex64::new(w.cos(), w.sin());
                for i in 0..n * n {
                    af[i] -= e * ak.data[i];
                }
            }
            let mut out = vec![0.0; n * n];
            if dtf {
                let h = cinv(&af, n);
                for i in 0..n {
                    let den: f64 = (0..n).map(|j| h[i * n + j].norm_sqr()).sum::<f64>().sqrt();
                    for j in 0..n {
                        out[i * n + j] = h[i * n + j].norm() / den.max(1e-300);
                    }
                }
            } else {
                for j in 0..n {
                    let den: f64 = (0..n).map(|i| af[i * n + j].norm_sqr()).sum::<f64>().sqrt();
                    for i in 0..n {
                        out[i * n + j] = af[i * n + j].norm() / den.max(1e-300);
                    }
                }
            }
            out
        })
        .collect();
    let mut out = vec![0.0; n * n];
    for m in &mats {
        for i in 0..n * n {
            out[i] += m[i] / mats.len() as f64;
        }
    }
    for i in 0..n {
        out[i * n + i] = 0.0;
    }
    ConnMatrix { n, data: out, directed: true }
}

/// Conditional (multivariate) time-domain Granger causality j -> i:
/// ln(var(e_i | without j) / var(e_i | full)). Uses the full VAR and the
/// reduced VARs (one per excluded source).
pub fn granger(d: &LabelData, p: usize) -> ConnMatrix {
    let n = d.n_labels;
    let (_, full) = fit_var(d, p);
    let rows: Vec<Vec<f64>> = (0..n)
        .into_par_iter()
        .map(|j| {
            // drop label j
            let keep: Vec<usize> = (0..n).filter(|&l| l != j).collect();
            let reduced: Vec<Vec<f32>> = d
                .epochs
                .iter()
                .map(|e| {
                    let mut o = Vec::with_capacity(keep.len() * d.n_times);
                    for &l in &keep {
                        o.extend_from_slice(&e[l * d.n_times..(l + 1) * d.n_times]);
                    }
                    o
                })
                .collect();
            let rd = LabelData { epochs: reduced.iter().map(|v| v.as_slice()).collect(), n_labels: keep.len(), n_times: d.n_times, sfreq: d.sfreq };
            let (_, sig_r) = fit_var(&rd, p);
            let mut col = vec![0.0; n];
            for (ri, &i) in keep.iter().enumerate() {
                let vr = sig_r.at(ri, ri);
                let vf = full.at(i, i);
                col[i] = (vr / vf).ln().max(0.0);
            }
            col
        })
        .collect();
    let mut out = vec![0.0; n * n];
    for j in 0..n {
        for i in 0..n {
            out[i * n + j] = rows[j][i];
        }
    }
    ConnMatrix { n, data: out, directed: true }
}

// ------------------------------------------------------- sliding window
/// Sliding-window connectivity on a continuous label signal; returns one matrix per window.
pub fn sliding(data: &[f32], n: usize, nt: usize, sfreq: f64, method: ConnMethod, fmin: f64, fmax: f64, win_s: f64, step_s: f64) -> Vec<(f64, ConnMatrix)> {
    let w = (win_s * sfreq) as usize;
    let st = ((step_s * sfreq) as usize).max(1);
    let an = if matches!(method, ConnMethod::Aec | ConnMethod::AecOrth) { Some(analytic(data, n, nt, sfreq, fmin, fmax)) } else { None };
    let mut out = vec![];
    let mut s = 0;
    while s + w <= nt {
        let m = match (&an, method) {
            (Some(an), _) => {
                let sub: Vec<Vec<Complex64>> = an.iter().map(|z| z[s..s + w].to_vec()).collect();
                aec(&sub, method == ConnMethod::AecOrth, (sfreq / (4.0 * fmax)).floor().max(1.0) as usize)
            }
            _ => {
                // split window into 1 s (or w/4) sub-segments for spectral estimates
                let seg = (sfreq as usize).min(w / 4).max(16);
                let win: Vec<f32> = (0..n).flat_map(|l| data[l * nt + s..l * nt + s + w].iter().cloned()).collect();
                let segs = segment(&win, n, w, seg);
                let ld = LabelData { epochs: segs.iter().map(|v| v.as_slice()).collect(), n_labels: n, n_times: seg, sfreq };
                spectral(&ld, method, fmin, fmax)
            }
        };
        out.push(((s as f64 + w as f64 / 2.0) / sfreq, m));
        s += st;
    }
    out
}

// --------------------------------------------------------- graph metrics
#[derive(Clone, Debug, Serialize)]
pub struct GraphMetrics {
    pub strength: Vec<f64>,
    pub clustering: Vec<f64>,
    pub betweenness: Vec<f64>,
    pub local_efficiency: Vec<f64>,
    pub global_efficiency: f64,
    pub char_path_length: f64,
    pub modularity: f64,
    pub communities: Vec<usize>,
    pub density: f64,
    pub threshold: f64,
}

/// Keep the strongest `density` fraction of edges (proportional threshold),
/// symmetrized, weights normalized to max 1.
pub fn threshold_proportional(m: &ConnMatrix, density: f64) -> (Vec<f64>, f64) {
    let n = m.n;
    let mut w = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            if i != j {
                w[i * n + j] = 0.5 * (m.data[i * n + j].abs() + m.data[j * n + i].abs());
            }
        }
    }
    let mut vals: Vec<f64> = (0..n).flat_map(|i| (i + 1..n).map(move |j| (i, j))).map(|(i, j)| w[i * n + j]).collect();
    vals.sort_by(|a, b| b.partial_cmp(a).unwrap());
    let k = ((vals.len() as f64 * density).round() as usize).clamp(1, vals.len().max(1));
    let thr = vals.get(k - 1).cloned().unwrap_or(0.0);
    let mx = vals.first().cloned().unwrap_or(1.0).max(1e-300);
    for v in w.iter_mut() {
        *v = if *v >= thr && *v > 0.0 { *v / mx } else { 0.0 };
    }
    (w, thr)
}

fn dijkstra_all(w: &[f64], n: usize) -> (Vec<Vec<f64>>, Vec<f64>) {
    // distances = 1/w ; Brandes betweenness accumulated in the same pass
    let rows: Vec<(Vec<f64>, Vec<f64>)> = (0..n)
        .into_par_iter()
        .map(|s| {
            let mut dist = vec![f64::INFINITY; n];
            let mut sigma = vec![0.0; n];
            let mut pred: Vec<Vec<usize>> = vec![vec![]; n];
            let mut done = vec![false; n];
            let mut order = vec![];
            dist[s] = 0.0;
            sigma[s] = 1.0;
            for _ in 0..n {
                let mut u = usize::MAX;
                let mut best = f64::INFINITY;
                for v in 0..n {
                    if !done[v] && dist[v] < best {
                        best = dist[v];
                        u = v;
                    }
                }
                if u == usize::MAX {
                    break;
                }
                done[u] = true;
                order.push(u);
                for v in 0..n {
                    let wt = w[u * n + v];
                    if wt <= 0.0 || done[v] {
                        continue;
                    }
                    let nd = dist[u] + 1.0 / wt;
                    if nd < dist[v] - 1e-12 {
                        dist[v] = nd;
                        sigma[v] = sigma[u];
                        pred[v] = vec![u];
                    } else if (nd - dist[v]).abs() <= 1e-12 {
                        sigma[v] += sigma[u];
                        pred[v].push(u);
                    }
                }
            }
            let mut delta = vec![0.0; n];
            let mut bc = vec![0.0; n];
            for &v in order.iter().rev() {
                for &u in &pred[v] {
                    delta[u] += sigma[u] / sigma[v] * (1.0 + delta[v]);
                }
                if v != s {
                    bc[v] += delta[v];
                }
            }
            (dist, bc)
        })
        .collect();
    let mut bc = vec![0.0; n];
    let mut dists = vec![];
    for (d, b) in rows {
        for i in 0..n {
            bc[i] += b[i] / 2.0;
        }
        dists.push(d);
    }
    let norm = if n > 2 { ((n - 1) * (n - 2)) as f64 / 2.0 } else { 1.0 };
    (dists, bc.iter().map(|b| b / norm).collect())
}

fn global_eff_sub(w: &[f64], n: usize, nodes: &[usize]) -> f64 {
    let k = nodes.len();
    if k < 2 {
        return 0.0;
    }
    let mut sub = vec![0.0; k * k];
    for (a, &i) in nodes.iter().enumerate() {
        for (b, &j) in nodes.iter().enumerate() {
            sub[a * k + b] = w[i * n + j];
        }
    }
    let (d, _) = dijkstra_all(&sub, k);
    let mut s = 0.0;
    for i in 0..k {
        for j in 0..k {
            if i != j && d[i][j].is_finite() {
                s += 1.0 / d[i][j];
            }
        }
    }
    s / (k * (k - 1)) as f64
}

/// Louvain modularity (single level repeated until no gain, then aggregated).
pub fn louvain(w: &[f64], n: usize) -> (Vec<usize>, f64) {
    let m2: f64 = w.iter().sum();
    if m2 <= 0.0 {
        return ((0..n).collect(), 0.0);
    }
    let mut comm: Vec<usize> = (0..n).collect();
    // current graph
    let mut g = w.to_vec();
    let mut gn = n;
    let mut node_of: Vec<usize> = (0..n).collect(); // original node -> current super node
    loop {
        let k: Vec<f64> = (0..gn).map(|i| g[i * gn..(i + 1) * gn].iter().sum()).collect();
        let mut c: Vec<usize> = (0..gn).collect();
        let mut tot = k.clone();
        let mut improved = false;
        for _ in 0..50 {
            let mut moved = false;
            for i in 0..gn {
                let ci = c[i];
                let mut kin: std::collections::HashMap<usize, f64> = std::collections::HashMap::new();
                for j in 0..gn {
                    let wij = g[i * gn + j];
                    if wij > 0.0 && j != i {
                        *kin.entry(c[j]).or_insert(0.0) += wij;
                    }
                }
                tot[ci] -= k[i];
                let base = kin.get(&ci).cloned().unwrap_or(0.0) - tot[ci] * k[i] / m2;
                let mut best = (ci, base);
                for (&cc, &kv) in &kin {
                    let gain = kv - tot[cc] * k[i] / m2;
                    if gain > best.1 + 1e-12 {
                        best = (cc, gain);
                    }
                }
                tot[best.0] += k[i];
                if best.0 != ci {
                    c[i] = best.0;
                    moved = true;
                    improved = true;
                }
            }
            if !moved {
                break;
            }
        }
        if !improved {
            break;
        }
        // relabel communities
        let mut map = std::collections::HashMap::new();
        for x in c.iter_mut() {
            let l = map.len();
            *x = *map.entry(*x).or_insert(l);
        }
        let nc = map.len();
        for v in node_of.iter_mut() {
            *v = c[*v];
        }
        if nc == gn {
            break;
        }
        let mut ng = vec![0.0; nc * nc];
        for i in 0..gn {
            for j in 0..gn {
                ng[c[i] * nc + c[j]] += g[i * gn + j];
            }
        }
        g = ng;
        gn = nc;
    }
    comm.copy_from_slice(&node_of);
    // modularity
    let k: Vec<f64> = (0..n).map(|i| w[i * n..(i + 1) * n].iter().sum()).collect();
    let mut q = 0.0;
    for i in 0..n {
        for j in 0..n {
            if comm[i] == comm[j] {
                q += w[i * n + j] - k[i] * k[j] / m2;
            }
        }
    }
    (comm, q / m2)
}

pub fn graph_metrics(m: &ConnMatrix, density: f64) -> GraphMetrics {
    let n = m.n;
    let (w, thr) = threshold_proportional(m, density);
    let strength: Vec<f64> = (0..n).map(|i| w[i * n..(i + 1) * n].iter().sum()).collect();
    // Onnela weighted clustering
    let wc: Vec<f64> = w.iter().map(|v| v.cbrt()).collect();
    let clustering: Vec<f64> = (0..n)
        .into_par_iter()
        .map(|i| {
            let nb: Vec<usize> = (0..n).filter(|&j| w[i * n + j] > 0.0).collect();
            let k = nb.len();
            if k < 2 {
                return 0.0;
            }
            let mut s = 0.0;
            for a in 0..k {
                for b in 0..k {
                    if a != b {
                        s += wc[i * n + nb[a]] * wc[nb[a] * n + nb[b]] * wc[nb[b] * n + i];
                    }
                }
            }
            s / (k * (k - 1)) as f64
        })
        .collect();
    let (d, betweenness) = dijkstra_all(&w, n);
    let mut ge = 0.0;
    let mut cpl = 0.0;
    let mut cnt = 0.0;
    for i in 0..n {
        for j in 0..n {
            if i != j && d[i][j].is_finite() {
                ge += 1.0 / d[i][j];
                cpl += d[i][j];
                cnt += 1.0;
            }
        }
    }
    let global_efficiency = ge / (n * (n - 1)).max(1) as f64;
    let char_path_length = if cnt > 0.0 { cpl / cnt } else { 0.0 };
    let local_efficiency: Vec<f64> = (0..n)
        .into_par_iter()
        .map(|i| {
            let nb: Vec<usize> = (0..n).filter(|&j| w[i * n + j] > 0.0).collect();
            if n > 200 {
                0.0
            } else {
                global_eff_sub(&w, n, &nb)
            }
        })
        .collect();
    let (communities, modularity) = louvain(&w, n);
    GraphMetrics { strength, clustering, betweenness, local_efficiency, global_efficiency, char_path_length, modularity, communities, density, threshold: thr }
}

// ------------------------------------------------- label time courses
/// Build a label-extraction matrix (n_labels x n_src) for fixed-orientation
/// sources: "mean" or "mean_flip" (MNE label sign flip from the dominant normal).
pub fn label_operator(src_parcel: &[u32], n_labels: usize, normals: &[[f64; 3]], flip: bool) -> Mat {
    let ns = src_parcel.len();
    let mut op = Mat::zeros(n_labels, ns);
    let mut members: Vec<Vec<usize>> = vec![vec![]; n_labels];
    for (i, &p) in src_parcel.iter().enumerate() {
        if (p as usize) < n_labels {
            members[p as usize].push(i);
        }
    }
    for (l, m) in members.iter().enumerate() {
        if m.is_empty() {
            continue;
        }
        let mut sign = vec![1.0; m.len()];
        if flip {
            // dominant direction = first right singular vector of the normals
            let mut c = Mat::zeros(3, 3);
            for &i in m {
                for a in 0..3 {
                    for b in 0..3 {
                        c.data[a * 3 + b] += normals[i][a] * normals[i][b];
                    }
                }
            }
            let (_, v) = eigh(&c);
            let dir = [v.at(0, 2), v.at(1, 2), v.at(2, 2)];
            let mut s: Vec<f64> = m.iter().map(|&i| { let d = normals[i][0] * dir[0] + normals[i][1] * dir[1] + normals[i][2] * dir[2]; if d < 0.0 { -1.0 } else { 1.0 } }).collect();
            // MNE: flip so that the majority is positive
            let tot: f64 = s.iter().sum();
            if tot < 0.0 {
                s.iter_mut().for_each(|x| *x = -*x);
            }
            sign = s;
        }
        for (k, &i) in m.iter().enumerate() {
            op.data[l * ns + i] = sign[k] / m.len() as f64;
        }
    }
    op
}
