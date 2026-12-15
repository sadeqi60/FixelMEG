//! Time-frequency analysis with complex Morlet wavelets (MNE
//! `tfr_array_morlet`: zero-mean wavelets normalised to unit energy, FFT
//! convolution, "same" output): single-trial power, average power and
//! inter-trial coherence.

use crate::signal::next_fast_len;
use rayon::prelude::*;
use rustfft::num_complex::Complex64;
use rustfft::FftPlanner;
use std::f64::consts::PI;

/// MNE `morlet(sfreq, freqs, n_cycles, zero_mean)`.
pub fn morlet(sfreq: f64, freqs: &[f64], n_cycles: &[f64], zero_mean: bool) -> Vec<Vec<Complex64>> {
    freqs
        .iter()
        .enumerate()
        .map(|(k, &f)| {
            let nc = if n_cycles.len() == 1 { n_cycles[0] } else { n_cycles[k] };
            let sigma_t = nc / (2.0 * PI * f);
            // t = arange(0, 5 sigma_t, 1/sfreq), mirrored
            let step = 1.0 / sfreq;
            let n = ((5.0 * sigma_t) / step).ceil() as usize;
            let half: Vec<f64> = (0..n).map(|i| i as f64 * step).collect();
            let mut t: Vec<f64> = half.iter().rev().map(|v| -v).collect();
            t.extend_from_slice(&half[1..]);
            let off = if zero_mean { (-2.0 * (PI * f * sigma_t).powi(2)).exp() } else { 0.0 };
            let mut w: Vec<Complex64> = t
                .iter()
                .map(|&tt| {
                    let osc = Complex64::new((2.0 * PI * f * tt).cos() - off, (2.0 * PI * f * tt).sin());
                    osc * (-(tt * tt) / (2.0 * sigma_t * sigma_t)).exp()
                })
                .collect();
            let nrm = w.iter().map(|c| c.norm_sqr()).sum::<f64>().sqrt();
            let s = 1.0 / (0.5f64.sqrt() * nrm);
            w.iter_mut().for_each(|c| *c *= s);
            w
        })
        .collect()
}

pub struct Tfr {
    pub freqs: Vec<f64>,
    /// n_chan x n_freq x n_times (row major), average single-trial power
    pub power: Vec<f64>,
    /// same shape, inter-trial coherence (empty if not requested)
    pub itc: Vec<f64>,
    pub n_chan: usize,
    pub n_times: usize,
}

/// Morlet TFR of epochs `data[e][c * n_times + t]` (f32): average power and ITC
/// per channel (MNE output "avg_power_itc").
pub fn tfr_morlet(epochs: &[&[f32]], n_chan: usize, n_times: usize, sfreq: f64, freqs: &[f64], n_cycles: &[f64], zero_mean: bool, with_itc: bool) -> Result<Tfr, String> {
    let ws = morlet(sfreq, freqs, n_cycles, zero_mean);
    let max_size = ws.iter().map(|w| w.len()).max().unwrap_or(1);
    if max_size > n_times {
        return Err(format!("the longest wavelet ({max_size} samples) is longer than the epochs ({n_times} samples): use fewer cycles or higher frequencies"));
    }
    let nfft = next_fast_len(n_times + max_size - 1);
    let mut planner = FftPlanner::<f64>::new();
    let fwd = planner.plan_fft_forward(nfft);
    let inv = planner.plan_fft_inverse(nfft);
    let fws: Vec<Vec<Complex64>> = ws
        .iter()
        .map(|w| {
            let mut b = vec![Complex64::new(0.0, 0.0); nfft];
            b[..w.len()].copy_from_slice(w);
            fwd.process(&mut b);
            b
        })
        .collect();
    let nf = freqs.len();
    let ne = epochs.len().max(1) as f64;
    let per_chan: Vec<(Vec<f64>, Vec<f64>)> = (0..n_chan)
        .into_par_iter()
        .map(|c| {
            let mut pw = vec![0.0; nf * n_times];
            let mut plf = vec![Complex64::new(0.0, 0.0); nf * n_times];
            let mut bx = vec![Complex64::new(0.0, 0.0); nfft];
            let mut buf = vec![Complex64::new(0.0, 0.0); nfft];
            for ep in epochs {
                for v in bx.iter_mut() {
                    *v = Complex64::new(0.0, 0.0);
                }
                for t in 0..n_times {
                    bx[t].re = ep[c * n_times + t] as f64;
                }
                fwd.process(&mut bx);
                for (fi, fw) in fws.iter().enumerate() {
                    for k in 0..nfft {
                        buf[k] = bx[k] * fw[k];
                    }
                    inv.process(&mut buf);
                    // "same": centre n_times of the first n_times + size - 1 samples
                    let start = (ws[fi].len() - 1) / 2;
                    for t in 0..n_times {
                        let z = buf[start + t] / nfft as f64;
                        let a = z.norm();
                        pw[fi * n_times + t] += a * a;
                        if with_itc && a > 0.0 {
                            plf[fi * n_times + t] += z / a;
                        }
                    }
                }
            }
            pw.iter_mut().for_each(|v| *v /= ne);
            let itc = if with_itc { plf.iter().map(|z| z.norm() / ne).collect() } else { vec![] };
            (pw, itc)
        })
        .collect();
    let mut power = Vec::with_capacity(n_chan * nf * n_times);
    let mut itc = vec![];
    for (p, i) in per_chan {
        power.extend(p);
        itc.extend(i);
    }
    Ok(Tfr { freqs: freqs.to_vec(), power, itc, n_chan, n_times })
}

/// Real part of the Morlet cross-spectral density per frequency (MNE
/// `csd_array_morlet` with `zero_mean=False` wavelets): the epochs are cropped to
/// [tmin, tmax] plus half the longest wavelet, transformed, cropped again to
/// [tmin, tmax] and C_ij = mean over epochs and samples of X_i conj(X_j) / sfreq.
/// `epochs[e][c * n_times + t]`, the first sample at time `t0`.
pub fn csd_morlet_real(epochs: &[&[f32]], n_chan: usize, n_times: usize, sfreq: f64, t0: f64, tmin: f64, tmax: f64, freqs: &[f64], n_cycles: &[f64]) -> Result<Vec<crate::linalg::Mat>, String> {
    let ws = morlet(sfreq, freqs, n_cycles, false);
    let times: Vec<f64> = (0..n_times).map(|i| t0 + i as f64 / sfreq).collect();
    let ss = |v: f64| times.iter().position(|&t| t >= v).unwrap_or(n_times); // np.searchsorted (left)
    let fmin_i = (0..freqs.len()).min_by(|&a, &b| freqs[a].partial_cmp(&freqs[b]).unwrap()).ok_or("no frequencies")?;
    let wl = ws[fmin_i].len() / 2;
    let a = ss(tmin).saturating_sub(wl);
    let b = (ss(tmax) + wl).min(n_times);
    let tt = &times[a..b];
    let ssl = |v: f64| tt.iter().position(|&t| t >= v).unwrap_or(tt.len());
    let (c0, c1) = (ssl(tmin - 1e-10), ssl(tmax + 1e-10));
    let n = b - a;
    let m = c1.saturating_sub(c0);
    if m == 0 {
        return Err("empty CSD window".into());
    }
    let max_size = ws.iter().map(|w| w.len()).max().unwrap();
    let nfft = next_fast_len(n + max_size - 1);
    let mut planner = FftPlanner::<f64>::new();
    let fwd = planner.plan_fft_forward(nfft);
    let inv = planner.plan_fft_inverse(nfft);
    let ne = epochs.len();
    let mut out = vec![];
    for w in &ws {
        let mut fw = vec![Complex64::new(0.0, 0.0); nfft];
        fw[..w.len()].copy_from_slice(w);
        fwd.process(&mut fw);
        let start = (w.len() - 1) / 2;
        // rows: channel; columns: (epoch, sample) re and im stacked
        let rows: Vec<Vec<f64>> = (0..n_chan)
            .into_par_iter()
            .map(|c| {
                let mut r = Vec::with_capacity(2 * ne * m);
                let mut buf = vec![Complex64::new(0.0, 0.0); nfft];
                for ep in epochs {
                    buf.iter_mut().for_each(|v| *v = Complex64::new(0.0, 0.0));
                    for t in 0..n {
                        buf[t].re = ep[c * n_times + a + t] as f64;
                    }
                    fwd.process(&mut buf);
                    for k in 0..nfft {
                        buf[k] *= fw[k];
                    }
                    inv.process(&mut buf);
                    for t in c0..c1 {
                        let z = buf[start + t] / nfft as f64;
                        r.push(z.re);
                        r.push(z.im);
                    }
                }
                r
            })
            .collect();
        let cols = 2 * ne * m;
        let mut am = crate::linalg::Mat::zeros(n_chan, cols);
        for (c, r) in rows.iter().enumerate() {
            am.row_mut(c).copy_from_slice(r);
        }
        let mut g = am.gram_rows();
        let s = 1.0 / ((ne * m) as f64 * sfreq);
        g.data.iter_mut().for_each(|v| *v *= s);
        out.push(g);
    }
    Ok(out)
}
