//! fMRI numerics: Butterworth filtering (scipy `butter` + `sosfiltfilt`),
//! nilearn `signal.clean` (detrend, filter, confound regression, z-scoring),
//! high-variance (tCompCor) confounds, the SPM canonical HRF and nilearn's
//! first-level design matrix, OLS / AR(1) GLM with t and z contrasts,
//! Gaussian smoothing, rigid motion correction and functional connectivity.
//! Arrays of signals are time-major: `x[t * n + j]` for T samples of n series.

use crate::linalg::{dot, Mat};
use rayon::prelude::*;
use rustfft::num_complex::Complex64 as C;
use std::f64::consts::PI;

// ------------------------------------------------------------ Butterworth

/// Second-order sections [b0 b1 b2 a0 a1 a2] of a digital Butterworth filter
/// (scipy `butter(order, Wn, btype, output="sos", fs=fs)`). `low`/`high` are
/// the pass-band edges in Hz: high-pass only (low None), low-pass only (high
/// None) or band-pass.
pub fn butter_sos(order: usize, high_pass: Option<f64>, low_pass: Option<f64>, fs: f64) -> Vec<[f64; 6]> {
    let n = order;
    // analog prototype poles
    let proto: Vec<C> = (0..n).map(|i| { let m = -(n as f64) + 1.0 + 2.0 * i as f64; -C::from_polar(1.0, PI * m / (2.0 * n as f64)) }).collect();
    let warp = |f: f64| 4.0 * (PI * (2.0 * f / fs) / 2.0).tan();
    let (zs, ps, mut k): (Vec<C>, Vec<C>, f64) = match (high_pass, low_pass) {
        (Some(hp), Some(lp)) => {
            let (w0, w1) = (warp(hp), warp(lp));
            let bw = w1 - w0;
            let wo = (w0 * w1).sqrt();
            let mut p = vec![];
            for &q in &proto {
                let pl = q * (bw / 2.0);
                let s = (pl * pl - C::new(wo * wo, 0.0)).sqrt();
                p.push(pl + s);
                p.push(pl - s);
            }
            (vec![C::new(0.0, 0.0); n], p, bw.powi(n as i32))
        }
        (Some(hp), None) => {
            let wo = warp(hp);
            let p: Vec<C> = proto.iter().map(|&q| C::new(wo, 0.0) / q).collect();
            let pr: C = proto.iter().fold(C::new(1.0, 0.0), |a, &q| a * (-q));
            (vec![C::new(0.0, 0.0); n], p, 1.0 / pr.re)
        }
        (None, Some(lp)) => {
            let wo = warp(lp);
            (vec![], proto.iter().map(|&q| q * wo).collect(), wo.powi(n as i32))
        }
        (None, None) => return vec![],
    };
    // bilinear transform, fs = 2 -> fs2 = 4
    let f2 = C::new(4.0, 0.0);
    let mut zd: Vec<C> = zs.iter().map(|&z| (f2 + z) / (f2 - z)).collect();
    let pd: Vec<C> = ps.iter().map(|&p| (f2 + p) / (f2 - p)).collect();
    let num = zs.iter().fold(C::new(1.0, 0.0), |a, &z| a * (f2 - z));
    let den = ps.iter().fold(C::new(1.0, 0.0), |a, &p| a * (f2 - p));
    k *= (num / den).re;
    while zd.len() < pd.len() {
        zd.push(C::new(-1.0, 0.0));
    }
    // pair poles: conjugate pairs, then the real pole (odd orders)
    let mut cplx: Vec<C> = pd.iter().cloned().filter(|p| p.im > 1e-9).collect();
    cplx.sort_by(|a, b| a.norm().partial_cmp(&b.norm()).unwrap());
    let reals: Vec<f64> = pd.iter().filter(|p| p.im.abs() <= 1e-9).map(|p| p.re).collect();
    let mut zr: Vec<f64> = zd.iter().map(|z| z.re).collect();
    let mut sos = vec![];
    // pair real poles two by two when there are several (band-pass of odd order)
    let mut rp = reals.clone();
    let mut take_z = |m: usize| -> Vec<f64> { let v: Vec<f64> = zr.drain(..m.min(zr.len())).collect(); v };
    for p in &cplx {
        let z = take_z(2);
        let b = poly(&z);
        sos.push([b[0], b[1], b[2], 1.0, -2.0 * p.re, p.norm_sqr()]);
    }
    while rp.len() >= 2 {
        let (p1, p2) = (rp.remove(0), rp.remove(0));
        let z = take_z(2);
        let b = poly(&z);
        sos.push([b[0], b[1], b[2], 1.0, -(p1 + p2), p1 * p2]);
    }
    if let Some(p) = rp.pop() {
        let z = take_z(1);
        let b = poly(&z);
        sos.push([b[0], b[1], 0.0, 1.0, -p, 0.0]);
    }
    if let Some(s) = sos.first_mut() {
        s[0] *= k;
        s[1] *= k;
        s[2] *= k;
    }
    sos
}

/// Monic polynomial coefficients [1, -(z1+z2), z1 z2] (padded to 3).
fn poly(z: &[f64]) -> [f64; 3] {
    match z.len() {
        0 => [1.0, 0.0, 0.0],
        1 => [1.0, -z[0], 0.0],
        _ => [1.0, -(z[0] + z[1]), z[0] * z[1]],
    }
}

fn sosfilt_zi(sos: &[[f64; 6]]) -> Vec<[f64; 2]> {
    let mut scale = 1.0;
    sos.iter()
        .map(|s| {
            let (b0, b1, b2, a1, a2) = (s[0] / s[3], s[1] / s[3], s[2] / s[3], s[4] / s[3], s[5] / s[3]);
            // (I - companion(a)^T) zi = b[1:] - a[1:] b0
            let (m00, m01, m10, m11) = (1.0 + a1, -1.0, a2, 1.0);
            let (r0, r1) = (b1 - a1 * b0, b2 - a2 * b0);
            let det = m00 * m11 - m01 * m10;
            let zi = [(r0 * m11 - m01 * r1) / det, (m00 * r1 - m10 * r0) / det];
            let out = [zi[0] * scale, zi[1] * scale];
            scale *= (s[0] + s[1] + s[2]) / (s[3] + s[4] + s[5]);
            out
        })
        .collect()
}

fn sosfilt_inplace(sos: &[[f64; 6]], x: &mut [f64], zi: &[[f64; 2]], x0: f64) {
    for (s, z) in sos.iter().zip(zi) {
        let (b0, b1, b2, a1, a2) = (s[0], s[1], s[2], s[4], s[5]);
        let (mut z0, mut z1) = (z[0] * x0, z[1] * x0);
        for v in x.iter_mut() {
            let xi = *v;
            let y = b0 * xi + z0;
            z0 = b1 * xi - a1 * y + z1;
            z1 = b2 * xi - a2 * y;
            *v = y;
        }
    }
}

/// scipy `sosfiltfilt(sos, x, padtype="odd")`.
pub fn sosfiltfilt(sos: &[[f64; 6]], x: &[f64]) -> Result<Vec<f64>, String> {
    if sos.is_empty() {
        return Ok(x.to_vec());
    }
    let first_order = sos.iter().filter(|s| s[2] == 0.0).count().min(sos.iter().filter(|s| s[5] == 0.0).count());
    let padlen = 3 * (2 * sos.len() + 1 - first_order);
    let n = x.len();
    if n <= padlen {
        return Err(format!("the signal must be longer than {padlen} samples for this filter"));
    }
    let mut e = Vec::with_capacity(n + 2 * padlen);
    for i in (1..=padlen).rev() {
        e.push(2.0 * x[0] - x[i]);
    }
    e.extend_from_slice(x);
    for i in 1..=padlen {
        e.push(2.0 * x[n - 1] - x[n - 1 - i]);
    }
    let zi = sosfilt_zi(sos);
    let x0 = e[0];
    sosfilt_inplace(sos, &mut e, &zi, x0);
    e.reverse();
    let y0 = e[0];
    sosfilt_inplace(sos, &mut e, &zi, y0);
    e.reverse();
    Ok(e[padlen..padlen + n].to_vec())
}

// ------------------------------------------------------------ nilearn signal

/// Linear detrend of each column (nilearn `_detrend`).
pub fn detrend(x: &mut [f64], t: usize, n: usize) {
    let tm = (t as f64 - 1.0) / 2.0;
    let mut reg: Vec<f64> = (0..t).map(|i| i as f64 - tm).collect();
    let nr = reg.iter().map(|v| v * v).sum::<f64>().sqrt();
    if nr > 0.0 {
        reg.iter_mut().for_each(|v| *v /= nr);
    }
    for j in 0..n {
        let m = (0..t).map(|i| x[i * n + j]).sum::<f64>() / t as f64;
        let mut c = 0.0;
        for i in 0..t {
            x[i * n + j] -= m;
            c += reg[i] * x[i * n + j];
        }
        if t > 1 {
            for i in 0..t {
                x[i * n + j] -= reg[i] * c;
            }
        }
    }
}

fn col_apply(x: &mut [f64], t: usize, n: usize, f: impl Fn(&mut Vec<f64>) -> Result<(), String> + Sync) -> Result<(), String> {
    let cols: Vec<Result<Vec<f64>, String>> = (0..n)
        .into_par_iter()
        .map(|j| {
            let mut c: Vec<f64> = (0..t).map(|i| x[i * n + j]).collect();
            f(&mut c)?;
            Ok(c)
        })
        .collect();
    for (j, c) in cols.into_iter().enumerate() {
        let c = c?;
        for i in 0..t {
            x[i * n + j] = c[i];
        }
    }
    Ok(())
}

fn zscore_sample(x: &mut [f64], t: usize, n: usize, center: bool) {
    for j in 0..n {
        let m = (0..t).map(|i| x[i * n + j]).sum::<f64>() / t as f64;
        if center {
            for i in 0..t {
                x[i * n + j] -= m;
            }
        }
        let mm = if center { 0.0 } else { m };
        let mut sd = ((0..t).map(|i| (x[i * n + j] - mm).powi(2)).sum::<f64>() / (t as f64 - 1.0)).sqrt();
        if sd < f64::EPSILON {
            sd = 1.0;
        }
        for i in 0..t {
            x[i * n + j] /= sd;
        }
    }
}

/// Orthonormal basis (columns) of the column space of `a` (t x m), by
/// modified Gram–Schmidt with column pivoting and nilearn's rank tolerance.
fn orth_basis(a: &[f64], t: usize, m: usize) -> Vec<Vec<f64>> {
    let mut cols: Vec<Vec<f64>> = (0..m).map(|j| (0..t).map(|i| a[i * m + j]).collect()).collect();
    let mut q: Vec<Vec<f64>> = vec![];
    let mut used = vec![false; m];
    let tol = f64::EPSILON * 100.0;
    for _ in 0..m {
        // pivot: largest remaining norm
        let (jb, nb) = (0..m).filter(|&j| !used[j]).map(|j| (j, dot(&cols[j], &cols[j]).sqrt())).fold((usize::MAX, -1.0), |b, c| if c.1 > b.1 { c } else { b });
        if jb == usize::MAX || nb <= tol {
            break;
        }
        used[jb] = true;
        let v: Vec<f64> = cols[jb].iter().map(|x| x / nb).collect();
        for j in 0..m {
            if !used[j] {
                let c = dot(&v, &cols[j]);
                for i in 0..t {
                    cols[j][i] -= c * v[i];
                }
            }
        }
        q.push(v);
    }
    q
}

pub struct CleanOptions {
    pub detrend: bool,
    pub standardize: bool,
    pub high_pass: Option<f64>,
    pub low_pass: Option<f64>,
    pub t_r: f64,
}

/// nilearn `signal.clean` (butterworth filter, zscore_sample, standardised confounds).
/// `x`: t x n signals (modified in place); `conf`: t x m confounds.
pub fn clean(x: &mut [f64], t: usize, n: usize, conf: Option<(&[f64], usize)>, o: &CleanOptions) -> Result<(), String> {
    let mut cf: Option<(Vec<f64>, usize)> = conf.filter(|c| c.1 > 0).map(|(c, m)| (c.to_vec(), m));
    if o.detrend {
        detrend(x, t, n);
        if let Some((c, m)) = cf.as_mut() {
            let m = *m;
            detrend(c, t, m);
        }
    }
    if o.high_pass.is_some() || o.low_pass.is_some() {
        let nyq = 0.5 / o.t_r;
        let eps = f32::EPSILON as f64;
        let hp = o.high_pass.map(|f| if f >= nyq { nyq - nyq * 10.0 * eps } else { f });
        let lp = o.low_pass.map(|f| if f >= nyq { nyq - nyq * 10.0 * eps } else { f });
        let sos = butter_sos(5, hp, lp, 1.0 / o.t_r);
        col_apply(x, t, n, |c| { *c = sosfiltfilt(&sos, c)?; Ok(()) })?;
        if let Some((c, m)) = cf.as_mut() {
            let m = *m;
            col_apply(c, t, m, |v| { *v = sosfiltfilt(&sos, v)?; Ok(()) })?;
        }
    }
    if let Some((mut c, m)) = cf {
        zscore_sample(&mut c, t, m, true);
        let q = orth_basis(&c, t, m);
        let qs = &q;
        col_apply(x, t, n, |col| {
            for v in qs {
                let a = dot(v, col);
                for i in 0..t {
                    col[i] -= a * v[i];
                }
            }
            Ok(())
        })?;
    }
    if o.standardize {
        zscore_sample(x, t, n, true);
    }
    Ok(())
}

/// numpy percentile with linear interpolation.
pub fn percentile(v: &[f64], q: f64) -> f64 {
    let mut s: Vec<f64> = v.iter().cloned().filter(|x| x.is_finite()).collect();
    if s.is_empty() {
        return f64::NAN;
    }
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let pos = q / 100.0 * (s.len() - 1) as f64;
    let i = pos.floor() as usize;
    let f = pos - i as f64;
    if i + 1 < s.len() { s[i] + f * (s[i + 1] - s[i]) } else { s[i] }
}

/// nilearn `high_variance_confounds`: left singular vectors of the series with
/// the highest variance (t x n_conf, time-major).
pub fn high_variance_confounds(x: &[f64], t: usize, n: usize, n_conf: usize, pct: f64, detrend_first: bool) -> Vec<f64> {
    let mut s = x.to_vec();
    if detrend_first {
        detrend(&mut s, t, n);
    }
    let var: Vec<f64> = (0..n).map(|j| (0..t).map(|i| s[i * n + j].powi(2)).sum::<f64>() / t as f64).collect();
    let thr = percentile(&var, 100.0 - pct);
    let keep: Vec<usize> = (0..n).filter(|&j| var[j] > thr).collect();
    let m = keep.len();
    if m == 0 {
        return vec![0.0; t * n_conf];
    }
    let mut a = Mat::zeros(t, m);
    for i in 0..t {
        for (c, &j) in keep.iter().enumerate() {
            a.data[i * m + c] = s[i * n + j];
        }
    }
    // U from the eigenvectors of A A^T (t x t)
    let g = a.gram_rows();
    let (vals, vecs) = crate::linalg::eigh(&g);
    let k = n_conf.min(t);
    let mut out = vec![0.0; t * k];
    for c in 0..k {
        let col = t - 1 - c;
        let _ = vals[col];
        for i in 0..t {
            out[i * k + c] = vecs.at(i, col);
        }
    }
    out
}

// ------------------------------------------------------------ HRF and design

fn ln_gamma(x: f64) -> f64 {
    crate::stats::ln_gamma(x)
}

fn gamma_pdf(x: f64, a: f64, loc: f64) -> f64 {
    let y = x - loc;
    if y <= 0.0 {
        if y == 0.0 && a == 1.0 { 1.0 } else { 0.0 }
    } else {
        ((a - 1.0) * y.ln() - y - ln_gamma(a)).exp()
    }
}

fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    if n == 1 {
        return vec![a];
    }
    let step = (b - a) / (n - 1) as f64;
    (0..n).map(|i| if i == n - 1 { b } else { a + i as f64 * step }).collect()
}

/// SPM canonical HRF on the oversampled grid (nilearn `spm_hrf`).
pub fn spm_hrf(t_r: f64, oversampling: usize) -> Vec<f64> {
    let dt = t_r / oversampling as f64;
    let n = (32.0 / dt).round() as usize;
    let ts = linspace(0.0, 32.0, n);
    let mut h: Vec<f64> = ts.iter().map(|&x| gamma_pdf(x, 6.0, dt) - 0.167 * gamma_pdf(x, 16.0, dt)).collect();
    let s: f64 = h.iter().sum();
    h.iter_mut().for_each(|v| *v /= s);
    h
}

/// One event-related regressor (nilearn `compute_regressor` with the "spm" HRF).
pub fn compute_regressor(onsets: &[f64], durations: &[f64], amps: &[f64], frame_times: &[f64], oversampling: usize) -> Vec<f64> {
    let nf = frame_times.len();
    let min_onset = -24.0;
    let (mini, maxi) = (frame_times.iter().cloned().fold(f64::INFINITY, f64::min), frame_times.iter().cloned().fold(f64::NEG_INFINITY, f64::max));
    let nhr = (nf as f64 - 1.0) / (maxi - mini) * (maxi * (1.0 + 1.0 / (nf as f64 - 1.0)) - mini - min_onset) * oversampling as f64 + 1.0;
    let fhr = linspace(mini + min_onset, maxi * (1.0 + 1.0 / (nf as f64 - 1.0)), nhr.round() as usize);
    let tmax = fhr.len();
    let ss = |v: f64| fhr.partition_point(|&x| x < v);
    let mut reg = vec![0.0; tmax];
    let mut on = vec![];
    for (o, a) in onsets.iter().zip(amps) {
        let t = ss(*o).min(tmax - 1);
        reg[t] += a;
        on.push(t);
    }
    for (i, ((o, d), a)) in onsets.iter().zip(durations).zip(amps).enumerate() {
        let mut t = ss(o + d).min(tmax - 1);
        if t < tmax - 1 && t == on[i] {
            t += 1;
        }
        reg[t] -= a;
    }
    for i in 1..tmax {
        reg[i] += reg[i - 1];
    }
    let tr = frame_times.windows(2).map(|w| w[1] - w[0]).fold(f64::INFINITY, f64::min);
    let h = spm_hrf(tr, oversampling);
    // causal convolution truncated to the regressor length
    let conv: Vec<f64> = (0..tmax)
        .into_par_iter()
        .map(|i| {
            let lo = i.saturating_sub(h.len() - 1);
            (lo..=i).map(|j| reg[j] * h[i - j]).sum()
        })
        .collect();
    // linear interpolation at the frame times
    frame_times
        .iter()
        .map(|&ft| {
            let k = fhr.partition_point(|&x| x < ft);
            if k == 0 {
                conv[0]
            } else if k >= tmax {
                conv[tmax - 1]
            } else {
                let (x0, x1) = (fhr[k - 1], fhr[k]);
                let w = (ft - x0) / (x1 - x0);
                conv[k - 1] * (1.0 - w) + conv[k] * w
            }
        })
        .collect()
}

/// nilearn `create_cosine_drift` (DCT-II basis up to the high-pass cut-off, plus constant).
pub fn cosine_drift(high_pass: f64, frame_times: &[f64]) -> Vec<Vec<f64>> {
    let n = frame_times.len();
    let dt = (frame_times[n - 1] - frame_times[0]) / (n as f64 - 1.0);
    let order = ((2.0 * n as f64 * high_pass * dt).floor() as usize).min(n - 1);
    let nrm = (2.0 / n as f64).sqrt();
    let mut cols: Vec<Vec<f64>> = (1..=order).map(|k| (0..n).map(|t| nrm * ((PI / n as f64) * (t as f64 + 0.5) * k as f64).cos()).collect()).collect();
    cols.push(vec![1.0; n]);
    cols
}

#[derive(Clone)]
pub struct Event {
    pub onset: f64,
    pub duration: f64,
    pub trial_type: String,
    pub modulation: f64,
}

/// nilearn `make_first_level_design_matrix(hrf_model="spm", drift_model="cosine")`:
/// conditions (sorted names), extra regressors, cosine drifts, constant.
/// Returns (column names, t x p row-major).
pub fn design_matrix(frame_times: &[f64], events: &[Event], add: &[(String, Vec<f64>)], high_pass: f64) -> (Vec<String>, Vec<f64>) {
    let mut names: Vec<String> = events.iter().map(|e| e.trial_type.clone()).collect();
    names.sort();
    names.dedup();
    let mut cols: Vec<Vec<f64>> = names
        .iter()
        .map(|c| {
            let ev: Vec<&Event> = events.iter().filter(|e| &e.trial_type == c).collect();
            compute_regressor(&ev.iter().map(|e| e.onset).collect::<Vec<_>>(), &ev.iter().map(|e| e.duration).collect::<Vec<_>>(), &ev.iter().map(|e| e.modulation).collect::<Vec<_>>(), frame_times, 50)
        })
        .collect();
    for (n, c) in add {
        names.push(n.clone());
        cols.push(c.clone());
    }
    let dr = cosine_drift(high_pass, frame_times);
    let nd = dr.len();
    for (k, c) in dr.into_iter().enumerate() {
        names.push(if k + 1 == nd { "constant".into() } else { format!("drift_{}", k + 1) });
        cols.push(c);
    }
    let t = frame_times.len();
    let p = cols.len();
    let mut x = vec![0.0; t * p];
    for (j, c) in cols.iter().enumerate() {
        for i in 0..t {
            x[i * p + j] = c[i];
        }
    }
    (names, x)
}

// ------------------------------------------------------------------- GLM

fn pinv(x: &Mat) -> (Mat, usize) {
    // via SVD of X (t x p, t >= p)
    let (u, s, vt) = crate::linalg::svd_thin(x, 1e-12);
    let r = s.len();
    // pinv = V diag(1/s) U^T  (p x t)
    let mut out = Mat::zeros(x.cols, x.rows);
    for k in 0..r {
        let iv = 1.0 / s[k];
        for i in 0..x.cols {
            let a = vt.at(k, i) * iv;
            if a == 0.0 {
                continue;
            }
            for j in 0..x.rows {
                out.data[i * x.rows + j] += a * u.at(j, k);
            }
        }
    }
    (out, r)
}

pub struct GlmFit {
    pub p: usize,
    pub n: usize,
    /// p x n
    pub beta: Vec<f64>,
    /// per voxel
    pub dispersion: Vec<f64>,
    /// AR(1) coefficient per voxel (0 for OLS)
    pub rho: Vec<f64>,
    /// normalized covariance of beta per distinct rho label (p x p) and voxel -> label
    pub covs: Vec<Mat>,
    pub label: Vec<usize>,
    pub df: f64,
}

/// nilearn `run_glm`: OLS, then (ar1) the per-voxel AR(1) coefficient of the
/// residuals truncated to 2 decimals and a pre-whitened refit per value.
/// `y`: t x n (time-major), `x`: t x p.
pub fn run_glm(y: &[f64], t: usize, n: usize, x: &[f64], p: usize, ar1: bool) -> GlmFit {
    let xm = Mat::from_vec(t, p, x.to_vec());
    let fit = |xw: &Mat, cols: &[usize], yw: &(dyn Fn(usize) -> Vec<f64> + Sync)| -> (Vec<Vec<f64>>, Vec<f64>, Mat, usize, Vec<Vec<f64>>) {
        let (pi, r) = pinv(xw);
        let res: Vec<(Vec<f64>, f64, Vec<f64>)> = cols
            .par_iter()
            .map(|&j| {
                let yy = yw(j);
                let b: Vec<f64> = (0..p).map(|i| dot(pi.row(i), &yy)).collect();
                let resid: Vec<f64> = (0..t).map(|k| yy[k] - dot(xw.row(k), &b)).collect();
                let ss = resid.iter().map(|v| v * v).sum::<f64>();
                (b, ss, resid)
            })
            .collect();
        let nc = pi.matmul(&pi.t());
        let mut bs = vec![];
        let mut ssr = vec![];
        let mut rs = vec![];
        for (b, s, rr) in res {
            bs.push(b);
            ssr.push(s);
            rs.push(rr);
        }
        (bs, ssr, nc, r, rs)
    };
    let all: Vec<usize> = (0..n).collect();
    let ycol = |j: usize| -> Vec<f64> { (0..t).map(|k| y[k * n + j]).collect() };
    let (b, ssr, nc, rank, resid) = fit(&xm, &all, &ycol);
    let df = (t - rank) as f64;
    let mut beta = vec![0.0; p * n];
    let mut disp = vec![0.0; n];
    for j in 0..n {
        for i in 0..p {
            beta[i * n + j] = b[j][i];
        }
        disp[j] = ssr[j] / df;
    }
    if !ar1 {
        return GlmFit { p, n, beta, dispersion: disp, rho: vec![0.0; n], covs: vec![nc], label: vec![0; n], df };
    }
    // Yule-Walker AR(1) on residuals (mean of the whole residual array removed)
    let gm = resid.iter().map(|r| r.iter().sum::<f64>()).sum::<f64>() / (n * t) as f64;
    let rho: Vec<f64> = resid
        .iter()
        .map(|r| {
            let yv: Vec<f64> = r.iter().map(|v| v - gm).collect();
            let r0 = yv.iter().map(|v| v * v).sum::<f64>() / t as f64;
            let r1 = (0..t - 1).map(|k| yv[k] * yv[k + 1]).sum::<f64>() / (t - 1) as f64;
            let a = if r0 > 0.0 { r1 / r0 } else { 0.0 };
            ((a * 100.0).trunc()) / 100.0
        })
        .collect();
    let mut keys: Vec<i64> = rho.iter().map(|r| (r * 100.0).round() as i64).collect();
    keys.sort_unstable();
    keys.dedup();
    let label: Vec<usize> = rho.iter().map(|r| keys.binary_search(&((r * 100.0).round() as i64)).unwrap()).collect();
    let mut covs = vec![];
    for (li, &kv) in keys.iter().enumerate() {
        let r = kv as f64 / 100.0;
        let cols: Vec<usize> = (0..n).filter(|&j| label[j] == li).collect();
        let mut xw = xm.clone();
        for k in (1..t).rev() {
            for i in 0..p {
                xw.data[k * p + i] = xm.data[k * p + i] - r * xm.data[(k - 1) * p + i];
            }
        }
        let yw = |j: usize| -> Vec<f64> { let c = ycol(j); (0..t).map(|k| if k == 0 { c[0] } else { c[k] - r * c[k - 1] }).collect() };
        let (b, ssr, nc, _, _) = fit(&xw, &cols, &yw);
        for (q, &j) in cols.iter().enumerate() {
            for i in 0..p {
                beta[i * n + j] = b[q][i];
            }
            disp[j] = ssr[q] / df;
        }
        covs.push(nc);
    }
    GlmFit { p, n, beta, dispersion: disp, rho, covs, label, df }
}

/// Inverse of the standard normal CDF (Wichura AS241, ~1e-16).
pub fn norm_ppf(p: f64) -> f64 {
    if p <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }
    let q = p - 0.5;
    if q.abs() <= 0.425 {
        let r = 0.180625 - q * q;
        return q * (((((((2509.0809287301226727 * r + 33430.575583588128105) * r + 67265.770927008700853) * r + 45921.953931549871457) * r + 13731.693765509461125) * r + 1971.5909503065514427) * r + 133.14166789178437745) * r + 3.387132872796366608)
            / (((((((5226.495278852545925 * r + 28729.085735721942674) * r + 39307.89580009271061) * r + 21213.794301586595867) * r + 5394.1960214247511077) * r + 687.1870074920579083) * r + 42.313330701600911252) * r + 1.0);
    }
    let mut r = if q < 0.0 { p } else { 1.0 - p };
    r = (-r.ln()).sqrt();
    let v = if r <= 5.0 {
        r -= 1.6;
        (((((((7.7454501427834140764e-4 * r + 0.0227238449892691845833) * r + 0.24178072517745061177) * r + 1.27045825245236838258) * r + 3.64784832476320460504) * r + 5.7694972214606914055) * r + 4.6303378461565452959) * r + 1.42343711074968357734)
            / (((((((1.05075007164441684324e-9 * r + 5.475938084995344946e-4) * r + 0.0151986665636164571966) * r + 0.14810397642748007459) * r + 0.68976733498510000455) * r + 1.6763848301838038494) * r + 2.05319162663775882187) * r + 1.0)
    } else {
        r -= 5.0;
        (((((((2.01033439929228813265e-7 * r + 2.71155556874348757815e-5) * r + 0.0012426609473880784386) * r + 0.026532189526576123093) * r + 0.29656057182850489123) * r + 1.7848265399172913358) * r + 5.4637849111641143699) * r + 6.6579046435011037772)
            / (((((((2.04426310338993978564e-15 * r + 1.4215117583164458887e-7) * r + 1.8463183175100546818e-5) * r + 7.868691311456132591e-4) * r + 0.0148753612908506148525) * r + 0.13692988092273580531) * r + 0.59983220655588793769) * r + 1.0)
    };
    if q < 0.0 { -v } else { v }
}

/// t contrast: (effect, variance, t, z) per voxel (nilearn `compute_contrast`).
pub fn t_contrast(g: &GlmFit, c: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = g.n;
    let p = g.p;
    let cvar: Vec<f64> = g.covs.iter().map(|m| { let mut s = 0.0; for i in 0..p { for j in 0..p { s += c[i] * m.at(i, j) * c[j]; } } s }).collect();
    let res: Vec<(f64, f64, f64, f64)> = (0..n)
        .into_par_iter()
        .map(|j| {
            let eff: f64 = (0..p).map(|i| c[i] * g.beta[i * n + j]).sum();
            let var = cvar[g.label[j]] * g.dispersion[j];
            let t = if var > 0.0 { eff / var.sqrt() } else { 0.0 };
            // z from the t distribution's tail probabilities
            let z = if t >= 0.0 {
                let sf = 1.0 - crate::stats::t_cdf(t, g.df);
                let sf = if sf < 1e-300 { crate::stats::t_cdf(-t, g.df) } else { sf };
                -norm_ppf(sf)
            } else {
                norm_ppf(crate::stats::t_cdf(t, g.df))
            };
            (eff, var, t, z)
        })
        .collect();
    (res.iter().map(|r| r.0).collect(), res.iter().map(|r| r.1).collect(), res.iter().map(|r| r.2).collect(), res.iter().map(|r| r.3).collect())
}

// ------------------------------------------------------------- smoothing

/// scipy `gaussian_filter1d` weights (truncate 4).
fn gauss_kernel(sigma: f64) -> Vec<f64> {
    let r = (4.0 * sigma + 0.5) as i64;
    let mut w: Vec<f64> = (-r..=r).map(|x| (-0.5 * (x * x) as f64 / (sigma * sigma)).exp()).collect();
    let s: f64 = w.iter().sum();
    w.iter_mut().for_each(|v| *v /= s);
    w
}

/// Separable Gaussian smoothing of a volume (nilearn `smooth_img`, mode "reflect").
pub fn smooth_volume(v: &mut [f32], dims: [usize; 3], vox: [f64; 3], fwhm: f64) {
    if fwhm <= 0.0 {
        return;
    }
    let [nx, ny, nz] = dims;
    for ax in 0..3 {
        let sigma = fwhm / ((8.0f64 * 2f64.ln()).sqrt() * vox[ax]);
        if sigma <= 0.0 {
            continue;
        }
        let w = gauss_kernel(sigma);
        let r = (w.len() / 2) as i64;
        let len = dims[ax];
        let stride = match ax { 0 => 1, 1 => nx, _ => nx * ny };
        let lines: Vec<usize> = match ax {
            0 => (0..ny * nz).map(|q| q * nx).collect(),
            1 => (0..nz).flat_map(|k| (0..nx).map(move |i| i + nx * ny * k)).collect(),
            _ => (0..nx * ny).collect(),
        };
        let refl = |i: i64| -> usize {
            let l = len as i64;
            let mut i = i;
            loop {
                if i < 0 {
                    i = -i - 1;
                } else if i >= l {
                    i = 2 * l - i - 1;
                } else {
                    return i as usize;
                }
            }
        };
        let out: Vec<Vec<f32>> = lines
            .par_iter()
            .map(|&s0| {
                let line: Vec<f64> = (0..len).map(|i| v[s0 + i * stride] as f64).collect();
                (0..len as i64).map(|i| w.iter().enumerate().map(|(k, wk)| wk * line[refl(i + k as i64 - r)]).sum::<f64>() as f32).collect()
            })
            .collect();
        for (s0, o) in lines.iter().zip(out) {
            for i in 0..len {
                v[s0 + i * stride] = o[i];
            }
        }
    }
    let _ = nz;
}

// ------------------------------------------------------- motion correction

#[inline]
fn trilinear(v: &[f32], dims: [usize; 3], x: f64, y: f64, z: f64) -> Option<f64> {
    let [nx, ny, nz] = dims;
    if x < 0.0 || y < 0.0 || z < 0.0 || x > (nx - 1) as f64 || y > (ny - 1) as f64 || z > (nz - 1) as f64 {
        return None;
    }
    let (i, j, k) = ((x.floor() as usize).min(nx.saturating_sub(2)), (y.floor() as usize).min(ny.saturating_sub(2)), (z.floor() as usize).min(nz.saturating_sub(2)));
    let (fx, fy, fz) = (x - i as f64, y - j as f64, z - k as f64);
    let at = |a: usize, b: usize, c: usize| v[(a.min(nx - 1)) + nx * ((b.min(ny - 1)) + ny * c.min(nz - 1))] as f64;
    let c00 = at(i, j, k) * (1.0 - fx) + at(i + 1, j, k) * fx;
    let c10 = at(i, j + 1, k) * (1.0 - fx) + at(i + 1, j + 1, k) * fx;
    let c01 = at(i, j, k + 1) * (1.0 - fx) + at(i + 1, j, k + 1) * fx;
    let c11 = at(i, j + 1, k + 1) * (1.0 - fx) + at(i + 1, j + 1, k + 1) * fx;
    Some((c00 * (1.0 - fy) + c10 * fy) * (1.0 - fz) + (c01 * (1.0 - fy) + c11 * fy) * fz)
}

/// Rotation matrix R = Rx(a) Ry(b) Rz(c).
pub fn rot(a: f64, b: f64, c: f64) -> [[f64; 3]; 3] {
    let (sa, ca, sb, cb, sc, cc) = (a.sin(), a.cos(), b.sin(), b.cos(), c.sin(), c.cos());
    let rx = [[1.0, 0.0, 0.0], [0.0, ca, -sa], [0.0, sa, ca]];
    let ry = [[cb, 0.0, sb], [0.0, 1.0, 0.0], [-sb, 0.0, cb]];
    let rz = [[cc, -sc, 0.0], [sc, cc, 0.0], [0.0, 0.0, 1.0]];
    mul3(&mul3(&rx, &ry), &rz)
}
fn mul3(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut o = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..3 {
                o[i][j] += a[i][k] * b[k][j];
            }
        }
    }
    o
}

/// Map a reference voxel (i,j,k) through rigid params q = [tx,ty,tz (mm), rx,ry,rz (rad)]
/// about the volume centre into moving-voxel coordinates.
fn map_vox(q: &[f64; 6], r: &[[f64; 3]; 3], vox: [f64; 3], ctr: [f64; 3], p: [f64; 3]) -> [f64; 3] {
    let x = [(p[0] - ctr[0]) * vox[0], (p[1] - ctr[1]) * vox[1], (p[2] - ctr[2]) * vox[2]];
    let mut y = [0.0; 3];
    for i in 0..3 {
        y[i] = r[i][0] * x[0] + r[i][1] * x[1] + r[i][2] * x[2] + q[i];
    }
    [y[0] / vox[0] + ctr[0], y[1] / vox[1] + ctr[1], y[2] / vox[2] + ctr[2]]
}

fn downsample2(v: &[f32], dims: [usize; 3]) -> (Vec<f32>, [usize; 3]) {
    let nd = [(dims[0] + 1) / 2, (dims[1] + 1) / 2, (dims[2] + 1) / 2];
    let mut o = vec![0f32; nd[0] * nd[1] * nd[2]];
    for k in 0..nd[2] {
        for j in 0..nd[1] {
            for i in 0..nd[0] {
                let mut s = 0f32;
                let mut c = 0f32;
                for dk in 0..2 {
                    for dj in 0..2 {
                        for di in 0..2 {
                            let (a, b, cc) = (2 * i + di, 2 * j + dj, 2 * k + dk);
                            if a < dims[0] && b < dims[1] && cc < dims[2] {
                                s += v[a + dims[0] * (b + dims[1] * cc)];
                                c += 1.0;
                            }
                        }
                    }
                }
                o[i + nd[0] * (j + nd[1] * k)] = s / c;
            }
        }
    }
    (o, nd)
}

/// Rigid registration of `mov` to `refv` (least squares, Gauss–Newton,
/// two resolutions). Returns q = [tx, ty, tz (mm), rx, ry, rz (rad)]
/// such that ref(p) ≈ mov(T_q(p)).
pub fn register_rigid(refv: &[f32], mov: &[f32], dims: [usize; 3], vox: [f64; 3], init: [f64; 6]) -> [f64; 6] {
    let mut q = init;
    let levels: Vec<(Vec<f32>, Vec<f32>, [usize; 3], [f64; 3])> = {
        let mut r1 = refv.to_vec();
        let mut m1 = mov.to_vec();
        smooth_volume(&mut r1, dims, vox, 2.0 * vox[0]);
        smooth_volume(&mut m1, dims, vox, 2.0 * vox[0]);
        let (r2, d2) = downsample2(&r1, dims);
        let (m2, _) = downsample2(&m1, dims);
        let v2 = [vox[0] * 2.0, vox[1] * 2.0, vox[2] * 2.0];
        vec![(r2, m2, d2, v2), (refv.to_vec(), mov.to_vec(), dims, vox)]
    };
    for (rv, mv, d, vx) in &levels {
        let d = *d;
        let vx = *vx;
        // centre in voxels of this level (same physical centre for both levels)
        let ctr = [(d[0] as f64 - 1.0) / 2.0, (d[1] as f64 - 1.0) / 2.0, (d[2] as f64 - 1.0) / 2.0];
        let mean = rv.iter().map(|&v| v as f64).sum::<f64>() / rv.len() as f64;
        let mut pts = vec![];
        for k in 1..d[2].saturating_sub(1) {
            for j in 1..d[1].saturating_sub(1) {
                for i in 1..d[0].saturating_sub(1) {
                    if rv[i + d[0] * (j + d[1] * k)] as f64 > mean {
                        pts.push([i as f64, j as f64, k as f64]);
                    }
                }
            }
        }
        if pts.len() < 50 {
            continue;
        }
        for _it in 0..15 {
            let r = rot(q[3], q[4], q[5]);
            let h = 1e-4;
            let rs: [[[f64; 3]; 3]; 3] = [rot(q[3] + h, q[4], q[5]), rot(q[3], q[4] + h, q[5]), rot(q[3], q[4], q[5] + h)];
            let acc = pts
                .par_iter()
                .fold(
                    || ([[0.0f64; 6]; 6], [0.0f64; 6], 0.0f64),
                    |mut a, p| {
                        let m = map_vox(&q, &r, vx, ctr, *p);
                        let val = match trilinear(mv, d, m[0], m[1], m[2]) { Some(v) => v, None => return a };
                        let g = [
                            (trilinear(mv, d, m[0] + 0.5, m[1], m[2]).unwrap_or(val) - trilinear(mv, d, m[0] - 0.5, m[1], m[2]).unwrap_or(val)) / vx[0],
                            (trilinear(mv, d, m[0], m[1] + 0.5, m[2]).unwrap_or(val) - trilinear(mv, d, m[0], m[1] - 0.5, m[2]).unwrap_or(val)) / vx[1],
                            (trilinear(mv, d, m[0], m[1], m[2] + 0.5).unwrap_or(val) - trilinear(mv, d, m[0], m[1], m[2] - 0.5).unwrap_or(val)) / vx[2],
                        ];
                        // d(mapped point, mm)/dq
                        let x = [(p[0] - ctr[0]) * vx[0], (p[1] - ctr[1]) * vx[1], (p[2] - ctr[2]) * vx[2]];
                        let mut jrow = [g[0], g[1], g[2], 0.0, 0.0, 0.0];
                        for (a_i, rr) in rs.iter().enumerate() {
                            let mut dy = 0.0;
                            for i in 0..3 {
                                let yi = (rr[i][0] - r[i][0]) * x[0] + (rr[i][1] - r[i][1]) * x[1] + (rr[i][2] - r[i][2]) * x[2];
                                dy += g[i] * yi / h;
                            }
                            jrow[3 + a_i] = dy;
                        }
                        let e = val - rv[p[0] as usize + d[0] * (p[1] as usize + d[1] * p[2] as usize)] as f64;
                        for i in 0..6 {
                            a.1[i] += jrow[i] * e;
                            for j in 0..6 {
                                a.0[i][j] += jrow[i] * jrow[j];
                            }
                        }
                        a.2 += e * e;
                        a
                    },
                )
                .reduce(|| ([[0.0; 6]; 6], [0.0; 6], 0.0), |mut a, b| { for i in 0..6 { a.1[i] += b.1[i]; for j in 0..6 { a.0[i][j] += b.0[i][j]; } } a.2 += b.2; a });
            let mut hm = nalgebra::Matrix6::<f64>::zeros();
            let mut gv = nalgebra::Vector6::<f64>::zeros();
            for i in 0..6 {
                gv[i] = -acc.1[i];
                for j in 0..6 {
                    hm[(i, j)] = acc.0[i][j];
                }
                hm[(i, i)] *= 1.0 + 1e-6;
            }
            let dq = match hm.lu().solve(&gv) { Some(v) => v, None => break };
            for i in 0..6 {
                q[i] += dq[i];
            }
            let step = (dq[0].powi(2) + dq[1].powi(2) + dq[2].powi(2)).sqrt() + 50.0 * (dq[3].abs() + dq[4].abs() + dq[5].abs());
            if step < 1e-4 {
                break;
            }
        }
    }
    q
}

/// Resample `mov` onto the reference grid through rigid params q (trilinear, 0 outside).
pub fn reslice(mov: &[f32], dims: [usize; 3], vox: [f64; 3], q: &[f64; 6]) -> Vec<f32> {
    let r = rot(q[3], q[4], q[5]);
    let ctr = [(dims[0] as f64 - 1.0) / 2.0, (dims[1] as f64 - 1.0) / 2.0, (dims[2] as f64 - 1.0) / 2.0];
    let n = dims[0] * dims[1] * dims[2];
    (0..n)
        .into_par_iter()
        .map(|idx| {
            let i = idx % dims[0];
            let j = (idx / dims[0]) % dims[1];
            let k = idx / (dims[0] * dims[1]);
            let m = map_vox(q, &r, vox, ctr, [i as f64, j as f64, k as f64]);
            trilinear(mov, dims, m[0], m[1], m[2]).unwrap_or(0.0) as f32
        })
        .collect()
}

/// Framewise displacement (Power et al. 2012; rotations on a 50 mm sphere).
pub fn framewise_displacement(params: &[[f64; 6]]) -> Vec<f64> {
    let mut fd = vec![0.0; params.len()];
    for t in 1..params.len() {
        let (a, b) = (&params[t], &params[t - 1]);
        fd[t] = (0..3).map(|i| (a[i] - b[i]).abs()).sum::<f64>() + 50.0 * (3..6).map(|i| (a[i] - b[i]).abs()).sum::<f64>();
    }
    fd
}

// ---------------------------------------------------------- connectivity

/// nilearn `ConnectivityMeasure` with the Ledoit–Wolf estimator:
/// "correlation" (z-scored series) or "partial correlation". `x`: t x n.
pub fn connectivity(x: &[f64], t: usize, n: usize, kind: &str) -> Vec<f64> {
    let mut rows: Vec<Vec<f64>> = (0..t).map(|i| x[i * n..(i + 1) * n].to_vec()).collect();
    let corr_of = |c: &Mat| -> Vec<f64> {
        let d: Vec<f64> = (0..n).map(|i| 1.0 / c.at(i, i).sqrt()).collect();
        let mut o = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                o[i * n + j] = if i == j { 1.0 } else { c.at(i, j) * d[i] * d[j] };
            }
        }
        o
    };
    if kind == "partial correlation" {
        let c = crate::decode::ledoit_wolf(&rows);
        let prec = Mat::from_na(&c.to_na().try_inverse().unwrap_or_else(|| nalgebra::DMatrix::identity(n, n)));
        let mut o = corr_of(&prec);
        for i in 0..n {
            for j in 0..n {
                if i != j {
                    o[i * n + j] = -o[i * n + j];
                }
            }
        }
        o
    } else {
        let mut flat: Vec<f64> = rows.iter().flatten().cloned().collect();
        zscore_sample(&mut flat, t, n, true);
        rows = (0..t).map(|i| flat[i * n..(i + 1) * n].to_vec()).collect();
        let c = crate::decode::ledoit_wolf(&rows);
        corr_of(&c)
    }
}

// ------------------------------------------------ BOLD -> T1 registration

pub fn mat4_mul(a: &[[f64; 4]; 4], b: &[[f64; 4]; 4]) -> [[f64; 4]; 4] {
    let mut o = [[0.0; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            for k in 0..4 {
                o[i][j] += a[i][k] * b[k][j];
            }
        }
    }
    o
}
pub fn mat4_inv(m: &[[f64; 4]; 4]) -> [[f64; 4]; 4] {
    let n = nalgebra::Matrix4::from_fn(|i, j| m[i][j]);
    let iv = n.try_inverse().unwrap_or(nalgebra::Matrix4::identity());
    let mut o = [[0.0; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            o[i][j] = iv[(i, j)];
        }
    }
    o
}
pub fn apply4(m: &[[f64; 4]; 4], p: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2] + m[0][3],
        m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2] + m[1][3],
        m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2] + m[2][3],
    ]
}

/// Rigid transform (scanner mm -> scanner mm) about `c`: R (p - c) + c + t.
pub fn rigid_about(q: &[f64; 6], c: [f64; 3]) -> [[f64; 4]; 4] {
    let r = rot(q[3], q[4], q[5]);
    let mut m = [[0.0; 4]; 4];
    for i in 0..3 {
        for j in 0..3 {
            m[i][j] = r[i][j];
        }
        m[i][3] = c[i] + q[i] - (r[i][0] * c[0] + r[i][1] * c[1] + r[i][2] * c[2]);
    }
    m[3][3] = 1.0;
    m
}

pub struct VolRef<'a> {
    pub data: &'a [f32],
    pub dims: [usize; 3],
    /// voxel -> scanner mm
    pub affine: [[f64; 4]; 4],
}

/// Normalised mutual information rigid registration of a (mean) EPI to a T1:
/// returns M such that T1(M p) matches EPI(p) for scanner coordinates p,
/// i.e. the EPI-scanner -> T1-scanner transform. Coarse-to-fine pattern search
/// over 6 parameters from the scanner-coordinate alignment (with a centroid
/// shift when the volumes are far apart).
pub fn register_epi_to_t1(epi: &VolRef, t1: &VolRef, mask_frac: f64) -> ([[f64; 4]; 4], f64) {
    let [nx, ny, nz] = epi.dims;
    let vmax = epi.data.iter().cloned().fold(0f32, f32::max) as f64;
    let thr = mask_frac * vmax;
    let mut pts: Vec<([f64; 3], f64)> = vec![];
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let v = epi.data[i + nx * (j + ny * k)] as f64;
                if v > thr {
                    pts.push((apply4(&epi.affine, [i as f64, j as f64, k as f64]), v));
                }
            }
        }
    }
    if pts.len() < 100 {
        return (rigid_about(&[0.0; 6], [0.0; 3]), 0.0);
    }
    let c = { let mut s = [0.0; 3]; for (p, _) in &pts { for i in 0..3 { s[i] += p[i]; } } [s[0] / pts.len() as f64, s[1] / pts.len() as f64, s[2] / pts.len() as f64] };
    // T1 brain-ish centroid (voxels above the mean)
    let t1m = t1.data.iter().map(|&v| v as f64).sum::<f64>() / t1.data.len() as f64;
    let ct1 = {
        let [mx, my, mz] = t1.dims;
        let mut s = [0.0; 3];
        let mut n = 0.0;
        for k in (0..mz).step_by(2) {
            for j in (0..my).step_by(2) {
                for i in (0..mx).step_by(2) {
                    if t1.data[i + mx * (j + my * k)] as f64 > t1m {
                        let p = apply4(&t1.affine, [i as f64, j as f64, k as f64]);
                        for a in 0..3 {
                            s[a] += p[a];
                        }
                        n += 1.0;
                    }
                }
            }
        }
        [s[0] / n, s[1] / n, s[2] / n]
    };
    let lo = thr;
    let t1inv = mat4_inv(&t1.affine);
    let tmax = t1.data.iter().cloned().fold(0f32, f32::max) as f64;
    const NB: usize = 32;
    let nmi = |q: &[f64; 6], stride: usize| -> f64 {
        let m = rigid_about(q, c);
        let mut h = vec![0.0f64; NB * NB];
        let mut tot = 0.0;
        for (p, v) in pts.iter().step_by(stride) {
            let tp = apply4(&t1inv, apply4(&m, *p));
            if let Some(tv) = trilinear(t1.data, t1.dims, tp[0], tp[1], tp[2]) {
                let a = (((v - lo) / (vmax - lo + 1e-12)) * (NB as f64 - 1e-9)).clamp(0.0, NB as f64 - 1.0) as usize;
                let b = ((tv / (tmax + 1e-12)) * (NB as f64 - 1e-9)).clamp(0.0, NB as f64 - 1.0) as usize;
                h[a * NB + b] += 1.0;
                tot += 1.0;
            }
        }
        if tot < 50.0 {
            return 0.0;
        }
        let ent = |v: &[f64]| -> f64 { v.iter().filter(|&&x| x > 0.0).map(|&x| { let p = x / tot; -p * p.ln() }).sum() };
        let ha: Vec<f64> = (0..NB).map(|a| (0..NB).map(|b| h[a * NB + b]).sum()).collect();
        let hb: Vec<f64> = (0..NB).map(|b| (0..NB).map(|a| h[a * NB + b]).sum()).collect();
        (ent(&ha) + ent(&hb)) / ent(&h)
    };
    let mut q = [0.0; 6];
    let d = [ct1[0] - c[0], ct1[1] - c[1], ct1[2] - c[2]];
    if (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() > 20.0 {
        q[0] = d[0];
        q[1] = d[1];
        q[2] = d[2];
    }
    let n = pts.len();
    let mut best = 0.0;
    for &(step, stride) in &[(8.0f64, (n / 8000).max(1)), (4.0, (n / 15000).max(1)), (2.0, (n / 30000).max(1)), (1.0, (n / 60000).max(1)), (0.5, 1usize), (0.25, 1)] {
        best = nmi(&q, stride);
        loop {
            let mut improved = false;
            for i in 0..6 {
                let s = if i < 3 { step } else { step.to_radians() };
                for sign in [1.0, -1.0] {
                    let mut qq = q;
                    qq[i] += sign * s;
                    let v = nmi(&qq, stride);
                    if v > best + 1e-7 {
                        best = v;
                        q = qq;
                        improved = true;
                        break;
                    }
                }
            }
            if !improved {
                break;
            }
        }
    }
    (rigid_about(&q, c), best)
}

/// Resample a label volume (nearest neighbour) onto the EPI grid through the
/// EPI-scanner -> T1-scanner transform `m`. Labels are 0 outside.
pub fn labels_to_epi(lab: &[u16], ldims: [usize; 3], laff: &[[f64; 4]; 4], epi_dims: [usize; 3], epi_aff: &[[f64; 4]; 4], m: &[[f64; 4]; 4]) -> Vec<u16> {
    let full = mat4_mul(&mat4_inv(laff), &mat4_mul(m, epi_aff));
    let [nx, ny, nz] = epi_dims;
    (0..nx * ny * nz)
        .into_par_iter()
        .map(|idx| {
            let i = idx % nx;
            let j = (idx / nx) % ny;
            let k = idx / (nx * ny);
            // majority over a 3x3x3 sub-grid of the EPI voxel
            let mut counts: Vec<(u16, u16)> = vec![];
            for a in [-1.0 / 3.0, 0.0, 1.0 / 3.0] {
                for b in [-1.0 / 3.0, 0.0, 1.0 / 3.0] {
                    for cc in [-1.0 / 3.0, 0.0, 1.0 / 3.0] {
                        let p = apply4(&full, [i as f64 + a, j as f64 + b, k as f64 + cc]);
                        let (x, y, z) = (p[0].round(), p[1].round(), p[2].round());
                        if x < 0.0 || y < 0.0 || z < 0.0 || x >= ldims[0] as f64 || y >= ldims[1] as f64 || z >= ldims[2] as f64 {
                            continue;
                        }
                        let l = lab[x as usize + ldims[0] * (y as usize + ldims[1] * z as usize)];
                        match counts.iter_mut().find(|c| c.0 == l) {
                            Some(c) => c.1 += 1,
                            None => counts.push((l, 1)),
                        }
                    }
                }
            }
            counts.iter().max_by_key(|c| c.1).map(|c| c.0).unwrap_or(0)
        })
        .collect()
}

/// Voxel -> scanner mm.
pub fn apply_affine(m: &[[f64; 4]; 4], p: [f64; 3]) -> [f64; 3] {
    apply4(m, p)
}
