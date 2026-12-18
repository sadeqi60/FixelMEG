//! Automatic labelling of ICA components with the two classifiers shipped by
//! mne-icalabel (BSD-3-Clause), reimplemented feature for feature:
//!
//! * **ICLabel** (Pion-Tonachini et al. 2019, EEG): 32x32 scalp map
//!   (EEGLAB `topoplotFast`, biharmonic spline `v4` gridding), median Welch
//!   PSD 1..100 Hz in dB (`eeg_rpsd`) and 1 s autocorrelation resampled to
//!   100 lags (`eeg_autocorr_welch` / `eeg_autocorr`, scipy `resample_poly`).
//!   Seven classes: brain, muscle, eye, heart, line noise, channel noise, other.
//! * **MEGnet** (Treacher et al. 2021, MEG): 120x120 RGB topomap of the
//!   magnetometers as mne-icalabel draws it (Brainstorm-like 2D layout,
//!   `mne.viz.plot_topomap` with Clough-Tocher interpolation, head
//!   extrapolation, `bwr` colours on black) and the 250 Hz source time course
//!   in 60 s chunks with overlap voting. Four classes: brain/other, eye
//!   blink, heart, eye movement.
//!
//! The networks themselves are the ONNX files of mne-icalabel run by
//! [`crate::fm::onnx`].

use crate::fm::onnx::{Model, T};
use rayon::prelude::*;
use rustfft::{num_complex::Complex64, FftPlanner};
use std::collections::HashMap;

pub const ICLABEL_CLASSES: [&str; 7] = ["brain", "muscle", "eye", "heart", "line noise", "channel noise", "other"];
pub const MEGNET_CLASSES: [&str; 4] = ["brain/other", "eye blink", "heart", "eye movement"];

// ====================================================================== ICLabel features

/// Features of `n` components: topo (n x 32 x 32, row = image row), psd and
/// autocorrelation (n x 100), each already scaled by 0.99 like mne-icalabel.
pub struct IcLabelFeatures {
    pub n: usize,
    pub topo: Vec<f32>,
    pub psd: Vec<f32>,
    pub ac: Vec<f32>,
}

fn next_pow2(x: usize) -> usize {
    if x <= 1 { 1 } else { x.next_power_of_two() }
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { 0.5 * (v[n / 2 - 1] + v[n / 2]) }
}

/// Segment starts used by eeg_rpsd / eeg_autocorr_welch: ceil(k * n_points/2)
/// for every half-overlapping window inside floor(N / n_points) * n_points.
fn seg_starts(n_times: usize, n_points: usize) -> Vec<usize> {
    let cutoff = (n_times / n_points) * n_points;
    let stop = cutoff as f64 - n_points as f64 / 2.0;
    let step = n_points as f64 / 2.0;
    let mut out = vec![];
    let mut k = 0usize;
    loop {
        let v = k as f64 * step;
        if v >= stop {
            break;
        }
        out.push(v.ceil() as usize);
        k += 1;
    }
    out
}

/// Modified Bessel function of the first kind, order 0 (power series).
fn bessel_i0(x: f64) -> f64 {
    let (mut s, mut t, mut k) = (1.0, 1.0, 1.0);
    let q = x * x / 4.0;
    loop {
        t *= q / (k * k);
        s += t;
        if t < 1e-17 * s {
            return s;
        }
        k += 1.0;
    }
}

/// scipy.signal.resample_poly(x, up, down) along one row (window kaiser 5,
/// constant zero padding).
pub fn resample_poly(x: &[f64], up: usize, down: usize) -> Vec<f64> {
    fn gcd(a: usize, b: usize) -> usize {
        if b == 0 { a } else { gcd(b, a % b) }
    }
    let g = gcd(up, down);
    let (up, down) = (up / g, down / g);
    if up == 1 && down == 1 {
        return x.to_vec();
    }
    let n_in = x.len();
    let n_out = (n_in * up).div_ceil(down);
    let max_rate = up.max(down);
    let f_c = 1.0 / max_rate as f64;
    let half_len = 10 * max_rate;
    let nt = 2 * half_len + 1;
    // firwin(nt, f_c, window=('kaiser', 5.0)), scaled to unit DC gain, times up
    let alpha = 0.5 * (nt - 1) as f64;
    let sinc = |v: f64| if v == 0.0 { 1.0 } else { (std::f64::consts::PI * v).sin() / (std::f64::consts::PI * v) };
    let i0b = bessel_i0(5.0);
    let mut h: Vec<f64> = (0..nt)
        .map(|i| {
            let m = i as f64 - alpha;
            let r = 2.0 * i as f64 / (nt - 1) as f64 - 1.0;
            f_c * sinc(f_c * m) * bessel_i0(5.0 * (1.0 - r * r).max(0.0).sqrt()) / i0b
        })
        .collect();
    let s: f64 = h.iter().sum();
    h.iter_mut().for_each(|v| *v = *v / s * up as f64);
    let n_pre_pad = down - half_len % down;
    let n_pre_remove = (half_len + n_pre_pad) / down;
    let hp_len = nt + n_pre_pad;
    let hp = |j: usize| if j >= n_pre_pad && j < hp_len { h[j - n_pre_pad] } else { 0.0 };
    (0..n_out)
        .map(|k| {
            let m = (k + n_pre_remove) * down; // index in the upsampled, filtered signal
            let mut acc = 0.0;
            // x[i] contributes h[m - i*up]
            let i_lo = if m + 1 > hp_len { (m + 1 - hp_len).div_ceil(up) } else { 0 };
            let i_hi = (m / up).min(n_in.saturating_sub(1));
            if n_in > 0 && i_lo <= i_hi {
                for i in i_lo..=i_hi {
                    acc += x[i] * hp(m - i * up);
                }
            }
            acc
        })
        .collect()
}

fn autocorr_resample(ac: &[f64], sfreq: f64) -> Vec<f64> {
    let mut down = sfreq as usize;
    if ac.len() as f64 * 100.0 / down as f64 > 101.0 {
        down += 1;
    }
    let r = resample_poly(ac, 100, down);
    r[1..101.min(r.len())].to_vec()
}

/// EEGLAB topoplotFast on a 32x32 grid (rd: arc radius, th: angle in radians).
struct Topoplot {
    /// grid value = sum_k g[cell][k] * w_k with w = G^-1 v; NaN-mask cells hold empty rows
    gval: Vec<Vec<f64>>,
    lu: crate::linalg::Mat,
    piv: Vec<usize>,
}

impl Topoplot {
    fn new(rd: &[f64], th: &[f64]) -> Topoplot {
        let n = rd.len();
        let rmax = 0.5;
        let plotrad = (rd.iter().cloned().fold(f64::MIN, f64::max) * 1.02).min(1.0).max(0.5);
        let sq = rmax / plotrad;
        let x: Vec<f64> = (0..n).map(|i| rd[i] * th[i].cos() * sq).collect();
        let y: Vec<f64> = (0..n).map(|i| rd[i] * th[i].sin() * sq).collect();
        let xmin = x.iter().cloned().fold(-rmax, f64::min);
        let xmax = x.iter().cloned().fold(rmax, f64::max);
        let ymin = y.iter().cloned().fold(-rmax, f64::min);
        let ymax = y.iter().cloned().fold(rmax, f64::max);
        let lin = |a: f64, b: f64, i: usize| a + (b - a) * i as f64 / 31.0;
        let xi: Vec<f64> = (0..32).map(|i| lin(xmin, xmax, i)).collect();
        let yi: Vec<f64> = (0..32).map(|i| lin(ymin, ymax, i)).collect();
        let green = |d: f64| if d == 0.0 { 0.0 } else { d * d * (d.ln() - 1.0) };
        let mut gm = crate::linalg::Mat::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                if i != j {
                    gm.set(i, j, green(((x[i] - x[j]).powi(2) + (y[i] - y[j]).powi(2)).sqrt()));
                }
            }
        }
        let piv = crate::linalg::lu_factor(&mut gm);
        // output image cell (a, b) = vq[b][a] (mne-icalabel transposes), where
        // vq[r][c] is evaluated at (xi[c], yi[r]); the head mask is evaluated
        // at (xi[b], yi[a]) before the transpose.
        let mut gval = vec![vec![]; 32 * 32];
        for a in 0..32 {
            for b in 0..32 {
                if (xi[b] * xi[b] + yi[a] * yi[a]).sqrt() > rmax {
                    continue;
                }
                let (qx, qy) = (xi[a], yi[b]);
                gval[a * 32 + b] = (0..n)
                    .map(|k| {
                        let d = ((qx - x[k]).powi(2) + (qy - y[k]).powi(2)).sqrt();
                        if d.abs() <= 1e-8 { 0.0 } else { green(d) }
                    })
                    .collect();
            }
        }
        Topoplot { gval, lu: gm, piv }
    }
    fn render(&self, v: &[f64]) -> Vec<f64> {
        let b = crate::linalg::Mat::from_vec(v.len(), 1, v.to_vec());
        let w = crate::linalg::lu_solve(&self.lu, &self.piv, &b).data;
        let mut img: Vec<f64> = self.gval.iter().map(|g| g.iter().zip(&w).map(|(p, q)| p * q).sum()).collect();
        let mx = img.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        if mx > 0.0 {
            img.iter_mut().for_each(|v| *v /= mx);
        }
        img
    }
}

/// EEGLAB-style polar electrode coordinates from head-frame positions (as
/// mne-icalabel `_mne_to_eeglab_locs`): returns (rd, th in radians).
pub fn eeglab_locs(pos: &[[f64; 3]]) -> (Vec<f64>, Vec<f64>) {
    let mut rd = vec![];
    let mut th = vec![];
    for p in pos {
        let (x, y, z) = (p[1], -p[0], p[2]);
        let az = y.atan2(x);
        let el = z.atan2((x * x + y * y).sqrt());
        th.push(-az);
        rd.push((std::f64::consts::FRAC_PI_2 - el) / std::f64::consts::PI);
    }
    (rd, th)
}

/// ICLabel features. `weights` (n_comp x n_ch, row-major) maps the channel data
/// in microvolts to the component activations; `data` is n_ch x n_times in
/// volts; `pos` are the head-frame electrode positions.
pub fn iclabel_features(data: &[f32], n_ch: usize, n_times: usize, sfreq: f64, weights: &[f64], n_comp: usize, pos: &[[f64; 3]]) -> IcLabelFeatures {
    // inverse weights (scalp maps): pinv(weights) columns
    let wm = nalgebra::DMatrix::from_row_slice(n_comp, n_ch, weights);
    let winv = wm.clone().pseudo_inverse(1e-15).unwrap_or_else(|_| nalgebra::DMatrix::zeros(n_ch, n_comp));
    let (rd, th) = eeglab_locs(pos);
    let tp = Topoplot::new(&rd, &th);

    let nyq = (sfreq / 2.0).floor() as usize;
    let nfreqs = nyq.min(100);
    let s_int = sfreq as usize;
    let np_psd = n_times.min(s_int);
    let win: Vec<f64> = (0..np_psd).map(|k| if np_psd == 1 { 1.0 } else { 0.54 - 0.46 * (2.0 * std::f64::consts::PI * k as f64 / (np_psd - 1) as f64).cos() }).collect();
    let den = sfreq * win.iter().map(|v| v * v).sum::<f64>();
    let starts_psd = seg_starts(n_times, np_psd);
    let welch_ac = n_times as f64 / sfreq > 5.0;
    let np_ac = n_times.min((sfreq * 3.0) as usize);
    let nfft_ac = if welch_ac { next_pow2(2 * np_ac - 1) } else { next_pow2(2 * n_times - 1) };
    let starts_ac = seg_starts(n_times, np_ac);

    let per: Vec<(Vec<f64>, Vec<f64>, Vec<f64>)> = (0..n_comp)
        .into_par_iter()
        .map(|c| {
            let mut planner = FftPlanner::<f64>::new();
            // activation in microvolt units (EEGLAB icaact), no centring
            let wr = &weights[c * n_ch..(c + 1) * n_ch];
            let mut act = vec![0f64; n_times];
            for (j, &wj) in wr.iter().enumerate() {
                if wj == 0.0 {
                    continue;
                }
                let row = &data[j * n_times..(j + 1) * n_times];
                let s = wj * 1e6;
                for (a, &v) in act.iter_mut().zip(row) {
                    *a += s * v as f64;
                }
            }
            // ---- topo
            let col: Vec<f64> = (0..n_ch).map(|i| winv[(i, c)]).collect();
            let topo = tp.render(&col);
            // ---- psd (eeg_rpsd)
            let fft = planner.plan_fft_forward(np_psd);
            let mut spec: Vec<Vec<f64>> = vec![Vec::with_capacity(starts_psd.len()); nfreqs];
            let mut buf = vec![Complex64::new(0.0, 0.0); np_psd];
            for &s0 in &starts_psd {
                for k in 0..np_psd {
                    buf[k] = Complex64::new(act[s0 + k] * win[k], 0.0);
                }
                fft.process(&mut buf);
                for f in 0..nfreqs {
                    let mut p = buf[f + 1].norm_sqr() * 2.0 / den;
                    if nfreqs == nyq && f == nfreqs - 1 {
                        p /= 2.0;
                    }
                    spec[f].push(p);
                }
            }
            let mut psd: Vec<f64> = spec.iter_mut().map(|v| 20.0 * median(v).log10()).collect();
            while psd.len() < 100 {
                psd.push(*psd.last().unwrap_or(&0.0));
            }
            for li in [49usize, 59] {
                if psd[li - 1] - psd[li] > 5.0 && psd[li + 1] - psd[li] > 5.0 {
                    psd[li] = 0.5 * (psd[li - 1] + psd[li + 1]);
                }
            }
            let mx = psd.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            psd.iter_mut().for_each(|v| *v /= mx);
            // ---- autocorrelation
            let fwd = planner.plan_fft_forward(nfft_ac);
            let inv = planner.plan_fft_inverse(nfft_ac);
            let mut pw = vec![0f64; nfft_ac];
            let mut b2 = vec![Complex64::new(0.0, 0.0); nfft_ac];
            let segs: Vec<(usize, usize)> = if welch_ac { starts_ac.iter().map(|&s| (s, np_ac)).collect() } else { vec![(0, n_times)] };
            for &(s0, len) in &segs {
                b2.iter_mut().for_each(|v| *v = Complex64::new(0.0, 0.0));
                for k in 0..len {
                    b2[k] = Complex64::new(act[s0 + k], 0.0);
                }
                fwd.process(&mut b2);
                for (p, v) in pw.iter_mut().zip(&b2) {
                    *p += v.norm_sqr();
                }
            }
            let nseg = segs.len() as f64;
            for (v, p) in b2.iter_mut().zip(&pw) {
                *v = Complex64::new(if welch_ac { p / nseg } else { *p }, 0.0);
            }
            inv.process(&mut b2);
            let r: Vec<f64> = b2.iter().map(|v| v.re / nfft_ac as f64).collect();
            let mut ac: Vec<f64>;
            if welch_ac {
                ac = r[..=s_int].to_vec();
                let a0 = ac[0];
                for (j, v) in ac.iter_mut().enumerate() {
                    let n_ = if j < s_int { (np_ac - j) as f64 } else { (np_ac as f64 - s_int as f64).max(1.0) };
                    *v /= a0 * n_ / np_ac as f64;
                }
            } else {
                ac = if n_times < s_int { r[..n_times].iter().cloned().chain(std::iter::repeat(0.0).take(s_int - n_times + 1)).collect() } else { r[..=s_int].to_vec() };
                let a0 = ac[0];
                ac.iter_mut().for_each(|v| *v /= a0);
            }
            let ac = autocorr_resample(&ac, sfreq);
            (topo, psd, ac)
        })
        .collect();
    let mut f = IcLabelFeatures { n: n_comp, topo: vec![], psd: vec![], ac: vec![] };
    for (t, p, a) in per {
        f.topo.extend(t.iter().map(|v| (v * 0.99) as f32));
        f.psd.extend(p.iter().map(|v| (v * 0.99) as f32));
        f.ac.extend(a.iter().map(|v| (v * 0.99) as f32));
    }
    f
}

/// Run ICLabelNet (with EEGLAB's four symmetries: map, -map, mirrored map,
/// -mirrored map; averaged inside the network). Returns n x 7 probabilities.
pub fn iclabel_run(model: &Model, f: &IcLabelFeatures) -> Result<Vec<f32>, String> {
    let n = f.n;
    let mut topo = Vec::with_capacity(4 * n * 1024);
    for k in 0..4 {
        for c in 0..n {
            let img = &f.topo[c * 1024..(c + 1) * 1024];
            for a in 0..32 {
                for b in 0..32 {
                    let bb = if k >= 2 { 31 - b } else { b };
                    let v = img[a * 32 + bb];
                    topo.push(if k % 2 == 1 { -v } else { v });
                }
            }
        }
    }
    let rep = |v: &[f32]| -> Vec<f32> { (0..4).flat_map(|_| v.iter().cloned()).collect() };
    let mut feeds = HashMap::new();
    feeds.insert("topo".to_string(), T::new(vec![4 * n, 1, 32, 32], topo));
    feeds.insert("psds".to_string(), T::new(vec![4 * n, 1, 1, 100], rep(&f.psd)));
    feeds.insert("autocorr".to_string(), T::new(vec![4 * n, 1, 1, 100], rep(&f.ac)));
    let out = model.outputs.first().ok_or("ICLabel model has no output")?.clone();
    let r = model.run(feeds, &[&out])?;
    if r[0].numel() != 7 * n {
        return Err(format!("ICLabel output has shape {:?}", r[0].shape));
    }
    Ok(r[0].f.clone())
}

// ====================================================================== MEGnet features

fn cross(o: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
}

/// Indices of the convex hull vertices (strict, counter-clockwise).
fn convex_hull(p: &[[f64; 2]]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..p.len()).collect();
    idx.sort_by(|&a, &b| p[a][0].partial_cmp(&p[b][0]).unwrap().then(p[a][1].partial_cmp(&p[b][1]).unwrap()));
    let mut lower: Vec<usize> = vec![];
    for &i in &idx {
        while lower.len() >= 2 && cross(p[lower[lower.len() - 2]], p[lower[lower.len() - 1]], p[i]) <= 0.0 {
            lower.pop();
        }
        lower.push(i);
    }
    let mut upper: Vec<usize> = vec![];
    for &i in idx.iter().rev() {
        while upper.len() >= 2 && cross(p[upper[upper.len() - 2]], p[upper[upper.len() - 1]], p[i]) <= 0.0 {
            upper.pop();
        }
        upper.push(i);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

/// Delaunay triangulation (Bowyer-Watson). Triangles are counter-clockwise;
/// `nbr[t][k]` is the triangle opposite vertex k (or usize::MAX).
pub struct Delaunay {
    pub pts: Vec<[f64; 2]>,
    pub tri: Vec<[usize; 3]>,
    pub nbr: Vec<[usize; 3]>,
    pub vnbr: Vec<Vec<usize>>,
}

impl Delaunay {
    pub fn new(pts: &[[f64; 2]]) -> Delaunay {
        let n = pts.len();
        let (mut x0, mut x1, mut y0, mut y1) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
        for p in pts {
            x0 = x0.min(p[0]);
            x1 = x1.max(p[0]);
            y0 = y0.min(p[1]);
            y1 = y1.max(p[1]);
        }
        let d = (x1 - x0).max(y1 - y0).max(1e-12) * 100.0;
        let (cx, cy) = ((x0 + x1) / 2.0, (y0 + y1) / 2.0);
        let mut all = pts.to_vec();
        all.push([cx - 2.0 * d, cy - d]);
        all.push([cx + 2.0 * d, cy - d]);
        all.push([cx, cy + 2.0 * d]);
        let mut tris: Vec<[usize; 3]> = vec![[n, n + 1, n + 2]];
        let in_circle = |t: &[usize; 3], p: [f64; 2], all: &[[f64; 2]]| -> bool {
            let (a, b, c) = (all[t[0]], all[t[1]], all[t[2]]);
            let (adx, ady) = (a[0] - p[0], a[1] - p[1]);
            let (bdx, bdy) = (b[0] - p[0], b[1] - p[1]);
            let (cdx, cdy) = (c[0] - p[0], c[1] - p[1]);
            let det = (adx * adx + ady * ady) * (bdx * cdy - cdx * bdy) - (bdx * bdx + bdy * bdy) * (adx * cdy - cdx * ady) + (cdx * cdx + cdy * cdy) * (adx * bdy - bdx * ady);
            det > 0.0 // counter-clockwise triangles
        };
        for i in 0..n {
            let p = all[i];
            let (bad, good): (Vec<[usize; 3]>, Vec<[usize; 3]>) = tris.iter().partition(|t| in_circle(t, p, &all));
            let mut edges: Vec<(usize, usize)> = vec![];
            for t in &bad {
                for k in 0..3 {
                    edges.push((t[k], t[(k + 1) % 3]));
                }
            }
            let boundary: Vec<(usize, usize)> = edges.iter().cloned().filter(|&(a, b)| !edges.contains(&(b, a))).collect();
            tris = good;
            for (a, b) in boundary {
                tris.push([a, b, i]);
            }
        }
        tris.retain(|t| t.iter().all(|&v| v < n));
        let mut emap: HashMap<(usize, usize), usize> = HashMap::new();
        for (ti, t) in tris.iter().enumerate() {
            for k in 0..3 {
                emap.insert((t[(k + 1) % 3], t[(k + 2) % 3]), ti);
            }
        }
        let nbr: Vec<[usize; 3]> = tris
            .iter()
            .map(|t| {
                let mut o = [usize::MAX; 3];
                for k in 0..3 {
                    if let Some(&tj) = emap.get(&(t[(k + 2) % 3], t[(k + 1) % 3])) {
                        o[k] = tj;
                    }
                }
                o
            })
            .collect();
        let mut vnbr = vec![vec![]; n];
        for t in &tris {
            for k in 0..3 {
                for j in 0..3 {
                    if j != k && !vnbr[t[k]].contains(&t[j]) {
                        vnbr[t[k]].push(t[j]);
                    }
                }
            }
        }
        vnbr.iter_mut().for_each(|v| v.sort());
        Delaunay { pts: pts.to_vec(), tri: tris, nbr, vnbr }
    }

    fn bary(&self, t: usize, p: [f64; 2]) -> [f64; 3] {
        let [a, b, c] = self.tri[t].map(|i| self.pts[i]);
        let det = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1]);
        let l1 = ((b[1] - c[1]) * (p[0] - c[0]) + (c[0] - b[0]) * (p[1] - c[1])) / det;
        let l2 = ((c[1] - a[1]) * (p[0] - c[0]) + (a[0] - c[0]) * (p[1] - c[1])) / det;
        [l1, l2, 1.0 - l1 - l2]
    }

    /// Containing triangle and barycentric coordinates (None outside the hull).
    pub fn locate(&self, p: [f64; 2]) -> Option<(usize, [f64; 3])> {
        let eps = 100.0 * f64::EPSILON;
        for t in 0..self.tri.len() {
            let c = self.bary(t, p);
            if c.iter().all(|&v| v >= -eps) {
                return Some((t, c));
            }
        }
        None
    }
}

/// scipy CloughTocher2DInterpolator on a fixed triangulation.
pub struct CloughTocher<'a> {
    d: &'a Delaunay,
}

impl<'a> CloughTocher<'a> {
    pub fn new(d: &'a Delaunay) -> Self {
        CloughTocher { d }
    }
    /// Gradients by global curvature minimisation (scipy estimate_gradients_2d_global).
    pub fn gradients(&self, f: &[f64]) -> Vec<[f64; 2]> {
        let d = self.d;
        let n = d.pts.len();
        let mut y = vec![[0.0f64; 2]; n];
        for _ in 0..400 {
            let mut err = 0.0f64;
            for i in 0..n {
                let mut q = [0.0f64; 4];
                let mut s = [0.0f64; 2];
                for &j in &d.vnbr[i] {
                    let ex = d.pts[j][0] - d.pts[i][0];
                    let ey = d.pts[j][1] - d.pts[i][1];
                    let l = (ex * ex + ey * ey).sqrt();
                    let l3 = l * l * l;
                    let df2 = -ex * y[j][0] - ey * y[j][1];
                    q[0] += 4.0 * ex * ex / l3;
                    q[1] += 4.0 * ex * ey / l3;
                    q[3] += 4.0 * ey * ey / l3;
                    s[0] += (6.0 * (f[i] - f[j]) - 2.0 * df2) * ex / l3;
                    s[1] += (6.0 * (f[i] - f[j]) - 2.0 * df2) * ey / l3;
                }
                q[2] = q[1];
                let det = q[0] * q[3] - q[1] * q[2];
                let r0 = (q[3] * s[0] - q[1] * s[1]) / det;
                let r1 = (-q[2] * s[0] + q[0] * s[1]) / det;
                let mut change = (y[i][0] + r0).abs().max((y[i][1] + r1).abs());
                y[i] = [-r0, -r1];
                change /= 1.0f64.max(r0.abs().max(r1.abs()));
                err = err.max(change);
            }
            if err < 1e-6 {
                break;
            }
        }
        y
    }
    pub fn eval(&self, t: usize, b: [f64; 3], f: &[f64], df: &[[f64; 2]]) -> f64 {
        let d = self.d;
        let v = d.tri[t];
        let p = |k: usize| d.pts[v[k]];
        let (e12x, e12y) = (p(1)[0] - p(0)[0], p(1)[1] - p(0)[1]);
        let (e23x, e23y) = (p(2)[0] - p(1)[0], p(2)[1] - p(1)[1]);
        let (e31x, e31y) = (p(0)[0] - p(2)[0], p(0)[1] - p(2)[1]);
        let (f1, f2, f3) = (f[v[0]], f[v[1]], f[v[2]]);
        let g = |k: usize| df[v[k]];
        let df12 = g(0)[0] * e12x + g(0)[1] * e12y;
        let df21 = -(g(1)[0] * e12x + g(1)[1] * e12y);
        let df23 = g(1)[0] * e23x + g(1)[1] * e23y;
        let df32 = -(g(2)[0] * e23x + g(2)[1] * e23y);
        let df31 = g(2)[0] * e31x + g(2)[1] * e31y;
        let df13 = -(g(0)[0] * e31x + g(0)[1] * e31y);
        let c3000 = f1;
        let c2100 = (df12 + 3.0 * c3000) / 3.0;
        let c2010 = (df13 + 3.0 * c3000) / 3.0;
        let c0300 = f2;
        let c1200 = (df21 + 3.0 * c0300) / 3.0;
        let c0210 = (df23 + 3.0 * c0300) / 3.0;
        let c0030 = f3;
        let c1020 = (df31 + 3.0 * c0030) / 3.0;
        let c0120 = (df32 + 3.0 * c0030) / 3.0;
        let c2001 = (c2100 + c2010 + c3000) / 3.0;
        let c0201 = (c1200 + c0300 + c0210) / 3.0;
        let c0021 = (c1020 + c0120 + c0030) / 3.0;
        let mut gg = [0.0f64; 3];
        for k in 0..3 {
            let it = d.nbr[t][k];
            if it == usize::MAX {
                gg[k] = -0.5;
                continue;
            }
            let w = d.tri[it];
            let cen = [(d.pts[w[0]][0] + d.pts[w[1]][0] + d.pts[w[2]][0]) / 3.0, (d.pts[w[0]][1] + d.pts[w[1]][1] + d.pts[w[2]][1]) / 3.0];
            let c = d.bary(t, cen);
            gg[k] = match k {
                0 => (2.0 * c[2] + c[1] - 1.0) / (2.0 - 3.0 * c[2] - 3.0 * c[1]),
                1 => (2.0 * c[0] + c[2] - 1.0) / (2.0 - 3.0 * c[0] - 3.0 * c[2]),
                _ => (2.0 * c[1] + c[0] - 1.0) / (2.0 - 3.0 * c[1] - 3.0 * c[0]),
            };
        }
        let c0111 = (gg[0] * (-c0300 + 3.0 * c0210 - 3.0 * c0120 + c0030) + (-c0300 + 2.0 * c0210 - c0120 + c0021 + c0201)) / 2.0;
        let c1011 = (gg[1] * (-c0030 + 3.0 * c1020 - 3.0 * c2010 + c3000) + (-c0030 + 2.0 * c1020 - c2010 + c2001 + c0021)) / 2.0;
        let c1101 = (gg[2] * (-c3000 + 3.0 * c2100 - 3.0 * c1200 + c0300) + (-c3000 + 2.0 * c2100 - c1200 + c2001 + c0201)) / 2.0;
        let c1002 = (c1101 + c1011 + c2001) / 3.0;
        let c0102 = (c1101 + c0111 + c0201) / 3.0;
        let c0012 = (c1011 + c0111 + c0021) / 3.0;
        let c0003 = (c1002 + c0102 + c0012) / 3.0;
        let mn = b[0].min(b[1]).min(b[2]);
        let (b1, b2, b3, b4) = (b[0] - mn, b[1] - mn, b[2] - mn, 3.0 * mn);
        b1.powi(3) * c3000 + 3.0 * b1 * b1 * b2 * c2100 + 3.0 * b1 * b1 * b3 * c2010 + 3.0 * b1 * b1 * b4 * c2001 + 3.0 * b1 * b2 * b2 * c1200 + 6.0 * b1 * b2 * b4 * c1101 + 3.0 * b1 * b3 * b3 * c1020 + 6.0 * b1 * b3 * b4 * c1011 + 3.0 * b1 * b4 * b4 * c1002 + b2.powi(3) * c0300 + 3.0 * b2 * b2 * b3 * c0210 + 3.0 * b2 * b2 * b4 * c0201 + 3.0 * b2 * b3 * b3 * c0120 + 6.0 * b2 * b3 * b4 * c0111 + 3.0 * b2 * b4 * b4 * c0102 + b3.powi(3) * c0030 + 3.0 * b3 * b3 * b4 * c0021 + 3.0 * b3 * b4 * b4 * c0012 + b4.powi(3) * c0003
    }
}

/// The MEGnet topomap layout of a magnetometer array (device-frame positions):
/// Brainstorm-like 2D projection, head-extrapolated triangulation and the
/// 120x120 grid, shared by all components.
pub struct MegnetLayout {
    pub pos: Vec<[f64; 2]>,
    tri: Delaunay,
    n_real: usize,
    /// per grid cell (row-major, row 0 = bottom): containing triangle + barycentric coords
    cells: Vec<Option<(usize, [f64; 3])>>,
    extent: [f64; 4],
    /// distance used for the extrapolation points (median inter-sensor distance)
    pub distance: f64,
}

// Pixel geometry of mne-icalabel's 1.3 in, 120 dpi, bbox-tight PNG, fitted to its
// output: image centre (px), scale (px per unit of the topomap) and the radius
// where the black head outline starts.
const IMG_CX: f64 = 60.057;
const IMG_CY: f64 = 59.944;
const IMG_SC: f64 = 58.39;
const IMG_RIN: f64 = 1.0035;
const RES: usize = 120;

impl MegnetLayout {
    pub fn new(loc: &[[f64; 3]]) -> Result<MegnetLayout, String> {
        let n = loc.len();
        if n < 4 {
            return Err("MEGnet needs at least 4 magnetometers".into());
        }
        let mut th = vec![];
        let mut newr = vec![];
        for p in loc {
            let az = p[1].atan2(p[0]);
            let el = p[2].atan2((p[0] * p[0] + p[1] * p[1]).sqrt());
            th.push(az);
            newr.push(1.0 - el / std::f64::consts::PI * 2.0);
        }
        let p2: Vec<[f64; 2]> = (0..n).map(|i| [newr[i] * th[i].cos(), newr[i] * th[i].sin()]).collect();
        let hull = convex_hull(&p2);
        // interp1d over the border angles (3 periods), sorted by angle
        let tau = 2.0 * std::f64::consts::PI;
        let mut xs: Vec<(f64, f64)> = vec![];
        for sh in [-tau, 0.0, tau] {
            for &b in &hull {
                xs.push((th[b] + sh, 1.0 / newr[b]));
            }
        }
        xs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        let interp = |t: f64| -> f64 {
            let k = xs.partition_point(|v| v.0 < t).clamp(1, xs.len() - 1);
            let (a, b) = (xs[k - 1], xs[k]);
            if b.0 == a.0 { a.1 } else { a.1 + (b.1 - a.1) * (t - a.0) / (b.0 - a.0) }
        };
        let pos: Vec<[f64; 2]> = (0..n)
            .map(|i| {
                let r = (newr[i] * interp(th[i])).min(1.0);
                [r * th[i].cos(), r * th[i].sin()]
            })
            .collect();
        // outlines: head circle radius 1.01, mask scale from the outermost sensor
        let maxn = pos.iter().map(|p| (p[0] * p[0] + p[1] * p[1]).sqrt()).fold(0.0, f64::max);
        let mask_scale = (maxn * 1.01).max(1.0);
        let clip_r = mask_scale;
        let lim = (mask_scale * 1.01).max(clip_r);
        let extent = [-lim, lim, -lim, lim];
        // extrapolation points on a circle outside the head (extrapolate='head')
        let t0 = Delaunay::new(&pos);
        let mut dists: Vec<f64> = vec![];
        for t in &t0.tri {
            for k in 0..3 {
                let (a, b) = (pos[t[k]], pos[t[(k + 1) % 3]]);
                dists.push(((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt());
            }
        }
        let distance = median(&mut dists);
        let angle = (distance / clip_r).min(1.0).asin();
        let n_pnts = 12usize.max((tau / angle).round() as usize);
        let use_r = clip_r * 1.1 + distance;
        let mut all = pos.clone();
        for k in 0..n_pnts {
            let a = tau * k as f64 / n_pnts as f64;
            all.push([a.cos() * use_r, a.sin() * use_r]);
        }
        let tri = Delaunay::new(&all);
        let cells: Vec<Option<(usize, [f64; 3])>> = (0..RES * RES)
            .into_par_iter()
            .map(|c| {
                let (r, col) = (c / RES, c % RES);
                let x = extent[0] + (extent[1] - extent[0]) * col as f64 / (RES - 1) as f64;
                let y = extent[2] + (extent[3] - extent[2]) * r as f64 / (RES - 1) as f64;
                tri.locate([x, y])
            })
            .collect();
        Ok(MegnetLayout { pos, tri, n_real: n, cells, extent, distance })
    }

    /// The interpolated 120x120 field (row 0 = bottom; NaN outside the triangulation).
    pub fn field(&self, v: &[f64]) -> Vec<f64> {
        let n = self.n_real;
        let ne = self.tri.pts.len() - n;
        // border='mean': each extra point takes the mean of its real neighbours
        let mut ve = vec![0.0; ne];
        let mut used = vec![false; ne];
        for e in 0..ne {
            let ng: Vec<usize> = self.tri.vnbr[n + e].iter().cloned().filter(|&j| j < n).collect();
            if !ng.is_empty() {
                used[e] = true;
                ve[e] = ng.iter().map(|&j| v[j]).sum::<f64>() / ng.len() as f64;
            }
        }
        if used.iter().any(|&u| u) && !used.iter().all(|&u| u) {
            let m = ve.iter().zip(&used).filter(|(_, &u)| u).map(|(v, _)| *v).sum::<f64>() / used.iter().filter(|&&u| u).count() as f64;
            for e in 0..ne {
                if !used[e] {
                    ve[e] = m;
                }
            }
        }
        let f: Vec<f64> = v.iter().cloned().chain(ve).collect();
        let ct = CloughTocher::new(&self.tri);
        let g = ct.gradients(&f);
        self.cells.iter().map(|c| match c {
            Some((t, b)) => ct.eval(*t, *b, &f, &g),
            None => f64::NAN,
        }).collect()
    }

    /// 120x120x3 image (row 0 = top) as mne-icalabel's PNG, values 0..255.
    pub fn image(&self, v: &[f64]) -> Vec<f32> {
        let z = self.field(v);
        let vmax = v.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        let vmin = if v.iter().cloned().fold(f64::MAX, f64::min) >= 0.0 { 0.0 } else { -vmax };
        let lut = |x: f64| -> [f64; 3] {
            // matplotlib 'bwr' sampled at 256 levels
            let t = if vmax > vmin { ((x - vmin) / (vmax - vmin)).clamp(0.0, 1.0) } else { 0.0 };
            let k = ((t * 256.0) as usize).min(255) as f64 / 255.0;
            if k < 0.5 { [2.0 * k, 2.0 * k, 1.0] } else { [1.0, 2.0 - 2.0 * k, 2.0 - 2.0 * k] }
        };
        let col: Vec<[f64; 3]> = z.iter().map(|&x| lut(if x.is_nan() { 0.0 } else { x })).collect();
        let [x0, x1, y0, y1] = self.extent;
        let ss = 4;
        let mut img = vec![0f32; RES * RES * 3];
        img.par_chunks_mut(RES * 3).enumerate().for_each(|(r, row)| {
            for c in 0..RES {
                let mut acc = [0.0f64; 3];
                for sy in 0..ss {
                    for sx in 0..ss {
                        let px = c as f64 + (sx as f64 + 0.5) / ss as f64;
                        let py = r as f64 + (sy as f64 + 0.5) / ss as f64;
                        let x = (px - IMG_CX) / IMG_SC;
                        let y = (IMG_CY - py) / IMG_SC;
                        if (x * x + y * y).sqrt() >= IMG_RIN {
                            continue;
                        }
                        let fx = ((x - x0) / (x1 - x0) * (RES - 1) as f64).clamp(0.0, RES as f64 - 1.0001);
                        let fy = ((y - y0) / (y1 - y0) * (RES - 1) as f64).clamp(0.0, RES as f64 - 1.0001);
                        let (i0, j0) = (fx as usize, fy as usize);
                        let (ax, ay) = (fx - i0 as f64, fy - j0 as f64);
                        for ch in 0..3 {
                            acc[ch] += col[j0 * RES + i0][ch] * (1.0 - ax) * (1.0 - ay) + col[j0 * RES + i0 + 1][ch] * ax * (1.0 - ay) + col[(j0 + 1) * RES + i0][ch] * (1.0 - ax) * ay + col[(j0 + 1) * RES + i0 + 1][ch] * ax * ay;
                        }
                    }
                }
                for ch in 0..3 {
                    row[c * 3 + ch] = (acc[ch] / (ss * ss) as f64 * 255.0).round() as f32;
                }
            }
        });
        img
    }
}

/// Start samples of MEGnet's 60 s chunks (15000 samples at 250 Hz, 3750
/// overlap); like mne-icalabel the last start is always n - 15000, even when
/// it repeats one already listed.
pub fn megnet_chunks(n: usize) -> Vec<usize> {
    let (len, ov) = (15000usize, 3750usize);
    let mut st = vec![];
    let mut s = 0;
    while s + len <= n {
        st.push(s);
        s += len - ov;
    }
    if !st.is_empty() {
        st.push(n - len);
    }
    st
}

/// MEGnet probabilities (4) for one component from its image (120x120x3) and
/// 250 Hz time course (at least 15000 samples), with mne-icalabel's chunk vote.
pub fn megnet_run(model: &Model, img: &[f32], ts: &[f32]) -> Result<Vec<f32>, String> {
    let n = ts.len();
    if n < 15000 {
        return Err("MEGnet needs at least 60 s of data at 250 Hz".into());
    }
    let all = megnet_chunks(n);
    // vote weights: each sample shares one vote among the chunks covering it
    // (a repeated start counts twice in the cover but is one chunk)
    let mut cover = vec![0u32; n];
    for &s in &all {
        for c in &mut cover[s..s + 15000] {
            *c += 1;
        }
    }
    let mut starts: Vec<usize> = vec![];
    for &s in &all {
        if !starts.contains(&s) {
            starts.push(s);
        }
    }
    let votes: Vec<f64> = starts.iter().map(|&s| {
        let reps = all.iter().filter(|&&a| a == s).count() as f64;
        reps * cover[s..s + 15000].iter().map(|&c| 1.0 / c as f64).sum::<f64>()
    }).collect();
    let out = model.outputs.first().ok_or("MEGnet model has no output")?.clone();
    // the spatial branch is the same for every chunk: compute it once
    const SPATIAL: &str = "StatefulPartitionedCall/model/spatial_flatten/Reshape:0";
    let mut spatial: Option<T> = None;
    let mut preds: Vec<Vec<f64>> = vec![];
    for (k, &s) in starts.iter().enumerate() {
        let mut feeds = HashMap::new();
        feeds.insert("temporal_input".to_string(), T::new(vec![1, 15000, 1], ts[s..s + 15000].to_vec()));
        let wanted: Vec<&str> = match &spatial {
            Some(sp) => {
                feeds.insert(SPATIAL.to_string(), sp.clone());
                vec![&out]
            }
            None => {
                feeds.insert("spatial_input".to_string(), T::new(vec![1, 120, 120, 3], img.to_vec()));
                if model_has(model, SPATIAL) { vec![&out, SPATIAL] } else { vec![&out] }
            }
        };
        let r = model.run(feeds, &wanted)?;
        if r.len() > 1 {
            spatial = Some(r[1].clone());
        }
        preds.push(r[0].f.iter().map(|&v| v as f64 * votes[k]).collect());
    }
    let mut p = vec![0f64; preds[0].len()];
    for q in &preds {
        for (a, b) in p.iter_mut().zip(q) {
            *a += b / preds.len() as f64;
        }
    }
    let s: f64 = p.iter().sum();
    Ok(p.iter().map(|v| (v / s) as f32).collect())
}

fn model_has(m: &Model, name: &str) -> bool {
    m.produces(name)
}
