//! Sleep EEG: spindle and slow-wave detection (the YASA algorithms:
//! Lacourse et al. 2018 for spindles, Massimini 2004 / Carrier 2011 for slow
//! waves), per-epoch band power, hypnogram parsing and sleep statistics.
//! Signals are single channels in microvolts.

use crate::signal::{self, design_filter_tb, fir_zero_phase_f64, hann_periodic, next_fast_len};
use rustfft::num_complex::Complex64;
use rustfft::FftPlanner;
use serde::{Deserialize, Serialize};

// ------------------------------------------------------------ helpers

/// scipy.signal.find_peaks: local maxima (plateau midpoints) filtered by
/// height (inclusive bounds) and minimum distance (higher peaks win).
pub fn find_peaks(x: &[f64], height: (Option<f64>, Option<f64>), distance: Option<f64>) -> Vec<usize> {
    let n = x.len();
    let mut peaks = vec![];
    if n >= 3 {
        let mut i = 1;
        let i_max = n - 1;
        while i < i_max {
            if x[i - 1] < x[i] {
                let mut ia = i + 1;
                while ia < i_max && x[ia] == x[i] {
                    ia += 1;
                }
                if x[ia] < x[i] {
                    peaks.push((i + ia - 1) / 2);
                    i = ia;
                }
            }
            i += 1;
        }
    }
    peaks.retain(|&p| height.0.map_or(true, |h| x[p] >= h) && height.1.map_or(true, |h| x[p] <= h));
    if let Some(d) = distance {
        let d = d.ceil() as usize;
        let np = peaks.len();
        let mut keep = vec![true; np];
        let mut order: Vec<usize> = (0..np).collect();
        order.sort_by(|&a, &b| x[peaks[a]].partial_cmp(&x[peaks[b]]).unwrap().then(a.cmp(&b)));
        for &j in order.iter().rev() {
            if !keep[j] {
                continue;
            }
            let mut k = j as isize - 1;
            while k >= 0 && peaks[j] - peaks[k as usize] < d {
                keep[k as usize] = false;
                k -= 1;
            }
            let mut k = j + 1;
            while k < np && peaks[k] - peaks[j] < d {
                keep[k] = false;
                k += 1;
            }
        }
        peaks = peaks.into_iter().zip(keep).filter(|(_, k)| *k).map(|(p, _)| p).collect();
    }
    peaks
}

/// scipy.signal.peak_prominences with no window.
pub fn prominences(x: &[f64], peaks: &[usize]) -> Vec<f64> {
    peaks
        .iter()
        .map(|&p| {
            let mut lmin = x[p];
            let mut i = p as isize;
            while i >= 0 && x[i as usize] <= x[p] {
                lmin = lmin.min(x[i as usize]);
                i -= 1;
            }
            let mut rmin = x[p];
            let mut i = p;
            while i < x.len() && x[i] <= x[p] {
                rmin = rmin.min(x[i]);
                i += 1;
            }
            x[p] - lmin.max(rmin)
        })
        .collect()
}

fn detrend_linear(x: &[f64]) -> Vec<f64> {
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    let t: Vec<f64> = (0..x.len()).map(|i| i as f64 - (n - 1.0) / 2.0).collect();
    let tt: f64 = t.iter().map(|v| v * v).sum();
    let tx: f64 = t.iter().zip(x).map(|(a, b)| a * b).sum();
    let k = if tt > 0.0 { tx / tt } else { 0.0 };
    x.iter().zip(&t).map(|(v, ti)| v - mean - ti * k).collect()
}

fn ptp(x: &[f64]) -> f64 {
    x.iter().cloned().fold(f64::MIN, f64::max) - x.iter().cloned().fold(f64::MAX, f64::min)
}

fn median(mut v: Vec<f64>) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

/// Linear interpolation (np.interp with constant fill outside [t0, t_end]).
fn interp_fill(t: &[f64], y: &[f64], n: usize, sf: f64, fill: f64) -> Vec<f64> {
    let mut out = vec![fill; n];
    if t.is_empty() {
        return out;
    }
    let mut j = 0;
    for (i, o) in out.iter_mut().enumerate() {
        let ti = i as f64 / sf;
        if ti < t[0] || ti > *t.last().unwrap() {
            continue;
        }
        while j + 1 < t.len() && t[j + 1] < ti {
            j += 1;
        }
        if j + 1 >= t.len() {
            *o = y[j];
            continue;
        }
        let (t0, t1) = (t[j], t[j + 1]);
        *o = if t1 > t0 { y[j] + (y[j + 1] - y[j]) * (ti - t0) / (t1 - t0) } else { y[j] };
    }
    out
}

/// YASA `moving_transform` ("rms" or "corr"), linearly interpolated to every sample.
pub fn moving_transform(x: &[f64], y: Option<&[f64]>, sf: f64, window: f64, step: f64, corr: bool) -> Vec<f64> {
    let n = x.len();
    let halfdur = window / 2.0;
    let total = n as f64 / sf;
    let last = n as i64 - 1;
    let mut cx = vec![0.0; n + 1];
    let mut cx2 = vec![0.0; n + 1];
    let mut cy = vec![0.0; n + 1];
    let mut cy2 = vec![0.0; n + 1];
    let mut cxy = vec![0.0; n + 1];
    for i in 0..n {
        let a = x[i];
        let b = y.map_or(0.0, |y| y[i]);
        cx[i + 1] = cx[i] + a;
        cx2[i + 1] = cx2[i] + a * a;
        cy[i + 1] = cy[i] + b;
        cy2[i + 1] = cy2[i] + b * b;
        cxy[i + 1] = cxy[i] + a * b;
    }
    let mut ts = vec![];
    let mut out = vec![];
    let mut k = 0usize;
    loop {
        let idx = k as f64 * step;
        if idx >= total {
            break;
        }
        k += 1;
        let mut beg = ((idx - halfdur) * sf) as i64; // truncation like astype(int)
        let mut end = ((idx + halfdur) * sf) as i64;
        if beg < 0 {
            beg = 0;
        }
        if end > last {
            end = n as i64;
        }
        let (b, e) = (beg as usize, end as usize);
        ts.push((beg + end) as f64 / 2.0 / sf);
        let w = (e - b) as f64;
        let v = if corr {
            let sx = cx[e] - cx[b];
            let sy = cy[e] - cy[b];
            let sxy = cxy[e] - cxy[b];
            let vx = (cx2[e] - cx2[b] - sx * sx / w).max(0.0);
            let vy = (cy2[e] - cy2[b] - sy * sy / w).max(0.0);
            let den = (vx * vy).sqrt();
            if w >= 2.0 && den != 0.0 {
                (sxy - sx * sy / w) / den
            } else {
                f64::NAN
            }
        } else if w > 0.0 {
            ((cx2[e] - cx2[b]) / w).sqrt()
        } else {
            f64::NAN
        };
        out.push(v);
    }
    interp_fill(&ts, &out, n, sf, 0.0)
}

/// scipy.signal.stft power (hann, boundary zeros, padded): (freqs, times, power F x T).
pub fn stft_power(x: &[f64], sf: f64, window: f64, step: f64, band: (f64, f64)) -> (Vec<f64>, Vec<f64>, Vec<Vec<f64>>) {
    let nperseg = (window * sf) as usize;
    let noverlap = (nperseg as f64 - step * sf) as usize;
    let nstep = nperseg - noverlap;
    let half = nperseg / 2;
    let mut xe = vec![0.0; half];
    xe.extend_from_slice(x);
    xe.extend(std::iter::repeat(0.0).take(half));
    let rem = (xe.len() as i64 - nperseg as i64).rem_euclid(nstep as i64) as usize;
    let nadd = (nstep - rem) % nstep % nperseg;
    xe.extend(std::iter::repeat(0.0).take(nadd));
    let nseg = (xe.len() - noverlap) / nstep;
    let win = hann_periodic(nperseg);
    let wsum: f64 = win.iter().sum();
    let nf = nperseg / 2 + 1;
    let freqs_all: Vec<f64> = (0..nf).map(|k| k as f64 * sf / nperseg as f64).collect();
    let fidx: Vec<usize> = (0..nf).filter(|&k| freqs_all[k] >= band.0 && freqs_all[k] <= band.1).collect();
    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(nperseg);
    let mut p = vec![vec![0.0; nseg]; fidx.len()];
    let mut buf = vec![Complex64::new(0.0, 0.0); nperseg];
    for s in 0..nseg {
        for i in 0..nperseg {
            buf[i] = Complex64::new(xe[s * nstep + i] * win[i] / wsum, 0.0);
        }
        fft.process(&mut buf);
        for (r, &k) in fidx.iter().enumerate() {
            p[r][s] = buf[k].norm_sqr();
        }
    }
    let t: Vec<f64> = (0..nseg).map(|s| (s * nstep) as f64 / sf).collect();
    (fidx.iter().map(|&k| freqs_all[k]).collect(), t, p)
}

fn trimbothstd(x: &[f64], cut: f64) -> f64 {
    let mut v: Vec<f64> = x.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    let lo = (cut * n as f64) as usize;
    let s = &v[lo..n - lo];
    let m = s.iter().sum::<f64>() / s.len() as f64;
    (s.iter().map(|a| (a - m) * (a - m)).sum::<f64>() / (s.len() as f64 - 1.0)).sqrt()
}

fn bandpass(x: &[f64], sf: f64, l: f64, h: f64, ltb: Option<f64>, htb: Option<f64>) -> Vec<f64> {
    let mut y = x.to_vec();
    if let Some(f) = design_filter_tb(sf, Some(l), Some(h), ltb, htb) {
        fir_zero_phase_f64(&mut y, &f);
    }
    y
}

// ------------------------------------------------------------ spindles

#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct SpindleOptions {
    pub freq_sp: (f64, f64),
    pub freq_broad: (f64, f64),
    pub duration: (f64, f64),
    pub min_distance_ms: f64,
    pub thresh_rel_pow: f64,
    pub thresh_corr: f64,
    pub thresh_rms: f64,
}
impl Default for SpindleOptions {
    fn default() -> Self {
        SpindleOptions { freq_sp: (12.0, 15.0), freq_broad: (1.0, 30.0), duration: (0.5, 2.0), min_distance_ms: 500.0, thresh_rel_pow: 0.2, thresh_corr: 0.65, thresh_rms: 1.5 }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Spindle {
    pub start: f64,
    pub peak: f64,
    pub end: f64,
    pub duration: f64,
    pub amplitude: f64,
    pub amp_filtered: f64,
    pub rms: f64,
    pub abs_power: f64,
    pub rel_power: f64,
    pub frequency: f64,
    pub oscillations: usize,
    pub symmetry: f64,
}

/// Spindle detection on one channel (µV). `mask`: samples where detection is
/// allowed (e.g. N2/N3 from the hypnogram), all when None.
pub fn spindles_detect(x: &[f64], sf: f64, mask: Option<&[bool]>, o: &SpindleOptions) -> Vec<Spindle> {
    let n = x.len();
    if n < (3.0 * sf) as usize {
        return vec![];
    }
    let broad = bandpass(x, sf, o.freq_broad.0, o.freq_broad.1, None, None);
    let sigma = bandpass(x, sf, o.freq_sp.0, o.freq_sp.1, Some(1.5), Some(1.5));
    // analytic signal of the sigma band (FFT length next_fast_len, cropped)
    let nfast = next_fast_len(n);
    let mut padded = sigma.clone();
    padded.resize(nfast, 0.0);
    let mut planner = FftPlanner::<f64>::new();
    let an = signal::hilbert(&padded, &mut planner);
    let inst_pow: Vec<f64> = an[..n].iter().map(|c| c.norm_sqr()).collect();
    let phase: Vec<f64> = an[..n].iter().map(|c| c.im.atan2(c.re)).collect();
    let inst_freq: Vec<f64> = (0..n - 1).map(|i| sf / (2.0 * std::f64::consts::PI) * (phase[i + 1] - phase[i])).collect();
    // relative sigma power from the STFT of the broadband signal
    let (f, t_stft, sxx) = stft_power(&broad, sf, 2.0, 0.2, o.freq_broad);
    let nt = t_stft.len();
    let rel_coarse: Vec<f64> = (0..nt)
        .map(|j| {
            let tot: f64 = (0..f.len()).map(|r| sxx[r][j]).sum();
            let sg: f64 = (0..f.len()).filter(|&r| f[r] >= o.freq_sp.0 && f[r] <= o.freq_sp.1).map(|r| sxx[r][j]).sum();
            sg / tot
        })
        .collect();
    let rel_pow = interp_fill(&t_stft, &rel_coarse, n, sf, 0.0);
    let mcorr = moving_transform(&sigma, Some(&broad), sf, 0.3, 0.1, true);
    let mrms = moving_transform(&sigma, None, sf, 0.3, 0.1, false);
    let in_mask = |i: usize| mask.map_or(true, |m| m[i]);
    let mr: Vec<f64> = (0..n).filter(|&i| in_mask(i)).map(|i| mrms[i]).collect();
    if mr.len() < 3 {
        return vec![];
    }
    let thresh_rms = (mr.iter().sum::<f64>() / mr.len() as f64 + o.thresh_rms * trimbothstd(&mr, 0.10)).min(10.0);
    let mut idx_sum: Vec<f64> = (0..n)
        .map(|i| {
            if !in_mask(i) {
                return 0.0;
            }
            (rel_pow[i] >= o.thresh_rel_pow) as u8 as f64 + (mcorr[i] >= o.thresh_corr) as u8 as f64 + (mrms[i] >= thresh_rms) as u8 as f64
        })
        .collect();
    // np.convolve(.., ones(w), 'same') / w
    let w = (0.1 * sf) as usize;
    if w > 1 {
        let mut c = vec![0.0; n + 1];
        for i in 0..n {
            c[i + 1] = c[i] + idx_sum[i];
        }
        let left = (w - 1) / 2; // 'same' centring for an even/odd kernel
        idx_sum = (0..n)
            .map(|i| {
                let a = (i as i64 - (w as i64 - 1 - left as i64)).max(0) as usize;
                let b = (i + left + 1).min(n);
                (c[b] - c[a]) / w as f64
            })
            .collect();
    }
    let mut where_sp: Vec<usize> = (0..n).filter(|&i| idx_sum[i] > 2.0).collect();
    if where_sp.is_empty() {
        return vec![];
    }
    // merge events closer than min_distance
    let min_d = o.min_distance_ms / 1000.0 * sf;
    if min_d > 0.0 {
        let mut filled = vec![];
        for k in 0..where_sp.len() - 1 {
            let d = where_sp[k + 1] - where_sp[k];
            if d > 1 && (d as f64) < min_d {
                filled.extend(where_sp[k] + 1..where_sp[k + 1]);
            }
        }
        if !filled.is_empty() {
            where_sp.extend(filled);
            where_sp.sort_unstable();
        }
    }
    let mut runs: Vec<(usize, usize)> = vec![];
    let mut s0 = where_sp[0];
    for k in 1..where_sp.len() {
        if where_sp[k] != where_sp[k - 1] + 1 {
            runs.push((s0, where_sp[k - 1]));
            s0 = where_sp[k];
        }
    }
    runs.push((s0, *where_sp.last().unwrap()));
    let distance = 60.0 * sf / 1000.0;
    let mut out = vec![];
    for (a, b) in runs {
        let (st, en) = (a as f64 / sf, b as f64 / sf);
        let dur = en - st;
        if !(dur > o.duration.0 && dur < o.duration.1) {
            continue;
        }
        let det = detrend_linear(&broad[a..=b]);
        let rms = (det.iter().map(|v| v * v).sum::<f64>() / det.len() as f64).sqrt();
        let i0 = t_stft.partition_point(|&t| t < st);
        let i1 = t_stft.partition_point(|&t| t <= en);
        let rel = if i0 < i1 {
            median(rel_coarse[i0..i1].to_vec())
        } else {
            let mid = 0.5 * (st + en);
            let j = (0..nt).min_by(|&p, &q| (t_stft[p] - mid).abs().partial_cmp(&(t_stft[q] - mid).abs()).unwrap()).unwrap_or(0);
            rel_coarse[j]
        };
        let ip: Vec<f64> = (a..=b).map(|i| inst_pow[i]).filter(|&v| v > 0.0).map(|v| v.log10()).collect();
        let fr: Vec<f64> = (a..=b).filter(|&i| i < n - 1).map(|i| inst_freq[i]).filter(|&v| v > 0.0).collect();
        let peaks = find_peaks(&det, (None, None), Some(distance));
        let (osc, pk) = if peaks.is_empty() {
            (0, det.len() / 2)
        } else {
            let pr = prominences(&det, &peaks);
            let mut best = 0;
            for k in 1..pr.len() {
                if pr[k] > pr[best] {
                    best = k;
                }
            }
            (peaks.len(), peaks[best])
        };
        out.push(Spindle {
            start: st,
            peak: st + pk as f64 / sf,
            end: en,
            duration: dur,
            amplitude: ptp(&det),
            amp_filtered: ptp(&sigma[a..=b]),
            rms,
            abs_power: median(ip),
            rel_power: rel,
            frequency: median(fr),
            oscillations: osc,
            symmetry: pk as f64 / det.len() as f64,
        });
    }
    out
}

// ------------------------------------------------------------ slow waves

#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct SwOptions {
    pub freq_sw: (f64, f64),
    pub dur_neg: (f64, f64),
    pub dur_pos: (f64, f64),
    pub amp_neg: (f64, f64),
    pub amp_pos: (f64, f64),
    pub amp_ptp: (f64, f64),
}
impl Default for SwOptions {
    fn default() -> Self {
        SwOptions { freq_sw: (0.3, 1.5), dur_neg: (0.3, 1.5), dur_pos: (0.1, 1.0), amp_neg: (40.0, 200.0), amp_pos: (10.0, 150.0), amp_ptp: (75.0, 350.0) }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct SlowWave {
    pub start: f64,
    pub neg_peak: f64,
    pub mid_crossing: f64,
    pub pos_peak: f64,
    pub end: f64,
    pub duration: f64,
    pub val_neg_peak: f64,
    pub val_pos_peak: f64,
    pub ptp: f64,
    pub slope: f64,
    pub frequency: f64,
}

fn round4(v: f64) -> f64 {
    (v * 1e4).round() / 1e4
}

/// Slow-wave detection on one channel (µV).
pub fn sw_detect(x: &[f64], sf: f64, mask: Option<&[bool]>, o: &SwOptions) -> Vec<SlowWave> {
    let n = x.len();
    if n < (5.0 * sf) as usize {
        return vec![];
    }
    let f = bandpass(x, sf, o.freq_sw.0, o.freq_sw.1, Some(0.2), Some(0.2));
    let neg: Vec<f64> = f.iter().map(|v| -v).collect();
    let in_mask = |i: usize| mask.map_or(true, |m| m[i]);
    let mut ineg: Vec<usize> = find_peaks(&neg, (Some(o.amp_neg.0), Some(o.amp_neg.1)), None).into_iter().filter(|&i| in_mask(i)).collect();
    let mut ipos: Vec<usize> = find_peaks(&f, (Some(o.amp_pos.0), Some(o.amp_pos.1)), None).into_iter().filter(|&i| in_mask(i)).collect();
    if ineg.is_empty() || ipos.is_empty() {
        return vec![];
    }
    if ipos.last() < ineg.last() {
        ipos.push(ineg.last().unwrap() + 1);
    }
    // closest following positive peak for every negative peak
    let mut pos_of: Vec<usize> = ineg.iter().map(|&i| ipos[ipos.partition_point(|&p| p < i).min(ipos.len() - 1)]).collect();
    // keep peak-to-peak in range
    let val = |i: usize| if i < n { f[i] } else { 0.0 };
    let keep: Vec<bool> = ineg.iter().zip(&pos_of).map(|(&a, &b)| {
        let p = f[a].abs() + val(b);
        p > o.amp_ptp.0 && p < o.amp_ptp.1
    }).collect();
    ineg = ineg.iter().zip(&keep).filter(|(_, k)| **k).map(|(v, _)| *v).collect();
    pos_of = pos_of.iter().zip(&keep).filter(|(_, k)| **k).map(|(v, _)| *v).collect();
    if ineg.is_empty() {
        return vec![];
    }
    // zero crossings
    let mut zc: Vec<usize> = (0..n - 1).filter(|&i| (f[i] > 0.0) != (f[i + 1] > 0.0)).collect();
    let mx = (*pos_of.last().unwrap()).max(*ineg.last().unwrap());
    if zc.last().map_or(true, |&z| z < mx) {
        zc.push(mx);
    }
    let nz = zc.len();
    let around = |p: usize| -> (i64, i64) {
        let k = zc.partition_point(|&z| z < p);
        // numpy: zc[k - 1] wraps to the last element when k == 0
        let prev = if k == 0 { zc[nz - 1] } else { zc[k - 1] } as i64 - p as i64;
        let next = zc[k.min(nz - 1)] as i64 - p as i64;
        (prev, next)
    };
    let mut out = vec![];
    for (&a, &b) in ineg.iter().zip(&pos_of) {
        let (pn, fnz) = around(a);
        let (pp, fp) = around(b);
        let neg_dur = (pn.abs() + fnz) as f64 / sf;
        let pos_dur = (pp.abs() + fp) as f64 / sf;
        let start = (a as i64 + pn) as f64 / sf;
        let end = (b as i64 + fp) as f64 / sf;
        let dur = round4(end - start);
        let dur_both = round4(pos_dur + neg_dur);
        let mid = (a as i64 + fnz) as f64 / sf;
        let pt = f[a].abs();
        let slope = pt / (mid - a as f64 / sf);
        let good = pn != 0 && fnz != 0 && pp != 0 && fp != 0 && dur == dur_both && dur <= o.dur_neg.1 + o.dur_pos.1 && dur >= o.dur_neg.0 + o.dur_pos.0
            && neg_dur > o.dur_neg.0 && neg_dur < o.dur_neg.1 && pos_dur > o.dur_pos.0 && pos_dur < o.dur_pos.1 && mid > start && mid < end && slope.is_finite() && slope > 0.0;
        if good {
            out.push(SlowWave { start, neg_peak: a as f64 / sf, mid_crossing: mid, pos_peak: b as f64 / sf, end, duration: dur, val_neg_peak: f[a], val_pos_peak: val(b), ptp: pt + val(b), slope, frequency: 1.0 / dur });
        }
    }
    out
}

// ------------------------------------------------------------ hypnogram

/// Stage codes (YASA): -2 unscored, -1 artefact, 0 W, 1 N1, 2 N2, 3 N3, 4 REM.
pub fn stage_code(s: &str) -> i8 {
    // plain integers follow YASA (0 W, 1 N1, 2 N2, 3 N3, 4 REM); "Sleep stage 4"
    // and "S4" are Rechtschaffen & Kales stage 4 (= N3)
    let u = s.trim().to_ascii_uppercase();
    let t = u.trim_start_matches("SLEEP STAGE ").trim_start_matches("STAGE ");
    let rk = t.len() != u.len();
    match t {
        "W" | "WAKE" | "0" => 0,
        "1" | "N1" | "S1" => 1,
        "2" | "N2" | "S2" => 2,
        "3" | "N3" | "S3" | "S4" | "N4" => 3,
        "4" => if rk { 3 } else { 4 },
        "R" | "REM" | "5" => 4,
        "MOVEMENT TIME" | "M" | "ART" | "-1" => -1,
        _ => -2,
    }
}

/// Hypnogram per epoch from (onset, duration, description) annotations.
pub fn hypnogram_from_annotations(ann: &[(f64, f64, String)], epoch: f64, n_epochs: usize) -> Vec<i8> {
    let mut h = vec![-2i8; n_epochs];
    for (on, dur, d) in ann {
        let c = stage_code(d);
        if c == -2 && !d.to_ascii_lowercase().contains("sleep stage") {
            continue;
        }
        let a = (on / epoch).round().max(0.0) as usize;
        let b = (((on + dur) / epoch).round() as usize).min(n_epochs);
        for v in h.iter_mut().take(b).skip(a) {
            *v = c;
        }
    }
    h
}

#[derive(Serialize, Default)]
pub struct SleepStats {
    pub tib_min: f64,
    pub spt_min: f64,
    pub tst_min: f64,
    pub waso_min: f64,
    pub sol_min: f64,
    pub se_pct: f64,
    pub stage_min: [f64; 5],
    pub stage_pct_tst: [f64; 5],
    pub lat_n1_min: f64,
    pub lat_n2_min: f64,
    pub lat_n3_min: f64,
    pub lat_rem_min: f64,
}

/// Standard sleep statistics (YASA `sleep_statistics` conventions).
pub fn sleep_statistics(h: &[i8], epoch: f64) -> SleepStats {
    let m = epoch / 60.0;
    let n = h.len();
    let sleep = |c: i8| (1..=4).contains(&c);
    let first = h.iter().position(|&c| sleep(c));
    let last = h.iter().rposition(|&c| sleep(c));
    let mut s = SleepStats { tib_min: n as f64 * m, ..Default::default() };
    for k in 0..5 {
        s.stage_min[k] = h.iter().filter(|&&c| c == k as i8).count() as f64 * m;
    }
    s.tst_min = s.stage_min[1..].iter().sum();
    if let (Some(a), Some(b)) = (first, last) {
        s.spt_min = (b - a + 1) as f64 * m;
        s.waso_min = h[a..=b].iter().filter(|&&c| !sleep(c)).count() as f64 * m;
        s.sol_min = a as f64 * m;
    }
    s.se_pct = if s.tib_min > 0.0 { 100.0 * s.tst_min / s.tib_min } else { 0.0 };
    for k in 0..5 {
        s.stage_pct_tst[k] = if s.tst_min > 0.0 && k > 0 { 100.0 * s.stage_min[k] / s.tst_min } else { 0.0 };
    }
    let lat = |c: i8| h.iter().position(|&x| x == c).map_or(f64::NAN, |i| i as f64 * m);
    s.lat_n1_min = lat(1);
    s.lat_n2_min = lat(2);
    s.lat_n3_min = lat(3);
    s.lat_rem_min = lat(4);
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn peaks_basic() {
        let x = [0.0, 1.0, 0.0, 2.0, 2.0, 0.0, 1.0, 3.0, 1.0];
        assert_eq!(find_peaks(&x, (None, None), None), vec![1, 3, 7]);
        assert_eq!(find_peaks(&x, (None, None), Some(3.0)), vec![3, 7]);
        let p = prominences(&x, &[1, 3, 7]);
        assert_eq!(p, vec![1.0, 2.0, 2.0]);
    }
}
