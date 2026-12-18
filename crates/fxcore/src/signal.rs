//! Signal processing: MNE-compatible zero-phase FIR filtering (firwin design),
//! notch filtering, FFT resampling, Welch PSD and Hilbert transform.

use rayon::prelude::*;
use rustfft::{num_complex::Complex64, FftPlanner};
use std::f64::consts::PI;

const LENGTH_FACTOR_HAMMING: f64 = 3.3;

fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        (PI * x).sin() / (PI * x)
    }
}

fn hamming(n: usize) -> Vec<f64> {
    if n == 1 {
        return vec![1.0];
    }
    (0..n)
        .map(|i| 0.54 - 0.46 * (2.0 * PI * i as f64 / (n - 1) as f64).cos())
        .collect()
}

pub fn hann_periodic(n: usize) -> Vec<f64> {
    (0..n).map(|i| 0.5 - 0.5 * (2.0 * PI * i as f64 / n as f64).cos()).collect()
}

pub fn hamming_periodic(n: usize) -> Vec<f64> {
    (0..n).map(|i| 0.54 - 0.46 * (2.0 * PI * i as f64 / n as f64).cos()).collect()
}

/// scipy.signal.firwin(numtaps, cutoff, window='hamming', pass_zero=True, fs=2)
fn firwin_lowpass(numtaps: usize, cutoff: f64) -> Vec<f64> {
    let alpha = 0.5 * (numtaps as f64 - 1.0);
    let w = hamming(numtaps);
    let mut h: Vec<f64> = (0..numtaps)
        .map(|i| {
            let m = i as f64 - alpha;
            cutoff * sinc(cutoff * m) * w[i]
        })
        .collect();
    let s: f64 = h.iter().sum();
    for v in h.iter_mut() {
        *v /= s;
    }
    h
}

/// MNE's `_firwin_design`: build a linear-phase filter from gain control
/// points (freq normalized so that Nyquist == 1; gains are 0/1).
pub fn firwin_design(n: usize, freq: &[f64], gain: &[f64]) -> Vec<f64> {
    let mut h = vec![0.0; n];
    let mut prev_freq = *freq.last().unwrap();
    let mut prev_gain = *gain.last().unwrap();
    if prev_gain == 1.0 {
        h[n / 2] = 1.0;
    }
    for i in (0..freq.len() - 1).rev() {
        let this_freq = freq[i];
        let this_gain = gain[i];
        if this_gain != prev_gain {
            let transition = (prev_freq - this_freq) / 2.0;
            let mut this_n = (LENGTH_FACTOR_HAMMING / transition).round() as usize;
            this_n += 1 - this_n % 2;
            let this_n = this_n.min(n - (1 - n % 2));
            let this_h = firwin_lowpass(this_n, (prev_freq + this_freq) / 2.0);
            let offset = (n - this_n) / 2;
            for (k, v) in this_h.iter().enumerate() {
                if this_gain == 0.0 {
                    h[offset + k] -= v;
                } else {
                    h[offset + k] += v;
                }
            }
        }
        prev_gain = this_gain;
        prev_freq = this_freq;
    }
    h
}

#[derive(Clone, Debug)]
pub struct FirFilter {
    pub h: Vec<f64>,
}

/// Design an MNE-default FIR filter (zero-phase, hamming window, firwin design,
/// "auto" transition bandwidths and length).
pub fn design_filter(sfreq: f64, l_freq: Option<f64>, h_freq: Option<f64>) -> Option<FirFilter> {
    design_filter_tb(sfreq, l_freq, h_freq, None, None)
}

/// As `design_filter`, with explicit transition bandwidths (MNE
/// `l_trans_bandwidth` / `h_trans_bandwidth`; None = "auto").
pub fn design_filter_tb(sfreq: f64, l_freq: Option<f64>, h_freq: Option<f64>, l_tb: Option<f64>, h_tb: Option<f64>) -> Option<FirFilter> {
    let nyq = sfreq / 2.0;
    let l_freq = l_freq.filter(|&f| f > 0.0);
    let h_freq = h_freq.filter(|&f| f < nyq);
    if l_freq.is_none() && h_freq.is_none() {
        return None;
    }
    let l_trans = l_freq.map(|l| l_tb.unwrap_or((0.25 * l).max(2.0)).min(l));
    let h_trans = h_freq.map(|h| h_tb.unwrap_or((0.25 * h).max(2.0)).min(nyq - h));
    let min_trans = l_trans.unwrap_or(f64::INFINITY).min(h_trans.unwrap_or(f64::INFINITY));
    let mut n = (LENGTH_FACTOR_HAMMING / min_trans * sfreq).ceil() as usize;
    n += (n - 1) % 2;
    let (mut freq, mut gain): (Vec<f64>, Vec<f64>);
    match (l_freq, h_freq) {
        (None, Some(h)) => {
            let hs = h + h_trans.unwrap();
            freq = vec![0.0, h, hs];
            gain = vec![1.0, 1.0, 0.0];
            if hs != nyq {
                freq.push(nyq);
                gain.push(0.0);
            }
        }
        (Some(l), None) => {
            let ls = l - l_trans.unwrap();
            freq = vec![ls, l, nyq];
            gain = vec![0.0, 1.0, 1.0];
            if ls != 0.0 {
                freq.insert(0, 0.0);
                gain.insert(0, 0.0);
            }
        }
        (Some(l), Some(h)) => {
            let ls = l - l_trans.unwrap();
            let hs = h + h_trans.unwrap();
            freq = vec![ls, l, h, hs];
            gain = vec![0.0, 1.0, 1.0, 0.0];
            if hs != nyq {
                freq.push(nyq);
                gain.push(0.0);
            }
            if ls != 0.0 {
                freq.insert(0, 0.0);
                gain.insert(0, 0.0);
            }
        }
        _ => unreachable!(),
    }
    let fnorm: Vec<f64> = freq.iter().map(|f| f / nyq).collect();
    Some(FirFilter { h: firwin_design(n, &fnorm, &gain) })
}

/// Band-stop (notch) filter at `freqs` with stop width `width` (Hz) and 1 Hz transitions.
pub fn design_notch(sfreq: f64, freqs: &[f64], width: Option<f64>) -> Option<FirFilter> {
    let nyq = sfreq / 2.0;
    let tb = 1.0;
    let mut freq = vec![0.0];
    let mut gain = vec![1.0];
    let mut any = false;
    for &f in freqs {
        let w = width.unwrap_or(f / 200.0).max(0.5);
        let s1 = f - w / 2.0;
        let s2 = f + w / 2.0;
        if s2 + tb >= nyq || s1 - tb <= 0.0 {
            continue;
        }
        any = true;
        freq.extend_from_slice(&[s1 - tb, s1, s2, s2 + tb]);
        gain.extend_from_slice(&[1.0, 0.0, 0.0, 1.0]);
    }
    if !any {
        return None;
    }
    freq.push(nyq);
    gain.push(1.0);
    let mut n = (LENGTH_FACTOR_HAMMING / tb * sfreq).ceil() as usize;
    n += (n - 1) % 2;
    let fnorm: Vec<f64> = freq.iter().map(|f| f / nyq).collect();
    Some(FirFilter { h: firwin_design(n, &fnorm, &gain) })
}

/// Apply a linear-phase FIR filter with zero phase (delay compensated), using
/// MNE's "reflect_limited" edge padding. Operates in place on each row.
pub fn apply_fir_zero_phase(data: &mut [f32], n_times: usize, filt: &FirFilter) {
    let h = &filt.h;
    let nh = h.len();
    let n_edge = nh.min(n_times).saturating_sub(1);
    let padded = n_times + 2 * n_edge;
    let n_fft = next_fast_len(padded + nh - 1);
    let mut planner = FftPlanner::<f64>::new();
    let fwd = planner.plan_fft_forward(n_fft);
    let inv = planner.plan_fft_inverse(n_fft);
    // spectrum of h
    let mut hf: Vec<Complex64> = vec![Complex64::new(0.0, 0.0); n_fft];
    for (i, v) in h.iter().enumerate() {
        hf[i].re = *v;
    }
    fwd.process(&mut hf);
    let delay = (nh - 1) / 2;
    data.par_chunks_mut(n_times).for_each(|row| {
        let mut buf = vec![Complex64::new(0.0, 0.0); n_fft];
        let x0 = row[0] as f64;
        let x1 = row[n_times - 1] as f64;
        // left reflect: 2*x[0] - x[n_edge..1]
        for k in 0..n_edge {
            let src = n_edge - k; // n_edge .. 1
            buf[k].re = 2.0 * x0 - row[src.min(n_times - 1)] as f64;
        }
        for k in 0..n_times {
            buf[n_edge + k].re = row[k] as f64;
        }
        for k in 0..n_edge {
            let src = n_times as isize - 2 - k as isize;
            let src = src.max(0) as usize;
            buf[n_edge + n_times + k].re = 2.0 * x1 - row[src] as f64;
        }
        fwd.process(&mut buf);
        for (b, hh) in buf.iter_mut().zip(hf.iter()) {
            *b *= hh;
        }
        inv.process(&mut buf);
        let scale = 1.0 / n_fft as f64;
        for k in 0..n_times {
            row[k] = (buf[n_edge + k + delay].re * scale) as f32;
        }
    });
}

/// Zero-phase FIR filtering of one f64 signal (same edge handling as
/// `apply_fir_zero_phase`: odd reflection by the filter length).
pub fn fir_zero_phase_f64(row: &mut [f64], filt: &FirFilter) {
    let n_times = row.len();
    if n_times == 0 {
        return;
    }
    let h = &filt.h;
    let nh = h.len();
    let n_edge = nh.min(n_times).saturating_sub(1);
    let padded = n_times + 2 * n_edge;
    let n_fft = next_fast_len(padded + nh - 1);
    let mut planner = FftPlanner::<f64>::new();
    let fwd = planner.plan_fft_forward(n_fft);
    let inv = planner.plan_fft_inverse(n_fft);
    let mut hf: Vec<Complex64> = vec![Complex64::new(0.0, 0.0); n_fft];
    for (i, v) in h.iter().enumerate() {
        hf[i].re = *v;
    }
    fwd.process(&mut hf);
    let delay = (nh - 1) / 2;
    let mut buf = vec![Complex64::new(0.0, 0.0); n_fft];
    let (x0, x1) = (row[0], row[n_times - 1]);
    for k in 0..n_edge {
        buf[k].re = 2.0 * x0 - row[(n_edge - k).min(n_times - 1)];
    }
    for k in 0..n_times {
        buf[n_edge + k].re = row[k];
    }
    for k in 0..n_edge {
        let src = (n_times as isize - 2 - k as isize).max(0) as usize;
        buf[n_edge + n_times + k].re = 2.0 * x1 - row[src];
    }
    fwd.process(&mut buf);
    for (b, hh) in buf.iter_mut().zip(hf.iter()) {
        *b *= hh;
    }
    inv.process(&mut buf);
    let scale = 1.0 / n_fft as f64;
    for k in 0..n_times {
        row[k] = buf[n_edge + k + delay].re * scale;
    }
}

pub fn next_fast_len(n: usize) -> usize {
    // smallest 2^a 3^b 5^c >= n
    let mut best = usize::MAX;
    let mut p2 = 1usize;
    while p2 < 2 * n.max(1) {
        let mut p3 = p2;
        while p3 < 2 * n.max(1) {
            let mut p5 = p3;
            while p5 < n {
                p5 *= 5;
            }
            if p5 < best {
                best = p5;
            }
            p3 *= 3;
            if p3 >= n && p3 < best {
                best = p3;
            }
        }
        p2 *= 2;
        if p2 >= n && p2 < best {
            best = p2;
        }
    }
    best.max(1)
}

/// FFT-based resampling of each row (like scipy.signal.resample / MNE with
/// npad and reflect-limited padding). Returns new data and new n_times.
pub fn resample(data: &[f32], n_chan: usize, n_times: usize, up: f64, down: f64) -> (Vec<f32>, usize) {
    // pad to reduce edge effects
    let npad = (n_times / 20).max(100).min(n_times.saturating_sub(1));
    resample_pad(data, n_chan, n_times, up, down, npad)
}

/// [`resample`] with an explicit reflect-limited padding (0 = plain FFT
/// resampling, as MNE's `resample(npad=0)` / scipy.signal.resample).
pub fn resample_pad(data: &[f32], n_chan: usize, n_times: usize, up: f64, down: f64, npad: usize) -> (Vec<f32>, usize) {
    let ratio = up / down;
    let new_n = ((n_times as f64) * ratio).round() as usize;
    let padded = n_times + 2 * npad;
    let new_padded = ((padded as f64) * ratio).round() as usize;
    let mut planner = FftPlanner::<f64>::new();
    let fwd = planner.plan_fft_forward(padded);
    let inv = planner.plan_fft_inverse(new_padded);
    let out_pad = (npad as f64 * ratio).round() as usize;
    let mut out = vec![0f32; n_chan * new_n];
    out.par_chunks_mut(new_n).enumerate().for_each(|(c, orow)| {
        let row = &data[c * n_times..(c + 1) * n_times];
        let mut buf = vec![Complex64::new(0.0, 0.0); padded];
        let x0 = row[0] as f64;
        let x1 = row[n_times - 1] as f64;
        for k in 0..npad {
            buf[k].re = 2.0 * x0 - row[(npad - k).min(n_times - 1)] as f64;
            buf[npad + n_times + k].re =
                2.0 * x1 - row[(n_times as isize - 2 - k as isize).max(0) as usize] as f64;
        }
        for k in 0..n_times {
            buf[npad + k].re = row[k] as f64;
        }
        fwd.process(&mut buf);
        let mut nb = vec![Complex64::new(0.0, 0.0); new_padded];
        let m = padded.min(new_padded);
        let half = m / 2;
        for k in 0..=half {
            if k < padded && k < new_padded {
                nb[k] = buf[k];
            }
        }
        for k in 1..(m - half) {
            nb[new_padded - k] = buf[padded - k];
        }
        if m % 2 == 0 && new_padded != padded {
            // split Nyquist bin
            if new_padded > padded {
                nb[half] = buf[half] * 0.5;
                nb[new_padded - half] = buf[half] * 0.5;
            } else {
                nb[half] = buf[half] + buf[padded - half];
            }
        }
        inv.process(&mut nb);
        let scale = 1.0 / padded as f64;
        for k in 0..new_n {
            orow[k] = (nb[(out_pad + k).min(new_padded - 1)].re * scale) as f32;
        }
    });
    (out, new_n)
}

/// Welch PSD per row. Returns (freqs, psd[ch * nfreq + f]) in units²/Hz.
pub fn psd_welch(data: &[f32], n_chan: usize, n_times: usize, sfreq: f64, n_fft: usize, fmin: f64, fmax: f64) -> (Vec<f64>, Vec<f64>) {
    let n_fft = n_fft.min(n_times).max(8);
    let win = hamming_periodic(n_fft);
    let wss: f64 = win.iter().map(|w| w * w).sum();
    let n_seg = n_times / n_fft;
    let n_freq_full = n_fft / 2 + 1;
    let freqs_full: Vec<f64> = (0..n_freq_full).map(|k| k as f64 * sfreq / n_fft as f64).collect();
    let keep: Vec<usize> = (0..n_freq_full).filter(|&k| freqs_full[k] >= fmin && freqs_full[k] <= fmax).collect();
    let nf = keep.len();
    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(n_fft);
    let mut out = vec![0.0; n_chan * nf];
    out.par_chunks_mut(nf.max(1)).enumerate().for_each(|(c, orow)| {
        if nf == 0 {
            return;
        }
        let row = &data[c * n_times..(c + 1) * n_times];
        let mut acc = vec![0.0; n_freq_full];
        let mut buf = vec![Complex64::new(0.0, 0.0); n_fft];
        for s in 0..n_seg.max(1) {
            let seg = &row[s * n_fft..(s * n_fft + n_fft).min(n_times)];
            let mean: f64 = seg.iter().map(|&v| v as f64).sum::<f64>() / seg.len() as f64;
            for k in 0..n_fft {
                let v = if k < seg.len() { seg[k] as f64 - mean } else { 0.0 };
                buf[k] = Complex64::new(v * win[k], 0.0);
            }
            fft.process(&mut buf);
            for k in 0..n_freq_full {
                acc[k] += buf[k].norm_sqr();
            }
        }
        let scale = 1.0 / (sfreq * wss * n_seg.max(1) as f64);
        for (j, &k) in keep.iter().enumerate() {
            let mut v = acc[k] * scale;
            if k != 0 && !(n_fft % 2 == 0 && k == n_fft / 2) {
                v *= 2.0;
            }
            orow[j] = v;
        }
    });
    (keep.iter().map(|&k| freqs_full[k]).collect(), out)
}

/// Analytic signal (Hilbert transform) of a real signal.
pub fn hilbert(x: &[f64], planner: &mut FftPlanner<f64>) -> Vec<Complex64> {
    let n = x.len();
    let fwd = planner.plan_fft_forward(n);
    let inv = planner.plan_fft_inverse(n);
    let mut buf: Vec<Complex64> = x.iter().map(|&v| Complex64::new(v, 0.0)).collect();
    fwd.process(&mut buf);
    let mut h = vec![0.0; n];
    if n % 2 == 0 {
        h[0] = 1.0;
        h[n / 2] = 1.0;
        for v in h.iter_mut().take(n / 2).skip(1) {
            *v = 2.0;
        }
    } else {
        h[0] = 1.0;
        for v in h.iter_mut().take((n + 1) / 2).skip(1) {
            *v = 2.0;
        }
    }
    for (b, hh) in buf.iter_mut().zip(h.iter()) {
        *b *= *hh;
    }
    inv.process(&mut buf);
    let s = 1.0 / n as f64;
    buf.iter().map(|c| c * s).collect()
}

/// Find events on a stim channel (MNE `find_events` default: onsets of
/// non-zero steps, consecutive=True semantics simplified to "value changes to non-zero").
pub fn find_events(stim: &[f32], first_samp: i64, min_duration: usize) -> Vec<[i64; 3]> {
    let mut ev = vec![];
    let mut prev = 0i64;
    let mut i = 0usize;
    while i < stim.len() {
        let v = stim[i].round() as i64;
        if v != prev && v > 0 {
            // ensure it persists for min_duration samples
            let ok = (0..min_duration.max(1)).all(|k| i + k >= stim.len() || stim[i + k].round() as i64 == v);
            if ok {
                ev.push([i as i64 + first_samp, prev, v]);
            }
        }
        prev = v;
        i += 1;
    }
    ev
}
