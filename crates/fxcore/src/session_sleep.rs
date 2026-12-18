//! Sleep analysis through the session: hypnogram (from EDF+ annotations or a
//! separate file), per-epoch spectrogram and band power, spindle and slow-wave
//! detection (YASA algorithms) per channel, densities per stage, averaged
//! event waveforms and sleep statistics.

use crate::session::{Res, Session};
use crate::signal;
use crate::sleep::{self, SpindleOptions, SwOptions};
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::{json, Value};

#[derive(Deserialize)]
#[serde(default)]
pub struct SleepRequest {
    /// channel names (empty: central EEG channels, else the first EEG channels)
    pub channels: Vec<String>,
    pub epoch: f64,
    /// stages included in the detections (YASA default: spindles N1–N3, slow waves N2–N3)
    pub include_sp: Vec<i8>,
    pub include_sw: Vec<i8>,
    pub spindles: SpindleOptions,
    pub sw: SwOptions,
    pub fmax: f64,
}
impl Default for SleepRequest {
    fn default() -> Self {
        SleepRequest { channels: vec![], epoch: 30.0, include_sp: vec![1, 2, 3], include_sw: vec![2, 3], spindles: Default::default(), sw: Default::default(), fmax: 30.0 }
    }
}

const BANDS: [(&str, f64, f64); 5] = [("delta", 0.5, 4.0), ("theta", 4.0, 8.0), ("alpha", 8.0, 12.0), ("sigma", 12.0, 16.0), ("beta", 16.0, 30.0)];
const STAGES: [&str; 5] = ["W", "N1", "N2", "N3", "REM"];

impl Session {
    /// Hypnogram from a separate file: EDF+ annotations (Sleep-EDF style) or text
    /// (one stage per line or per row; W/N1/N2/N3/R or 0–4, optional header).
    pub fn sleep_load_hypnogram(&mut self, buf: &[u8], epoch: f64) -> Res<Value> {
        let n_ep = ((self.n_times as f64 / self.sfreq) / epoch).floor().max(1.0) as usize;
        let h = if buf.len() > 256 && buf.starts_with(b"0       ") {
            let (_, ann) = crate::eegio::read_edf(buf)?;
            let a: Vec<(f64, f64, String)> = ann.into_iter().map(|a| (a.onset, a.duration, a.desc)).collect();
            sleep::hypnogram_from_annotations(&a, epoch, n_ep)
        } else {
            let txt = String::from_utf8_lossy(buf);
            let mut v = vec![];
            for line in txt.lines() {
                let cell = line.split(|c| c == ',' || c == '\t' || c == ';').map(str::trim).filter(|c| !c.is_empty()).last().unwrap_or("");
                if cell.is_empty() {
                    continue;
                }
                let c = sleep::stage_code(cell);
                if c == -2 && v.is_empty() && cell.chars().any(|ch| ch.is_ascii_alphabetic()) && !matches!(cell.to_ascii_uppercase().as_str(), "UNS" | "UNSCORED" | "?") {
                    continue; // header
                }
                v.push(c);
            }
            v.resize(n_ep, -2);
            v
        };
        let scored = h.iter().filter(|&&c| c >= 0).count();
        if scored == 0 {
            return Err("no sleep stages found in the hypnogram file".into());
        }
        self.hypnogram = Some((epoch, h.clone()));
        self.sleepfm.scored = None;
        Ok(json!({"epoch": epoch, "n_epochs": h.len(), "n_scored": scored, "hypnogram": h}))
    }

    fn sleep_channels(&self, names: &[String]) -> Res<Vec<usize>> {
        let info = self.info.as_ref().ok_or("load a recording first")?;
        if !names.is_empty() {
            return names.iter().map(|n| info.chs.iter().position(|c| &c.name == n).ok_or(format!("no channel {n}"))).collect();
        }
        let eeg: Vec<usize> = info.chs.iter().enumerate().filter(|(_, c)| c.type_str() == "eeg" && !info.bads.contains(&c.name)).map(|(i, _)| i).collect();
        if eeg.is_empty() {
            return Err("no EEG channels".into());
        }
        let central: Vec<usize> = eeg.iter().cloned().filter(|&c| {
            let n = crate::session_eeg::canon_name(&info.chs[c].name);
            matches!(n.as_str(), "C3" | "C4" | "CZ" | "FPZ-CZ" | "FZ" | "PZ-OZ") || n.starts_with("C3") || n.starts_with("C4")
        }).take(4).collect();
        Ok(if central.is_empty() { eeg.into_iter().take(4).collect() } else { central })
    }

    pub fn sleep_analyze(&mut self, req: &SleepRequest) -> Res<Value> {
        let t0 = crate::clock::now_ms();
        let chans = self.sleep_channels(&req.channels)?;
        let info = self.info.as_ref().unwrap();
        let sf = self.sfreq;
        let n = self.n_times;
        let ep_n = (req.epoch * sf).round() as usize;
        let n_ep = (n / ep_n.max(1)).max(1);
        // hypnogram: loaded file, else EDF+ annotations
        let hyp: Option<Vec<i8>> = match &self.hypnogram {
            Some((e, h)) if (*e - req.epoch).abs() < 1e-9 => Some(h.clone()),
            _ => {
                let h = sleep::hypnogram_from_annotations(&self.annotations, req.epoch, n_ep);
                if h.iter().any(|&c| c >= 0) { Some(h) } else { None }
            }
        };
        let stage_at = |i: usize| -> i8 { hyp.as_ref().map_or(-2, |h| h.get(i / ep_n.max(1)).cloned().unwrap_or(-2)) };
        let mask_for = |inc: &[i8]| -> Option<Vec<bool>> { hyp.as_ref().map(|_| (0..n).map(|i| inc.contains(&stage_at(i))).collect()) };
        let mask_sp = mask_for(&req.include_sp);
        let mask_sw = mask_for(&req.include_sw);
        // µV signals
        let sig: Vec<Vec<f64>> = chans
            .iter()
            .map(|&c| {
                let sc = if info.chs[c].type_str() == "eeg" || info.chs[c].unit == crate::fif::FIFF_UNIT_V { 1e6 } else { 1.0 };
                self.data[c * n..(c + 1) * n].iter().map(|&v| v as f64 * sc).collect()
            })
            .collect();
        // per-epoch Welch spectrum (4 s Hamming) of the mean over channels
        let nfft = ((4.0 * sf) as usize).min(ep_n).max(8);
        let mut spec = vec![];
        let mut freqs = vec![];
        let mut band = vec![vec![0.0; n_ep]; BANDS.len()];
        for e in 0..n_ep {
            let a = e * ep_n;
            let seg: Vec<f32> = sig.iter().flat_map(|s| s[a..a + ep_n].iter().map(|&v| v as f32)).collect();
            let (f, p) = signal::psd_welch(&seg, sig.len(), ep_n, sf, nfft, 0.0, req.fmax.min(sf / 2.0));
            let nf = f.len();
            let mean: Vec<f64> = (0..nf).map(|k| (0..sig.len()).map(|c| p[c * nf + k]).sum::<f64>() / sig.len() as f64).collect();
            let tot: f64 = (0..nf).filter(|&k| f[k] >= 0.5 && f[k] < 30.0).map(|k| mean[k]).sum();
            for (b, (_, lo, hi)) in BANDS.iter().enumerate() {
                band[b][e] = (0..nf).filter(|&k| f[k] >= *lo && f[k] < *hi).map(|k| mean[k]).sum::<f64>() / tot.max(1e-300);
            }
            spec.push(mean.iter().map(|v| (10.0 * v.max(1e-30).log10()) as f32).collect::<Vec<f32>>());
            freqs = f;
        }
        // detections per channel (in parallel)
        let det: Vec<(Vec<sleep::Spindle>, Vec<sleep::SlowWave>)> = sig
            .par_iter()
            .map(|x| (sleep::spindles_detect(x, sf, mask_sp.as_deref(), &req.spindles), sleep::sw_detect(x, sf, mask_sw.as_deref(), &req.sw)))
            .collect();
        // averaged waveforms (broadband, µV) around spindle peaks (±1 s) and SW negative peaks (±2 s)
        let avg = |x: &[f64], centers: &[f64], half: f64| -> Vec<f64> {
            let h = (half * sf).round() as i64;
            let mut acc = vec![0.0; (2 * h + 1) as usize];
            let mut k = 0.0;
            for &c in centers {
                let ci = (c * sf).round() as i64;
                if ci - h < 0 || ci + h >= n as i64 {
                    continue;
                }
                for j in -h..=h {
                    acc[(j + h) as usize] += x[(ci + j) as usize];
                }
                k += 1.0;
            }
            if k > 0.0 {
                acc.iter_mut().for_each(|v| *v /= k);
            }
            acc
        };
        let stage_min: Vec<f64> = (0..5).map(|s| hyp.as_ref().map_or(0.0, |h| h.iter().filter(|&&c| c == s as i8).count() as f64 * req.epoch / 60.0)).collect();
        let total_min = n as f64 / sf / 60.0;
        let mut per_chan = vec![];
        for (ci, (sp, sw)) in det.iter().enumerate() {
            let sp_st: Vec<i8> = sp.iter().map(|s| stage_at((s.start * sf) as usize)).collect();
            let sw_st: Vec<i8> = sw.iter().map(|s| stage_at((s.start * sf) as usize)).collect();
            let dens = |st: &[i8], inc: &[i8]| -> Value {
                if hyp.is_none() {
                    return json!({"all": st.len() as f64 / total_min});
                }
                let mut o = serde_json::Map::new();
                for s in inc {
                    let m = stage_min[*s as usize];
                    o.insert(STAGES[*s as usize].into(), json!(if m > 0.0 { st.iter().filter(|&&x| x == *s).count() as f64 / m } else { 0.0 }));
                }
                Value::Object(o)
            };
            let sp_peaks: Vec<f64> = sp.iter().map(|s| s.peak).collect();
            let sw_peaks: Vec<f64> = sw.iter().map(|s| s.neg_peak).collect();
            per_chan.push(json!({
                "name": info.chs[chans[ci]].name,
                "spindles": sp, "spindle_stage": sp_st, "slow_waves": sw, "sw_stage": sw_st,
                "spindle_density": dens(&sp_st, &req.include_sp), "sw_density": dens(&sw_st, &req.include_sw),
                "spindle_avg": avg(&sig[ci], &sp_peaks, 1.0), "sw_avg": avg(&sig[ci], &sw_peaks, 2.0),
            }));
        }
        let stats = hyp.as_ref().map(|h| json!(sleep::sleep_statistics(h, req.epoch)));
        Ok(json!({
            "ms": crate::clock::now_ms() - t0, "sfreq": sf, "epoch": req.epoch, "n_epochs": n_ep,
            "hypnogram": hyp, "stats": stats,
            "freqs": freqs, "spectrogram": spec,
            "bands": BANDS.iter().map(|b| b.0).collect::<Vec<_>>(), "band_power": band,
            "channels": per_chan,
        }))
    }
}
