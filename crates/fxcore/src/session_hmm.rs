//! Session glue for dynamic brain-state models (fxcore::hmm): continuous data →
//! parcel (or sensor) time courses → TDE-PCA or amplitude envelopes → HMM →
//! state time courses, summary statistics, state power maps and coherence
//! networks.

use crate::hmm::{self, FitOptions, FitResult, HmmParams, Series};
use crate::session::{sensor_cov, Res, Session, SpectrumRequest};
use crate::signal;
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::{json, Value};

fn now_ms() -> f64 {
    crate::clock::now_ms()
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct HmmRequest {
    /// "parcels" (source space, needs anatomy + coregistration) or "sensors"
    pub data: String,
    pub atlas: usize,
    /// sensor type in sensor mode: "mag" | "grad" | "eeg"
    pub sensor: String,
    /// "tde" (time-delay embedded, zero-mean states) or "ae" (amplitude envelope, learned means)
    pub mode: String,
    pub tmin: f64,
    pub tmax: f64,
    /// band-pass applied before everything else
    pub fmin: f64,
    pub fmax: f64,
    /// target sampling rate after decimation
    pub fs: f64,
    pub n_emb: usize,
    /// 0 = automatic (2 x channels, at most 120)
    pub n_pca: usize,
    /// AE moving-average window (s)
    pub ae_win: f64,
    pub inverse: String,
    pub snr: f64,
    /// symmetric orthogonalisation of parcel time courses (leakage correction)
    pub orth: bool,
    /// state spectra frequency range
    pub spec_fmin: f64,
    pub spec_fmax: f64,
}

impl Default for HmmRequest {
    fn default() -> Self {
        HmmRequest {
            data: "parcels".into(),
            atlas: 0,
            sensor: "mag".into(),
            mode: "tde".into(),
            tmin: 0.0,
            tmax: 1e9,
            fmin: 1.0,
            fmax: 45.0,
            fs: 250.0,
            n_emb: 15,
            n_pca: 0,
            ae_win: 0.1,
            inverse: "MNE".into(),
            snr: 3.0,
            orth: true,
            spec_fmin: 1.0,
            spec_fmax: 45.0,
        }
    }
}

pub struct HmmState {
    pub req: HmmRequest,
    pub channels: Vec<String>,
    pub colors: Vec<[u8; 3]>,
    /// all-channel indices for each analysed sensor (sensor mode, for topomaps)
    pub sensor_ch: Vec<usize>,
    /// standardised channel data at `fs` (T0 x C)
    pub chan: Series,
    /// model input (embedded / envelope, standardised)
    pub prep: Series,
    /// row r of `prep` is sample r + offset of `chan`
    pub offset: usize,
    pub fs: f64,
    pub t0: f64,
    pub explained: f64,
    pub fit: Option<FitResult>,
    pub device: String,
    pub topos: Vec<Vec<f32>>,
}

impl Session {
    /// Continuous MEG data → band-passed, decimated channel time courses for the HMM.
    pub fn hmm_prepare(&mut self, req: &HmmRequest) -> Res<Value> {
        let t0 = now_ms();
        if self.n_times == 0 {
            return Err("load a recording first".into());
        }
        let sf = self.sfreq;
        let s0 = ((req.tmin.max(0.0) * sf) as usize).min(self.n_times);
        let s1 = ((req.tmax * sf) as usize).min(self.n_times);
        if s1 <= s0 + (10.0 * sf) as usize {
            return Err("the HMM needs at least 10 s of continuous data".into());
        }
        let n = s1 - s0;
        let info = self.info.as_ref().ok_or("no recording")?;
        let parcels = req.data == "parcels";
        // channel rows to read
        let rows: Vec<usize> = if parcels {
            self.meg_picks.clone()
        } else {
            let kind = req.sensor.as_str();
            let p: Vec<usize> = info.pick_str(kind).into_iter().filter(|&c| !info.bads.contains(&info.chs[c].name)).collect();
            if p.is_empty() {
                return Err(format!("no good {kind} channels"));
            }
            p
        };
        let mut x = Vec::with_capacity(rows.len() * n);
        for &c in &rows {
            x.extend_from_slice(&self.data[c * self.n_times + s0..c * self.n_times + s1]);
        }
        let dec = ((sf / req.fs.max(1.0)).floor() as usize).max(1);
        let fs = sf / dec as f64;
        let fmax = req.fmax.min(fs / 2.5);
        if let Some(f) = signal::design_filter(sf, Some(req.fmin).filter(|v| *v > 0.0), Some(fmax)) {
            signal::apply_fir_zero_phase(&mut x, n, &f);
        }
        let nd = n / dec;
        let mut xd: Vec<f32> = (0..rows.len()).flat_map(|c| { let x = &x; (0..nd).map(move |t| x[c * n + t * dec]) }).collect();
        drop(x);
        let (channels, colors, sensor_ch, nc) = if parcels {
            let a = self.atlases.get(req.atlas).ok_or("no atlas: build the anatomy first")?.clone();
            let n_surf = self.anat.as_ref().ok_or("no anatomy: segment the MRI first")?.src.n_surf;
            let mixed = a.has_volume(n_surf);
            self.ensure_inverse(0.2, Some(0.8), mixed)?;
            let lk = if mixed {
                let sp = SpectrumRequest { atlas: req.atlas, source: "raw".into(), tmin: req.tmin, tmax: req.tmax, fmin: req.fmin, fmax, seg_len: 2.0, inverse: req.inverse.clone(), snr: req.snr, flip: true, mixed: true, ..Default::default() };
                let (segs, _, _) = self.sensor_segments(&sp)?;
                let c = sensor_cov(&segs, self.meg_picks.len());
                self.label_kernel(&a, &req.inverse, req.snr, true, Some(&c))?
            } else {
                self.label_kernel(&a, &req.inverse, req.snr, true, None)?
            };
            let nl = a.labels.len();
            let nm = self.meg_picks.len();
            let mut lt = vec![0f32; nl * nd];
            lt.par_chunks_mut(nd).enumerate().for_each(|(l, row)| {
                let w = lk.row(l);
                for c in 0..nm {
                    let wc = w[c] as f32;
                    if wc == 0.0 {
                        continue;
                    }
                    let xr = &xd[c * nd..(c + 1) * nd];
                    for t in 0..nd {
                        row[t] += wc * xr[t];
                    }
                }
            });
            // drop empty parcels (no sources)
            let keep: Vec<usize> = (0..nl).filter(|&l| lt[l * nd..(l + 1) * nd].iter().any(|v| *v != 0.0)).collect();
            let mut y: Vec<f32> = keep.iter().flat_map(|&l| lt[l * nd..(l + 1) * nd].to_vec()).collect();
            if req.orth {
                hmm::symmetric_orthogonalise(&mut y, keep.len(), nd);
            }
            xd = y;
            (keep.iter().map(|&l| a.labels[l].clone()).collect::<Vec<_>>(), keep.iter().map(|&l| a.colors[l]).collect::<Vec<_>>(), vec![], keep.len())
        } else {
            (rows.iter().map(|&c| info.chs[c].name.clone()).collect(), vec![], rows.clone(), rows.len())
        };
        let mut chan = Series::from_channels(&xd, nc, nd);
        chan.standardize();
        // model input
        let (prep, offset, explained) = if req.mode == "ae" {
            let w = ((req.ae_win * fs).round() as usize).max(1);
            let mut e = hmm::amplitude_envelope(&chan, w);
            // sensor mode: many channels → PCA to 40 dims first
            if e.d > 40 {
                let (p, _, _) = hmm::pca(&e, 40);
                e = p;
            }
            e.standardize();
            (e, (w - 1) / 2, 1.0)
        } else {
            let mut base = chan.clone();
            if base.d > 40 {
                let (p, _, _) = hmm::pca(&base, 40);
                base = p;
                base.standardize();
            }
            let te = hmm::time_embed(&base, req.n_emb);
            let npca = if req.n_pca > 0 { req.n_pca } else { (2 * base.d).min(120) };
            let (mut p, _, ev) = hmm::pca(&te, npca);
            p.standardize();
            (p, (req.n_emb.max(1) - 1) / 2, ev)
        };
        let meta = json!({"channels": channels, "n_channels": nc, "fs": fs, "t": prep.t, "d": prep.d, "duration": prep.t as f64 / fs,
            "explained": explained, "mode": req.mode, "data": req.data, "ms": now_ms() - t0});
        self.hmm = Some(HmmState { req: req.clone(), channels, colors, sensor_ch, chan, prep, offset, fs, t0: s0 as f64 / sf, explained, fit: None, device: String::new(), topos: vec![] });
        Ok(meta)
    }

    /// Model input for the GPU fitter: (row-major data, T, D).
    pub fn hmm_series(&self) -> Res<(&[f64], usize, usize)> {
        let h = self.hmm.as_ref().ok_or("prepare the HMM data first")?;
        Ok((&h.prep.x, h.prep.t, h.prep.d))
    }

    /// Fit on the CPU (rayon threads) and summarise.
    pub fn hmm_fit(&mut self, o: &FitOptions, progress: &dyn Fn(&str, f64)) -> Res<Value> {
        let t0 = now_ms();
        let h = self.hmm.as_mut().ok_or("prepare the HMM data first")?;
        let mut o = o.clone();
        o.learn_means = h.req.mode == "ae";
        let r = hmm::fit(&h.prep, &o, progress);
        h.fit = Some(r);
        h.device = "CPU threads".into();
        self.hmm_summary(now_ms() - t0)
    }

    /// Install parameters fitted elsewhere (WebGPU) and summarise. The posterior
    /// state probabilities are recomputed here in f64.
    pub fn hmm_install(&mut self, p: HmmParams, history: Vec<f64>, init_ll: Vec<f64>, n_iter: usize, device: &str, fit_ms: f64) -> Res<Value> {
        let h = self.hmm.as_mut().ok_or("prepare the HMM data first")?;
        let ll = hmm::log_likelihoods(&h.prep, &p);
        let e = hmm::forward_backward(&ll, h.prep.t, p.k, &p.pi, &p.trans);
        h.fit = Some(FitResult { params: p, gamma: e.gamma, loglik: e.loglik, history, n_iter, init_logliks: init_ll });
        h.device = device.into();
        self.hmm_summary(fit_ms)
    }

    fn hmm_summary(&mut self, fit_ms: f64) -> Res<Value> {
        let t0 = now_ms();
        let topo = {
            let h = self.hmm.as_ref().unwrap();
            if h.req.data == "sensors" { self.topos.iter().find(|(k, _)| *k == h.req.sensor).map(|(_, t)| t) } else { None }
        };
        let n_ch_all = self.n_ch;
        let h = self.hmm.as_mut().unwrap();
        let r = h.fit.as_ref().unwrap();
        let k = r.params.k;
        let states = hmm::argmax_states(&r.gamma, k);
        let stats = hmm::summary_stats(&states, k, h.fs);
        // state-weighted multitaper spectra of the channel data aligned with the model rows
        let c = h.chan.d;
        let rows = Series { x: h.chan.x[h.offset * c..(h.offset + h.prep.t) * c].to_vec(), t: h.prep.t, d: c };
        let with_coh = h.req.data == "parcels" && c <= 400;
        let win = ((2.0 * h.fs) as usize).max(16);
        let sp = hmm::state_spectra_opt(&rows, &r.gamma, k, h.fs, win, 4.0, 7, h.req.spec_fmin, h.req.spec_fmax, with_coh);
        let nf = sp.freqs.len();
        // power maps: band-integrated PSD per channel and state; relative to the state mean (osl-dynamic)
        let df = if nf > 1 { sp.freqs[1] - sp.freqs[0] } else { 1.0 };
        let power: Vec<Vec<f64>> = (0..k).map(|j| (0..c).map(|ch| sp.psd[(j * c + ch) * nf..(j * c + ch + 1) * nf].iter().sum::<f64>() * df).collect()).collect();
        let mean_psd: Vec<Vec<f64>> = (0..k).map(|j| (0..nf).map(|f| (0..c).map(|ch| sp.psd[(j * c + ch) * nf + f]).sum::<f64>() / c as f64).collect()).collect();
        h.topos = match &topo {
            Some(t) => (0..k)
                .map(|j| {
                    let mu: Vec<f64> = (0..c).map(|ch| power.iter().map(|p| p[ch]).sum::<f64>() / k as f64).collect();
                    let mut v = vec![0.0; n_ch_all];
                    for (i, &ch) in h.sensor_ch.iter().enumerate() {
                        v[ch] = power[j][i] - mu[i];
                    }
                    t.render_sum(&v)
                })
                .collect(),
            None => vec![],
        };
        let coh: Vec<Vec<f32>> = (0..k).map(|j| sp.coh.get(j * c * c..(j + 1) * c * c).map(|s| s.iter().map(|v| *v as f32).collect()).unwrap_or_default()).collect();
        let out = json!({
            "k": k, "fs": h.fs, "t": h.prep.t, "t0": h.t0 + h.offset as f64 / h.fs, "duration": h.prep.t as f64 / h.fs,
            "mode": h.req.mode, "data": h.req.data, "sensor": h.req.sensor, "channels": h.channels, "colors": h.colors,
            "loglik": r.loglik, "history": r.history, "init_logliks": r.init_logliks, "n_iter": r.n_iter,
            "trans": r.params.trans, "pi": r.params.pi, "stats": stats, "explained": h.explained, "d": h.prep.d,
            "freqs": sp.freqs, "psd_mean": mean_psd, "power": power, "coh": coh, "device": h.device,
            "ms": {"fit": fit_ms, "summary": now_ms() - t0},
        });
        Ok(out)
    }

    /// Posterior state probabilities (T x K, f32).
    pub fn hmm_gamma(&self) -> Res<Vec<f32>> {
        let f = self.hmm.as_ref().and_then(|h| h.fit.as_ref()).ok_or("no HMM fit")?;
        Ok(f.gamma.iter().map(|v| *v as f32).collect())
    }

    /// Sensor-mode state power topomap (deviation from the state mean).
    pub fn hmm_topo(&self, k: usize) -> Res<Vec<f32>> {
        let h = self.hmm.as_ref().ok_or("no HMM")?;
        h.topos.get(k).cloned().ok_or_else(|| "no topomap (sensor mode only)".into())
    }
}
