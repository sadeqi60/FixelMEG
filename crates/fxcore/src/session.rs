//! End-to-end analysis session: the state machine behind the fixelMEG web app
//! (and the native CLI). Everything here is target-independent Rust.

use crate::anatomy::{self, Anatomy, Parcellation};
use crate::connectivity::{self as conn, ConnMatrix, ConnMethod, LabelData};
use crate::conform::{self, Conformed};
use crate::coreg::{self, CoregResult};
use crate::cov::{self, Covariance};
use crate::fif::{self, MeasInfo};
use crate::forward::BemModel;
use crate::geom::*;
use crate::inverse::{self, InverseOperator, InverseParams, Method, PickOri};
use crate::linalg::Mat;
use crate::mesh::Surface;
use crate::nifti;
use crate::preproc::{self, EpochParams, Epochs, Ica, IcaScores};
use crate::signal;
use crate::topomap::{self, Topo};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

pub type Res<T> = Result<T, String>;

fn now_ms() -> f64 {
    crate::clock::now_ms()
}

#[derive(Serialize, Clone)]
pub struct ChanOut {
    pub name: String,
    pub kind: String,
    pub bad: bool,
}

pub struct Evoked {
    pub name: String,
    pub data: Vec<f32>, // n_ch(all) x nt
    pub nave: usize,
    pub n_rejected: usize,
    pub nt: usize,
    pub tmin: f64,
}

pub struct Stc {
    pub data: Vec<f32>, // n_src x nt
    pub n_src: usize,
    pub nt: usize,
    pub tmin: f64,
    pub tstep: f64,
    pub signed: bool,
    pub method: String,
    pub cond: String,
}

#[derive(Default)]
pub struct Session {
    pub info: Option<MeasInfo>,
    pub sfreq: f64,
    pub first_samp: i64,
    pub n_times: usize,
    pub n_ch: usize,
    pub data: Vec<f32>,
    pub filter_desc: String,
    pub ica: Option<Ica>,
    pub ica_scores: Option<IcaScores>,
    pub ica_applied: Vec<usize>,
    pub events: Vec<[i64; 3]>,
    pub epochs: Vec<(String, Epochs)>,
    pub evokeds: Vec<Evoked>,
    pub noise_cov: Option<Covariance>,
    pub conformed: Option<Conformed>,
    pub labels: Option<Vec<u8>>,
    pub anat: Option<Anatomy>,
    pub atlases: Vec<Parcellation>,
    pub head_mri: Option<Transform>,
    pub coreg: Option<CoregResult>,
    pub meg_picks: Vec<usize>,
    pub gain: Option<Mat>,
    pub inv: Option<InverseOperator>,
    pub stc: Option<Stc>,
    pub topos: Vec<(String, Topo)>,
    pub last_conn: Option<(ConnMatrix, usize)>,
    pub dk_colors: Vec<[u8; 3]>,
    pub dicom: Option<crate::dicom::DicomSet>,
    pub native_affine: Option<[[f64; 4]; 4]>,
    pub ggseg_cache: Vec<(usize, Value)>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub struct FilterParams {
    pub l_freq: Option<f64>,
    pub h_freq: Option<f64>,
    pub notch: Vec<f64>,
}

#[derive(Deserialize)]
#[serde(default)]
pub struct EpochRequest {
    /// condition name -> event ids
    pub conditions: Vec<(String, Vec<i64>)>,
    pub tmin: f64,
    pub tmax: f64,
    pub baseline: Option<(f64, f64)>,
    pub reject_grad: Option<f64>,
    pub reject_mag: Option<f64>,
    pub reject_eeg: Option<f64>,
    pub reject_eog: Option<f64>,
}
impl Default for EpochRequest {
    fn default() -> Self {
        let d = EpochParams::default();
        EpochRequest { conditions: vec![], tmin: d.tmin, tmax: d.tmax, baseline: d.baseline, reject_grad: d.reject[0], reject_mag: d.reject[1], reject_eeg: d.reject[2], reject_eog: d.reject[3] }
    }
}

#[derive(Deserialize)]
#[serde(default)]
pub struct InverseRequest {
    pub method: String,
    pub snr: f64,
    pub loose: f64,
    pub depth: Option<f64>,
    pub pick_ori: String,
    pub condition: usize,
    pub lcmv_reg: f64,
}
impl Default for InverseRequest {
    fn default() -> Self {
        InverseRequest { method: "dSPM".into(), snr: 3.0, loose: 0.2, depth: Some(0.8), pick_ori: "norm".into(), condition: 0, lcmv_reg: 0.05 }
    }
}

#[derive(Deserialize)]
#[serde(default)]
pub struct ConnRequest {
    pub atlas: usize,
    pub method: String,
    pub fmin: f64,
    pub fmax: f64,
    /// "epochs" (all conditions or `condition`) or "raw"
    pub source: String,
    pub condition: Option<usize>,
    pub tmin: f64,
    pub tmax: f64,
    pub seg_len: f64,
    pub inverse: String,
    pub snr: f64,
    pub density: f64,
    pub var_order: usize,
    pub sliding_win: Option<f64>,
    pub sliding_step: f64,
    pub flip: bool,
}
impl Default for ConnRequest {
    fn default() -> Self {
        ConnRequest {
            atlas: 0,
            method: "wpli".into(),
            fmin: 8.0,
            fmax: 13.0,
            source: "auto".into(),
            condition: None,
            tmin: 0.0,
            tmax: 120.0,
            seg_len: 2.0,
            inverse: "dSPM".into(),
            snr: 1.0,
            density: 0.15,
            var_order: 8,
            sliding_win: None,
            sliding_step: 1.0,
            flip: true,
        }
    }
}

fn type_code(c: &fif::ChannelInfo) -> u8 {
    match c.type_str() {
        "grad" => 0,
        "mag" => 1,
        "eeg" => 2,
        "eog" => 3,
        _ => 255,
    }
}

impl Session {
    pub fn new() -> Self {
        Session { dk_colors: vec![[200, 200, 200]; 68], ..Default::default() }
    }

    fn info(&self) -> Res<&MeasInfo> {
        self.info.as_ref().ok_or_else(|| "no MEG file loaded".to_string())
    }

    // ------------------------------------------------------------ MEG IO
    pub fn load_fif(&mut self, buf: &[u8]) -> Res<Value> {
        let t0 = now_ms();
        let raw = fif::RawFif::open(buf).map_err(|e| format!("{:?}", e))?;
        let data = raw.read_all(0, raw.n_times);
        let t1 = now_ms();
        let info = raw.info.clone();
        let mut out = self.install_raw(info, data, raw.first_samp, raw.n_times, None)?;
        out["read_ms"] = json!(t1 - t0);
        out["total_ms"] = json!(now_ms() - t0);
        out["format"] = json!("FIF");
        Ok(out)
    }

    /// Load a MATLAB recording (FieldTrip / EEGLAB / Brainstorm / plain matrix).
    pub fn load_mat(&mut self, buf: &[u8]) -> Res<Value> {
        let t0 = now_ms();
        let rec = crate::mat::import(buf)?;
        let t1 = now_ms();
        let ev = if rec.events.is_empty() { None } else { Some(rec.events.clone()) };
        let mut out = self.install_raw(rec.info, rec.data, 0, rec.n_times, ev)?;
        out["read_ms"] = json!(t1 - t0);
        out["total_ms"] = json!(now_ms() - t0);
        out["format"] = json!(rec.format);
        out["notes"] = json!(rec.notes);
        Ok(out)
    }

    /// Install a continuous recording (any source) and reset downstream state.
    pub fn install_raw(&mut self, info: MeasInfo, data: Vec<f32>, first_samp: i64, n_times: usize, events: Option<Vec<[i64; 3]>>) -> Res<Value> {
        if info.chs.is_empty() || n_times == 0 {
            return Err("the recording has no channels or no samples".into());
        }
        if data.len() != info.chs.len() * n_times {
            return Err("data size does not match channels x samples".into());
        }
        self.sfreq = info.sfreq;
        self.first_samp = first_samp;
        self.n_times = n_times;
        self.n_ch = info.chs.len();
        self.data = data;
        self.meg_picks = info
            .chs
            .iter()
            .enumerate()
            .filter(|(_, c)| c.is_meg() && !info.bads.contains(&c.name))
            .map(|(i, _)| i)
            .collect();
        self.info = Some(info);
        let n_ssp = self.apply_ssp();
        self.filter_desc = String::new();
        self.ica = None;
        self.ica_scores = None;
        self.ica_applied.clear();
        self.events.clear();
        self.epochs.clear();
        self.evokeds.clear();
        self.noise_cov = None;
        self.gain = None;
        self.inv = None;
        self.stc = None;
        self.last_conn = None;
        self.build_topos();
        let ev = match events {
            Some(e) => {
                let pairs: Vec<(i64, i64)> = e.iter().map(|x| (x[0] + first_samp, x[2])).collect();
                let mut v = self.set_events(pairs);
                v["channel"] = json!("file");
                v
            }
            None => self.find_events(None),
        };
        let has_geo = self.meg_picks.iter().any(|&c| { let l = self.info.as_ref().unwrap().chs[c].loc; l[0] != 0.0 || l[1] != 0.0 || l[2] != 0.0 });
        Ok(json!({
            "sfreq": self.sfreq, "n_times": self.n_times, "duration": self.n_times as f64 / self.sfreq,
            "n_channels": self.n_ch, "first_samp": self.first_samp,
            "channels": self.channels(), "n_dig": self.info()?.dig.len(),
            "has_dev_head": self.info()?.dev_head_t.is_some(),
            "has_sensor_geometry": has_geo,
            "lowpass": self.info()?.lowpass, "highpass": self.info()?.highpass, "line_freq": self.info()?.line_freq,
            "projs": self.info()?.projs.iter().map(|p| p.desc.clone()).collect::<Vec<_>>(),
            "bads": self.info()?.bads.clone(),
            "events": ev,
            "ssp_applied": n_ssp,
            "n_meg": self.meg_picks.len(),
        }))
    }

    /// Apply all SSP projectors in the file to the MEG channels (MNE proj=True default).
    fn apply_ssp(&mut self) -> usize {
        let info = self.info.as_ref().unwrap();
        let meg: Vec<usize> = info.chs.iter().enumerate().filter(|(_, c)| c.is_meg()).map(|(i, _)| i).collect();
        let names: Vec<String> = meg.iter().map(|&c| info.chs[c].name.clone()).collect();
        let u = cov::projector_basis(&info.projs, &names, true);
        let k = u.rows;
        if k == 0 {
            return 0;
        }
        let nt = self.n_times;
        let n = meg.len();
        // x <- x - U^T (U x), processed in time blocks
        let data_ptr = self.data.as_mut_ptr() as usize;
        (0..nt).into_par_iter().step_by(4096).for_each(|t0| {
            let t1 = (t0 + 4096).min(nt);
            let d = data_ptr as *mut f32;
            let mut coef = vec![0.0f64; k * (t1 - t0)];
            for (j, &c) in meg.iter().enumerate() {
                for kk in 0..k {
                    let w = u.at(kk, j);
                    for t in t0..t1 {
                        // SAFETY: disjoint time ranges per task
                        coef[kk * (t1 - t0) + t - t0] += w * unsafe { *d.add(c * nt + t) } as f64;
                    }
                }
            }
            for (j, &c) in meg.iter().enumerate() {
                for kk in 0..k {
                    let w = u.at(kk, j);
                    for t in t0..t1 {
                        unsafe { *d.add(c * nt + t) -= (w * coef[kk * (t1 - t0) + t - t0]) as f32 };
                    }
                }
            }
        });
        let _ = n;
        k
    }

    pub fn channels(&self) -> Vec<ChanOut> {
        match &self.info {
            Some(info) => info.chs.iter().map(|c| ChanOut { name: c.name.clone(), kind: c.type_str().to_string(), bad: info.bads.contains(&c.name) }).collect(),
            None => vec![],
        }
    }

    pub fn set_bads(&mut self, bads: Vec<String>) -> Res<()> {
        let info = self.info.as_mut().ok_or("no data")?;
        info.bads = bads;
        let info = self.info.as_ref().unwrap();
        self.meg_picks = info.chs.iter().enumerate().filter(|(_, c)| c.is_meg() && !info.bads.contains(&c.name)).map(|(i, _)| i).collect();
        self.gain = None;
        self.inv = None;
        self.build_topos();
        Ok(())
    }

    fn build_topos(&mut self) {
        self.topos.clear();
        if let Some(info) = &self.info {
            for kind in ["mag", "grad", "eeg"] {
                if let Some(t) = topomap::build(info, kind, 64) {
                    self.topos.push((kind.to_string(), t));
                }
            }
        }
    }

    pub fn topo_layout(&self) -> Value {
        json!(self.topos.iter().map(|(k, t)| json!({"kind": k, "pos": t.pos, "names": t.names, "grid": t.grid, "radius": t.radius})).collect::<Vec<_>>())
    }

    /// Topomap image for an evoked (cond) at time index (or ICA component when cond < 0).
    pub fn topomap(&self, kind: &str, cond: i64, t_idx: usize) -> Res<Vec<f32>> {
        let (_, t) = self.topos.iter().find(|(k, _)| k == kind).ok_or("no such sensor type")?;
        let vals: Vec<f64> = if cond >= 0 {
            let ev = self.evokeds.get(cond as usize).ok_or("no evoked")?;
            let ti = t_idx.min(ev.nt - 1);
            (0..self.n_ch).map(|c| ev.data[c * ev.nt + ti] as f64).collect()
        } else {
            let ica = self.ica.as_ref().ok_or("no ICA")?;
            let comp = (-cond - 1) as usize;
            let topo = ica.topo(comp);
            let mut v = vec![0.0; self.n_ch];
            for (j, &ch) in ica.picks.iter().enumerate() {
                v[ch] = topo[j];
            }
            v
        };
        Ok(t.render(&vals))
    }

    /// Decimated raw (or ICA source) traces for the viewer: picks x n_out.
    pub fn raw_window(&self, picks: &[usize], start: f64, dur: f64, n_out: usize) -> Vec<f32> {
        let n_out = n_out.max(1);
        let picks: Vec<usize> = picks.iter().cloned().filter(|&c| c < self.n_ch).collect();
        let start = start.max(0.0);
        let s0 = ((start * self.sfreq) as usize).min(self.n_times);
        let s1 = (((start + dur) * self.sfreq) as usize).min(self.n_times);
        let n = s1 - s0;
        let mut out = vec![0f32; picks.len() * n_out * 2];
        if n == 0 {
            return out;
        }
        // min/max envelope per output pixel for faithful decimated display
        out.par_chunks_mut(n_out * 2).enumerate().for_each(|(pi, row)| {
            let ch = picks[pi];
            let d = &self.data[ch * self.n_times + s0..ch * self.n_times + s1];
            for o in 0..n_out {
                let a = o * n / n_out;
                let b = ((o + 1) * n / n_out).max(a + 1).min(n);
                let (mut mn, mut mx) = (f32::MAX, f32::MIN);
                for &v in &d[a..b] {
                    mn = mn.min(v);
                    mx = mx.max(v);
                }
                row[2 * o] = mn;
                row[2 * o + 1] = mx;
            }
        });
        out
    }

    pub fn find_events(&mut self, stim: Option<&str>) -> Value {
        let info = match &self.info {
            Some(i) => i,
            None => return json!([]),
        };
        let pref = ["STI101", "STI 014", "STI014", "STI 101", "UPPT001", "TRIGGER"];
        let ch = match stim {
            Some(s) => info.chs.iter().position(|c| c.name == s),
            None => pref.iter().find_map(|p| info.chs.iter().position(|c| c.name == *p)).or_else(|| info.chs.iter().position(|c| c.kind == fif::FIFFV_STIM_CH)),
        };
        let ch = match ch {
            Some(c) => c,
            None => return json!([]),
        };
        let row = &self.data[ch * self.n_times..(ch + 1) * self.n_times];
        self.events = signal::find_events(row, self.first_samp, 1);
        let mut counts: std::collections::BTreeMap<i64, usize> = Default::default();
        for e in &self.events {
            *counts.entry(e[2]).or_default() += 1;
        }
        json!({"channel": info.chs[ch].name, "n": self.events.len(), "counts": counts.iter().map(|(k, v)| json!({"id": k, "count": v})).collect::<Vec<_>>(),
               "samples": self.events.iter().map(|e| e[0]).collect::<Vec<_>>(), "ids": self.events.iter().map(|e| e[2]).collect::<Vec<_>>()})
    }

    /// Set events from an external table (sample, id) e.g. BIDS events.tsv.
    pub fn set_events(&mut self, ev: Vec<(i64, i64)>) -> Value {
        self.events = ev.iter().map(|&(s, id)| [s, 0, id]).collect();
        let mut counts: std::collections::BTreeMap<i64, usize> = Default::default();
        for e in &self.events {
            *counts.entry(e[2]).or_default() += 1;
        }
        json!({"n": self.events.len(), "counts": counts.iter().map(|(k, v)| json!({"id": k, "count": v})).collect::<Vec<_>>()})
    }

    // ------------------------------------------------------------ preprocessing
    pub fn filter(&mut self, p: &FilterParams) -> Res<Value> {
        let t0 = now_ms();
        let sf = self.sfreq;
        let nt = self.n_times;
        let info = self.info()?;
        // filter data channels only (keep stim untouched)
        let rows: Vec<usize> = info.chs.iter().enumerate().filter(|(_, c)| c.kind != fif::FIFFV_STIM_CH).map(|(i, _)| i).collect();
        let mut desc = vec![];
        let mut taps = 0;
        if let Some(f) = signal::design_filter(sf, p.l_freq, p.h_freq) {
            taps = f.h.len();
            apply_rows(&mut self.data, nt, &rows, &f);
            desc.push(format!("{}-{} Hz", p.l_freq.map(|v| format!("{v}")).unwrap_or("DC".into()), p.h_freq.map(|v| format!("{v}")).unwrap_or("Nyq".into())));
        }
        if !p.notch.is_empty() {
            if let Some(f) = signal::design_notch(sf, &p.notch, None) {
                apply_rows(&mut self.data, nt, &rows, &f);
                desc.push(format!("notch {:?}", p.notch));
            }
        }
        self.filter_desc = desc.join(", ");
        Ok(json!({"ms": now_ms() - t0, "taps": taps, "desc": self.filter_desc}))
    }

    pub fn psd(&self, fmin: f64, fmax: f64, kind: &str) -> Res<Value> {
        let t0 = now_ms();
        let info = self.info()?;
        let picks: Vec<usize> = info.chs.iter().enumerate().filter(|(_, c)| c.type_str() == kind && !info.bads.contains(&c.name)).map(|(i, _)| i).collect();
        if picks.is_empty() {
            return Err("no channels of this type".into());
        }
        let nt = self.n_times;
        let mut sub = Vec::with_capacity(picks.len() * nt);
        for &c in &picks {
            sub.extend_from_slice(&self.data[c * nt..(c + 1) * nt]);
        }
        let nfft = (self.sfreq * 2.0).round() as usize;
        let (freqs, psd) = signal::psd_welch(&sub, picks.len(), nt, self.sfreq, nfft.next_power_of_two().min(8192), fmin, fmax);
        let nf = freqs.len();
        let db: Vec<f32> = psd.iter().map(|&v| (10.0 * (v.max(1e-60)).log10()) as f32).collect();
        Ok(json!({"freqs": freqs, "n_ch": picks.len(), "psd_db": db, "names": picks.iter().map(|&i| info.chs[i].name.clone()).collect::<Vec<_>>(), "ms": now_ms() - t0, "nf": nf}))
    }

    pub fn ica_fit(&mut self, n_comp: usize, seed: u64) -> Res<Value> {
        let t0 = now_ms();
        let info = self.info()?;
        let picks = self.meg_picks.clone();
        // MNE-like pre-whitening: one std per channel type
        let mut type_std = std::collections::HashMap::new();
        for kind in ["mag", "grad"] {
            let idx: Vec<usize> = picks.iter().cloned().filter(|&c| info.chs[c].type_str() == kind).collect();
            if idx.is_empty() {
                continue;
            }
            let mut s = 0.0;
            let mut s2 = 0.0;
            let mut n = 0.0;
            for &c in &idx {
                for &v in self.data[c * self.n_times..(c + 1) * self.n_times].iter().step_by(7) {
                    s += v as f64;
                    s2 += (v as f64) * (v as f64);
                    n += 1.0;
                }
            }
            type_std.insert(kind, (s2 / n - (s / n).powi(2)).sqrt().max(1e-30));
        }
        let scale: Vec<f64> = picks.iter().map(|&c| 1.0 / type_std[info.chs[c].type_str()]).collect();
        let decim = ((self.n_times as f64 / 60000.0).ceil() as usize).max((self.sfreq / 250.0).floor() as usize).max(1);
        let ica = preproc::ica_fit(&self.data, self.n_times, &picks, &scale, n_comp, decim, 300, seed);
        let t1 = now_ms();
        let eog: Vec<usize> = info.chs.iter().enumerate().filter(|(_, c)| c.kind == fif::FIFFV_EOG_CH).map(|(i, _)| i).collect();
        let ecg = info.chs.iter().position(|c| c.kind == fif::FIFFV_ECG_CH);
        let mags: Vec<usize> = picks.iter().cloned().filter(|&c| info.chs[c].type_str() == "mag").collect();
        let scores = preproc::ica_detect(&ica, &self.data, self.n_times, self.sfreq, &eog, ecg, &mags);
        let out = json!({"n_comp": ica.n_comp, "iterations": ica.iterations, "explained": ica.explained_var, "scores": scores,
                          "fit_ms": t1 - t0, "total_ms": now_ms() - t0, "decim": decim, "has_eog": !eog.is_empty(), "has_ecg": ecg.is_some()});
        self.ica = Some(ica);
        self.ica_scores = Some(scores);
        Ok(out)
    }

    pub fn ica_sources_window(&self, start: f64, dur: f64, n_out: usize) -> Res<Vec<f32>> {
        let n_out = n_out.max(1);
        let start = start.max(0.0);
        let ica = self.ica.as_ref().ok_or("no ICA")?;
        let s0 = ((start * self.sfreq) as usize).min(self.n_times);
        let s1 = (((start + dur) * self.sfreq) as usize).min(self.n_times);
        let n = s1 - s0;
        if n == 0 {
            return Ok(vec![0f32; ica.n_comp * n_out * 2]);
        }
        // extract window of picked channels, compute sources
        let mut sub = vec![0f32; self.n_ch * n];
        for &c in &ica.picks {
            sub[c * n..(c + 1) * n].copy_from_slice(&self.data[c * self.n_times + s0..c * self.n_times + s1]);
        }
        let src = ica.sources(&sub, n);
        let mut out = vec![0f32; ica.n_comp * n_out * 2];
        out.par_chunks_mut(n_out * 2).enumerate().for_each(|(ci, row)| {
            let d = &src[ci * n..(ci + 1) * n];
            for o in 0..n_out {
                let a = o * n / n_out;
                let b = ((o + 1) * n / n_out).max(a + 1).min(n);
                let (mut mn, mut mx) = (f32::MAX, f32::MIN);
                for &v in &d[a..b] {
                    mn = mn.min(v);
                    mx = mx.max(v);
                }
                row[2 * o] = mn;
                row[2 * o + 1] = mx;
            }
        });
        Ok(out)
    }

    pub fn ica_apply(&mut self, exclude: &[usize]) -> Res<Value> {
        let t0 = now_ms();
        let ica = self.ica.as_ref().ok_or("no ICA")?;
        ica.apply(&mut self.data, self.n_times, exclude);
        self.ica_applied = exclude.to_vec();
        // invalidate downstream
        self.epochs.clear();
        self.evokeds.clear();
        self.noise_cov = None;
        self.inv = None;
        self.stc = None;
        Ok(json!({"ms": now_ms() - t0, "removed": exclude}))
    }

    pub fn make_epochs(&mut self, req: &EpochRequest) -> Res<Value> {
        let t0 = now_ms();
        let info = self.info()?;
        let types: Vec<u8> = info.chs.iter().map(|c| if info.bads.contains(&c.name) { 255 } else { type_code(c) }).collect();
        let p = EpochParams { tmin: req.tmin, tmax: req.tmax, baseline: req.baseline, reject: [req.reject_grad, req.reject_mag, req.reject_eeg, req.reject_eog] };
        self.epochs.clear();
        self.evokeds.clear();
        let mut conds = req.conditions.clone();
        if conds.is_empty() {
            let mut ids: Vec<i64> = self.events.iter().map(|e| e[2]).collect();
            ids.sort();
            ids.dedup();
            conds = ids.iter().map(|i| (format!("event {i}"), vec![*i])).collect();
        }
        let mut out = vec![];
        for (name, ids) in conds {
            let ev: Vec<i64> = self.events.iter().filter(|e| ids.contains(&e[2])).map(|e| e[0]).collect();
            if ev.is_empty() {
                continue;
            }
            let ep = preproc::make_epochs(&self.data, self.n_ch, self.n_times, self.sfreq, self.first_samp, &ev, &types, &p);
            let avg = ep.average();
            out.push(json!({"name": name, "nave": ep.data.len(), "rejected": ep.n_rejected, "n_times": ep.n_times, "tmin": ep.tmin}));
            self.evokeds.push(Evoked { name: name.clone(), data: avg, nave: ep.data.len(), n_rejected: ep.n_rejected, nt: ep.n_times, tmin: ep.tmin });
            self.epochs.push((name, ep));
        }
        // noise covariance from the pre-stimulus baseline of all epochs
        let mut cov_desc = "none".to_string();
        if req.tmin < 0.0 {
            self.compute_noise_cov_baseline(req.tmin, 0.0)?;
            cov_desc = "baseline (empirical, regularized 0.1)".into();
        }
        self.inv = None;
        self.stc = None;
        Ok(json!({"conditions": out, "ms": now_ms() - t0, "sfreq": self.sfreq, "noise_cov": cov_desc}))
    }

    pub fn evoked(&self, i: usize) -> Res<(Vec<f32>, usize, f64)> {
        let e = self.evokeds.get(i).ok_or("no evoked")?;
        Ok((e.data.clone(), e.nt, e.tmin))
    }

    /// Global field power per sensor type for an evoked (for the butterfly/GFP plot).
    pub fn evoked_summary(&self, i: usize) -> Res<Value> {
        let e = self.evokeds.get(i).ok_or("no evoked")?;
        let info = self.info()?;
        let mut gfp = serde_json::Map::new();
        for kind in ["mag", "grad", "eeg"] {
            let idx: Vec<usize> = (0..self.n_ch).filter(|&c| info.chs[c].type_str() == kind && !info.bads.contains(&info.chs[c].name)).collect();
            if idx.is_empty() {
                continue;
            }
            let g: Vec<f64> = (0..e.nt).map(|t| (idx.iter().map(|&c| (e.data[c * e.nt + t] as f64).powi(2)).sum::<f64>() / idx.len() as f64).sqrt()).collect();
            gfp.insert(kind.into(), json!(g));
        }
        Ok(json!({"name": e.name, "nave": e.nave, "rejected": e.n_rejected, "nt": e.nt, "tmin": e.tmin, "sfreq": self.sfreq, "gfp": gfp}))
    }

    fn compute_noise_cov_baseline(&mut self, t0: f64, t1: f64) -> Res<()> {
        let picks = self.meg_picks.clone();
        let mut segs: Vec<Vec<f32>> = vec![];
        for (_, ep) in &self.epochs {
            for s in ep.segments(t0, t1) {
                let nt = s.len() / self.n_ch;
                let mut sub = Vec::with_capacity(picks.len() * nt);
                for &c in &picks {
                    sub.extend_from_slice(&s[c * nt..(c + 1) * nt]);
                }
                segs.push(sub);
            }
        }
        if segs.is_empty() {
            return Err("no epochs for noise covariance".into());
        }
        let nt = segs[0].len() / picks.len();
        let refs: Vec<(&[f32], usize)> = segs.iter().map(|s| (s.as_slice(), nt)).collect();
        let info = self.info()?;
        let names: Vec<String> = picks.iter().map(|&c| info.chs[c].name.clone()).collect();
        let mut c = cov::empirical_cov(&refs, picks.len(), names);
        let blocks: Vec<(Vec<usize>, f64)> = ["mag", "grad"].iter().map(|k| ((0..picks.len()).filter(|&i| info.chs[picks[i]].type_str() == *k).collect(), 0.1)).collect();
        cov::regularize(&mut c, &blocks);
        self.noise_cov = Some(c);
        Ok(())
    }

    /// Ad-hoc diagonal noise covariance (MNE make_ad_hoc_cov) for resting-state data.
    fn ad_hoc_cov(&self) -> Res<Covariance> {
        let info = self.info()?;
        let n = self.meg_picks.len();
        let mut m = Mat::zeros(n, n);
        for (i, &c) in self.meg_picks.iter().enumerate() {
            let s: f64 = match info.chs[c].type_str() {
                "grad" => 5e-13,
                "mag" => 20e-15,
                _ => 0.2e-6,
            };
            m.set(i, i, s * s);
        }
        Ok(Covariance { names: self.meg_picks.iter().map(|&c| info.chs[c].name.clone()).collect(), data: m, nfree: 1 })
    }

    // -------------------------------------------------------------- MRI
    pub fn load_mri(&mut self, buf: &[u8]) -> Res<Value> {
        let t0 = now_ms();
        let vol = nifti::read_volume(buf)?;
        let mut out = self.install_volume(vol)?;
        out["ms"] = json!(now_ms() - t0);
        out["format"] = json!("NIfTI/MGZ");
        Ok(out)
    }

    /// Start collecting DICOM files for a volume.
    pub fn dicom_begin(&mut self) {
        self.dicom = Some(crate::dicom::DicomSet::default());
    }
    pub fn dicom_add(&mut self, name: &str, buf: &[u8]) -> Res<usize> {
        let d = self.dicom.get_or_insert_with(Default::default);
        d.add(name, buf);
        Ok(d.frames.len())
    }
    pub fn dicom_series(&self) -> Value {
        match &self.dicom {
            Some(d) => json!({"series": d.series(), "best": d.best_series(), "errors": d.errors}),
            None => json!({"series": [], "best": null, "errors": []}),
        }
    }
    /// Assemble the chosen series (or the most T1-like one) and conform it.
    pub fn dicom_finish(&mut self, uid: Option<&str>) -> Res<Value> {
        let t0 = now_ms();
        let d = self.dicom.take().ok_or("no DICOM files added")?;
        let uid = uid.map(|s| s.to_string()).or_else(|| d.best_series()).ok_or_else(|| {
            format!("no readable DICOM images{}", if d.errors.is_empty() { String::new() } else { format!(": {}", d.errors.join("; ")) })
        })?;
        let info = d.series().into_iter().find(|s| s.uid == uid);
        let vol = d.volume(&uid)?;
        let mut out = self.install_volume(vol)?;
        out["ms"] = json!(now_ms() - t0);
        out["format"] = json!("DICOM");
        out["series"] = json!(info);
        out["n_errors"] = json!(d.errors.len());
        Ok(out)
    }

    fn install_volume(&mut self, vol: nifti::Volume) -> Res<Value> {
        if vol.dims.iter().any(|&d| d < 8) {
            return Err(format!("volume too small: {:?}", vol.dims));
        }
        let c = conform::conform(&vol);
        let out = json!({"dims_in": vol.dims, "pixdim": vol.pixdim});
        self.native_affine = Some(vol.affine);
        self.conformed = Some(c);
        self.labels = None;
        self.anat = None;
        self.atlases.clear();
        self.ggseg_cache.clear();
        self.gain = None;
        self.inv = None;
        Ok(out)
    }

    pub fn t1(&self) -> Res<&[u8]> {
        Ok(&self.conformed.as_ref().ok_or("no MRI")?.data)
    }

    pub fn segment_cpu(&mut self, model: &str, bin: &[u8], progress: crate::meshnet::Progress) -> Res<Value> {
        let t0 = now_ms();
        let spec = crate::meshnet::model_spec(model).ok_or("unknown model")?;
        let net = crate::meshnet::MeshNet::load(spec, bin)?;
        let c = self.conformed.as_ref().ok_or("no MRI")?;
        let mut lab = crate::meshnet::infer(&net, &c.data, progress);
        crate::cleanup::class_cleanup(&mut lab);
        self.labels = Some(lab);
        Ok(json!({"ms": now_ms() - t0, "device": "cpu"}))
    }

    pub fn set_labels(&mut self, mut lab: Vec<u8>, cleanup: bool) -> Res<()> {
        if lab.len() != crate::mri::NV {
            return Err("label volume must be 256^3".into());
        }
        if cleanup {
            crate::cleanup::class_cleanup(&mut lab);
        }
        self.labels = Some(lab);
        Ok(())
    }

    pub fn set_dk_colors(&mut self, cm: &Value) {
        // brainchop colormap json with R,G,B arrays, labels 1..68 cortical
        if let (Some(r), Some(g), Some(b)) = (cm["R"].as_array(), cm["G"].as_array(), cm["B"].as_array()) {
            if r.len() < 69 || g.len() < 69 || b.len() < 69 {
                return; // not a DK (104-class) colormap
            }
            self.dk_colors = (1..=68).map(|i| [r[i].as_u64().unwrap_or(128) as u8, g[i].as_u64().unwrap_or(128) as u8, b[i].as_u64().unwrap_or(128) as u8]).collect();
        }
    }

    pub fn build_anatomy(&mut self, spacing: f64, progress: &dyn Fn(&str, f64)) -> Res<Value> {
        let t0 = now_ms();
        let c = self.conformed.as_ref().ok_or("no MRI")?;
        let lab = self.labels.as_ref().ok_or("run segmentation first")?;
        let p = anatomy::AnatomyParams { spacing_mm: spacing, ..Default::default() };
        let an = anatomy::build(&c.data, lab, &p, progress);
        self.atlases = vec![
            anatomy::dk_parcellation(&an.src, &self.dk_colors),
            anatomy::lobe_parcellation(&an.src),
            anatomy::subdivided_parcellation(&an.src, 114),
            anatomy::subdivided_parcellation(&an.src, 219),
            anatomy::subdivided_parcellation(&an.src, 448),
        ];
        let out = json!({"ms": now_ms() - t0, "n_src": an.src.rr.len(), "head_v": an.head.rr.len(), "pial_v": [an.pial[0].rr.len(), an.pial[1].rr.len()],
            "skull_v": an.inner_skull.rr.len(), "atlases": self.atlases.iter().map(|a| json!({"name": a.name, "n": a.labels.len()})).collect::<Vec<_>>(),
            "timings": an.timings});
        self.anat = Some(an);
        self.gain = None;
        self.inv = None;
        Ok(out)
    }

    pub fn surface(&self, name: &str) -> Res<&Surface> {
        let an = self.anat.as_ref().ok_or("no anatomy")?;
        Ok(match name {
            "head" => &an.head,
            "skull" => &an.inner_skull,
            "lh" => &an.pial[0],
            "rh" => &an.pial[1],
            _ => return Err("unknown surface".into()),
        })
    }

    pub fn atlas_json(&self, i: usize) -> Res<Value> {
        let a = self.atlases.get(i).ok_or("no atlas")?;
        let cent = anatomy::parcel_centroids(&self.anat.as_ref().unwrap().src, a);
        Ok(json!({"name": a.name, "labels": a.labels, "colors": a.colors, "hemi": a.hemi, "centroids": cent}))
    }

    /// Per pial vertex parcel index for atlas i, hemisphere h.
    pub fn atlas_vertex_parcels(&self, i: usize, h: usize) -> Res<Vec<u32>> {
        let a = self.atlases.get(i).ok_or("no atlas")?;
        let an = self.anat.as_ref().ok_or("no anatomy")?;
        Ok(if i == 0 {
            an.pial_dk[h].iter().map(|&d| d as u32).collect()
        } else if i == 1 {
            an.pial_dk[h].iter().map(|&d| { let hh = d as usize / anatomy::N_DK; (hh * anatomy::LOBE_NAMES.len() + anatomy::DK_LOBE[d as usize % anatomy::N_DK] as usize) as u32 }).collect()
        } else {
            an.pial_to_src[h].iter().map(|&s| a.src_parcel[s as usize]).collect()
        })
    }

    pub fn pial_to_src(&self, h: usize) -> Res<Vec<u32>> {
        Ok(self.anat.as_ref().ok_or("no anatomy")?.pial_to_src[h].clone())
    }

    /// ggseg-style lateral/medial vector schematics for atlas i (cached).
    pub fn ggseg(&mut self, i: usize) -> Res<Value> {
        if let Some((_, v)) = self.ggseg_cache.iter().find(|(k, _)| *k == i) {
            return Ok(v.clone());
        }
        let t0 = now_ms();
        let n = self.atlases.get(i).ok_or("no atlas")?.labels.len();
        let vl = [self.atlas_vertex_parcels(i, 0)?, self.atlas_vertex_parcels(i, 1)?];
        let an = self.anat.as_ref().ok_or("no anatomy")?;
        let views = crate::ggseg::build([(&an.pial[0].rr, &an.pial[0].tris), (&an.pial[1].rr, &an.pial[1].tris)], [&vl[0], &vl[1]], n, 2.0);
        let v = json!({"atlas": i, "views": views, "ms": now_ms() - t0});
        self.ggseg_cache.push((i, v.clone()));
        Ok(v)
    }

    /// Head->MRI transform from anatomical landmarks given in native T1 voxel
    /// coordinates (BIDS T1w.json AnatomicalLandmarkCoordinates) matched to the
    /// digitized fiducials of the MEG file.
    pub fn trans_from_landmarks(&mut self, lm: &Value) -> Res<Value> {
        let aff = self.native_affine.ok_or("load the MRI first")?;
        let conf = self.conformed.as_ref().ok_or("load the MRI first")?.affine;
        let cinv = crate::geom::invert4(&conf);
        let info = self.info()?;
        let mut src = vec![];
        let mut dst = vec![];
        for (names, ident) in [(["LPA", "lpa"], 1), (["NAS", "Nasion"], 2), (["RPA", "rpa"], 3)] {
            let v = names.iter().find_map(|n| lm.get(*n)).and_then(|v| v.as_array()).ok_or(format!("landmark {} missing", names[0]))?;
            let p: Vec<f64> = v.iter().filter_map(|x| x.as_f64()).collect();
            if p.len() != 3 {
                return Err("landmarks must be [i, j, k] voxel coordinates".into());
            }
            let ras = apply4(&aff, [p[0], p[1], p[2]]);
            let cv = apply4(&cinv, ras);
            dst.push(crate::mri::vox2tkr(cv));
            let d = info.dig.iter().find(|d| d.kind == fif::FIFFV_POINT_CARDINAL && d.ident == ident).ok_or("the MEG file has no digitized fiducials")?;
            src.push(scale(d.r, 1e3));
        }
        let m = rigid_fit(&src, &dst);
        let err: Vec<f64> = (0..3).map(|k| norm(sub(apply4(&m, src[k]), dst[k]))).collect();
        let mut mm = m;
        for r in 0..3 {
            mm[r][3] *= 1e-3; // translation in metres for the head->MRI transform
        }
        let r = self.set_trans(mm)?;
        Ok(json!({"trans": mm, "fiducial_error_mm": err, "median_mm": r["median_mm"]}))
    }

    // ------------------------------------------------------------- coreg
    pub fn coregister(&mut self) -> Res<Value> {
        let t0 = now_ms();
        let an = self.anat.as_ref().ok_or("no anatomy")?;
        let info = self.info()?;
        let co = coreg::coregister(&info.dig, &an.head).ok_or("not enough digitization points for coregistration")?;
        let out = json!({"ms": now_ms() - t0, "median_mm": co.median_mm, "rms_mm": co.rms_mm, "n_points": co.n_points, "n_inliers": co.n_inliers, "trans": co.head_mri_t.m});
        self.head_mri = Some(co.head_mri_t);
        self.coreg = Some(co);
        self.gain = None;
        self.inv = None;
        Ok(out)
    }

    pub fn set_trans(&mut self, m: [[f64; 4]; 4]) -> Res<Value> {
        let t = Transform { from: coreg::FRAME_HEAD, to: coreg::FRAME_MRI, m };
        self.head_mri = Some(t);
        self.gain = None;
        self.inv = None;
        let d = match (&self.anat, &self.info) {
            (Some(an), Some(info)) => coreg::dig_distances(&info.dig, &an.head, &t),
            _ => vec![],
        };
        let mut s = d.clone();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap());
        Ok(json!({"median_mm": s.get(s.len() / 2).cloned().unwrap_or(0.0)}))
    }

    pub fn load_trans(&mut self, buf: &[u8]) -> Res<Value> {
        let mut t = fif::read_trans(buf).map_err(|e| format!("{:?}", e))?;
        if t.from == coreg::FRAME_MRI {
            t = t.inverse();
        }
        self.set_trans(t.m)
    }

    /// Dig points (MRI frame, mm) and sensor positions (MRI, mm) for display.
    pub fn sensors_and_dig(&self) -> Res<Value> {
        let info = self.info()?;
        let t = self.head_mri.ok_or("no coregistration")?;
        let dig: Vec<Value> = info.dig.iter().map(|d| json!({"kind": d.kind, "r": scale(t.apply(d.r), 1e3)})).collect();
        let dev = info.dev_head_t.ok_or("no dev_head_t")?;
        let dm = t.compose(&dev);
        let sens: Vec<Value> = self
            .meg_picks
            .iter()
            .map(|&c| {
                let l = info.chs[c].loc;
                let p = dm.apply([l[0] as f64, l[1] as f64, l[2] as f64]);
                let ez = dm.apply_dir([l[9] as f64, l[10] as f64, l[11] as f64]);
                json!({"r": scale(p, 1e3), "n": ez, "kind": info.chs[c].type_str()})
            })
            .collect();
        Ok(json!({"dig": dig, "sensors": sens}))
    }

    // ---------------------------------------------------------- forward
    pub fn forward(&mut self) -> Res<Value> {
        let t0 = now_ms();
        let info = self.info()?;
        let an = self.anat.as_ref().ok_or("no anatomy")?;
        let t = self.head_mri.ok_or("no coregistration")?;
        let dev = info.dev_head_t.ok_or("no device->head transform in FIF")?;
        let dev_mri = t.compose(&dev);
        let chs: Vec<&fif::ChannelInfo> = self.meg_picks.iter().map(|&c| &info.chs[c]).collect();
        let coils = crate::coils::pack(&crate::coils::create_meg_coils(&chs, 2, &dev_mri)?);
        let mut skull = an.inner_skull.clone();
        skull.scale(1e-3);
        let t1 = now_ms();
        let bem = BemModel::new(vec![skull], &[0.3]);
        let t2 = now_ms();
        let sol = bem.specify_coils(&coils);
        let g = bem.meg_field(&an.src.rr, &coils, &sol);
        let t3 = now_ms();
        self.gain = Some(g);
        self.inv = None;
        Ok(json!({"ms": now_ms() - t0, "bem_ms": t2 - t1, "field_ms": t3 - t2, "n_src": an.src.rr.len(), "n_chan": self.meg_picks.len(), "bem_vertices": an.inner_skull.rr.len()}))
    }

    fn ensure_inverse(&mut self, loose: f64, depth: Option<f64>) -> Res<f64> {
        let t0 = now_ms();
        if self.inv.as_ref().map_or(false, |i| (i.loose - loose).abs() < 1e-9) {
            return Ok(0.0);
        }
        if self.gain.is_none() {
            self.forward()?;
        }
        let info = self.info()?;
        let gain = self.gain.as_ref().unwrap();
        let an = self.anat.as_ref().unwrap();
        let names: Vec<String> = self.meg_picks.iter().map(|&c| info.chs[c].name.clone()).collect();
        let noise = match &self.noise_cov {
            Some(c) => c.clone(),
            None => self.ad_hoc_cov()?,
        };
        let (proj, nproj) = cov::make_projector(&info.projs, &names, true);
        let n = names.len();
        let scal = cov::channel_scalings(info, &self.meg_picks);
        let est = cov::estimate_rank(&noise.data, &(0..n).collect::<Vec<_>>(), &scal, 1e-6);
        let rank = est.min(n - nproj);
        let pc = cov::prepare_noise_cov(&noise.data, &proj, &[(0..n).collect()], &[rank]);
        let grads: Vec<usize> = (0..n).filter(|&i| info.chs[self.meg_picks[i]].is_grad()).collect();
        let depth_chs = if grads.is_empty() { (0..n).collect() } else { grads };
        let params = InverseParams { loose, depth, ..Default::default() };
        let inv = inverse::make_inverse_operator(gain, Some(&an.src.nn), &pc, &proj, &depth_chs, &params);
        self.inv = Some(inv);
        Ok(now_ms() - t0)
    }

    fn meg_rows(&self, data: &[f32], nt: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.meg_picks.len() * nt);
        for &c in &self.meg_picks {
            out.extend_from_slice(&data[c * nt..(c + 1) * nt]);
        }
        out
    }

    pub fn inverse(&mut self, req: &InverseRequest) -> Res<Value> {
        let t0 = now_ms();
        let inv_ms = self.ensure_inverse(req.loose, req.depth)?;
        let ev = self.evokeds.get(req.condition).ok_or("make epochs/evoked first")?;
        let d = self.meg_rows(&ev.data, ev.nt);
        let lambda2 = 1.0 / (req.snr * req.snr);
        let t1 = now_ms();
        let (stc, signed) = if req.method.eq_ignore_ascii_case("lcmv") {
            let w = self.lcmv_filters(req.lcmv_reg, req.condition)?;
            let ns = w.rows;
            let nch = w.cols;
            let mut out = vec![0f32; ns * ev.nt];
            out.par_chunks_mut(ev.nt).enumerate().for_each(|(s, row)| {
                let wr = w.row(s);
                for c in 0..nch {
                    let x = &d[c * ev.nt..(c + 1) * ev.nt];
                    for t in 0..ev.nt {
                        row[t] += (wr[c] * x[t] as f64) as f32;
                    }
                }
                if req.pick_ori != "normal" {
                    row.iter_mut().for_each(|v| *v = v.abs());
                }
            });
            (out, req.pick_ori == "normal")
        } else {
            let inv = self.inv.as_ref().unwrap();
            let pick = if req.pick_ori == "normal" { PickOri::Normal } else { PickOri::Norm };
            let k = inv.kernel_nave(lambda2, Method::parse(&req.method), pick, ev.nave as f64);
            (k.apply(&d, ev.nt), req.pick_ori == "normal")
        };
        let t2 = now_ms();
        let ns = self.anat.as_ref().unwrap().src.rr.len();
        // peak
        let (mut pk, mut pt, mut pv) = (0, 0, 0f32);
        for s in 0..ns {
            for t in 0..ev.nt {
                let v = stc[s * ev.nt + t].abs();
                if v > pv {
                    pv = v;
                    pk = s;
                    pt = t;
                }
            }
        }
        let tstep = 1.0 / self.sfreq;
        let out = json!({"ms": now_ms() - t0, "make_inverse_ms": inv_ms, "apply_ms": t2 - t1, "n_src": ns, "nt": ev.nt, "tmin": ev.tmin, "tstep": tstep,
            "peak": {"src": pk, "t": ev.tmin + pt as f64 * tstep, "value": pv, "pos": scale(self.anat.as_ref().unwrap().src.rr[pk], 1e3),
                      "label": self.atlases.first().map(|a| a.labels[a.src_parcel[pk] as usize].clone())}, "signed": signed});
        self.stc = Some(Stc { data: stc, n_src: ns, nt: ev.nt, tmin: ev.tmin, tstep, signed, method: req.method.clone(), cond: ev.name.clone() });
        Ok(out)
    }

    fn lcmv_filters(&self, reg: f64, cond: usize) -> Res<Mat> {
        let info = self.info()?;
        let gain = self.gain.as_ref().ok_or("no forward")?;
        let an = self.anat.as_ref().unwrap();
        let (_, ep) = self.epochs.get(cond).ok_or("no epochs")?;
        let picks = &self.meg_picks;
        let segs: Vec<Vec<f32>> = ep.segments(0.0, ep.tmin + (ep.n_times - 1) as f64 / ep.sfreq).iter().map(|s| {
            let nt = s.len() / self.n_ch;
            let mut sub = Vec::with_capacity(picks.len() * nt);
            for &c in picks {
                sub.extend_from_slice(&s[c * nt..(c + 1) * nt]);
            }
            sub
        }).collect();
        let nt = segs[0].len() / picks.len();
        let refs: Vec<(&[f32], usize)> = segs.iter().map(|s| (s.as_slice(), nt)).collect();
        let names: Vec<String> = picks.iter().map(|&c| info.chs[c].name.clone()).collect();
        let dc = cov::empirical_cov(&refs, picks.len(), names.clone());
        let noise = match &self.noise_cov {
            Some(c) => c.clone(),
            None => self.ad_hoc_cov()?,
        };
        let (proj, nproj) = cov::make_projector(&info.projs, &names, true);
        let n = names.len();
        let scal = cov::channel_scalings(info, picks);
        let rank = cov::estimate_rank(&noise.data, &(0..n).collect::<Vec<_>>(), &scal, 1e-6).min(n - nproj);
        let pc = cov::prepare_noise_cov(&noise.data, &proj, &[(0..n).collect()], &[rank]);
        let w = cov::whitener(&pc);
        let wp = w.matmul(&proj);
        Ok(inverse::lcmv(gain, &dc.data, &wp, Some(&an.src.nn), reg))
    }

    pub fn stc_data(&self) -> Res<&[f32]> {
        Ok(&self.stc.as_ref().ok_or("no source estimate")?.data)
    }

    /// Mean source time course per parcel for atlas (n_labels x nt).
    pub fn stc_parcels(&self, atlas: usize) -> Res<Vec<f32>> {
        let s = self.stc.as_ref().ok_or("no source estimate")?;
        let a = self.atlases.get(atlas).ok_or("no atlas")?;
        let nl = a.labels.len();
        let mut out = vec![0f32; nl * s.nt];
        let mut cnt = vec![0f32; nl];
        for (i, &p) in a.src_parcel.iter().enumerate() {
            cnt[p as usize] += 1.0;
            for t in 0..s.nt {
                out[p as usize * s.nt + t] += s.data[i * s.nt + t];
            }
        }
        for l in 0..nl {
            for t in 0..s.nt {
                out[l * s.nt + t] /= cnt[l].max(1.0);
            }
        }
        Ok(out)
    }

    // ------------------------------------------------------ connectivity
    pub fn connectivity(&mut self, req: &ConnRequest) -> Res<Value> {
        let t0 = now_ms();
        let method = ConnMethod::parse(&req.method).ok_or("unknown connectivity method")?;
        self.ensure_inverse(0.2, Some(0.8))?;
        let t_inv = now_ms();
        let a = self.atlases.get(req.atlas).ok_or("no atlas")?.clone();
        let an = self.anat.as_ref().unwrap();
        let nl = a.labels.len();
        let inv = self.inv.as_ref().unwrap();
        let lambda2 = 1.0 / (req.snr * req.snr);
        let k = inv.kernel(lambda2, Method::parse(&req.inverse), PickOri::Normal);
        let ks = k.signed_matrix(); // n_src x n_meg
        let lop = conn::label_operator(&a.src_parcel, nl, &an.src.nn, req.flip);
        let lk = lop.matmul(&ks); // n_labels x n_meg
        let nmeg = self.meg_picks.len();
        let apply = |x: &[f32], nt: usize| -> Vec<f32> {
            let mut out = vec![0f32; nl * nt];
            out.par_chunks_mut(nt).enumerate().for_each(|(l, row)| {
                let w = lk.row(l);
                for c in 0..nmeg {
                    let wc = w[c] as f32;
                    if wc == 0.0 {
                        continue;
                    }
                    let xr = &x[c * nt..(c + 1) * nt];
                    for t in 0..nt {
                        row[t] += wc * xr[t];
                    }
                }
            });
            out
        };
        let use_epochs = match req.source.as_str() {
            "epochs" => true,
            "raw" => false,
            _ => !self.epochs.is_empty(),
        };
        let mut sfreq = self.sfreq;
        let label_epochs: Vec<Vec<f32>>;
        let nt;
        let mut continuous: Option<(Vec<f32>, usize)> = None;
        if use_epochs {
            let sel: Vec<&Epochs> = match req.condition {
                Some(c) => vec![&self.epochs.get(c).ok_or("no such condition")?.1],
                None => self.epochs.iter().map(|(_, e)| e).collect(),
            };
            let first = sel.first().ok_or("no epochs")?;
            nt = first.n_times;
            label_epochs = sel.iter().flat_map(|e| e.data.iter()).map(|ep| apply(&self.meg_rows(ep, nt), nt)).collect();
        } else {
            // continuous span, low-passed and decimated
            let s0 = ((req.tmin * self.sfreq) as usize).min(self.n_times);
            let s1 = ((req.tmax * self.sfreq) as usize).min(self.n_times);
            let n = s1 - s0;
            let mut x = Vec::with_capacity(nmeg * n);
            for &c in &self.meg_picks {
                x.extend_from_slice(&self.data[c * self.n_times + s0..c * self.n_times + s1]);
            }
            let target = (req.fmax * 4.0).max(100.0);
            let dec = ((self.sfreq / target).floor() as usize).max(1);
            if dec > 1 {
                if let Some(f) = signal::design_filter(self.sfreq, None, Some(self.sfreq / dec as f64 / 2.5)) {
                    signal::apply_fir_zero_phase(&mut x, n, &f);
                }
            }
            let nd = n / dec;
            let xd: Vec<f32> = (0..nmeg).flat_map(|c| { let x = &x; (0..nd).map(move |t| x[c * n + t * dec]) }).collect();
            sfreq = self.sfreq / dec as f64;
            let lt = apply(&xd, nd);
            let seg = ((req.seg_len * sfreq) as usize).max(16);
            label_epochs = conn::segment(&lt, nl, nd, seg);
            nt = seg;
            continuous = Some((lt, nd));
        }
        let t_ts = now_ms();
        let ld = LabelData { epochs: label_epochs.iter().map(|v| v.as_slice()).collect(), n_labels: nl, n_times: nt, sfreq };
        let m = match method {
            ConnMethod::Pdc => conn::pdc_dtf(&ld, req.var_order, req.fmin, req.fmax, false),
            ConnMethod::Dtf => conn::pdc_dtf(&ld, req.var_order, req.fmin, req.fmax, true),
            ConnMethod::Granger => conn::granger(&ld, req.var_order),
            ConnMethod::Aec | ConnMethod::AecOrth => {
                let mut acc = vec![0.0; nl * nl];
                let dec = (sfreq / (4.0 * req.fmax)).floor().max(1.0) as usize;
                if let Some((lt, nd)) = &continuous {
                    let an = conn::analytic(lt, nl, *nd, sfreq, req.fmin, req.fmax);
                    acc = conn::aec(&an, method == ConnMethod::AecOrth, dec).data;
                } else {
                    for e in &ld.epochs {
                        let an = conn::analytic(e, nl, nt, sfreq, req.fmin, req.fmax);
                        let r = conn::aec(&an, method == ConnMethod::AecOrth, dec);
                        for i in 0..nl * nl {
                            acc[i] += r.data[i] / ld.epochs.len() as f64;
                        }
                    }
                }
                ConnMatrix { n: nl, data: acc, directed: false }
            }
            ConnMethod::Corr => {
                let mut acc = vec![0.0; nl * nl];
                for e in &ld.epochs {
                    let r = conn::correlation(e, nl, nt);
                    for i in 0..nl * nl {
                        acc[i] += r.data[i] / ld.epochs.len() as f64;
                    }
                }
                ConnMatrix { n: nl, data: acc, directed: false }
            }
            _ => conn::spectral(&ld, method, req.fmin, req.fmax),
        };
        let t_conn = now_ms();
        let g = conn::graph_metrics(&m, req.density);
        let t_graph = now_ms();
        let mut sliding = Value::Null;
        if let (Some(w), Some((lt, nd))) = (req.sliding_win, &continuous) {
            let sl = conn::sliding(lt, nl, *nd, sfreq, method, req.fmin, req.fmax, w, req.sliding_step);
            sliding = json!({"times": sl.iter().map(|x| x.0).collect::<Vec<_>>(),
                             "mean": sl.iter().map(|x| { let n = x.1.n; let mut s = 0.0; for i in 0..n { for j in 0..n { if i != j { s += x.1.data[i*n+j]; } } } s / (n * (n - 1)) as f64 }).collect::<Vec<_>>(),
                             "matrices": sl.iter().map(|x| x.1.data.iter().map(|v| *v as f32).collect::<Vec<f32>>()).collect::<Vec<_>>()});
        }
        let out = json!({"n": nl, "matrix": m.data.iter().map(|v| *v as f32).collect::<Vec<f32>>(), "directed": m.directed, "graph": g, "labels": a.labels, "colors": a.colors,
            "n_segments": ld.epochs.len(), "seg_times": nt, "sfreq": sfreq, "source": if use_epochs { "epochs" } else { "raw" },
            "ms": {"inverse": t_inv - t0, "label_ts": t_ts - t_inv, "connectivity": t_conn - t_ts, "graph": t_graph - t_conn, "total": now_ms() - t0},
            "sliding": sliding});
        self.last_conn = Some((m, req.atlas));
        Ok(out)
    }
}

fn apply_rows(data: &mut [f32], nt: usize, rows: &[usize], f: &signal::FirFilter) {
    // filter selected rows in groups to bound the temporary copy
    for grp in rows.chunks(32) {
        let mut sub = Vec::with_capacity(grp.len() * nt);
        for &r in grp {
            sub.extend_from_slice(&data[r * nt..(r + 1) * nt]);
        }
        signal::apply_fir_zero_phase(&mut sub, nt, f);
        for (k, &r) in grp.iter().enumerate() {
            data[r * nt..(r + 1) * nt].copy_from_slice(&sub[k * nt..(k + 1) * nt]);
        }
    }
}

fn apply4(m: &[[f64; 4]; 4], p: V3) -> V3 {
    [
        m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2] + m[0][3],
        m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2] + m[1][3],
        m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2] + m[2][3],
    ]
}

/// Least-squares rigid transform (Kabsch) mapping src points onto dst.
fn rigid_fit(src: &[V3], dst: &[V3]) -> [[f64; 4]; 4] {
    use nalgebra::{Matrix3, Vector3};
    let n = src.len() as f64;
    let cs = src.iter().fold(Vector3::zeros(), |a, p| a + Vector3::new(p[0], p[1], p[2])) / n;
    let cd = dst.iter().fold(Vector3::zeros(), |a, p| a + Vector3::new(p[0], p[1], p[2])) / n;
    let mut h = Matrix3::zeros();
    for (s, d) in src.iter().zip(dst) {
        h += (Vector3::new(s[0], s[1], s[2]) - cs) * (Vector3::new(d[0], d[1], d[2]) - cd).transpose();
    }
    let svd = h.svd(true, true);
    let (u, vt) = (svd.u.unwrap(), svd.v_t.unwrap());
    let mut d = Matrix3::identity();
    if (vt.transpose() * u.transpose()).determinant() < 0.0 {
        d[(2, 2)] = -1.0;
    }
    let r = vt.transpose() * d * u.transpose();
    let t = cd - r * cs;
    [[r[(0, 0)], r[(0, 1)], r[(0, 2)], t[0]], [r[(1, 0)], r[(1, 1)], r[(1, 2)], t[1]], [r[(2, 0)], r[(2, 1)], r[(2, 2)], t[2]], [0.0, 0.0, 0.0, 1.0]]
}
