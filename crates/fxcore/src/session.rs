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

#[derive(Clone)]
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
    /// brainchop label names / colours (index = label value)
    pub seg_names: Vec<String>,
    pub seg_colors: Vec<[u8; 3]>,
    /// subject-space label volume of each atlas (label index + 1), cropped
    pub atlas_vols: Vec<Option<CropVol>>,
    pub mni: Option<crate::atlas::MniReg>,
    /// the inverse operator includes the volume (subcortical/cerebellar) sources
    pub inv_mixed: bool,
    /// dynamic brain-state model (TDE-HMM / AE-HMM)
    pub hmm: Option<crate::session_hmm::HmmState>,
    /// source-imaging modality: "auto" (MEG when present), "meg" or "eeg"
    pub modality: String,
    /// EEG reference applied to the data ("" = as recorded)
    pub eeg_ref: String,
    /// icosphere grade of the 3-layer EEG BEM (0 = default 3)
    pub eeg_bem_grade: usize,
    /// EDF+ annotations (onset s, duration s, text)
    pub annotations: Vec<(f64, f64, String)>,
    /// loaded hypnogram: (epoch length s, stage code per epoch)
    pub hypnogram: Option<(f64, Vec<i8>)>,
    /// last time-resolved decoding result (label, tmin, tstep, AUC)
    pub last_decode: Option<(String, f64, f64, Vec<f64>)>,
    /// multi-subject group store
    pub group: Vec<crate::session_analysis::GroupSubject>,
    /// fMRI (BOLD) series and results
    pub fmri: Option<crate::session_fmri::FmriState>,
    pub dbs: crate::session_dbs::DbsState,
    /// fMRI-derived source-variance prior for the minimum-norm inverse
    pub fmri_prior: Option<crate::session_multimodal::FmriPrior>,
    /// apply `fmri_prior` when building the inverse operator
    pub prior_on: bool,
    /// foundation-model state (installed model, embeddings)
    pub fm: crate::session_fm::FmState,
    /// SleepFM model and cached modality embeddings
    pub sleepfm: crate::session_sleepfm::SleepFmState,
    pub icalabel: crate::session_icalabel::IcaLabelState,
    /// MedSigLIP slices of the T1, their embeddings and last analysis
    pub msl: crate::session_medsiglip::MslState,
    /// event ids of each epochs condition (name, ids), as last epoched
    pub epoch_conds: Vec<(String, Vec<i64>)>,
    /// the current inverse operator was built with the fMRI prior
    pub inv_prior: bool,
    /// last band-pass / notch applied to the data (re-used for the empty-room recording)
    pub last_filter: Option<FilterParams>,
    /// noise covariance from an empty-room recording (all matched MEG channels)
    pub er_cov: Option<Covariance>,
    /// FreeSurfer subject files read with neuroformats-rs
    pub fs: Vec<crate::fsurf::FsItem>,
}

/// A cropped u16 volume in conformed space.
#[derive(Clone, Default)]
pub struct CropVol {
    pub lo: [usize; 3],
    pub dims: [usize; 3],
    pub data: Vec<u16>,
}
impl CropVol {
    pub fn from_full(v: &[u16]) -> CropVol {
        let d = crate::mri::D;
        let (mut lo, mut hi) = ([d; 3], [0usize; 3]);
        for (i, &x) in v.iter().enumerate() {
            if x != 0 {
                let p = [i % d, (i / d) % d, i / (d * d)];
                for k in 0..3 {
                    lo[k] = lo[k].min(p[k]);
                    hi[k] = hi[k].max(p[k]);
                }
            }
        }
        if lo[0] > hi[0] {
            return CropVol::default();
        }
        let dims = [hi[0] - lo[0] + 1, hi[1] - lo[1] + 1, hi[2] - lo[2] + 1];
        let mut data = vec![0u16; dims[0] * dims[1] * dims[2]];
        for z in 0..dims[2] {
            for y in 0..dims[1] {
                let s0 = (lo[0]) + d * ((y + lo[1]) + d * (z + lo[2]));
                let o0 = dims[0] * (y + dims[1] * z);
                data[o0..o0 + dims[0]].copy_from_slice(&v[s0..s0 + dims[0]]);
            }
        }
        CropVol { lo, dims, data }
    }
    pub fn full(&self) -> Vec<u16> {
        let d = crate::mri::D;
        let mut v = vec![0u16; crate::mri::NV];
        for z in 0..self.dims[2] {
            for y in 0..self.dims[1] {
                let s0 = self.lo[0] + d * ((y + self.lo[1]) + d * (z + self.lo[2]));
                let o0 = self.dims[0] * (y + self.dims[1] * z);
                v[s0..s0 + self.dims[0]].copy_from_slice(&self.data[o0..o0 + self.dims[0]]);
            }
        }
        v
    }
    pub fn remap(&mut self, m: &[u32]) {
        for x in self.data.iter_mut() {
            if *x != 0 {
                let n = m[*x as usize - 1];
                *x = if n == anatomy::NONE { 0 } else { n as u16 + 1 };
            }
        }
    }
}

/// Request for region / source power spectra.
#[derive(Deserialize, Clone)]
#[serde(default)]
pub struct SpectrumRequest {
    pub atlas: usize,
    /// "raw" (continuous), "epochs" or "auto"
    pub source: String,
    pub condition: Option<usize>,
    pub tmin: f64,
    pub tmax: f64,
    pub fmin: f64,
    pub fmax: f64,
    /// Welch segment length (s)
    pub seg_len: f64,
    pub inverse: String,
    pub snr: f64,
    pub flip: bool,
    /// include volume sources in the inverse (auto-enabled for deep atlases)
    pub mixed: bool,
    /// band for source power maps
    pub band: (f64, f64),
    /// normalization band for relative power
    pub total: (f64, f64),
}
impl Default for SpectrumRequest {
    fn default() -> Self {
        SpectrumRequest { atlas: 0, source: "auto".into(), condition: None, tmin: 0.0, tmax: 300.0, fmin: 1.0, fmax: 45.0, seg_len: 2.0, inverse: "dSPM".into(), snr: 1.0,
            flip: true, mixed: false, band: (8.0, 13.0), total: (1.0, 45.0) }
    }
}

#[derive(Deserialize, Default, Clone)]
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
    /// mixed source space: add the subcortical / cerebellar volume sources
    pub mixed: bool,
    /// DICS: frequency band and the active / baseline windows (s)
    pub dics_fmin: f64,
    pub dics_fmax: f64,
    pub dics_active: (f64, f64),
    pub dics_baseline: (f64, f64),
}
impl Default for InverseRequest {
    fn default() -> Self {
        InverseRequest { method: "dSPM".into(), snr: 3.0, loose: 0.2, depth: Some(0.8), pick_ori: "norm".into(), condition: 0, lcmv_reg: 0.05, mixed: false,
            dics_fmin: 8.0, dics_fmax: 12.0, dics_active: (0.0, 0.5), dics_baseline: (f64::NEG_INFINITY, 0.0) }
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
    pub mixed: bool,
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
            mixed: false,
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

    pub(crate) fn info(&self) -> Res<&MeasInfo> {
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

    /// Install an imported recording (MAT, EDF/BDF, BrainVision, EEGLAB).
    pub fn load_recording(&mut self, rec: crate::mat::MatRecording, t0: f64) -> Res<Value> {
        let t1 = now_ms();
        let ev = if rec.events.is_empty() { None } else { Some(rec.events.clone()) };
        let mut out = self.install_raw(rec.info, rec.data, 0, rec.n_times, ev)?;
        out["read_ms"] = json!(t1 - t0);
        out["total_ms"] = json!(now_ms() - t0);
        out["format"] = json!(rec.format);
        out["notes"] = json!(rec.notes);
        Ok(out)
    }
    pub fn load_edf(&mut self, buf: &[u8]) -> Res<Value> {
        let t0 = now_ms();
        let (rec, ann) = crate::eegio::read_edf(buf)?;
        if rec.info.chs.is_empty() {
            return Err("the EDF file has no signals (only annotations: load it as a hypnogram on the Sleep page)".into());
        }
        let mut out = self.load_recording(rec, t0)?;
        self.annotations = ann.iter().map(|a| (a.onset, a.duration, a.desc.clone())).collect();
        out["annotations"] = json!(ann.iter().take(5000).map(|a| json!({"onset": a.onset, "duration": a.duration, "description": a.desc})).collect::<Vec<_>>());
        Ok(out)
    }
    pub fn load_brainvision(&mut self, vhdr: &str, eeg: &[u8], vmrk: Option<&str>) -> Res<Value> {
        let t0 = now_ms();
        let rec = crate::eegio::read_brainvision(vhdr, eeg, vmrk)?;
        self.load_recording(rec, t0)
    }
    pub fn load_set(&mut self, set: &[u8], fdt: Option<&[u8]>) -> Res<Value> {
        let t0 = now_ms();
        let rec = crate::mat::import_with(set, fdt)?;
        self.load_recording(rec, t0)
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
        self.info = Some(info);
        self.eeg_ref.clear();
        self.annotations.clear();
        self.hypnogram = None;
        self.sleepfm.emb = None;
        self.sleepfm.scored = None;
        self.compute_picks();
        let n_ssp = self.apply_ssp();
        self.filter_desc = String::new();
        self.last_filter = None;
        self.er_cov = None;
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
        let meg: Vec<usize> = self.info()?.chs.iter().enumerate().filter(|(_, c)| c.is_meg()).map(|(i, _)| i).collect();
        let has_geo = meg.iter().any(|&c| { let l = self.info.as_ref().unwrap().chs[c].loc; l[0] != 0.0 || l[1] != 0.0 || l[2] != 0.0 });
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
            "n_meg": meg.len(),
            "n_picks": self.meg_picks.len(),
            "modality": self.active_modality(),
            "n_eeg": self.info()?.chs.iter().filter(|c| c.type_str() == "eeg").count(),
            "n_eeg_pos": self.info()?.chs.iter().filter(|c| c.type_str() == "eeg" && (c.loc[0] != 0.0 || c.loc[1] != 0.0 || c.loc[2] != 0.0)).count(),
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
        self.after_channel_change();
        Ok(())
    }

    pub(crate) fn build_topos(&mut self) {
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
        self.last_filter = Some(p.clone());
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
        for kind in ["mag", "grad", "eeg"] {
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
        self.icalabel.last = None;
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
        self.epoch_conds = conds.clone();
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
        if let Some(c) = self.er_cov_for_picks() {
            self.noise_cov = Some(c);
            cov_desc = "empty-room recording (empirical, regularized 0.1)".into();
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
        self.mni = None;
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
        self.mni = None;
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
        self.mni = None;
        Ok(())
    }

    pub fn set_dk_colors(&mut self, cm: &Value) {
        // brainchop colormap json with R,G,B arrays, labels 1..68 cortical
        if let (Some(r), Some(g), Some(b)) = (cm["R"].as_array(), cm["G"].as_array(), cm["B"].as_array()) {
            if r.len() < 69 || g.len() < 69 || b.len() < 69 {
                return; // not a DK (104-class) colormap
            }
            self.dk_colors = (1..=68).map(|i| [r[i].as_u64().unwrap_or(128) as u8, g[i].as_u64().unwrap_or(128) as u8, b[i].as_u64().unwrap_or(128) as u8]).collect();
            self.seg_colors = (0..r.len()).map(|i| [r[i].as_u64().unwrap_or(128) as u8, g[i].as_u64().unwrap_or(128) as u8, b[i].as_u64().unwrap_or(128) as u8]).collect();
            self.seg_names = cm["labels"].as_array().map(|a| a.iter().map(|x| x.as_str().unwrap_or("").to_string()).collect()).unwrap_or_default();
        }
    }

    pub fn build_anatomy(&mut self, spacing: f64, progress: &dyn Fn(&str, f64)) -> Res<Value> {
        self.build_anatomy_with(&json!({"spacing": spacing}), progress)
    }

    /// Anatomy with options: {spacing, vol_spacing (0 = cortex only), mesh_mm (display mesh
    /// resolution: 1.2 standard, 0.8 high, 0 full), deep_meshes}.
    pub fn build_anatomy_with(&mut self, o: &Value, progress: &dyn Fn(&str, f64)) -> Res<Value> {
        let t0 = now_ms();
        let c = self.conformed.as_ref().ok_or("no MRI")?;
        let lab = self.labels.as_ref().ok_or("run segmentation first")?;
        let d = anatomy::AnatomyParams::default();
        let p = anatomy::AnatomyParams {
            spacing_mm: o["spacing"].as_f64().unwrap_or(d.spacing_mm),
            vol_spacing_mm: o["vol_spacing"].as_f64().unwrap_or(d.vol_spacing_mm),
            display_decim_mm: o["mesh_mm"].as_f64().unwrap_or(d.display_decim_mm),
            deep_meshes: o["deep_meshes"].as_bool().unwrap_or(true),
            ..d
        };
        let an = anatomy::build(&c.data, lab, &p, progress);
        let deep = anatomy::deep_parcellation(&an.src, &self.seg_names, &self.seg_colors);
        let dk = anatomy::dk_parcellation(&an.src, &self.dk_colors);
        self.atlases = vec![
            dk.clone(),
            anatomy::lobe_parcellation(&an.src),
            anatomy::subdivided_parcellation(&an.src, 114),
            anatomy::subdivided_parcellation(&an.src, 219),
            anatomy::subdivided_parcellation(&an.src, 448),
        ];
        // subject label volumes for display: DK and deep structures from brainchop
        let dkv: Vec<u16> = lab.iter().map(|&l| if (1..=68).contains(&l) { l as u16 } else { 0 }).collect();
        self.atlas_vols = vec![Some(CropVol::from_full(&dkv)), None, None, None, None];
        if an.src.vol_label.len() > 0 {
            let set: Vec<u8> = anatomy::DEEP_LABELS.iter().cloned().filter(|l| !(95..=96).contains(l)).collect();
            let names_in: Vec<String> = set.iter().map(|&l| self.seg_names.get(l as usize).cloned().unwrap_or_default().replace('*', "")).collect();
            let dv: Vec<u16> = lab
                .iter()
                .map(|&l| {
                    let l = if l == 95 || l == 96 { l + 2 } else { l };
                    match set.iter().position(|&x| x == l) {
                        Some(i) => deep.labels.iter().position(|n| *n == names_in[i]).map(|k| k as u16 + 1).unwrap_or(0),
                        None => 0,
                    }
                })
                .collect();
            let comb = anatomy::combine(&dk, &deep, an.src.n_surf);
            self.atlases.push(deep);
            self.atlas_vols.push(Some(CropVol::from_full(&dv)));
            self.atlases.push(comb);
            self.atlas_vols.push(None);
        }
        let out = json!({"ms": now_ms() - t0, "n_src": an.src.rr.len(), "n_surf": an.src.n_surf, "n_vol": an.src.vol_label.len(), "head_v": an.head.rr.len(),
            "pial_v": [an.pial[0].rr.len(), an.pial[1].rr.len()], "skull_v": an.inner_skull.rr.len(),
            "deep_meshes": an.deep.iter().map(|(l, s)| json!({"label": l, "name": self.seg_names.get(*l as usize).cloned().unwrap_or_default().replace('*', ""),
                "color": self.seg_colors.get(*l as usize).cloned().unwrap_or([200, 200, 200]), "n_vertices": s.rr.len()})).collect::<Vec<_>>(),
            "atlases": self.atlases.iter().map(|a| self.atlas_brief(a)).collect::<Vec<_>>(),
            "timings": an.timings});
        self.anat = Some(an);
        self.gain = None;
        self.inv = None;
        self.ggseg_cache.clear();
        Ok(out)
    }

    fn atlas_brief(&self, a: &Parcellation) -> Value {
        json!({"name": a.name, "n": a.labels.len(), "kind": a.kind, "id": a.id})
    }

    /// Register the subject to MNI152 (lazily; cached).
    pub fn mni_registration(&mut self) -> Res<Value> {
        if self.mni.is_none() {
            let lab = self.labels.as_ref().ok_or("run segmentation first")?;
            self.mni = Some(crate::atlas::register(lab)?);
        }
        Ok(serde_json::to_value(self.mni.as_ref().unwrap()).unwrap_or(Value::Null))
    }

    /// Load an MNI atlas (label NIfTI + metadata JSON from web/atlases/index.json), sample it
    /// into the subject and add it to the atlas list. Returns {index, ...}.
    pub fn load_mni_atlas(&mut self, buf: &[u8], meta_json: &str) -> Res<Value> {
        let t0 = now_ms();
        let meta: crate::atlas::AtlasMeta = serde_json::from_str(meta_json).map_err(|e| e.to_string())?;
        if let Some(i) = self.atlases.iter().position(|a| a.id == meta.id) {
            return Ok(json!({"index": i, "cached": true, "atlas": self.atlas_brief(&self.atlases[i])}));
        }
        let reg_info = self.mni_registration()?;
        let at = crate::atlas::MniAtlas::load(buf, meta)?;
        let lab = self.labels.as_ref().ok_or("run segmentation first")?;
        let an = self.anat.as_ref().ok_or("build the anatomy first")?;
        let reg = self.mni.as_ref().unwrap();
        let t1 = now_ms();
        let vol = crate::atlas::subject_volume(&at, reg, lab);
        let t2 = now_ms();
        let p = crate::atlas::parcellate(&at.meta, &vol, lab, &an.src, [(&an.pial[0].rr, &an.pial[0].nn), (&an.pial[1].rr, &an.pial[1].nn)]);
        if p.counts().iter().all(|&c| c == 0) {
            return Err(if p.kind == "cortical" { "no source falls in this atlas".into() } else { "no volume sources in these structures: rebuild the anatomy with deep sources".into() });
        }
        let (p, remap) = p.drop_empty_remap();
        let mut cv = CropVol::from_full(&vol);
        cv.remap(&remap);
        let i = self.atlases.len();
        let brief = self.atlas_brief(&p);
        self.atlases.push(p);
        self.atlas_vols.push(Some(cv));
        Ok(json!({"index": i, "atlas": brief, "registration": reg_info, "ms": {"register_sample": t2 - t1, "total": now_ms() - t0}}))
    }

    /// New atlas = cortical atlas `a` + deep / cerebellar atlas `b`.
    pub fn combine_atlases(&mut self, a: usize, b: usize) -> Res<Value> {
        let an = self.anat.as_ref().ok_or("no anatomy")?;
        let (pa, pb) = (self.atlases.get(a).ok_or("no atlas")?, self.atlases.get(b).ok_or("no atlas")?);
        let id = format!("{}+{}", pa.id, pb.id);
        if let Some(i) = self.atlases.iter().position(|x| x.id == id) {
            return Ok(json!({"index": i, "atlas": self.atlas_brief(&self.atlases[i])}));
        }
        let mut pa = pa.clone();
        if pa.vert_parcel.is_none() {
            pa.vert_parcel = Some([self.atlas_vertex_parcels(a, 0)?, self.atlas_vertex_parcels(a, 1)?]);
        }
        let c = anatomy::combine(&pa, pb, an.src.n_surf);
        let i = self.atlases.len();
        let brief = self.atlas_brief(&c);
        self.atlases.push(c);
        self.atlas_vols.push(None);
        Ok(json!({"index": i, "atlas": brief}))
    }

    /// Subject-space label volume of atlas i (label index + 1, 0 = none), 256^3.
    pub fn atlas_volume(&self, i: usize) -> Res<Vec<u16>> {
        match self.atlas_vols.get(i) {
            Some(Some(v)) => Ok(v.full()),
            _ => Err("this atlas has no volume representation".into()),
        }
    }

    /// Volume sources for display: positions (mm) and brainchop labels.
    pub fn vol_sources(&self) -> Res<Value> {
        let an = self.anat.as_ref().ok_or("no anatomy")?;
        let s = &an.src;
        let rr: Vec<f32> = s.rr[s.n_surf..].iter().flat_map(|r| [(r[0] * 1e3) as f32, (r[1] * 1e3) as f32, (r[2] * 1e3) as f32]).collect();
        Ok(json!({"n_surf": s.n_surf, "rr": rr, "label": s.vol_label}))
    }

    pub fn surface(&self, name: &str) -> Res<&Surface> {
        let an = self.anat.as_ref().ok_or("no anatomy")?;
        Ok(match name {
            "head" => &an.head,
            "head-hd" => &an.head_display,
            "skull" => &an.inner_skull,
            "lh" => &an.pial[0],
            "rh" => &an.pial[1],
            "lh-white" => &an.white[0],
            "rh-white" => &an.white[1],
            n if n.starts_with("deep") => {
                let l: u8 = n[4..].parse().map_err(|_| "bad deep surface")?;
                return an.deep.iter().find(|(x, _)| *x == l).map(|(_, s)| s).ok_or_else(|| "no such structure".to_string());
            }
            _ => return Err("unknown surface".into()),
        })
    }

    pub fn atlas_json(&self, i: usize) -> Res<Value> {
        let a = self.atlases.get(i).ok_or("no atlas")?;
        let an = self.anat.as_ref().ok_or("no anatomy")?;
        let cent = anatomy::parcel_centroids(&an.src, a);
        let counts = a.counts();
        let n_surf = an.src.n_surf;
        let vol: Vec<bool> = {
            let mut v = vec![false; a.labels.len()];
            for (i, &p) in a.src_parcel.iter().enumerate() {
                if p != anatomy::NONE && i >= n_surf {
                    v[p as usize] = true;
                }
            }
            v
        };
        Ok(json!({"name": a.name, "id": a.id, "kind": a.kind, "labels": a.labels, "colors": a.colors, "hemi": a.hemi, "centroids": cent, "counts": counts,
            "volume": vol, "citation": a.citation, "n_surf": n_surf,
            "vol_parcel": a.src_parcel.get(n_surf..).unwrap_or(&[]).iter().map(|&p| if p == anatomy::NONE { -1i64 } else { p as i64 }).collect::<Vec<_>>(), "has_volume_map": matches!(self.atlas_vols.get(i), Some(Some(_)))}))
    }

    /// Per pial vertex parcel index for atlas i, hemisphere h.
    pub fn atlas_vertex_parcels(&self, i: usize, h: usize) -> Res<Vec<u32>> {
        let a = self.atlases.get(i).ok_or("no atlas")?;
        let an = self.anat.as_ref().ok_or("no anatomy")?;
        if let Some(vp) = &a.vert_parcel {
            return Ok(vp[h].clone());
        }
        Ok(if a.id == "dk" {
            an.pial_dk[h].iter().map(|&d| d as u32).collect()
        } else if a.id == "lobes" {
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
        if !matches!(self.atlases[i].kind.as_str(), "cortical" | "whole-brain") {
            return Ok(json!({"atlas": i, "views": [], "ms": 0}));
        }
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
        let eye = Transform { from: 1, to: 4, m: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]] };
        // EEG positions are in the head frame already
        let dev = if self.active_modality() == "eeg" { eye } else { info.dev_head_t.ok_or("no dev_head_t")? };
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

    /// Every MEG and EEG channel with a position, bad ones included, in the MRI
    /// frame (mm): name, type, channel index, bad flag, location and normal.
    /// Feeds the 3D explorer, which needs names to link sensors to results.
    pub fn sensor_layout(&self) -> Res<Value> {
        let info = self.info()?;
        let t = self.head_mri.ok_or("no coregistration")?;
        let dm = info.dev_head_t.map(|d| t.compose(&d));
        let out: Vec<Value> = info
            .chs
            .iter()
            .enumerate()
            .filter_map(|(i, c)| {
                let l = c.loc;
                if !l[..3].iter().all(|x| x.is_finite()) || l[..3].iter().all(|x| *x == 0.0) {
                    return None;
                }
                let (p, n) = if c.is_meg() {
                    let m = dm?;
                    (m.apply([l[0] as f64, l[1] as f64, l[2] as f64]), m.apply_dir([l[9] as f64, l[10] as f64, l[11] as f64]))
                } else if c.type_str() == "eeg" {
                    let p = t.apply([l[0] as f64, l[1] as f64, l[2] as f64]);
                    let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt().max(1e-9);
                    (p, [p[0] / r, p[1] / r, p[2] / r])
                } else {
                    return None;
                };
                Some(json!({"i": i, "name": c.name, "kind": c.type_str(), "bad": info.bads.contains(&c.name), "r": scale(p, 1e3), "n": n}))
            })
            .collect();
        Ok(json!({"modality": self.active_modality(), "sensors": out}))
    }

    // ---------------------------------------------------------- forward
    pub fn forward(&mut self) -> Res<Value> {
        if self.active_modality() == "eeg" {
            return self.eeg_forward();
        }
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

    pub(crate) fn ensure_inverse(&mut self, loose: f64, depth: Option<f64>, mixed: bool) -> Res<f64> {
        let t0 = now_ms();
        let mixed = mixed && self.anat.as_ref().map_or(false, |a| a.src.rr.len() > a.src.n_surf);
        let n_src_all = self.anat.as_ref().map_or(0, |a| a.src.rr.len());
        let prior = if self.prior_on { self.fmri_prior.as_ref().filter(|p| p.weights.len() == n_src_all).map(|p| p.weights.clone()) } else { None };
        if self.inv.as_ref().map_or(false, |i| (i.loose - loose).abs() < 1e-9) && self.inv_mixed == mixed && self.inv_prior == prior.is_some() {
            return Ok(0.0);
        }
        if self.gain.is_none() {
            self.forward()?;
        }
        if self.active_modality() == "eeg" {
            self.ensure_avg_ref_proj();
        }
        let info = self.info()?;
        let an = self.anat.as_ref().unwrap();
        let n_surf = an.src.n_surf;
        let full = self.gain.as_ref().unwrap();
        // cortical-only operator: the first 3 * n_surf gain columns
        let sub;
        let gain = if mixed || full.cols == 3 * n_surf {
            full
        } else {
            let cols: Vec<usize> = (0..3 * n_surf).collect();
            sub = full.select(&(0..full.rows).collect::<Vec<_>>(), &cols);
            &sub
        };
        let names: Vec<String> = self.meg_picks.iter().map(|&c| info.chs[c].name.clone()).collect();
        let noise = match self.noise_cov.clone().or_else(|| self.er_cov_for_picks()) {
            Some(c) => c,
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
        let use_prior = prior.is_some();
        let params = InverseParams { loose, depth, weights: prior, ..Default::default() };
        let inv = inverse::make_inverse_operator(gain, Some(&an.src.nn[..n_surf]), &pc, &proj, &depth_chs, &params);
        self.inv = Some(inv);
        self.inv_mixed = mixed;
        self.inv_prior = use_prior;
        Ok(now_ms() - t0)
    }

    pub(crate) fn meg_rows(&self, data: &[f32], nt: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.meg_picks.len() * nt);
        for &c in &self.meg_picks {
            out.extend_from_slice(&data[c * nt..(c + 1) * nt]);
        }
        out
    }

    pub fn inverse(&mut self, req: &InverseRequest) -> Res<Value> {
        let t0 = now_ms();
        let inv_ms = self.ensure_inverse(req.loose, req.depth, req.mixed)?;
        let ev = self.evokeds.get(req.condition).ok_or("make epochs/evoked first")?;
        let d = self.meg_rows(&ev.data, ev.nt);
        let lambda2 = 1.0 / (req.snr * req.snr);
        let t1 = now_ms();
        if req.method.eq_ignore_ascii_case("dics") {
            return self.inverse_dics(req, t0, inv_ms);
        }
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
        let ns = stc.len() / ev.nt;
        let n_surf = self.anat.as_ref().unwrap().src.n_surf;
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
                      "label": self.atlases.iter().find(|a| a.src_parcel[pk] != anatomy::NONE).map(|a| a.labels[a.src_parcel[pk] as usize].clone())},
            "signed": signed, "mixed": self.inv_mixed, "n_surf": n_surf, "fmri_prior": self.inv_prior && !req.method.eq_ignore_ascii_case("lcmv")});
        self.stc = Some(Stc { data: stc, n_src: ns, nt: ev.nt, tmin: ev.tmin, tstep, signed, method: req.method.clone(), cond: ev.name.clone() });
        Ok(out)
    }

    fn lcmv_filters(&self, reg: f64, cond: usize) -> Res<Mat> {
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
        let info = self.info()?;
        let names: Vec<String> = picks.iter().map(|&c| info.chs[c].name.clone()).collect();
        let dc = cov::empirical_cov(&refs, picks.len(), names);
        self.beamformer_filters(&dc.data, reg)
    }

    /// Unit-noise-gain max-power beamformer filters (MNE `make_lcmv` / `make_dics`
    /// with real filters) for a data covariance or real CSD of the picks, whitened
    /// with the noise covariance (rank = channels − projectors).
    pub(crate) fn beamformer_filters(&self, data_cov: &Mat, reg: f64) -> Res<Mat> {
        let info = self.info()?;
        let full = self.gain.as_ref().ok_or("no forward")?;
        let an = self.anat.as_ref().unwrap();
        let n_src = if self.inv_mixed { an.src.rr.len() } else { an.src.n_surf };
        let gain = &full.select(&(0..full.rows).collect::<Vec<_>>(), &(0..3 * n_src).collect::<Vec<_>>());
        let picks = &self.meg_picks;
        let names: Vec<String> = picks.iter().map(|&c| info.chs[c].name.clone()).collect();
        let noise = match self.noise_cov.clone().or_else(|| self.er_cov_for_picks()) {
            Some(c) => c,
            None => self.ad_hoc_cov()?,
        };
        let (proj, nproj) = cov::make_projector(&info.projs, &names, true);
        let n = names.len();
        let scal = cov::channel_scalings(info, picks);
        let rank = cov::estimate_rank(&noise.data, &(0..n).collect::<Vec<_>>(), &scal, 1e-6).min(n - nproj);
        let pc = cov::prepare_noise_cov(&noise.data, &proj, &[(0..n).collect()], &[rank]);
        let w = cov::whitener(&pc);
        let wp = w.matmul(&proj);
        Ok(inverse::lcmv(gain, data_cov, &wp, Some(&an.src.nn[..n_src]), reg, Some(n - nproj)))
    }

    /// DICS: source power change (dB) between the active and baseline windows in a band.
    fn inverse_dics(&mut self, req: &InverseRequest, t0: f64, inv_ms: f64) -> Res<Value> {
        let t1 = now_ms();
        let (_, ep) = self.epochs.get(req.condition).ok_or("make epochs first")?;
        let tlast = ep.tmin + (ep.n_times - 1) as f64 / ep.sfreq;
        let act = (req.dics_active.0.max(ep.tmin), req.dics_active.1.min(tlast));
        let base = (req.dics_baseline.0.max(ep.tmin), req.dics_baseline.1.min(tlast));
        if act.1 <= act.0 || base.1 <= base.0 {
            return Err("DICS needs non-empty active and baseline windows inside the epochs".into());
        }
        let (pa, pb) = self.dics_power(req.condition, req.dics_fmin, req.dics_fmax, act, base, req.lcmv_reg)?;
        let stc: Vec<f32> = pa.iter().zip(&pb).map(|(a, b)| (10.0 * (a / b.max(1e-300)).log10()) as f32).collect();
        let ns = stc.len();
        let (pk, pv) = stc.iter().enumerate().fold((0, 0f32), |b, (i, &v)| if v.abs() > b.1.abs() { (i, v) } else { b });
        let n_surf = self.anat.as_ref().unwrap().src.n_surf;
        let tmid = 0.5 * (act.0 + act.1);
        let out = json!({"ms": now_ms() - t0, "make_inverse_ms": inv_ms, "apply_ms": now_ms() - t1, "n_src": ns, "nt": 1, "tmin": tmid, "tstep": 1.0 / self.sfreq,
            "peak": {"src": pk, "t": tmid, "value": pv, "pos": scale(self.anat.as_ref().unwrap().src.rr[pk], 1e3),
                     "label": self.atlases.iter().find(|a| a.src_parcel[pk] != anatomy::NONE).map(|a| a.labels[a.src_parcel[pk] as usize].clone())},
            "signed": true, "mixed": self.inv_mixed, "n_surf": n_surf, "units": "dB", "dics": {"fmin": req.dics_fmin, "fmax": req.dics_fmax, "active": act, "baseline": base}});
        self.stc = Some(Stc { data: stc, n_src: ns, nt: 1, tmin: tmid, tstep: 1.0 / self.sfreq, signed: true, method: "DICS".into(), cond: self.evokeds[req.condition].name.clone() });
        Ok(out)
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
        for (i, &p) in a.src_parcel.iter().enumerate().take(s.n_src) {
            if p == anatomy::NONE {
                continue;
            }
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
        let a = self.atlases.get(req.atlas).ok_or("no atlas")?.clone();
        let n_surf = self.anat.as_ref().ok_or("no anatomy")?.src.n_surf;
        let mixed = req.mixed || a.has_volume(n_surf);
        self.ensure_inverse(0.2, Some(0.8), mixed)?;
        let t_inv = now_ms();
        let nl = a.labels.len();
        let nmeg = self.meg_picks.len();
        let lk = if a.has_volume(n_surf) {
            let sp = SpectrumRequest { atlas: req.atlas, source: req.source.clone(), condition: req.condition, tmin: req.tmin, tmax: req.tmax, fmin: req.fmin, fmax: req.fmax,
                seg_len: req.seg_len, inverse: req.inverse.clone(), snr: req.snr, flip: req.flip, mixed: true, ..Default::default() };
            let (segs, _, _) = self.sensor_segments(&sp)?;
            let c = sensor_cov(&segs, nmeg);
            self.label_kernel(&a, &req.inverse, req.snr, req.flip, Some(&c))?
        } else {
            self.label_kernel(&a, &req.inverse, req.snr, req.flip, None)?
        };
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

    // ------------------------------------------------------ spectra
    /// MEG sensor data for spectral analyses: continuous data (low-passed and decimated,
    /// cut in `seg_len` segments) or epochs. Returns (segments [n_meg x nt], nt, sfreq).
    pub fn sensor_segments(&self, req: &SpectrumRequest) -> Res<(Vec<Vec<f32>>, usize, f64)> {
        let nmeg = self.meg_picks.len();
        if nmeg == 0 {
            return Err("no MEG channels".into());
        }
        let use_epochs = match req.source.as_str() {
            "epochs" => true,
            "raw" => false,
            _ => !self.epochs.is_empty(),
        };
        if use_epochs {
            let sel: Vec<&preproc::Epochs> = match req.condition {
                Some(c) => vec![&self.epochs.get(c).ok_or("no such condition")?.1],
                None => self.epochs.iter().map(|(_, e)| e).collect(),
            };
            let first = sel.first().ok_or("no epochs: make epochs or use continuous data")?;
            let nt = first.n_times;
            let segs: Vec<Vec<f32>> = sel.iter().flat_map(|e| e.data.iter()).map(|ep| self.meg_rows(ep, nt)).collect();
            return Ok((segs, nt, self.sfreq));
        }
        let s0 = ((req.tmin.max(0.0) * self.sfreq) as usize).min(self.n_times);
        let s1 = ((req.tmax * self.sfreq) as usize).min(self.n_times);
        if s1 <= s0 + 16 {
            return Err("empty time span".into());
        }
        let n = s1 - s0;
        let mut x = Vec::with_capacity(nmeg * n);
        for &c in &self.meg_picks {
            x.extend_from_slice(&self.data[c * self.n_times + s0..c * self.n_times + s1]);
        }
        // same decimation for every spectral view of one request (PSD range, band and total band)
        let target = (req.fmax.max(req.band.1).max(req.total.1) * 4.0).max(100.0);
        let dec = ((self.sfreq / target).floor() as usize).max(1);
        if dec > 1 {
            if let Some(f) = signal::design_filter(self.sfreq, None, Some(self.sfreq / dec as f64 / 2.5)) {
                signal::apply_fir_zero_phase(&mut x, n, &f);
            }
        }
        let nd = n / dec;
        let sfreq = self.sfreq / dec as f64;
        let seg = ((req.seg_len * sfreq) as usize).clamp(16, nd);
        let nseg = nd / seg;
        let segs: Vec<Vec<f32>> = (0..nseg)
            .map(|k| {
                let mut out = Vec::with_capacity(nmeg * seg);
                for c in 0..nmeg {
                    for t in 0..seg {
                        out.push(x[c * n + (k * seg + t) * dec]);
                    }
                }
                out
            })
            .collect();
        Ok((segs, seg, sfreq))
    }

    /// Linear operator label time course = row . sensor data (n_labels x n_meg).
    /// Cortical labels: mean of the signed normal-component source time courses (with
    /// MNE's sign flip). Volume labels (free orientation): first principal component
    /// of the label's source components under the data covariance `cov` (PCA-flip).
    pub fn label_kernel(&self, a: &Parcellation, inverse: &str, snr: f64, flip: bool, cov: Option<&Mat>) -> Res<Mat> {
        let an = self.anat.as_ref().ok_or("no anatomy")?;
        let inv = self.inv.as_ref().ok_or("no inverse operator")?;
        let k = inv.kernel(1.0 / (snr * snr), Method::parse(inverse), PickOri::Normal);
        let n_surf = an.src.n_surf.min(inv.n_src);
        let nl = a.labels.len();
        let sp: Vec<u32> = a.src_parcel[..n_surf].to_vec();
        let lop = conn::label_operator(&sp, nl, &an.src.nn[..n_surf], flip);
        let ks = k.signed_matrix();
        let mut lk = lop.matmul(&ks);
        if inv.n_src > n_surf {
            let mut members: Vec<Vec<usize>> = vec![vec![]; nl];
            for i in n_surf..inv.n_src {
                let p = a.src_parcel[i];
                if p != anatomy::NONE {
                    members[p as usize].push(i);
                }
            }
            let nmeg = ks.cols;
            let rows: Vec<(usize, Vec<f64>)> = members
                .par_iter()
                .enumerate()
                .filter(|(_, m)| !m.is_empty())
                .map(|(l, m)| {
                    let r: Vec<Vec<f64>> = m.iter().flat_map(|&s| k.source_rows(s)).collect();
                    let q = r.len();
                    // power iteration for the leading eigenvector of R C R^T
                    let mut u = vec![1.0 / (q as f64).sqrt(); q];
                    let mut lam = 0.0;
                    for _ in 0..300 {
                        let mut v = vec![0.0; nmeg];
                        for (j, rj) in r.iter().enumerate() {
                            for c in 0..nmeg {
                                v[c] += u[j] * rj[c];
                            }
                        }
                        let z: Vec<f64> = match cov {
                            Some(cm) => (0..nmeg).map(|i| crate::linalg::dot(cm.row(i), &v)).collect(),
                            None => v,
                        };
                        let mut u2: Vec<f64> = r.iter().map(|rj| crate::linalg::dot(rj, &z)).collect();
                        let nrm = u2.iter().map(|x| x * x).sum::<f64>().sqrt();
                        if nrm <= 0.0 {
                            break;
                        }
                        u2.iter_mut().for_each(|x| *x /= nrm);
                        let d: f64 = u2.iter().zip(&u).map(|(a, b)| (a - b).abs()).sum();
                        u = u2;
                        let done = (nrm - lam).abs() <= 1e-12 * nrm || d < 1e-10;
                        lam = nrm;
                        if done {
                            break;
                        }
                    }
                    // deterministic sign: the largest weight is positive
                    let imax = (0..q).max_by(|&a, &b| u[a].abs().partial_cmp(&u[b].abs()).unwrap()).unwrap_or(0);
                    let sg = if u[imax] < 0.0 { -1.0 } else { 1.0 };
                    let sc = sg / (m.len() as f64).sqrt();
                    let mut w = vec![0.0; nmeg];
                    for (j, rj) in r.iter().enumerate() {
                        for c in 0..nmeg {
                            w[c] += sc * u[j] * rj[c];
                        }
                    }
                    (l, w)
                })
                .collect();
            for (l, w) in rows {
                lk.row_mut(l).copy_from_slice(&w);
            }
        }
        Ok(lk)
    }

    /// Welch power spectra of atlas regions (label time courses through the inverse operator).
    pub fn region_psd(&mut self, req: &SpectrumRequest) -> Res<Value> {
        let t0 = now_ms();
        let a = self.atlases.get(req.atlas).ok_or("no atlas")?.clone();
        let n_surf = self.anat.as_ref().ok_or("build the anatomy first")?.src.n_surf;
        let vol = a.has_volume(n_surf);
        self.ensure_inverse(0.2, Some(0.8), req.mixed || vol)?;
        let t_inv = now_ms();
        let (segs, nt, sfreq) = self.sensor_segments(req)?;
        let nmeg = self.meg_picks.len();
        let cov = if vol { Some(sensor_cov(&segs, nmeg)) } else { None };
        let lk = self.label_kernel(&a, &req.inverse, req.snr, req.flip, cov.as_ref())?;
        let nl = a.labels.len();
        let mut freqs = vec![];
        let mut acc: Vec<f64> = vec![];
        for x in &segs {
            let lt = apply_operator(&lk, x, nt);
            let (f, p) = signal::psd_welch(&lt, nl, nt, sfreq, nt, req.fmin, req.fmax);
            if acc.is_empty() {
                acc = vec![0.0; p.len()];
                freqs = f;
            }
            for (a, b) in acc.iter_mut().zip(p) {
                *a += b / segs.len() as f64;
            }
        }
        let nf = freqs.len();
        let bands = [("delta", 1.0, 4.0), ("theta", 4.0, 8.0), ("alpha", 8.0, 13.0), ("beta", 13.0, 30.0), ("gamma", 30.0, 45.0)];
        let df = if nf > 1 { freqs[1] - freqs[0] } else { 1.0 };
        let band_power: Vec<Vec<f64>> = (0..nl)
            .map(|l| bands.iter().map(|(_, lo, hi)| (0..nf).filter(|&k| freqs[k] >= *lo && freqs[k] < *hi).map(|k| acc[l * nf + k] * df).sum()).collect())
            .collect();
        let peak: Vec<Value> = (0..nl)
            .map(|l| {
                let ks: Vec<usize> = (0..nf).filter(|&k| freqs[k] >= 7.0 && freqs[k] <= 14.0).collect();
                // alpha peak: maximum above the 1/f trend (log-log line through the band edges)
                if ks.len() < 3 {
                    return Value::Null;
                }
                let (k0, k1) = (ks[0], ks[ks.len() - 1]);
                let (lf0, lf1) = (freqs[k0].ln(), freqs[k1].ln());
                let (lp0, lp1) = (acc[l * nf + k0].max(1e-300).ln(), acc[l * nf + k1].max(1e-300).ln());
                let mut best = (f64::MIN, 0.0);
                for &k in &ks {
                    let trend = lp0 + (lp1 - lp0) * (freqs[k].ln() - lf0) / (lf1 - lf0);
                    let e = acc[l * nf + k].max(1e-300).ln() - trend;
                    if e > best.0 {
                        best = (e, freqs[k]);
                    }
                }
                if best.0 > 0.05 { json!(best.1) } else { Value::Null }
            })
            .collect();
        Ok(json!({"freqs": freqs, "n": nl, "nf": nf, "psd": acc.iter().map(|v| *v as f32).collect::<Vec<f32>>(), "labels": a.labels, "colors": a.colors,
            "bands": bands.iter().map(|b| json!({"name": b.0, "fmin": b.1, "fmax": b.2})).collect::<Vec<_>>(), "band_power": band_power, "peak_alpha": peak,
            "counts": a.counts(), "n_segments": segs.len(), "seg_times": nt, "sfreq": sfreq, "mixed": self.inv_mixed, "method": req.inverse,
            "unit": if req.inverse.eq_ignore_ascii_case("MNE") { "A²m²/Hz" } else { "(noise-normalized)²/Hz" },
            "ms": {"inverse": t_inv - t0, "total": now_ms() - t0}}))
    }

    /// Band power of every source (and relative to the `total` band):
    /// P_s = sum_j k_sj C_band k_sj^T, with C_band the band-limited Welch cross-spectrum of the
    /// sensors (exactly the integral of the source PSD over the band).
    pub fn source_band_power(&mut self, req: &SpectrumRequest) -> Res<Value> {
        let t0 = now_ms();
        self.ensure_inverse(0.2, Some(0.8), req.mixed)?;
        let (segs, nt, sfreq) = self.sensor_segments(req)?;
        let nmeg = self.meg_picks.len();
        let cb = band_csd(&segs, nmeg, nt, sfreq, req.band.0, req.band.1);
        let ct = band_csd(&segs, nmeg, nt, sfreq, req.total.0, req.total.1);
        let inv = self.inv.as_ref().unwrap();
        let k = inv.kernel(1.0 / (req.snr * req.snr), Method::parse(&req.inverse), PickOri::Norm);
        let ns = inv.n_src;
        let pw = |c: &Mat| -> Vec<f64> {
            let kc = k.k.matmul(c);
            (0..ns)
                .into_par_iter()
                .map(|s| {
                    let nn = k.noise_norm.as_ref().map(|v| v[s]).unwrap_or(1.0);
                    (0..3).map(|j| crate::linalg::dot(kc.row(3 * s + j), k.k.row(3 * s + j))).sum::<f64>() * nn * nn
                })
                .collect()
        };
        let p = pw(&cb);
        let pt = pw(&ct);
        let rel: Vec<f32> = p.iter().zip(&pt).map(|(a, b)| if *b > 0.0 { (a / b) as f32 } else { 0.0 }).collect();
        let pmax = p.iter().cloned().fold(0.0, f64::max);
        Ok(json!({"n_src": ns, "power": p.iter().map(|v| *v as f32).collect::<Vec<f32>>(), "relative": rel, "vmax": pmax, "band": req.band, "total": req.total,
            "n_segments": segs.len(), "mixed": self.inv_mixed, "method": req.inverse, "ms": now_ms() - t0}))
    }

    /// Welch power spectrum of one source (sum over its orientation components).
    pub fn source_psd(&mut self, src: usize, req: &SpectrumRequest) -> Res<Value> {
        self.ensure_inverse(0.2, Some(0.8), req.mixed)?;
        let (segs, nt, sfreq) = self.sensor_segments(req)?;
        let inv = self.inv.as_ref().unwrap();
        if src >= inv.n_src {
            return Err("source index out of range".into());
        }
        let k = inv.kernel(1.0 / (req.snr * req.snr), Method::parse(&req.inverse), PickOri::Norm);
        let rows = k.source_rows(src);
        let m = Mat::from_vec(rows.len(), rows[0].len(), rows.concat());
        let mut freqs = vec![];
        let mut acc = vec![];
        for x in &segs {
            let lt = apply_operator(&m, x, nt);
            let (f, p) = signal::psd_welch(&lt, rows.len(), nt, sfreq, nt, req.fmin, req.fmax);
            let nf = f.len();
            if acc.is_empty() {
                acc = vec![0.0; nf];
                freqs = f;
            }
            for r in 0..rows.len() {
                for i in 0..nf {
                    acc[i] += p[r * nf + i] / segs.len() as f64;
                }
            }
        }
        let an = self.anat.as_ref().unwrap();
        Ok(json!({"src": src, "freqs": freqs, "psd": acc, "pos": scale(an.src.rr[src], 1e3), "volume": src >= an.src.n_surf}))
    }
}

pub(crate) fn apply_rows(data: &mut [f32], nt: usize, rows: &[usize], f: &signal::FirFilter) {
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

/// rows of `op` (n_out x n_in) applied to channel-major data (n_in x nt)
fn apply_operator(op: &Mat, x: &[f32], nt: usize) -> Vec<f32> {
    let nin = op.cols;
    let mut out = vec![0f32; op.rows * nt];
    out.par_chunks_mut(nt).enumerate().for_each(|(l, row)| {
        let w = op.row(l);
        let mut acc = vec![0f64; nt];
        for c in 0..nin {
            let wc = w[c];
            if wc == 0.0 {
                continue;
            }
            let xr = &x[c * nt..(c + 1) * nt];
            for t in 0..nt {
                acc[t] += wc * xr[t] as f64;
            }
        }
        for t in 0..nt {
            row[t] = acc[t] as f32;
        }
    });
    out
}

/// Average sensor covariance of demeaned segments.
pub fn sensor_cov(segs: &[Vec<f32>], n: usize) -> Mat {
    let mut c = Mat::zeros(n, n);
    if segs.is_empty() {
        return c;
    }
    let nt = segs[0].len() / n;
    let parts: Vec<Vec<f64>> = segs
        .par_iter()
        .map(|x| {
            let mut z = vec![0f64; n * nt];
            for i in 0..n {
                let r = &x[i * nt..(i + 1) * nt];
                let m = r.iter().map(|&v| v as f64).sum::<f64>() / nt as f64;
                for t in 0..nt {
                    z[i * nt + t] = r[t] as f64 - m;
                }
            }
            let mut out = vec![0f64; n * n];
            for i in 0..n {
                for j in i..n {
                    let v = crate::linalg::dot(&z[i * nt..(i + 1) * nt], &z[j * nt..(j + 1) * nt]) / nt as f64;
                    out[i * n + j] = v;
                    out[j * n + i] = v;
                }
            }
            out
        })
        .collect();
    for p in parts {
        for (a, b) in c.data.iter_mut().zip(p) {
            *a += b / segs.len() as f64;
        }
    }
    c
}

/// Band-limited sensor cross-spectrum (real part), Welch-scaled like `psd_welch`:
/// diag = integral of the channel PSD over [fmin, fmax].
pub fn band_csd(segs: &[Vec<f32>], n: usize, nt: usize, sfreq: f64, fmin: f64, fmax: f64) -> Mat {
    use rustfft::{num_complex::Complex64, FftPlanner};
    let win = signal::hamming_periodic(nt);
    let wss: f64 = win.iter().map(|w| w * w).sum();
    let nfull = nt / 2 + 1;
    let keep: Vec<usize> = (0..nfull).filter(|&k| { let f = k as f64 * sfreq / nt as f64; f >= fmin && f <= fmax }).collect();
    let nk = keep.len();
    let df = sfreq / nt as f64;
    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(nt);
    let mut c = Mat::zeros(n, n);
    if nk == 0 || segs.is_empty() {
        return c;
    }
    for x in segs {
        // spectra of all channels at the kept bins
        let spec: Vec<Vec<Complex64>> = (0..n)
            .into_par_iter()
            .map(|i| {
                let r = &x[i * nt..(i + 1) * nt];
                let m = r.iter().map(|&v| v as f64).sum::<f64>() / nt as f64;
                let mut buf: Vec<Complex64> = (0..nt).map(|t| Complex64::new((r[t] as f64 - m) * win[t], 0.0)).collect();
                fft.process(&mut buf);
                keep.iter().map(|&k| {
                    let one_sided = if k != 0 && !(nt % 2 == 0 && k == nt / 2) { 2.0f64.sqrt() } else { 1.0 };
                    buf[k] * one_sided
                }).collect()
            })
            .collect();
        let scale = df / (sfreq * wss * segs.len() as f64);
        let rows: Vec<Vec<f64>> = (0..n)
            .into_par_iter()
            .map(|i| (0..n).map(|j| (0..nk).map(|k| (spec[i][k] * spec[j][k].conj()).re).sum::<f64>() * scale).collect())
            .collect();
        for (i, r) in rows.iter().enumerate() {
            for j in 0..n {
                c.data[i * n + j] += r[j];
            }
        }
    }
    c
}

#[cfg(test)]
mod spectra_tests {
    use super::*;
    #[test]
    fn band_csd_matches_welch() {
        let (n, nt, sf) = (5usize, 400usize, 200.2);
        let mut seed = 1u64;
        let mut rnd = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((seed >> 33) as f64 / (1u64 << 31) as f64) - 0.5 };
        let segs: Vec<Vec<f32>> = (0..4).map(|_| (0..n * nt).map(|_| rnd() as f32).collect()).collect();
        let w: Vec<f64> = (0..n).map(|_| rnd()).collect();
        let c = band_csd(&segs, n, nt, sf, 8.0, 13.0);
        let mut cw = vec![0.0; n];
        for i in 0..n { for j in 0..n { cw[i] += c.data[i * n + j] * w[j]; } }
        let p: f64 = (0..n).map(|i| w[i] * cw[i]).sum();
        let op = Mat::from_vec(1, n, w.clone());
        let mut acc = 0.0;
        let mut df = 0.0;
        for x in &segs {
            let lt = apply_operator(&op, x, nt);
            let (f, ps) = signal::psd_welch(&lt, 1, nt, sf, nt, 8.0, 13.0);
            df = f[1] - f[0];
            acc += ps.iter().sum::<f64>() / segs.len() as f64;
        }
        let q = acc * df;
        eprintln!("csd {} welch {} rel {:e}", p, q, (p - q).abs() / q);
        assert!((p - q).abs() / q < 1e-5);
    }
}
