//! ICA component labelling in the session (see icalabel.rs): ICLabel for EEG
//! decompositions, MEGnet for MEG ones. The ONNX networks are installed once
//! (the browser fetches them from web/models) and run on the current ICA.

use crate::clock::now_ms;
use crate::fm::onnx::Model;
use crate::icalabel as il;
use crate::session::{Res, Session};
use serde_json::{json, Value};

#[derive(Default)]
pub struct IcaLabelState {
    pub iclabel: Option<Model>,
    pub megnet: Option<Model>,
    /// last result (labels shown on the ICA cards, kept until the ICA changes)
    pub last: Option<Value>,
}

impl Session {
    /// Parse and keep one of the networks ("iclabel" or "megnet").
    pub fn icalabel_install(&mut self, kind: &str, onnx: &[u8]) -> Res<Value> {
        let m = Model::parse(onnx)?;
        let n = m.n_params();
        match kind {
            "iclabel" => self.icalabel.iclabel = Some(m),
            "megnet" => self.icalabel.megnet = Some(m),
            _ => return Err(format!("unknown ICA classifier {kind}")),
        }
        Ok(json!({"kind": kind, "params": n}))
    }

    /// Which classifier fits the current ICA ("iclabel" for EEG, "megnet"
    /// for MEG with magnetometers), and whether each is installed.
    pub fn icalabel_status(&self) -> Res<Value> {
        let info = self.info()?;
        let ica = self.ica.as_ref();
        let kinds: Vec<&str> = ica.map(|i| i.picks.iter().map(|&c| info.chs[c].type_str()).collect()).unwrap_or_default();
        let eeg = kinds.iter().any(|k| *k == "eeg");
        let mag = kinds.iter().any(|k| *k == "mag");
        let auto = if eeg { "iclabel" } else if mag { "megnet" } else { "" };
        Ok(json!({"auto": auto, "has_ica": ica.is_some(), "iclabel_ready": self.icalabel.iclabel.is_some(), "megnet_ready": self.icalabel.megnet.is_some(),
                  "duration": self.n_times as f64 / self.sfreq}))
    }

    /// Label every component of the current ICA. `kind` is "iclabel",
    /// "megnet" or "auto".
    pub fn icalabel_run(&mut self, kind: &str) -> Res<Value> {
        let t0 = now_ms();
        let kind = if kind == "auto" { self.icalabel_status()?["auto"].as_str().unwrap_or("").to_string() } else { kind.to_string() };
        let info = self.info()?.clone();
        let ica = self.ica.as_ref().ok_or("fit ICA first")?;
        let nt = self.n_times;
        let mut notes: Vec<String> = vec![];
        let (classes, probs): (Vec<&str>, Vec<f32>) = match kind.as_str() {
            "iclabel" => {
                let model = self.icalabel.iclabel.as_ref().ok_or("ICLabel network is not loaded")?;
                // EEG picks of the decomposition (ICLabel is an EEG model)
                let sel: Vec<usize> = (0..ica.picks.len()).filter(|&j| info.chs[ica.picks[j]].type_str() == "eeg").collect();
                if sel.len() < 4 {
                    return Err("ICLabel needs an ICA fitted on EEG channels (switch the modality to EEG and refit)".into());
                }
                if sel.len() != ica.picks.len() {
                    return Err("ICLabel needs an ICA fitted on EEG channels only".into());
                }
                let mut pos = vec![];
                for &j in &sel {
                    let l = &info.chs[ica.picks[j]].loc;
                    let p = [l[0] as f64, l[1] as f64, l[2] as f64];
                    if p.iter().all(|v| *v == 0.0) || p.iter().any(|v| !v.is_finite()) {
                        return Err(format!("channel {} has no position; set a montage first", info.chs[ica.picks[j]].name));
                    }
                    pos.push(p);
                }
                let nch = sel.len();
                let mut data = vec![0f32; nch * nt];
                for (k, &j) in sel.iter().enumerate() {
                    let c = ica.picks[j];
                    data[k * nt..(k + 1) * nt].copy_from_slice(&self.data[c * nt..(c + 1) * nt]);
                }
                // EEGLAB weights act on microvolts without the pre-whitening
                // (as mne-icalabel builds them from an MNE ICA)
                let mut w = vec![0f64; ica.n_comp * nch];
                for c in 0..ica.n_comp {
                    for (k, &j) in sel.iter().enumerate() {
                        w[c * nch + k] = ica.unmix.at(c, j);
                    }
                }
                if self.eeg_ref != "average" {
                    notes.push("the EEG is not re-referenced to the common average, which ICLabel expects (Re-reference in the Data step)".to_string());
                }
                if self.sfreq < 200.0 {
                    notes.push(format!("sampling rate {} Hz: ICLabel's PSD feature expects up to 100 Hz", self.sfreq));
                }
                let f = il::iclabel_features(&data, nch, nt, self.sfreq, &w, ica.n_comp, &pos);
                (il::ICLABEL_CLASSES.to_vec(), il::iclabel_run(model, &f)?)
            }
            "megnet" => {
                let model = self.icalabel.megnet.as_ref().ok_or("MEGnet network is not loaded")?;
                let mags: Vec<usize> = (0..ica.picks.len()).filter(|&j| info.chs[ica.picks[j]].type_str() == "mag").collect();
                if mags.len() < 4 {
                    return Err("MEGnet needs an ICA that includes magnetometers".into());
                }
                let loc: Vec<[f64; 3]> = mags.iter().map(|&j| {
                    let l = &info.chs[ica.picks[j]].loc;
                    [l[0] as f64, l[1] as f64, l[2] as f64]
                }).collect();
                let lay = il::MegnetLayout::new(&loc)?;
                // sources at 250 Hz
                let src = ica.sources(&self.data, nt);
                let (ts, n250) = if (self.sfreq - 250.0).abs() > 1e-6 { crate::signal::resample(&src, ica.n_comp, nt, 250.0, self.sfreq) } else { (src, nt) };
                if n250 < 15000 {
                    return Err(format!("MEGnet needs at least 60 s of recording (this one is {:.1} s)", nt as f64 / self.sfreq));
                }
                if ica.n_comp != 20 {
                    notes.push(format!("MEGnet was trained on 20-component decompositions (this one has {})", ica.n_comp));
                }
                let mut p = vec![];
                for c in 0..ica.n_comp {
                    // scalp map in channel units (mixing / pre-whitening scale)
                    let v: Vec<f64> = mags.iter().map(|&j| ica.mix.at(j, c) / ica.scale[j]).collect();
                    let img = lay.image(&v);
                    p.extend(il::megnet_run(model, &img, &ts[c * n250..(c + 1) * n250])?);
                }
                (il::MEGNET_CLASSES.to_vec(), p)
            }
            "" => return Err("no classifier fits this ICA (needs EEG or magnetometer channels)".into()),
            k => return Err(format!("unknown ICA classifier {k}")),
        };
        let nc = classes.len();
        let rows: Vec<Vec<f32>> = probs.chunks(nc).map(|r| r.to_vec()).collect();
        let labels: Vec<&str> = rows.iter().map(|r| classes[r.iter().enumerate().fold(0, |b, (i, &v)| if v > r[b] { i } else { b })]).collect();
        let out = json!({"model": if kind == "iclabel" { "ICLabel" } else { "MEGnet" }, "kind": kind, "classes": classes, "probs": rows, "labels": labels, "notes": notes, "ms": now_ms() - t0});
        self.icalabel.last = Some(out.clone());
        Ok(out)
    }
}
