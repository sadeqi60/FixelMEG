//! Automatic sleep staging with SleepFM through the session: channel to
//! modality assignment, the release's preprocessing, per-modality encoding,
//! the staging head (5 s predictions, averaged to 30 s epochs), agreement with
//! a scored hypnogram, modality ablation and the night's embedding map.

use crate::fm::sleepfm::{self, SleepFm, EMBED, MODALITIES, PATCH, STAGES};
use crate::fm::st::Weights;
use crate::session::{Res, Session};
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::{json, Value};

#[derive(Default)]
pub struct SleepFmState {
    pub model: Option<SleepFm>,
    /// cached modality embeddings: (key, embeddings (4, n, EMBED), present, n_patches)
    pub emb: Option<(String, Vec<f32>, [bool; 4], usize)>,
    /// the scored hypnogram (30 s) set aside when a prediction replaced it
    pub scored: Option<Vec<i8>>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub struct SleepFmRequest {
    /// (channel name, modality index 0–3, or -1 to leave out); empty: automatic
    pub assign: Vec<(String, i32)>,
    /// replace the session hypnogram with the predicted one (30 s epochs)
    pub use_as_hypnogram: bool,
    /// stage again with each modality left out
    pub ablation: bool,
    /// time range in s (tmax 0: to the end); a night longer than the staging
    /// head takes is cropped to the scored sleep period (±30 min) when known
    pub tmin: f64,
    pub tmax: f64,
}

/// Cohen's kappa, accuracy, per-stage F1 and the confusion matrix (rows:
/// reference, columns: prediction) over epochs scored in both.
pub fn agreement(r: &[i8], p: &[i8]) -> Value {
    let mut cm = [[0usize; 5]; 5];
    let mut n = 0usize;
    for (&a, &b) in r.iter().zip(p) {
        if (0..5).contains(&a) && (0..5).contains(&b) {
            cm[a as usize][b as usize] += 1;
            n += 1;
        }
    }
    if n == 0 {
        return Value::Null;
    }
    let diag: usize = (0..5).map(|i| cm[i][i]).sum();
    let acc = diag as f64 / n as f64;
    let rs: Vec<f64> = (0..5).map(|i| cm[i].iter().sum::<usize>() as f64).collect();
    let cs: Vec<f64> = (0..5).map(|j| (0..5).map(|i| cm[i][j]).sum::<usize>() as f64).collect();
    let pe: f64 = (0..5).map(|i| rs[i] * cs[i]).sum::<f64>() / (n as f64 * n as f64);
    let kappa = if pe < 1.0 { (acc - pe) / (1.0 - pe) } else { 1.0 };
    let f1: Vec<Value> = (0..5)
        .map(|i| {
            let tp = cm[i][i] as f64;
            if rs[i] + cs[i] == 0.0 { Value::Null } else { json!(2.0 * tp / (rs[i] + cs[i])) }
        })
        .collect();
    let macro_f1 = {
        let v: Vec<f64> = f1.iter().filter_map(|x| x.as_f64()).collect();
        v.iter().sum::<f64>() / v.len().max(1) as f64
    };
    json!({"n": n, "accuracy": acc, "kappa": kappa, "f1": f1, "macro_f1": macro_f1, "confusion": cm})
}

impl Session {
    pub fn sleepfm_install(&mut self, buf: &[u8]) -> Res<Value> {
        let t0 = crate::clock::now_ms();
        let ws = Weights::from_safetensors(buf, &[])?;
        let m = SleepFm::new(&ws)?;
        let r = json!({"params": m.n_params, "max_hours": m.max_patches() as f64 * 5.0 / 3600.0, "ms": crate::clock::now_ms() - t0});
        self.sleepfm.model = Some(m);
        self.sleepfm.emb = None;
        Ok(r)
    }

    /// Channels with their automatic modality (-1: not used).
    pub fn sleepfm_channels(&self) -> Res<Value> {
        let info = self.info.as_ref().ok_or("load a recording first")?;
        let ch: Vec<Value> = info
            .chs
            .iter()
            .filter(|c| c.type_str() != "stim")
            .map(|c| {
                let bad = info.bads.contains(&c.name);
                let m = if bad { -1 } else { sleepfm::guess_modality(&c.name, c.type_str()).map_or(-1, |m| m as i32) };
                json!({"name": c.name, "type": c.type_str(), "bad": bad, "modality": m})
            })
            .collect();
        Ok(json!({"channels": ch, "modalities": MODALITIES}))
    }

    fn sleepfm_assign(&self, req: &SleepFmRequest) -> Res<Vec<Vec<usize>>> {
        let info = self.info.as_ref().ok_or("load a recording first")?;
        let mut groups = vec![vec![]; 4];
        if req.assign.is_empty() {
            for (i, c) in info.chs.iter().enumerate() {
                if c.type_str() == "stim" || info.bads.contains(&c.name) {
                    continue;
                }
                if let Some(m) = sleepfm::guess_modality(&c.name, c.type_str()) {
                    groups[m].push(i);
                }
            }
        } else {
            for (name, m) in &req.assign {
                if *m < 0 || *m > 3 {
                    continue;
                }
                let i = info.chs.iter().position(|c| &c.name == name).ok_or(format!("no channel {name}"))?;
                groups[*m as usize].push(i);
            }
        }
        if groups.iter().all(|g| g.is_empty()) {
            return Err("no channels assigned to a SleepFM modality (EEG/EOG, respiration, ECG or EMG)".into());
        }
        Ok(groups)
    }

    pub fn sleepfm_stage(&mut self, req: &SleepFmRequest, progress: &mut dyn FnMut(&str, f64)) -> Res<Value> {
        let t0 = crate::clock::now_ms();
        let groups = self.sleepfm_assign(req)?;
        let model = self.sleepfm.model.as_ref().ok_or("load the SleepFM model first")?;
        let sf = self.sfreq;
        let dur = self.n_times as f64 / sf;
        let n_ep_all = (dur / 30.0).floor() as usize;
        // reference hypnogram (loaded, else EDF+ annotations), 30 s epochs from the start
        let reference_all: Option<Vec<i8>> = match &self.hypnogram {
            _ if self.sleepfm.scored.is_some() => self.sleepfm.scored.clone(),
            Some((e, h)) if (*e - 30.0).abs() < 1e-9 => Some(h.clone()),
            _ => {
                let h = crate::sleep::hypnogram_from_annotations(&self.annotations, 30.0, n_ep_all);
                if h.iter().any(|&c| c >= 0) { Some(h) } else { None }
            }
        };
        let max_s = model.max_patches() as f64 * 5.0;
        let mut notes = vec![];
        let (mut t0s, mut t1s) = (req.tmin.max(0.0), if req.tmax > 0.0 { req.tmax.min(dur) } else { dur });
        t0s = (t0s / 30.0).floor() * 30.0;
        if t1s - t0s > max_s {
            let sleep_ep: Vec<usize> = reference_all.iter().flat_map(|h| h.iter().enumerate().filter(|(_, &c)| (1..5).contains(&c)).map(|(i, _)| i)).collect();
            if let (Some(&a), Some(&b)) = (sleep_ep.first(), sleep_ep.last()) {
                let a = ((a as f64 * 30.0 - 1800.0).max(t0s) / 30.0).floor() * 30.0;
                t0s = a;
                t1s = ((b as f64 + 1.0) * 30.0 + 1800.0).min(t1s).min(a + max_s);
                notes.push(format!("the recording ({:.1} h) is longer than the {:.1} h the staging head takes: staged the scored sleep period ±30 min ({:.1}–{:.1} h)", dur / 3600.0, max_s / 3600.0, t0s / 3600.0, t1s / 3600.0));
            } else {
                t1s = t0s + max_s;
                notes.push(format!("the recording ({:.1} h) is longer than the {:.1} h the staging head takes: staged the first {:.1} h (set a time range)", dur / 3600.0, max_s / 3600.0, max_s / 3600.0));
            }
        }
        let s0 = (t0s * sf).round() as usize;
        let s1 = ((t1s * sf).round() as usize).min(self.n_times);
        let n = s1 - s0;
        let n128 = ((n as f64 / sf) * sleepfm::SFREQ) as usize;
        let n_patches = n128 / PATCH;
        if n_patches < 6 {
            return Err("the time range is shorter than 30 s".into());
        }
        let ep0 = (t0s / 30.0).round() as usize;
        let info = self.info.as_ref().unwrap();
        let key = format!("{:?}|{}|{}|{}|{}", groups, s0, s1, self.filter_desc, self.eeg_ref);
        let cached = matches!(&self.sleepfm.emb, Some((k, ..)) if *k == key);
        if !cached {
            let mut emb = vec![0f32; 4 * n_patches * EMBED];
            let mut present = [false; 4];
            let n_mod = groups.iter().filter(|g| !g.is_empty()).count();
            let mut k_mod = 0;
            for (m, g) in groups.iter().enumerate() {
                if g.is_empty() {
                    continue;
                }
                progress(&format!("preprocessing {} ({} channels)", MODALITIES[m], g.len()), k_mod as f64 / n_mod as f64);
                let pre: Vec<Vec<f32>> = g
                    .par_iter()
                    .map(|&c| {
                        let nt = self.n_times;
                        let x: Vec<f64> = self.data[c * nt + s0..c * nt + s1].iter().map(|&v| v as f64).collect();
                        sleepfm::preprocess(&x, sf)
                    })
                    .collect::<Result<_, _>>()?;
                let mut x = vec![0f32; g.len() * n_patches * PATCH];
                for (ci, p) in pre.iter().enumerate() {
                    x[ci * n_patches * PATCH..(ci + 1) * n_patches * PATCH].copy_from_slice(&p[..n_patches * PATCH]);
                }
                let label = format!("encoding {}", MODALITIES[m]);
                let base = k_mod as f64 / n_mod as f64;
                let e = model.encode_modality(&x, g.len(), n_patches, &mut |f| progress(&label, base + f / n_mod as f64));
                emb[m * n_patches * EMBED..(m + 1) * n_patches * EMBED].copy_from_slice(&e);
                present[m] = true;
                k_mod += 1;
            }
            self.sleepfm.emb = Some((key, emb, present, n_patches));
        }
        let (_, emb, present, _) = self.sleepfm.emb.as_ref().unwrap();
        let present = *present;
        progress("staging the night", 1.0);
        let out = model.stage(emb.clone(), present, n_patches)?;
        let probs = softmax(&out.logits, 5);
        // 30 s epochs: mean of the six 5 s probabilities
        let n_ep = n_patches / 6;
        let ep_probs: Vec<[f32; 5]> = (0..n_ep)
            .map(|e| {
                let mut p = [0f32; 5];
                for k in 0..6 {
                    for s in 0..5 {
                        p[s] += probs[(e * 6 + k) * 5 + s] / 6.0;
                    }
                }
                p
            })
            .collect();
        let hyp: Vec<i8> = ep_probs.iter().map(argmax).collect();
        let conf: Vec<f32> = ep_probs.iter().map(|p| p.iter().cloned().fold(0.0, f32::max)).collect();
        let reference: Option<Vec<i8>> = reference_all.as_ref().map(|h| (0..n_ep).map(|e| h.get(ep0 + e).cloned().unwrap_or(-2)).collect());
        let agree = reference.as_ref().map(|r| agreement(r, &hyp));
        // modality ablation: stage again without each present modality
        let mut ablation = vec![];
        if req.ablation && present.iter().filter(|&&p| p).count() > 1 {
            for m in 0..4 {
                if !present[m] {
                    continue;
                }
                progress(&format!("staging without {}", MODALITIES[m]), 1.0);
                let mut pr = present;
                pr[m] = false;
                let mut e2 = emb.clone();
                e2[m * n_patches * EMBED..(m + 1) * n_patches * EMBED].iter_mut().for_each(|v| *v = 0.0);
                let o = model.stage(e2, pr, n_patches)?;
                let pp = softmax(&o.logits, 5);
                let h2: Vec<i8> = (0..n_ep)
                    .map(|e| {
                        let mut p = [0f32; 5];
                        for k in 0..6 {
                            for s in 0..5 {
                                p[s] += pp[(e * 6 + k) * 5 + s];
                            }
                        }
                        argmax(&p)
                    })
                    .collect();
                let same = hyp.iter().zip(&h2).filter(|(a, b)| a == b).count() as f64 / n_ep.max(1) as f64;
                ablation.push(json!({
                    "modality": MODALITIES[m], "agreement_with_full": same,
                    "vs_reference": reference.as_ref().map(|r| agreement(r, &h2)),
                }));
            }
        }
        // night map: PCA (2-D) of the 30 s mean staging features
        let feats: Vec<f64> = (0..n_ep)
            .flat_map(|e| {
                let f = &out.features;
                (0..EMBED).map(move |d| (0..6).map(|k| f[(e * 6 + k) * EMBED + d] as f64).sum::<f64>() / 6.0)
            })
            .collect();
        let map = pca2(&feats, n_ep, EMBED);
        let stats = crate::sleep::sleep_statistics(&hyp, 30.0);
        let used: Vec<Value> = groups
            .iter()
            .enumerate()
            .map(|(m, g)| json!({"modality": MODALITIES[m], "channels": g.iter().map(|&c| info.chs[c].name.clone()).collect::<Vec<_>>()}))
            .collect();
        if req.use_as_hypnogram {
            let mut full = vec![-2i8; n_ep_all.max(ep0 + n_ep)];
            full[ep0..ep0 + n_ep].copy_from_slice(&hyp);
            if self.sleepfm.scored.is_none() {
                self.sleepfm.scored = reference_all.clone();
            }
            self.hypnogram = Some((30.0, full));
        }
        if !self.filter_desc.is_empty() {
            notes.push(format!("the data were filtered in the app ({}); SleepFM was trained on unfiltered recordings", self.filter_desc));
        }
        if !present[0] {
            notes.push("no EEG/EOG channel: staging from the other modalities only".into());
        }
        Ok(json!({
            "ms": crate::clock::now_ms() - t0, "cached_embeddings": cached,
            "stages": STAGES, "n_patches": n_patches, "t0": t0s, "t1": t1s, "epoch0": ep0, "n_epochs": n_ep,
            "probs5": probs, "epoch_probs": ep_probs, "hypnogram": hyp, "confidence": conf,
            "reference": reference, "agreement": agree, "ablation": ablation,
            "stats": stats, "map": map, "modalities": used, "used_as_hypnogram": req.use_as_hypnogram,
            "notes": notes,
        }))
    }
}

fn softmax(x: &[f32], k: usize) -> Vec<f32> {
    x.chunks(k)
        .flat_map(|r| {
            let m = r.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = r.iter().map(|v| (v - m).exp()).collect();
            let z: f32 = e.iter().sum();
            e.into_iter().map(move |v| v / z)
        })
        .collect()
}

fn argmax(p: &[f32; 5]) -> i8 {
    let mut b = 0;
    for s in 1..5 {
        if p[s] > p[b] {
            b = s;
        }
    }
    b as i8
}

/// First two principal-component scores of rows x (n, d), by power iteration.
fn pca2(x: &[f64], n: usize, d: usize) -> Vec<[f32; 2]> {
    if n < 3 {
        return vec![[0.0, 0.0]; n];
    }
    let mean: Vec<f64> = (0..d).map(|j| (0..n).map(|i| x[i * d + j]).sum::<f64>() / n as f64).collect();
    let xc: Vec<f64> = (0..n * d).map(|k| x[k] - mean[k % d]).collect();
    let mut cov = vec![0f64; d * d];
    for i in 0..n {
        let r = &xc[i * d..(i + 1) * d];
        for a in 0..d {
            for b in 0..d {
                cov[a * d + b] += r[a] * r[b];
            }
        }
    }
    let mut comps: Vec<Vec<f64>> = vec![];
    for _ in 0..2 {
        let mut v: Vec<f64> = (0..d).map(|j| 1.0 + (j as f64 * 0.37).sin()).collect();
        for _ in 0..300 {
            let mut w: Vec<f64> = (0..d).map(|a| (0..d).map(|b| cov[a * d + b] * v[b]).sum()).collect();
            for c in &comps {
                let dp: f64 = w.iter().zip(c).map(|(a, b)| a * b).sum();
                w.iter_mut().zip(c).for_each(|(a, b)| *a -= dp * b);
            }
            let nrm = w.iter().map(|a| a * a).sum::<f64>().sqrt().max(1e-300);
            v = w.iter().map(|a| a / nrm).collect();
        }
        comps.push(v);
    }
    (0..n)
        .map(|i| {
            let r = &xc[i * d..(i + 1) * d];
            [comps[0].iter().zip(r).map(|(a, b)| a * b).sum::<f64>() as f32, comps[1].iter().zip(r).map(|(a, b)| a * b).sum::<f64>() as f32]
        })
        .collect()
}
