//! Foundation-model session layer: install a downloaded model, embed the
//! recording (sliding windows) or the epochs, and run the analyses of the
//! Foundation page on the embeddings (2-D maps, decoding, few-shot curves,
//! RSA, unusual segments, embedding states).

use crate::clock::now_ms;
use crate::fm::analysis as an;
use crate::fm::st::Weights;
use crate::fm::ubm::{self, ChanDesc, Device, Ubm};
use crate::session::{Res, Session};
use serde::Deserialize;
use serde_json::{json, Value};

/// Preprocessed signal for the model (cached per data state and device).
pub struct FmPre {
    pub key: String,
    pub dev: Device,
    pub picks: Vec<usize>,
    pub x: Vec<f32>,
    pub nt: usize,
    pub feats: Vec<Option<Vec<f32>>>,
}

/// One embedded window.
#[derive(Clone)]
pub struct FmItem {
    /// start, seconds from the first sample
    pub t0: f64,
    /// condition index (epochs mode)
    pub cond: Option<usize>,
    /// mean over all tokens (dim)
    pub pooled: Vec<f32>,
    /// mean over time per channel (n_ch x dim)
    pub ch: Vec<f32>,
    /// all tokens, flattened (epochs mode only, for decoding)
    pub flat: Option<Vec<f32>>,
    /// preprocessed signal of the window, flattened (epochs mode only)
    pub sig: Option<Vec<f32>>,
}

#[derive(Clone)]
pub struct FmResult {
    /// "ubm", "brainomni", or the EEG model ("labram", "cbramod", "eegpt", "biot")
    pub kind: String,
    pub mode: String,
    pub dev: Device,
    pub win: f64,
    pub items: Vec<FmItem>,
    pub conds: Vec<String>,
    pub n_ch: usize,
    pub n_t: usize,
    pub dim: usize,
    pub ch_names: Vec<String>,
}

/// Windows to encode, and those already done.
pub struct FmPlan {
    t0: f64,
    /// model, signal, window length and kind of the embeddings
    key: String,
    mode: String,
    win: f64,
    ns: usize,
    conds: Vec<String>,
    wins: Vec<(usize, Option<usize>)>,
    items: Vec<Option<FmItem>>,
    pub reused: usize,
}

impl FmPlan {
    /// Indices of the windows that still have to be encoded.
    pub fn todo(&self) -> Vec<usize> {
        (0..self.wins.len()).filter(|&i| self.items[i].is_none()).collect()
    }
}

#[derive(Default)]
pub struct FmState {
    pub model_id: String,
    /// model used for embeddings: "ubm" or "brainomni"
    pub active: String,
    pub model: Option<std::sync::Arc<Ubm>>,
    /// windows of the MEG/EEG embedding under way
    pub plan: Option<FmPlan>,
    /// what the windows in `res` were encoded from, so equal windows are not encoded again
    pub res_key: String,
    pub pre: Option<FmPre>,
    pub res: Option<FmResult>,
    /// BrainOmni encoder (embeddings) and BrainTokenizer (reconstruction)
    pub omni: Option<crate::fm::brainomni::BrainOmni>,
    pub omni_id: String,
    pub tok: Option<crate::fm::brainomni::Tokenizer>,
    pub bo_pre: Option<crate::session_bo::BoPre>,
    /// EEG foundation model (LaBraM, CBraMod, EEGPT or BIOT)
    pub eeg: Option<crate::fm::eegfm::EegFm>,
    pub eeg_id: String,
    pub eeg_pre: Option<crate::session_eegfm::EegPre>,
    /// UBM fMRI encoder, grayordinate layout and template, inputs
    pub fmri_model: Option<Ubm>,
    pub fmri_id: String,
    pub fslr: Option<crate::fm::fslr::Layout>,
    pub fslr_tpl: Option<crate::fm::fslr::Cifti>,
    pub cifti: Option<crate::session_fmrifm::CiftiInput>,
    pub fmri_pre: Option<crate::session_fmrifm::FmriFmPre>,
    /// last embeddings of the other modality family (MEG/EEG vs fMRI)
    pub other: Option<FmResult>,
}

#[derive(Deserialize, Clone)]
pub struct FmEmbedRequest {
    /// "continuous" or "epochs"
    pub mode: String,
    /// window length (s), continuous mode
    #[serde(default = "d8")]
    pub win: f64,
    /// step between windows (s), continuous mode
    #[serde(default = "d4")]
    pub step: f64,
    /// window after each event (s), epochs mode
    #[serde(default = "d1")]
    pub duration: f64,
    /// window start relative to the event (s), epochs mode
    #[serde(default)]
    pub offset: f64,
    /// fMRI: "cifti" or "volume" (default: CIFTI when loaded)
    #[serde(default)]
    pub source: String,
    /// fMRI volume: "auto", "mni" (already in MNI space) or "subject"
    #[serde(default)]
    pub space: String,
}
fn d8() -> f64 {
    8.0
}
fn d4() -> f64 {
    4.0
}
fn d1() -> f64 {
    1.0
}

#[derive(Deserialize, Clone, Default)]
pub struct FmAnalyzeRequest {
    #[serde(default = "d30")]
    pub perplexity: f64,
    #[serde(default = "d5u")]
    pub folds: usize,
    #[serde(default = "d3")]
    pub states: usize,
    #[serde(default = "d35")]
    pub z_thresh: f64,
    #[serde(default)]
    pub seed: u64,
    /// analyses to run (empty = all that apply)
    #[serde(default)]
    pub only: Vec<String>,
}
fn d30() -> f64 {
    30.0
}
fn d5u() -> usize {
    5
}
fn d3() -> usize {
    3
}
fn d35() -> f64 {
    3.5
}

fn rows64(v: &[Vec<f32>]) -> Vec<Vec<f64>> {
    v.iter().map(|r| r.iter().map(|&x| x as f64).collect()).collect()
}

impl Session {
    /// Install a model from its release config and (a subset of) its
    /// safetensors weights.
    pub fn fm_install(&mut self, model_id: &str, config: &str, weights: &[u8], device: &str) -> Res<Value> {
        let t0 = now_ms();
        let dev = Device::parse(device)?;
        let cfg: Value = serde_json::from_str(config).map_err(|e| format!("model config: {e}"))?;
        let pre = ubm::tensor_prefixes(dev);
        let pre: Vec<&str> = pre.iter().map(|s| s.as_str()).collect();
        let mut ws = Weights::from_safetensors(weights, &pre)?;
        let m = Ubm::new(&cfg, &mut ws, dev)?;
        drop(ws);
        let out = json!({"model": model_id, "device": device, "dim": m.dim, "heads": m.heads, "layers": cfg["brain_model_config"]["encoder"]["depth"], "params": m.n_params, "patches": m.n_patch, "ms": now_ms() - t0});
        if dev == Device::Fmri {
            self.fm.fmri_model = Some(m);
            self.fm.fmri_id = model_id.to_string();
            self.fm.active = "ubm-fmri".into();
            return Ok(out);
        }
        self.fm.model = Some(std::sync::Arc::new(m));
        self.fm.plan = None;
        self.fm.res_key.clear();
        self.fm.model_id = format!("{model_id}:{device}");
        self.fm.active = "ubm".into();
        Ok(out)
    }

    /// Device the data supports: MEG when present, else EEG.
    pub fn fm_device(&self) -> Res<Device> {
        let info = self.info()?;
        if info.chs.iter().any(|c| c.is_meg()) && self.modality != "eeg" {
            Ok(Device::Meg)
        } else if info.chs.iter().any(|c| c.type_str() == "eeg") {
            Ok(Device::Eeg)
        } else {
            Err("the recording has neither MEG nor EEG channels".into())
        }
    }

    pub(crate) fn fm_prepare(&mut self, dev: Device) -> Res<()> {
        // a few thousand samples tell recordings of the same size apart
        let sum = self.data.iter().step_by((self.data.len() / 8191).max(1)).fold(0u64, |h, v| h.rotate_left(5) ^ v.to_bits() as u64);
        let key = format!("{}|{}|{}|{}|{}|{}|{sum:x}", dev.name(), self.n_times, self.filter_desc, self.ica_applied.len(), self.eeg_ref, self.data.len());
        if self.fm.pre.as_ref().is_some_and(|p| p.key == key) {
            return Ok(());
        }
        let info = self.info()?;
        let picks: Vec<usize> = info.chs.iter().enumerate().filter(|(_, c)| match dev { Device::Meg => c.is_meg(), Device::Eeg => c.type_str() == "eeg", Device::Fmri => false }).map(|(i, _)| i).collect();
        if picks.is_empty() {
            return Err(format!("no {} channels", dev.name()));
        }
        let nt = self.n_times;
        let mut sel = Vec::with_capacity(picks.len() * nt);
        for &c in &picks {
            sel.extend_from_slice(&self.data[c * nt..(c + 1) * nt]);
        }
        let (x, n2, _) = ubm::preprocess(&sel, picks.len(), nt, self.sfreq);
        let chans: Vec<ChanDesc> = picks.iter().map(|&c| {
            let ch = &info.chs[c];
            let mut loc = [0f64; 12];
            for i in 0..12 {
                loc[i] = ch.loc[i] as f64;
            }
            ChanDesc { loc, is_grad: ch.is_grad() }
        }).collect();
        let feats = ubm::channel_features(dev, &chans, info.dev_head_t.as_ref().map(|t| &t.m));
        self.fm.pre = Some(FmPre { key, dev, picks, x, nt: n2, feats });
        Ok(())
    }

    /// Embed sliding windows of the recording or the epochs.
    pub fn fm_embed(&mut self, req: &FmEmbedRequest, progress: &dyn Fn(&str, f64)) -> Res<Value> {
        if self.fm.active == "brainomni" {
            return self.bo_embed(req, progress);
        }
        if self.fm.active == "eegfm" {
            return self.eeg_embed(req, progress);
        }
        if self.fm.active == "ubm-fmri" {
            return self.fmri_embed(req, progress);
        }
        self.fm_plan(req, progress)?;
        let todo = self.fm.plan.as_ref().unwrap().todo();
        for (i, &w) in todo.iter().enumerate() {
            self.fm_encode(w)?;
            progress(&format!("encoding window {}/{}", i + 1, todo.len()), (i + 1) as f64 / todo.len() as f64);
        }
        self.fm_finish("cpu")
    }

    /// Do the slow parts of the next `fm_embed` that only depend on the recording.
    pub fn fm_warm(&mut self) -> Res<()> {
        match self.fm.model.as_ref().map(|m| m.dev) {
            Some(dev) if self.fm.active == "ubm" && self.fm_device().is_ok_and(|d| d == dev) => self.fm_prepare(dev),
            _ => Ok(()),
        }
    }

    /// Choose the windows of an embedding request. Windows the last run
    /// encoded with the same model, signal and length are taken from it.
    pub fn fm_plan(&mut self, req: &FmEmbedRequest, progress: &dyn Fn(&str, f64)) -> Res<()> {
        let t0 = now_ms();
        let dev = self.fm.model.as_ref().ok_or("load a foundation model first")?.dev;
        let want = self.fm_device()?;
        if dev != want && !(dev == Device::Eeg && self.info()?.chs.iter().any(|c| c.type_str() == "eeg")) {
            return Err(format!("the loaded model reads {}, this recording needs {}", dev.name(), want.name()));
        }
        progress("preprocessing (UBM pipeline: notch, 0.1–75 Hz, 200 Hz, robust scaling)", 0.0);
        self.fm_prepare(dev)?;
        let pre = self.fm.pre.as_ref().unwrap();
        let sf = ubm::SFREQ;
        // windows: (start sample at 200 Hz, condition)
        let mut wins: Vec<(usize, Option<usize>)> = vec![];
        let mut conds: Vec<String> = vec![];
        let (mode, win_s) = match req.mode.as_str() {
            "epochs" => {
                if self.epochs.is_empty() {
                    return Err("make epochs first (Evoked step), or use continuous windows".into());
                }
                let dur = ((req.duration / 0.5).ceil() * 0.5).max(0.5);
                let ns = (dur * sf).round() as usize;
                for (ci, (name, ep)) in self.epochs.iter().enumerate() {
                    conds.push(name.clone());
                    let ids = self.epoch_conds.iter().find(|(n, _)| n == name).map(|(_, i)| i.clone());
                    let ev: Vec<i64> = match ids {
                        Some(ids) => self.events.iter().filter(|e| ids.contains(&e[2])).map(|e| e[0]).collect(),
                        None => vec![],
                    };
                    for &k in &ep.kept_events {
                        if let Some(&s) = ev.get(k) {
                            let t = (s - self.first_samp) as f64 / self.sfreq + req.offset;
                            let a = (t * sf).round();
                            if a >= 0.0 && (a as usize) + ns <= pre.nt {
                                wins.push((a as usize, Some(ci)));
                            }
                        }
                    }
                }
                ("epochs", dur)
            }
            _ => {
                let w = ((req.win / 0.5).round() * 0.5).clamp(0.5, 16.0);
                let ns = (w * sf).round() as usize;
                let step = ((req.step.max(0.5)) * sf).round() as usize;
                let mut a = 0;
                while a + ns <= pre.nt {
                    wins.push((a, None));
                    a += step;
                }
                if wins.is_empty() {
                    return Err(format!("the recording is shorter than one {w} s window"));
                }
                ("continuous", w)
            }
        };
        if wins.is_empty() {
            return Err("no epoch fits inside the recording".into());
        }
        let key = format!("{}|{}|{}|{}", self.fm.model_id, pre.key, win_s, mode);
        let ns = (win_s * sf).round() as usize;
        let mut items: Vec<Option<FmItem>> = vec![None; wins.len()];
        if let (true, Some(r)) = (self.fm.res_key == key, self.fm.res.as_ref().filter(|r| r.kind == "ubm")) {
            let old: std::collections::HashMap<usize, &FmItem> = r.items.iter().map(|i| ((i.t0 * sf).round() as usize, i)).collect();
            for (it, &(a, cond)) in items.iter_mut().zip(&wins) {
                *it = old.get(&a).map(|&i| FmItem { cond, ..i.clone() });
            }
        }
        let reused = items.iter().flatten().count();
        self.fm.plan = Some(FmPlan { t0, key, mode: mode.into(), win: win_s, ns, conds, wins, items, reused });
        Ok(())
    }

    /// Preprocessed signal of planned window `w` (channels x samples).
    pub fn fm_window(&self, w: usize) -> Res<Vec<f32>> {
        let p = self.fm.plan.as_ref().ok_or("no embedding under way")?;
        let pre = self.fm.pre.as_ref().ok_or("no embedding under way")?;
        if !p.key.starts_with(&format!("{}|{}|", self.fm.model_id, pre.key)) {
            return Err("the model or the recording changed while windows were being encoded".into());
        }
        let a = p.wins[w].0;
        Ok((0..pre.picks.len()).flat_map(|c| pre.x[c * pre.nt + a..c * pre.nt + a + p.ns].iter().copied()).collect())
    }

    /// Encode planned window `w` on the CPU.
    pub fn fm_encode(&mut self, w: usize) -> Res<()> {
        let m = self.fm.model.clone().ok_or("load a foundation model first")?;
        let x = self.fm_window(w)?;
        let o = m.encode(&x, self.fm.plan.as_ref().unwrap().ns, &self.fm.pre.as_ref().unwrap().feats);
        self.fm_put(w, x, o);
        Ok(())
    }

    /// Transformer input of planned windows, one after the other, and the tokens in each.
    pub fn fm_tokens(&self, ws: &[usize]) -> Res<(Vec<f32>, usize)> {
        let m = self.fm.model.as_ref().ok_or("load a foundation model first")?;
        let (mut all, mut n) = (vec![], 0);
        for &w in ws {
            let x = self.fm_window(w)?;
            let (seq, k) = m.embed(&x, self.fm.plan.as_ref().unwrap().ns, &self.fm.pre.as_ref().unwrap().feats);
            n = k;
            all.extend(seq);
        }
        Ok((all, n))
    }

    /// Store the transformer output of planned windows (as `fm_tokens` ordered them).
    pub fn fm_store(&mut self, ws: &[usize], out: &[f32]) -> Res<()> {
        let m = self.fm.model.clone().ok_or("load a foundation model first")?;
        let one = out.len() / ws.len().max(1);
        for (i, &w) in ws.iter().enumerate() {
            let x = self.fm_window(w)?;
            let o = m.collect(&out[i * one..(i + 1) * one], self.fm.plan.as_ref().unwrap().ns, &self.fm.pre.as_ref().unwrap().feats);
            self.fm_put(w, x, o);
        }
        Ok(())
    }

    fn fm_put(&mut self, w: usize, x: Vec<f32>, o: ubm::UbmOut) {
        let feats = &self.fm.pre.as_ref().unwrap().feats;
        let (nc, d) = (feats.len(), o.tokens.len() / (o.n_ch * o.n_t));
        let n_valid = feats.iter().flatten().count();
        let mut pooled = vec![0f32; d];
        let mut ch = vec![0f32; nc * d];
        for c in (0..nc).filter(|&c| feats[c].is_some()) {
            for r in o.tokens[c * o.n_t * d..(c + 1) * o.n_t * d].chunks(d) {
                for j in 0..d {
                    ch[c * d + j] += r[j] / o.n_t as f32;
                    pooled[j] += r[j] / (o.n_t * n_valid) as f32;
                }
            }
        }
        let p = self.fm.plan.as_mut().unwrap();
        let ep = p.mode == "epochs";
        let (a, cond) = p.wins[w];
        p.items[w] = Some(FmItem { t0: a as f64 / ubm::SFREQ, cond, pooled, ch, flat: if ep { Some(o.tokens) } else { None }, sig: if ep { Some(x) } else { None } });
    }

    /// Close the plan: its windows become the current embeddings.
    pub fn fm_finish(&mut self, backend: &str) -> Res<Value> {
        let p = self.fm.plan.take().ok_or("no embedding under way")?;
        let m = self.fm.model.clone().ok_or("load a foundation model first")?;
        let items: Vec<FmItem> = p.items.into_iter().collect::<Option<_>>().ok_or("some windows were not encoded")?;
        let pre = self.fm.pre.as_ref().unwrap();
        let info = self.info()?;
        let ch_names: Vec<String> = pre.picks.iter().map(|&c| info.chs[c].name.clone()).collect();
        let dropped = pre.feats.iter().filter(|f| f.is_none()).count();
        let (nc, n_t, d, n) = (pre.picks.len(), p.ns.div_ceil(m.patch), m.dim, items.len());
        self.fm_set_result(FmResult { kind: "ubm".into(), mode: p.mode.clone(), dev: m.dev, win: p.win, items, conds: p.conds.clone(), n_ch: nc, n_t, dim: d, ch_names });
        self.fm.res_key = p.key;
        let ms = now_ms() - p.t0;
        Ok(json!({"mode": p.mode, "device": m.dev.name(), "backend": backend, "n_windows": n, "n_reused": p.reused, "window_s": p.win, "n_channels": nc, "n_dropped": dropped, "tokens_per_window": nc * n_t, "dim": d, "conditions": p.conds, "ms": ms, "ms_per_window": ms / (n - p.reused).max(1) as f64}))
    }

    /// Run the analyses that apply to the current embeddings.
    pub fn fm_analyze(&mut self, req: &FmAnalyzeRequest) -> Res<Value> {
        let t0 = now_ms();
        let r = self.fm.res.as_ref().ok_or("embed the recording first")?;
        let want = |k: &str| req.only.is_empty() || req.only.iter().any(|o| o == k);
        let wantd: &dyn Fn(&str) -> bool = &want;
        let pooled: Vec<Vec<f64>> = rows64(&r.items.iter().map(|i| i.pooled.clone()).collect::<Vec<_>>());
        let times: Vec<f64> = r.items.iter().map(|i| i.t0).collect();
        let mut out = json!({"model": r.kind, "mode": r.mode, "device": r.dev.name(), "n": r.items.len(), "times": times, "window_s": r.win, "conditions": r.conds, "dim": r.dim});
        let labels: Vec<Option<usize>> = r.items.iter().map(|i| i.cond).collect();
        out["labels"] = json!(labels);
        // ---- 2-D maps
        if want("map") && r.items.len() >= 3 {
            let (pc, ratio) = an::pca(&pooled, 10.min(r.items.len()));
            out["pca"] = json!(pc.iter().map(|v| [v[0], v.get(1).copied().unwrap_or(0.0)]).collect::<Vec<_>>());
            out["pca_ratio"] = json!(ratio);
            if r.items.len() <= 3000 {
                let ts = an::tsne(&pooled, req.perplexity, 1000);
                out["tsne"] = json!(ts);
            }
        }
        // ---- unusual segments and embedding states (continuous)
        if r.mode == "continuous" {
            if want("outliers") {
                let dist = an::distance_to_median(&pooled);
                let z = an::robust_z(&dist);
                let mut segs: Vec<[f64; 2]> = vec![];
                for (i, &zi) in z.iter().enumerate() {
                    if zi > req.z_thresh {
                        let (a, b) = (times[i], times[i] + r.win);
                        match segs.last_mut() {
                            Some(s) if a <= s[1] => s[1] = s[1].max(b),
                            _ => segs.push([a, b]),
                        }
                    }
                }
                // narrow each flagged span to where flagged windows overlap most
                out["outliers"] = json!({"z": z, "threshold": req.z_thresh, "segments": segs});
            }
            if want("states") && r.items.len() >= req.states.max(2) {
                let (pc, _) = an::pca(&pooled, 10.min(r.items.len()));
                let (lab, _, inertia) = an::kmeans(&pc, req.states, 10, req.seed + 7);
                let k = req.states.min(r.items.len());
                let mut trans = vec![vec![0usize; k]; k];
                for w in lab.windows(2) {
                    trans[w[0]][w[1]] += 1;
                }
                let occ: Vec<f64> = (0..k).map(|s| lab.iter().filter(|&&l| l == s).count() as f64 / lab.len() as f64).collect();
                out["states"] = json!({"labels": lab, "k": k, "transitions": trans, "occupancy": occ, "inertia": inertia});
            }
            if want("similarity") {
                let n = pooled.len();
                let norm: Vec<f64> = pooled.iter().map(|v| v.iter().map(|a| a * a).sum::<f64>().sqrt().max(1e-300)).collect();
                let mean = {
                    let mut m = vec![0.0; r.dim];
                    for v in &pooled {
                        for j in 0..r.dim {
                            m[j] += v[j] / n as f64;
                        }
                    }
                    m
                };
                let cen: Vec<Vec<f64>> = pooled.iter().map(|v| v.iter().zip(&mean).map(|(a, b)| a - b).collect()).collect();
                let cn: Vec<f64> = cen.iter().map(|v| v.iter().map(|a| a * a).sum::<f64>().sqrt().max(1e-300)).collect();
                let sim: Vec<Vec<f32>> = (0..n).map(|i| (0..n).map(|j| (cen[i].iter().zip(&cen[j]).map(|(a, b)| a * b).sum::<f64>() / (cn[i] * cn[j])) as f32).collect()).collect();
                let _ = norm;
                out["similarity"] = json!(sim);
            }
        }
        // ---- channel embedding geometry vs signal correlation (sensor RSA)
        if want("channels") && r.kind == "ubm" {
            let nc = r.n_ch;
            let d = r.dim;
            let mut che = vec![vec![0.0f64; d]; nc];
            for it in &r.items {
                for c in 0..nc {
                    for j in 0..d {
                        che[c][j] += it.ch[c * d + j] as f64 / r.items.len() as f64;
                    }
                }
            }
            // remove the mean channel embedding so the comparison is about differences
            let mm: Vec<f64> = (0..d).map(|j| che.iter().map(|v| v[j]).sum::<f64>() / nc as f64).collect();
            let chc: Vec<Vec<f64>> = che.iter().map(|v| v.iter().zip(&mm).map(|(a, b)| a - b).collect()).collect();
            let emb_rdm = an::rdm(&chc);
            let pre = self.fm.pre.as_ref().unwrap();
            let sig: Vec<Vec<f64>> = (0..nc).map(|c| pre.x[c * pre.nt..(c + 1) * pre.nt].iter().map(|&v| v as f64).collect()).collect();
            let sig_rdm = an::rdm(&sig);
            let (rho, p) = an::mantel(&emb_rdm, &sig_rdm, 500, req.seed + 3);
            // physical distance between sensors, for reference
            let pos: Vec<Option<[f64; 3]>> = pre.feats.iter().map(|f| f.as_ref().map(|v| [v[0] as f64, v[1] as f64, v[2] as f64])).collect();
            let mut dist = crate::linalg::Mat::zeros(nc, nc);
            for i in 0..nc {
                for j in 0..nc {
                    if let (Some(a), Some(b)) = (pos[i], pos[j]) {
                        dist.data[i * nc + j] = ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();
                    }
                }
            }
            let rho_dist = an::spearman(&an::upper(&emb_rdm), &an::upper(&dist));
            let to32 = |m: &crate::linalg::Mat| -> Vec<Vec<f32>> { (0..m.rows).map(|i| (0..m.cols).map(|j| (1.0 - m.data[i * m.cols + j]) as f32).collect()).collect() };
            out["channels"] = json!({"names": r.ch_names, "emb_sim": to32(&emb_rdm), "sig_corr": to32(&sig_rdm), "rho": rho, "p": p, "rho_distance": rho_dist});
        }
        if r.dev == Device::Fmri {
            self.fmri_fm_analyze(r, wantd, req.folds, req.seed, &mut out);
        }
        // ---- epochs: decoding, few-shot curve, condition RSA
        if r.mode == "epochs" && r.conds.len() >= 2 {
            let idx: Vec<usize> = (0..r.items.len()).filter(|&i| r.items[i].cond.is_some()).collect();
            let y: Vec<usize> = idx.iter().map(|&i| r.items[i].cond.unwrap()).collect();
            let nclass = r.conds.len();
            let tok: Vec<Vec<f64>> = idx.iter().map(|&i| r.items[i].flat.as_ref().unwrap().iter().map(|&v| v as f64).collect()).collect();
            let sig: Vec<Vec<f64>> = idx.iter().map(|&i| r.items[i].sig.as_ref().unwrap().iter().map(|&v| v as f64).collect()).collect();
            let counts: Vec<usize> = (0..nclass).map(|c| y.iter().filter(|&&v| v == c).count()).collect();
            let minc = *counts.iter().min().unwrap_or(&0);
            if want("decode") && minc >= 2 {
                let k = req.folds.min(minc).max(2);
                let folds = an::stratified_folds(&y, k, req.seed);
                let alphas: Vec<f64> = (0..7).map(|i| 10f64.powi(i)).collect();
                let (a_tok, al_tok) = an::ridge_cv_accuracy(&tok, &y, nclass, &folds, &alphas);
                let (a_sig, al_sig) = an::ridge_cv_accuracy(&sig, &y, nclass, &folds, &alphas);
                let ms = |v: &[f64]| { let m = v.iter().sum::<f64>() / v.len() as f64; (m, (v.iter().map(|a| (a - m) * (a - m)).sum::<f64>() / v.len() as f64).sqrt()) };
                let (mt, st) = ms(&a_tok);
                let (msg, ss) = ms(&a_sig);
                out["decode"] = json!({"folds": k, "fold_of": folds, "chance": 1.0 / nclass as f64, "counts": counts,
                    "model": {"acc": mt, "sd": st, "per_fold": a_tok, "alphas": al_tok},
                    "signal": {"acc": msg, "sd": ss, "per_fold": a_sig, "alphas": al_sig}});
            }
            if want("fewshot") && minc >= 2 {
                // label-free standardisation over all items, then prototypes
                let (zt, _) = an::standardize(&tok, &[]);
                let (zs, _) = an::standardize(&sig, &[]);
                let ks: Vec<usize> = [1, 2, 3, 5, 10, 20, 50, 100].into_iter().filter(|&k| k < minc).collect();
                let ct = an::few_shot_curve(&zt, &y, nclass, &ks, 30, req.seed + 11);
                let cs = an::few_shot_curve(&zs, &y, nclass, &ks, 30, req.seed + 11);
                out["fewshot"] = json!({"k": ct.iter().map(|c| c.0).collect::<Vec<_>>(),
                    "model": ct.iter().map(|c| [c.1, c.2]).collect::<Vec<_>>(), "signal": cs.iter().map(|c| [c.1, c.2]).collect::<Vec<_>>(), "chance": 1.0 / nclass as f64});
            }
            if want("rsa") {
                let cm = |x: &[Vec<f64>]| -> Vec<Vec<f64>> {
                    let (z, _) = an::standardize(x, &[]);
                    (0..nclass).map(|c| {
                        let rows: Vec<&Vec<f64>> = z.iter().zip(&y).filter(|(_, &l)| l == c).map(|(r, _)| r).collect();
                        let p = rows[0].len();
                        (0..p).map(|j| rows.iter().map(|r| r[j]).sum::<f64>() / rows.len() as f64).collect()
                    }).collect()
                };
                let rt = an::rdm(&cm(&tok));
                let rs = an::rdm(&cm(&sig));
                let rho = if nclass >= 3 { Some(an::spearman(&an::upper(&rt), &an::upper(&rs))) } else { None };
                let m2 = |m: &crate::linalg::Mat| -> Vec<Vec<f64>> { (0..m.rows).map(|i| m.data[i * m.cols..(i + 1) * m.cols].to_vec()).collect() };
                out["rsa"] = json!({"model": m2(&rt), "signal": m2(&rs), "rho": rho});
            }
        }
        out["ms"] = json!(now_ms() - t0);
        Ok(out)
    }

    /// Add the flagged unusual segments as BAD annotations.
    pub fn fm_annotate(&mut self, segments: &[[f64; 2]], label: &str) -> Res<Value> {
        for s in segments {
            self.annotations.push((s[0], s[1] - s[0], label.to_string()));
        }
        Ok(json!({"added": segments.len(), "n_annotations": self.annotations.len()}))
    }
}
