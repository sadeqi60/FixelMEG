//! UBM fMRI on the Foundation page, and alignment of MEG/EEG with fMRI
//! embeddings.
//!
//! Input, as the reference processor (`universal_brain.load_processor(...,
//! device="fmri")`): BOLD on the CIFTI 91k grayordinates, cleaned per
//! grayordinate over the whole run (linear detrend, z-score with ddof 1,
//! nilearn `signal.clean`), resampled to 1 Hz (linear interpolation); a
//! window starting at t reads the volumes from t + 5 s (haemodynamic delay)
//! for 16 s, which the encoder turns into 407 surface patches x 8 time
//! tokens.
//!
//! Sources: a CIFTI dense series (`.dtseries.nii`, e.g. HCP or fMRIPrep
//! `space-fsLR_den-91k` output), read exactly; or the volumetric series of
//! the fMRI step, sampled at each grayordinate's MNI position (fs_LR 32k
//! mid-thickness vertices and the template's 2 mm subcortical voxels) by a
//! Gaussian-weighted average of the voxels within one voxel size, after
//! mapping EPI voxels to MNI152 (EPI -> T1 registration and the subject's
//! MNI registration), or directly when the series is already in MNI space.
//! The volume route approximates HCP's ribbon-constrained surface mapping.

use crate::clock::now_ms;
use crate::fm::analysis as an;
use crate::fm::fslr::{self, Layout, N_GRAY};
use crate::fm::ubm::Device;
use crate::fmri::{apply4, mat4_inv, CleanOptions, Event};
use crate::session::{Res, Session};
use crate::session_fm::{FmEmbedRequest, FmItem, FmResult};
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::{json, Value};

/// BOLD delay of the reference extractor (s) and window length (s).
pub const OFFSET_S: f64 = 5.0;
pub const WINDOW_S: f64 = 16.0;

pub struct CiftiInput {
    pub name: String,
    /// time x 91282, standard order
    pub data: Vec<f32>,
    pub nt: usize,
    pub tr: f64,
    pub events: Vec<Event>,
}

/// Grayordinate series ready for the encoder (cached per source).
pub struct FmriFmPre {
    pub key: String,
    pub source: String,
    /// grayordinate-major (91282 x n_s), 1 Hz, cleaned
    pub y: Vec<f32>,
    pub n_s: usize,
    /// share of grayordinates with signal
    pub coverage: f64,
    /// patch-mean series (n_patch x n_s), and whether each patch has signal
    pub parcels: Vec<f32>,
    pub covered: Vec<bool>,
    pub events: Vec<Event>,
}

#[derive(Deserialize, Clone, Default)]
#[serde(default)]
pub struct AlignRequest {
    /// fMRI time = MEG/EEG time + lag (s), continuous alignment
    pub lag_s: f64,
    pub seed: u64,
}

/// np.interp of samples at k*tr onto 1 Hz (times 0, 1, ...).
fn resample_1hz(x: &[f64], tr: f64) -> Vec<f64> {
    let t = x.len();
    if (tr - 1.0).abs() < 1e-9 {
        return x.to_vec();
    }
    let n = ((t - 1) as f64 * tr).floor() as usize + 1;
    (0..n)
        .map(|j| {
            let s = j as f64 / tr;
            let k = (s.floor() as usize).min(t - 1);
            if k + 1 >= t {
                x[t - 1]
            } else {
                let f = s - k as f64;
                x[k] * (1.0 - f) + x[k + 1] * f
            }
        })
        .collect()
}

impl Session {
    /// Install the grayordinate layout from its public source files.
    pub fn fslr_install(&mut self, template: &[u8], glasser: &[u8], label_l: &[u8], label_r: &[u8], mid_l: &[u8], mid_r: &[u8]) -> Res<Value> {
        let t0 = now_ms();
        let l = fslr::build_layout(template, glasser, [label_l, label_r], [mid_l, mid_r])?;
        let tpl = fslr::read_cifti(template, false)?;
        let out = json!({"patches": l.n_patches, "areas": l.n_cortex, "subcortical": l.n_patches - l.n_cortex, "width": l.width, "names": l.names, "ms": now_ms() - t0});
        self.fm.fslr = Some(l);
        self.fm.fslr_tpl = Some(tpl);
        self.fm.fmri_pre = None;
        Ok(out)
    }

    pub fn fslr_layout(&self) -> Res<&Layout> {
        self.fm.fslr.as_ref().ok_or_else(|| "load the UBM fMRI model first (it fetches the grayordinate layout)".to_string())
    }

    /// fs_LR 32k mid-thickness mesh of a hemisphere: vertices (mm, flat).
    pub fn fslr_mesh_pos(&self, h: usize) -> Res<Vec<f32>> {
        Ok(self.fslr_layout()?.mesh[h.min(1)].0.iter().flatten().copied().collect())
    }
    pub fn fslr_mesh_tri(&self, h: usize) -> Res<Vec<u32>> {
        Ok(self.fslr_layout()?.mesh[h.min(1)].1.iter().flatten().copied().collect())
    }
    /// Patch of each vertex (-1 on the medial wall).
    pub fn fslr_vertex_patch(&self, h: usize) -> Res<Vec<i32>> {
        let l = self.fslr_layout()?;
        Ok(l.mesh[h.min(1)].2.iter().map(|&g| if g < 0 { -1 } else { l.patch_of[g as usize] as i32 }).collect())
    }

    /// Load a CIFTI dense series (time x grayordinates).
    pub fn fm_load_cifti(&mut self, buf: &[u8], name: &str, tr_override: f64) -> Res<Value> {
        let tpl = self.fm.fslr_tpl.as_ref().ok_or("load the UBM fMRI model first (it fetches the grayordinate template)")?;
        let c = fslr::read_cifti(buf, true)?;
        let data = fslr::to_standard_order(&c, tpl)?;
        let tr = if tr_override > 0.0 { tr_override } else { c.step };
        if !(tr > 0.05 && tr < 20.0) {
            return Err("the file gives no repetition time: enter the TR (s)".into());
        }
        if c.n_rows < 10 {
            return Err(format!("this file has {} time point(s): a dense time series (.dtseries.nii) is needed", c.n_rows));
        }
        let covered = (0..N_GRAY).filter(|&g| (0..c.n_rows).any(|t| data[t * N_GRAY + g] != 0.0)).count();
        let out = json!({"name": name, "nt": c.n_rows, "tr": tr, "duration": c.n_rows as f64 * tr, "grayordinates": covered});
        let events = self.fm.cifti.take().map(|c| c.events).unwrap_or_default();
        self.fm.cifti = Some(CiftiInput { name: name.into(), data, nt: c.n_rows, tr, events });
        self.fm.fmri_pre = None;
        Ok(out)
    }

    /// Events (BIDS onset / duration / trial_type) for the CIFTI series.
    pub fn fm_cifti_events(&mut self, ev: &Value) -> Res<Value> {
        let c = self.fm.cifti.as_mut().ok_or("load a CIFTI series first")?;
        c.events = ev
            .as_array()
            .ok_or("events must be a list")?
            .iter()
            .filter_map(|e| Some(Event { onset: e["onset"].as_f64()?, duration: e["duration"].as_f64().unwrap_or(0.0), trial_type: e["trial_type"].as_str().unwrap_or("task").to_string(), modulation: 1.0 }))
            .collect();
        self.fm.fmri_pre = None;
        let mut names: Vec<String> = c.events.iter().map(|e| e.trial_type.clone()).collect();
        names.sort();
        names.dedup();
        Ok(json!({"n": c.events.len(), "conditions": names}))
    }

    /// Weights mapping the volumetric fMRI series onto the grayordinates:
    /// per grayordinate, (masked voxel, weight) summing to 1.
    fn fmri_gray_weights(&mut self, space: &str) -> Res<(Vec<Vec<(u32, f32)>>, String)> {
        let f = self.fmri.as_ref().ok_or("load an fMRI series in step 11, or a CIFTI .dtseries.nii here")?;
        let subject = match space {
            "mni" => false,
            "subject" => true,
            _ => f.epi_t1.is_some() && self.labels.is_some(),
        };
        if subject {
            if f.epi_t1.is_none() {
                return Err("register the fMRI to the T1 first (step 11, Register to T1), or choose 'already in MNI space'".into());
            }
            self.mni_registration()?;
        }
        let f = self.fmri.as_ref().unwrap();
        let l = self.fm.fslr.as_ref().ok_or("load the UBM fMRI model first")?;
        let [nx, ny, nz] = f.dims;
        let vs: Vec<usize> = (0..nx * ny * nz).filter(|&v| f.mask[v]).collect();
        let to_mni: Box<dyn Fn([f64; 3]) -> [f64; 3] + Sync> = if subject {
            let m = f.epi_t1.unwrap();
            let cf = self.conformed.as_ref().ok_or("load a T1 image first (step 4)")?;
            let reg = self.mni.as_ref().unwrap();
            let to_vox = crate::fmri::mat4_mul(&mat4_inv(&cf.affine), &crate::fmri::mat4_mul(&m, &f.affine));
            Box::new(move |p| reg.map(crate::mri::vox2tkr(apply4(&to_vox, p))))
        } else {
            let a = f.affine;
            Box::new(move |p| apply4(&a, p))
        };
        let pos: Vec<[f64; 3]> = vs.par_iter().map(|&v| to_mni([(v % nx) as f64, ((v / nx) % ny) as f64, (v / (nx * ny)) as f64])).collect();
        let vmax = f.vox.iter().cloned().fold(0.0, f64::max);
        let rad = vmax.clamp(2.0, 6.0);
        let sig2 = 2.0 * (rad / 2.0).powi(2);
        let cell = |p: &[f64; 3]| -> (i64, i64, i64) { ((p[0] / rad).floor() as i64, (p[1] / rad).floor() as i64, (p[2] / rad).floor() as i64) };
        let mut grid: std::collections::HashMap<(i64, i64, i64), Vec<u32>> = std::collections::HashMap::new();
        for (i, p) in pos.iter().enumerate() {
            grid.entry(cell(p)).or_default().push(i as u32);
        }
        let w: Vec<Vec<(u32, f32)>> = l
            .gray_mni
            .par_iter()
            .map(|g| {
                let (cx, cy, cz) = cell(g);
                let mut out = vec![];
                let mut tot = 0.0;
                for dx in -1..=1 {
                    for dy in -1..=1 {
                        for dz in -1..=1 {
                            if let Some(list) = grid.get(&(cx + dx, cy + dy, cz + dz)) {
                                for &i in list {
                                    let p = &pos[i as usize];
                                    let d2 = (p[0] - g[0]).powi(2) + (p[1] - g[1]).powi(2) + (p[2] - g[2]).powi(2);
                                    if d2 <= rad * rad {
                                        let wt = (-d2 / sig2).exp();
                                        tot += wt;
                                        out.push((vs[i as usize] as u32, wt as f32));
                                    }
                                }
                            }
                        }
                    }
                }
                out.iter_mut().for_each(|x| x.1 /= tot as f32);
                out
            })
            .collect();
        let desc = if subject { format!("{} (EPI → T1 → MNI152, {rad:.1} mm Gaussian sampling)", f.name) } else { format!("{} (taken as MNI152 space, {rad:.1} mm Gaussian sampling)", f.name) };
        Ok((w, desc))
    }

    /// Clean, resample and cache the grayordinate series of the chosen source.
    pub fn fmri_fm_prepare(&mut self, source: &str, space: &str) -> Res<()> {
        let src = match source {
            "cifti" | "volume" => source.to_string(),
            _ => if self.fm.cifti.is_some() { "cifti".into() } else { "volume".into() },
        };
        let key = match src.as_str() {
            "cifti" => {
                let c = self.fm.cifti.as_ref().ok_or("load a CIFTI .dtseries.nii first")?;
                format!("cifti|{}|{}|{}|{}", c.name, c.nt, c.tr, c.events.len())
            }
            _ => {
                let f = self.fmri.as_ref().ok_or("load an fMRI series in step 11, or a CIFTI .dtseries.nii here")?;
                format!("vol|{}|{}|{}|{space}|{}|{}|{}", f.name, f.nt, f.preproc_desc, f.epi_t1.is_some(), self.mni.is_some(), f.events.len())
            }
        };
        if self.fm.fmri_pre.as_ref().is_some_and(|p| p.key == key) {
            return Ok(());
        }
        let (nt, tr, desc, events, weights) = if src == "cifti" {
            let c = self.fm.cifti.as_ref().unwrap();
            (c.nt, c.tr, format!("{} (CIFTI 91k)", c.name), c.events.clone(), None)
        } else {
            let (w, desc) = self.fmri_gray_weights(space)?;
            let f = self.fmri.as_ref().unwrap();
            (f.nt, f.tr, desc, f.events.clone(), Some(w))
        };
        let n_s = ((nt - 1) as f64 * tr).floor() as usize + 1;
        let opts = CleanOptions { detrend: true, standardize: true, high_pass: None, low_pass: None, t_r: tr };
        let mut y = vec![0f32; N_GRAY * n_s];
        let cif = self.fm.cifti.as_ref();
        let f = self.fmri.as_ref();
        let chunk = 512;
        let covered: Vec<bool> = y
            .par_chunks_mut(chunk * n_s)
            .enumerate()
            .flat_map_iter(|(ci, out)| {
                let g0 = ci * chunk;
                let c = out.len() / n_s;
                let mut x = vec![0f64; nt * c];
                let mut has = vec![false; c];
                for j in 0..c {
                    let g = g0 + j;
                    match &weights {
                        None => {
                            let d = &cif.unwrap().data;
                            for t in 0..nt {
                                x[t * c + j] = d[t * N_GRAY + g] as f64;
                            }
                        }
                        Some(w) => {
                            let f = f.unwrap();
                            let nv = f.dims[0] * f.dims[1] * f.dims[2];
                            for &(v, wt) in &w[g] {
                                for t in 0..nt {
                                    x[t * c + j] += wt as f64 * f.data[v as usize + nv * t] as f64;
                                }
                            }
                        }
                    }
                    has[j] = (1..nt).any(|t| x[t * c + j] != x[j]);
                }
                let _ = crate::fmri::clean(&mut x, nt, c, None, &opts);
                for j in 0..c {
                    if !has[j] {
                        continue;
                    }
                    let col: Vec<f64> = (0..nt).map(|t| x[t * c + j]).collect();
                    let r = resample_1hz(&col, tr);
                    for (s, v) in r.iter().take(n_s).enumerate() {
                        out[j * n_s + s] = *v as f32;
                    }
                }
                has
            })
            .collect();
        let l = self.fm.fslr.as_ref().unwrap();
        let np = l.n_patches;
        let mut parcels = vec![0f32; np * n_s];
        let mut pcov = vec![false; np];
        for p in 0..np {
            let gs: Vec<usize> = l.idx[p * l.width..(p + 1) * l.width].iter().map(|&g| g as usize).filter(|&g| g < N_GRAY && covered[g]).collect();
            if gs.is_empty() {
                continue;
            }
            pcov[p] = true;
            for s in 0..n_s {
                parcels[p * n_s + s] = gs.iter().map(|&g| y[g * n_s + s]).sum::<f32>() / gs.len() as f32;
            }
        }
        let coverage = covered.iter().filter(|&&c| c).count() as f64 / N_GRAY as f64;
        if coverage < 0.2 {
            return Err(format!("only {:.0}% of the model's grayordinates fall inside the fMRI brain mask: if the series is in subject space, register it to the T1 (step 11) and segment the T1 (step 4)", coverage * 100.0));
        }
        self.fm.fmri_pre = Some(FmriFmPre { key, source: desc, y, n_s, coverage, parcels, covered: pcov, events });
        Ok(())
    }

    /// Embed fMRI windows (continuous) or event-locked windows (epochs).
    pub fn fmri_embed(&mut self, req: &FmEmbedRequest, progress: &dyn Fn(&str, f64)) -> Res<Value> {
        let t0 = now_ms();
        if self.fm.fmri_model.is_none() {
            return Err("load the UBM fMRI model first".into());
        }
        progress("mapping to grayordinates, cleaning (detrend, z-score), resampling to 1 Hz", 0.0);
        self.fmri_fm_prepare(&req.source, &req.space)?;
        let pre = self.fm.fmri_pre.as_ref().unwrap();
        let l = self.fm.fslr.as_ref().unwrap();
        let m = self.fm.fmri_model.as_ref().unwrap();
        let off = OFFSET_S.round() as usize;
        let mut wins: Vec<(i64, Option<usize>)> = vec![];
        let mut conds: Vec<String> = vec![];
        let (mode, dur) = match req.mode.as_str() {
            "epochs" => {
                if pre.events.is_empty() {
                    return Err("this fMRI series has no events: load a BIDS events.tsv (fMRI step, or here for a CIFTI file), or use continuous windows".into());
                }
                let dur = ((req.duration / 2.0).round() * 2.0).clamp(2.0, WINDOW_S);
                conds = pre.events.iter().map(|e| e.trial_type.clone()).collect();
                conds.sort();
                conds.dedup();
                for e in &pre.events {
                    let s = (e.onset + req.offset).round() as i64;
                    if s + off as i64 >= 0 && (s + off as i64) as usize + dur as usize <= pre.n_s {
                        wins.push((s, conds.iter().position(|c| *c == e.trial_type)));
                    }
                }
                ("epochs", dur)
            }
            _ => {
                let w = ((req.win / 2.0).round() * 2.0).clamp(2.0, WINDOW_S);
                let step = req.step.max(1.0).round() as usize;
                let mut s = 0usize;
                while s + off + w as usize <= pre.n_s {
                    wins.push((s as i64, None));
                    s += step;
                }
                if wins.is_empty() {
                    return Err(format!("the series is shorter than one {w} s window plus the {off} s BOLD delay"));
                }
                ("continuous", w)
            }
        };
        if wins.is_empty() {
            return Err("no event window fits inside the series".into());
        }
        let ns = dur as usize;
        let np = l.n_patches;
        let d = m.dim;
        let mut items = Vec::with_capacity(wins.len());
        let mut n_t = 0;
        let mut n_valid = 0;
        for (wi, &(s, cond)) in wins.iter().enumerate() {
            let a = (s + off as i64) as usize;
            let mut x = vec![0f32; N_GRAY * ns];
            for g in 0..N_GRAY {
                x[g * ns..(g + 1) * ns].copy_from_slice(&pre.y[g * pre.n_s + a..g * pre.n_s + a + ns]);
            }
            let o = m.encode_fmri(&x, ns, &l.idx, l.width, &l.centroids, l.n_cortex);
            n_t = o.n_t;
            let valid: Vec<usize> = (0..np).filter(|&p| p < l.n_cortex || pre.covered[p]).collect();
            n_valid = valid.len();
            let mut pooled = vec![0f32; d];
            let mut ch = vec![0f32; np * d];
            for &p in &valid {
                for t in 0..o.n_t {
                    let r = &o.tokens[(p * o.n_t + t) * d..(p * o.n_t + t + 1) * d];
                    for j in 0..d {
                        ch[p * d + j] += r[j] / o.n_t as f32;
                        pooled[j] += r[j] / (o.n_t * valid.len()) as f32;
                    }
                }
            }
            let ep = mode == "epochs";
            let sig = if ep {
                let mut v = vec![0f32; np * ns];
                for p in 0..np {
                    v[p * ns..(p + 1) * ns].copy_from_slice(&pre.parcels[p * pre.n_s + a..p * pre.n_s + a + ns]);
                }
                Some(v)
            } else {
                None
            };
            items.push(FmItem { t0: s as f64, cond, pooled, flat: if ep { Some(ch.clone()) } else { None }, ch, sig });
            progress(&format!("encoding window {}/{}", wi + 1, wins.len()), (wi + 1) as f64 / wins.len() as f64);
        }
        let n_items = items.len();
        let (source, coverage) = (pre.source.clone(), pre.coverage);
        let names = l.names.clone();
        self.fm_set_result(FmResult { kind: "ubm-fmri".into(), mode: mode.into(), dev: Device::Fmri, win: dur, items, conds: conds.clone(), n_ch: np, n_t, dim: d, ch_names: names });
        let ms = now_ms() - t0;
        Ok(json!({"mode": mode, "device": "fmri", "n_windows": n_items, "window_s": dur, "bold_delay_s": OFFSET_S, "n_channels": np, "n_patches": np, "n_valid": n_valid,
            "tokens_per_window": n_valid * n_t, "dim": d, "conditions": conds, "source": source, "coverage": coverage, "ms": ms, "ms_per_window": ms / n_items as f64}))
    }

    /// Analyses specific to fMRI embeddings: area geometry vs functional
    /// connectivity, and decoding from each area's tokens.
    pub(crate) fn fmri_fm_analyze(&self, r: &FmResult, want: &dyn Fn(&str) -> bool, folds_k: usize, seed: u64, out: &mut Value) {
        let Some(pre) = self.fm.fmri_pre.as_ref() else { return };
        let Some(l) = self.fm.fslr.as_ref() else { return };
        let d = r.dim;
        let valid: Vec<usize> = (0..r.n_ch).filter(|&p| pre.covered[p]).collect();
        if want("channels") && valid.len() >= 4 {
            let n = valid.len();
            let mut che = vec![vec![0.0f64; d]; n];
            for it in &r.items {
                for (i, &p) in valid.iter().enumerate() {
                    for j in 0..d {
                        che[i][j] += it.ch[p * d + j] as f64 / r.items.len() as f64;
                    }
                }
            }
            let mm: Vec<f64> = (0..d).map(|j| che.iter().map(|v| v[j]).sum::<f64>() / n as f64).collect();
            let chc: Vec<Vec<f64>> = che.iter().map(|v| v.iter().zip(&mm).map(|(a, b)| a - b).collect()).collect();
            let emb_rdm = an::rdm(&chc);
            let sig: Vec<Vec<f64>> = valid.iter().map(|&p| pre.parcels[p * pre.n_s..(p + 1) * pre.n_s].iter().map(|&v| v as f64).collect()).collect();
            let sig_rdm = an::rdm(&sig);
            let (rho, pv) = an::mantel(&emb_rdm, &sig_rdm, 500, seed + 3);
            let mut dist = crate::linalg::Mat::zeros(n, n);
            for i in 0..n {
                for j in 0..n {
                    let (a, b) = (l.centroids[valid[i]], l.centroids[valid[j]]);
                    dist.data[i * n + j] = (((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)) as f64).sqrt();
                }
            }
            let rho_dist = an::spearman(&an::upper(&emb_rdm), &an::upper(&dist));
            let to32 = |m: &crate::linalg::Mat| -> Vec<Vec<f32>> { (0..m.rows).map(|i| (0..m.cols).map(|j| (1.0 - m.data[i * m.cols + j]) as f32).collect()).collect() };
            out["channels"] = json!({"names": valid.iter().map(|&p| r.ch_names[p].clone()).collect::<Vec<_>>(), "patch": valid, "emb_sim": to32(&emb_rdm), "sig_corr": to32(&sig_rdm), "rho": rho, "p": pv, "rho_distance": rho_dist, "fmri": true});
        }
        // per-area decoding (a searchlight over the model's surface patches)
        if r.mode == "epochs" && r.conds.len() >= 2 && want("areas") {
            let idx: Vec<usize> = (0..r.items.len()).filter(|&i| r.items[i].cond.is_some()).collect();
            let y: Vec<usize> = idx.iter().map(|&i| r.items[i].cond.unwrap()).collect();
            let nclass = r.conds.len();
            let minc = (0..nclass).map(|c| y.iter().filter(|&&v| v == c).count()).min().unwrap_or(0);
            if minc >= 2 {
                let k = folds_k.min(minc).max(2);
                let folds = an::stratified_folds(&y, k, seed);
                let alphas: Vec<f64> = (0..7).map(|i| 10f64.powi(i - 1)).collect();
                let acc: Vec<Option<f64>> = (0..r.n_ch)
                    .into_par_iter()
                    .map(|p| {
                        if !pre.covered[p] {
                            return None;
                        }
                        let x: Vec<Vec<f64>> = idx.iter().map(|&i| r.items[i].ch[p * d..(p + 1) * d].iter().map(|&v| v as f64).collect()).collect();
                        let (a, _) = an::ridge_cv_accuracy(&x, &y, nclass, &folds, &alphas);
                        Some(a.iter().sum::<f64>() / a.len() as f64)
                    })
                    .collect();
                let n_items = y.len() as f64;
                // binomial threshold (normal approximation), one-sided p < 0.05 Bonferroni-corrected over the areas tested
                let p0 = 1.0 / nclass as f64;
                let n_tested = acc.iter().filter(|a| a.is_some()).count().max(1) as f64;
                let z = crate::fmri::norm_ppf(1.0 - 0.05 / n_tested);
                let thr = p0 + z * (p0 * (1.0 - p0) / n_items).sqrt();
                let mut order: Vec<usize> = (0..r.n_ch).filter(|&p| acc[p].is_some()).collect();
                order.sort_by(|&a, &b| acc[b].partial_cmp(&acc[a]).unwrap());
                out["areas"] = json!({"acc": acc, "names": r.ch_names, "chance": p0, "threshold": thr, "n_tested": n_tested, "n_above": acc.iter().filter(|a| a.is_some_and(|v| v > thr)).count(), "top": order.iter().take(15).map(|&p| json!({"patch": p, "name": r.ch_names[p], "acc": acc[p]})).collect::<Vec<_>>(), "folds": k});
            }
        }
    }

    /// Replace the current embeddings, keeping the last result of the other
    /// modality family (MEG/EEG vs fMRI) for cross-modal alignment.
    pub fn fm_set_result(&mut self, r: FmResult) {
        let fam = |x: &FmResult| x.dev == Device::Fmri;
        if let Some(old) = self.fm.res.take() {
            if fam(&old) != fam(&r) {
                self.fm.other = Some(old);
            }
        }
        if self.fm.other.as_ref().is_some_and(|o| fam(o) == fam(&r)) {
            self.fm.other = None;
        }
        self.fm.res = Some(r);
    }

    /// Align MEG/EEG and fMRI embeddings: representational fusion of shared
    /// conditions (per fMRI area x MEG/EEG token time), the two modalities'
    /// conditions in UBM's shared space, and, for simultaneous continuous
    /// recordings, cross-validated prediction of fMRI window embeddings from
    /// the MEG/EEG embeddings of the same time span.
    pub fn fm_align(&self, req: &AlignRequest) -> Res<Value> {
        let t0 = now_ms();
        let (a, b) = match (self.fm.res.as_ref(), self.fm.other.as_ref()) {
            (Some(a), Some(b)) => (a, b),
            _ => return Err("embed both a MEG/EEG recording and an fMRI series (in either order) first".into()),
        };
        let (meg, fm) = if a.dev == Device::Fmri { (b, a) } else { (a, b) };
        if meg.dev == Device::Fmri || fm.dev != Device::Fmri {
            return Err("alignment needs one MEG/EEG and one fMRI embedding".into());
        }
        let d = fm.dim;
        let mut out = json!({"meg_model": meg.kind, "meg_device": meg.dev.name(), "meg_mode": meg.mode, "fmri_mode": fm.mode});
        if meg.mode == "epochs" && fm.mode == "epochs" {
            let norm = |s: &str| s.trim().to_lowercase();
            let shared: Vec<(usize, usize)> = meg.conds.iter().enumerate().filter_map(|(i, c)| fm.conds.iter().position(|x| norm(x) == norm(c)).map(|j| (i, j))).collect();
            out["conditions"] = json!(shared.iter().map(|&(i, _)| meg.conds[i].clone()).collect::<Vec<_>>());
            if shared.len() < 3 {
                return Err(format!("representational fusion needs at least 3 condition names shared by both recordings (MEG/EEG: {}; fMRI: {})", meg.conds.join(", "), fm.conds.join(", ")));
            }
            let nc = shared.len();
            // condition means of standardised features
            let cond_means = |r: &FmResult, f: &dyn Fn(&FmItem) -> Vec<f64>, which: &dyn Fn(usize) -> usize| -> Vec<Vec<f64>> {
                let rows: Vec<(usize, Vec<f64>)> = r.items.iter().filter_map(|it| it.cond.map(|c| (c, f(it)))).collect();
                let x: Vec<Vec<f64>> = rows.iter().map(|r| r.1.clone()).collect();
                let (z, _) = an::standardize(&x, &[]);
                (0..nc)
                    .map(|k| {
                        let c = which(k);
                        let sel: Vec<&Vec<f64>> = z.iter().zip(&rows).filter(|(_, r)| r.0 == c).map(|(v, _)| v).collect();
                        let p = z.first().map(|v| v.len()).unwrap_or(0);
                        if sel.is_empty() {
                            vec![0.0; p]
                        } else {
                            (0..p).map(|j| sel.iter().map(|v| v[j]).sum::<f64>() / sel.len() as f64).collect()
                        }
                    })
                    .collect()
            };
            let mw = |k: usize| shared[k].0;
            let fw = |k: usize| shared[k].1;
            // MEG/EEG RDMs per token time (UBM layout: channel x time x dim), else one RDM
            let time_resolved = meg.kind == "ubm" && meg.items.iter().all(|i| i.flat.as_ref().is_some_and(|f| f.len() == meg.n_ch * meg.n_t * meg.dim));
            let n_tt = if time_resolved { meg.n_t } else { 1 };
            let meg_rdms: Vec<Vec<f64>> = (0..n_tt)
                .map(|t| {
                    let f = |it: &FmItem| -> Vec<f64> {
                        if time_resolved {
                            let fl = it.flat.as_ref().unwrap();
                            let mut v = Vec::with_capacity(meg.n_ch * meg.dim);
                            for c in 0..meg.n_ch {
                                v.extend(fl[(c * meg.n_t + t) * meg.dim..(c * meg.n_t + t + 1) * meg.dim].iter().map(|&x| x as f64));
                            }
                            v
                        } else {
                            it.pooled.iter().map(|&x| x as f64).collect()
                        }
                    };
                    an::upper(&an::rdm(&cond_means(meg, &f, &mw)))
                })
                .collect();
            let token_s = if time_resolved { meg.win / meg.n_t as f64 } else { meg.win };
            let fus = |rdm_f: &[f64]| -> Vec<f64> { meg_rdms.iter().map(|m| an::spearman(m, rdm_f)).collect() };
            // whole-brain fMRI RDM and one per area
            let whole = an::upper(&an::rdm(&cond_means(fm, &|it| it.pooled.iter().map(|&x| x as f64).collect(), &fw)));
            let pre = self.fm.fmri_pre.as_ref();
            let area_rdms: Vec<Option<crate::linalg::Mat>> = (0..fm.n_ch)
                .into_par_iter()
                .map(|p| {
                    if pre.is_some_and(|q| !q.covered[p]) {
                        return None;
                    }
                    Some(an::rdm(&cond_means(fm, &|it| it.ch[p * d..(p + 1) * d].iter().map(|&x| x as f64).collect(), &fw)))
                })
                .collect();
            let areas: Vec<Option<Vec<f64>>> = area_rdms.par_iter().map(|m| m.as_ref().map(|m| fus(&an::upper(m)))).collect();
            // permutation null: relabel the fMRI conditions (all orders when nc <= 6, else 1000 random)
            let perms: Vec<Vec<usize>> = if nc <= 6 {
                let mut all = vec![];
                let mut v: Vec<usize> = (0..nc).collect();
                permutations(&mut v, 0, &mut all);
                all.into_iter().filter(|p| p.iter().enumerate().any(|(i, &j)| i != j)).collect()
            } else {
                let mut rng = an::Rng(req.seed + 29);
                (0..1000).map(|_| { let mut v: Vec<usize> = (0..nc).collect(); rng.shuffle(&mut v); v }).collect()
            };
            let permuted = |m: &crate::linalg::Mat, pm: &[usize]| -> Vec<f64> {
                let mut out = Vec::with_capacity(nc * (nc - 1) / 2);
                for i in 0..nc {
                    for j in i + 1..nc {
                        out.push(m.data[pm[i] * nc + pm[j]]);
                    }
                }
                out
            };
            // per-permutation maximum over areas x times (family-wise threshold) and per-area counts
            let null: Vec<(f64, Vec<f64>)> = perms
                .par_iter()
                .map(|pm| {
                    let per: Vec<f64> = area_rdms.iter().map(|m| m.as_ref().map(|m| fus(&permuted(m, pm)).into_iter().fold(f64::MIN, f64::max)).unwrap_or(f64::MIN)).collect();
                    (per.iter().cloned().fold(f64::MIN, f64::max), per)
                })
                .collect();
            let n_perm = null.len();
            let mut maxes: Vec<f64> = null.iter().map(|x| x.0).collect();
            maxes.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let fwe = maxes.get(((0.95 * n_perm as f64).ceil() as usize).saturating_sub(1).min(n_perm.saturating_sub(1))).copied().unwrap_or(1.0);
            let p_area: Vec<Option<f64>> = (0..fm.n_ch)
                .map(|p| areas[p].as_ref().map(|v| {
                    let obs = v.iter().cloned().fold(f64::MIN, f64::max);
                    (1 + null.iter().filter(|x| x.1[p] >= obs - 1e-12).count()) as f64 / (1 + n_perm) as f64
                }))
                .collect();
            let peak: Vec<Option<(f64, f64)>> = areas
                .iter()
                .map(|a| a.as_ref().map(|v| {
                    let (k, best) = v.iter().enumerate().fold((0, f64::MIN), |acc, (k, &x)| if x > acc.1 { (k, x) } else { acc });
                    ((k as f64 + 0.5) * token_s, best)
                }))
                .collect();
            let mut order: Vec<usize> = (0..fm.n_ch).filter(|&p| peak[p].is_some()).collect();
            order.sort_by(|&x, &y| peak[y].unwrap().1.partial_cmp(&peak[x].unwrap().1).unwrap());
            out["fusion"] = json!({
                "times": (0..n_tt).map(|t| (t as f64 + 0.5) * token_s).collect::<Vec<_>>(), "time_resolved": time_resolved,
                "whole": fus(&whole), "areas": areas, "names": fm.ch_names,
                "peak_time": peak.iter().map(|p| p.map(|x| x.0)).collect::<Vec<_>>(), "peak_rho": peak.iter().map(|p| p.map(|x| x.1)).collect::<Vec<_>>(),
                "top": order.iter().take(15).map(|&p| json!({"patch": p, "name": fm.ch_names[p], "rho": peak[p].unwrap().1, "time": peak[p].unwrap().0})).collect::<Vec<_>>(),
                "n_pairs": nc * (nc - 1) / 2, "n_perm": n_perm, "fwe_threshold": fwe, "p": p_area,
                "n_fwe": peak.iter().filter(|p| p.is_some_and(|x| x.1 > fwe)).count(),
            });
            // shared UBM space: condition means of the pooled embeddings
            if meg.kind == "ubm" && meg.dim == fm.dim {
                let cm = |r: &FmResult, w: &dyn Fn(usize) -> usize| -> Vec<Vec<f64>> {
                    let mut m: Vec<Vec<f64>> = (0..nc)
                        .map(|k| {
                            let c = w(k);
                            let sel: Vec<&FmItem> = r.items.iter().filter(|i| i.cond == Some(c)).collect();
                            (0..d).map(|j| sel.iter().map(|i| i.pooled[j] as f64).sum::<f64>() / sel.len().max(1) as f64).collect()
                        })
                        .collect();
                    // centre across conditions: what differs between conditions
                    for j in 0..d {
                        let mu = m.iter().map(|v| v[j]).sum::<f64>() / nc as f64;
                        m.iter_mut().for_each(|v| v[j] -= mu);
                    }
                    m
                };
                let (ma, fa) = (cm(meg, &mw), cm(fm, &fw));
                let cos = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(a, b)| a * b).sum::<f64>() / (x.iter().map(|a| a * a).sum::<f64>().sqrt() * y.iter().map(|a| a * a).sum::<f64>().sqrt()).max(1e-300);
                let sim: Vec<Vec<f64>> = ma.iter().map(|x| fa.iter().map(|y| cos(x, y)).collect()).collect();
                let hits = (0..nc).filter(|&i| (0..nc).all(|j| j == i || sim[i][j] < sim[i][i])).count();
                // linear CKA between the two condition-mean sets
                let gram = |m: &[Vec<f64>]| -> Vec<f64> { (0..nc).flat_map(|i| (0..nc).map(move |j| (i, j))).map(|(i, j)| m[i].iter().zip(&m[j]).map(|(a, b)| a * b).sum()).collect() };
                let (ka, kf) = (gram(&ma), gram(&fa));
                let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(a, b)| a * b).sum::<f64>();
                let cka = dot(&ka, &kf) / (dot(&ka, &ka).sqrt() * dot(&kf, &kf).sqrt()).max(1e-300);
                out["shared"] = json!({"similarity": sim, "matched": hits, "n": nc, "chance": 1.0, "cka": cka});
            }
        } else if meg.mode == "continuous" && fm.mode == "continuous" {
            // pair each fMRI window (neural time [t0, t0+win]) with the MEG/EEG windows inside it
            let mut xa = vec![];
            let mut xb = vec![];
            let mut times = vec![];
            for it in &fm.items {
                let (lo, hi) = (it.t0 - req.lag_s, it.t0 - req.lag_s + fm.win);
                let sel: Vec<&FmItem> = meg.items.iter().filter(|m| m.t0 >= lo && m.t0 + meg.win <= hi).collect();
                if sel.is_empty() {
                    continue;
                }
                xa.push((0..meg.dim).map(|j| sel.iter().map(|m| m.pooled[j] as f64).sum::<f64>() / sel.len() as f64).collect::<Vec<f64>>());
                xb.push(it.pooled.iter().map(|&v| v as f64).collect::<Vec<f64>>());
                times.push(it.t0);
            }
            let n = xa.len();
            out["n_pairs"] = json!(n);
            if n < 12 {
                return Err(format!("only {n} fMRI windows overlap the MEG/EEG recording (12 needed): for simultaneous recordings set the time offset; otherwise use epochs with shared condition names"));
            }
            let k = 10.min(n / 3).max(1);
            let (pa, _) = an::pca(&xa, k);
            let (pb, ratio) = an::pca(&xb, k);
            let r_obs = cv_ridge_r(&pa, &pb, 5);
            // null: circular shifts of the fMRI windows
            let mut rng = an::Rng(req.seed + 17);
            let mut null = vec![];
            for _ in 0..100 {
                let sh = 2 + rng.below(n - 4);
                let pbs: Vec<Vec<f64>> = (0..n).map(|i| pb[(i + sh) % n].clone()).collect();
                null.push(cv_ridge_r(&pa, &pbs, 5).iter().sum::<f64>() / k as f64);
            }
            let mean_obs = r_obs.iter().sum::<f64>() / k as f64;
            let p = (1 + null.iter().filter(|&&v| v >= mean_obs).count()) as f64 / (null.len() + 1) as f64;
            let null_mean = null.iter().sum::<f64>() / null.len() as f64;
            out["temporal"] = json!({"times": times, "r": r_obs, "mean_r": mean_obs, "explained": ratio, "null_mean": null_mean, "p": p, "lag_s": req.lag_s, "components": k});
        } else {
            return Err("embed both recordings the same way: epochs (for fusion of shared conditions) or continuous windows (for simultaneous recordings)".into());
        }
        out["ms"] = json!(now_ms() - t0);
        Ok(out)
    }
}

fn permutations(v: &mut Vec<usize>, k: usize, out: &mut Vec<Vec<usize>>) {
    if k == v.len() {
        out.push(v.clone());
        return;
    }
    for i in k..v.len() {
        v.swap(k, i);
        permutations(v, k + 1, out);
        v.swap(k, i);
    }
}

/// Cross-validated (contiguous folds) ridge prediction of each column of `y`
/// from `x`; returns the Pearson r of each column over the held-out folds.
fn cv_ridge_r(x: &[Vec<f64>], y: &[Vec<f64>], folds: usize) -> Vec<f64> {
    let n = x.len();
    let (p, q) = (x[0].len(), y[0].len());
    let mut pred = vec![vec![0.0; q]; n];
    for f in 0..folds {
        let (lo, hi) = (f * n / folds, (f + 1) * n / folds);
        let tr: Vec<usize> = (0..n).filter(|&i| i < lo || i >= hi).collect();
        // standardise on the training rows
        let mu: Vec<f64> = (0..p).map(|j| tr.iter().map(|&i| x[i][j]).sum::<f64>() / tr.len() as f64).collect();
        let sd: Vec<f64> = (0..p).map(|j| (tr.iter().map(|&i| (x[i][j] - mu[j]).powi(2)).sum::<f64>() / tr.len() as f64).sqrt().max(1e-12)).collect();
        let my: Vec<f64> = (0..q).map(|j| tr.iter().map(|&i| y[i][j]).sum::<f64>() / tr.len() as f64).collect();
        let z = |i: usize| -> Vec<f64> { (0..p).map(|j| (x[i][j] - mu[j]) / sd[j]).collect() };
        let mut a = nalgebra::DMatrix::<f64>::zeros(p, p);
        let mut b = nalgebra::DMatrix::<f64>::zeros(p, q);
        for &i in &tr {
            let zi = z(i);
            for r in 0..p {
                for c in 0..p {
                    a[(r, c)] += zi[r] * zi[c];
                }
                for c in 0..q {
                    b[(r, c)] += zi[r] * (y[i][c] - my[c]);
                }
            }
        }
        let lam = tr.len() as f64; // alpha = n (moderate shrinkage on standardised inputs)
        for r in 0..p {
            a[(r, r)] += lam;
        }
        let w = a.lu().solve(&b).unwrap_or_else(|| nalgebra::DMatrix::zeros(p, q));
        for i in lo..hi {
            let zi = z(i);
            for c in 0..q {
                pred[i][c] = my[c] + (0..p).map(|r| zi[r] * w[(r, c)]).sum::<f64>();
            }
        }
    }
    (0..q).map(|c| an::pearson(&pred.iter().map(|v| v[c]).collect::<Vec<_>>(), &y.iter().map(|v| v[c]).collect::<Vec<_>>())).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn resample_identity_and_half() {
        assert_eq!(resample_1hz(&[1.0, 2.0, 3.0], 1.0), vec![1.0, 2.0, 3.0]);
        let r = resample_1hz(&[0.0, 2.0, 4.0], 2.0);
        assert_eq!(r, vec![0.0, 1.0, 2.0, 3.0, 4.0]);
    }
}
