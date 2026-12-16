//! fMRI through the session: load a 4D BOLD series, motion correction,
//! brain mask, smoothing, quality control (FD, DVARS, carpet plot),
//! registration of the mean EPI to the T1, nuisance signals (motion, white
//! matter / CSF from the segmentation, high-variance tCompCor), first-level
//! GLM with t contrasts (nilearn semantics), and resting-state connectivity
//! between atlas regions or from a seed.

use crate::fmri::{self, CleanOptions, Event, GlmFit};
use crate::session::{Res, Session};
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::{json, Value};

pub struct FmriState {
    pub name: String,
    pub dims: [usize; 3],
    pub vox: [f64; 3],
    pub affine: [[f64; 4]; 4],
    pub tr: f64,
    pub nt: usize,
    /// frame-major: data[v + n_vox * t]
    pub data: Vec<f32>,
    pub mean: Vec<f32>,
    pub mask: Vec<bool>,
    pub motion: Vec<[f64; 6]>,
    pub fd: Vec<f64>,
    pub dvars: Vec<f64>,
    pub events: Vec<Event>,
    pub preproc_desc: String,
    /// EPI scanner -> T1 scanner
    pub epi_t1: Option<[[f64; 4]; 4]>,
    /// tissue label in EPI space: 0 none, 1 grey matter, 2 white matter, 3 CSF
    pub tissue: Option<Vec<u8>>,
    pub design: Option<(Vec<String>, Vec<f64>)>,
    pub glm: Option<GlmFit>,
    /// masked voxel indices used by the GLM (column order)
    pub glm_vox: Vec<usize>,
    pub maps: Vec<(String, Vec<f32>)>,
    pub conn: Option<(Vec<String>, Vec<f64>)>,
}

#[derive(Deserialize, Clone)]
#[serde(default)]
pub struct FmriPreRequest {
    pub realign: bool,
    pub smooth_fwhm: f64,
    /// drop this many initial volumes (non-steady state)
    pub dummy: usize,
}
impl Default for FmriPreRequest {
    fn default() -> Self {
        FmriPreRequest { realign: true, smooth_fwhm: 6.0, dummy: 0 }
    }
}

#[derive(Deserialize, Clone)]
#[serde(default)]
pub struct ContrastSpec {
    pub name: String,
    /// expression over condition names, e.g. "faces - houses" or "2*a - b - c"
    pub expr: String,
}
impl Default for ContrastSpec {
    fn default() -> Self {
        ContrastSpec { name: String::new(), expr: String::new() }
    }
}

#[derive(Deserialize, Clone)]
#[serde(default)]
pub struct FmriGlmRequest {
    pub high_pass: f64,
    pub noise_model: String,
    /// "motion6", "motion24", "wm_csf", "tcompcor"
    pub confounds: Vec<String>,
    pub contrasts: Vec<ContrastSpec>,
}
impl Default for FmriGlmRequest {
    fn default() -> Self {
        FmriGlmRequest { high_pass: 0.01, noise_model: "ar1".into(), confounds: vec!["motion6".into()], contrasts: vec![] }
    }
}

#[derive(Deserialize, Clone)]
#[serde(default)]
pub struct FmriRestRequest {
    /// atlas index (session atlases) for region connectivity
    pub atlas: usize,
    pub kind: String,
    pub high_pass: f64,
    pub low_pass: f64,
    pub confounds: Vec<String>,
    /// seed voxel (i, j, k) for a seed-correlation map
    pub seed: Option<[usize; 3]>,
}
impl Default for FmriRestRequest {
    fn default() -> Self {
        FmriRestRequest { atlas: 0, kind: "correlation".into(), high_pass: 0.01, low_pass: 0.1, confounds: vec!["motion6".into(), "wm_csf".into()], seed: None }
    }
}

/// nilearn `compute_epi_mask`-style mask: threshold at the largest gap of the
/// sorted mean intensities between the 20th and 85th percentiles, then the
/// largest connected component (6-connectivity) after a 2-voxel opening.
fn epi_mask(mean: &[f32], dims: [usize; 3]) -> Vec<bool> {
    let mut s: Vec<f32> = mean.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = s.len();
    let (a, b) = ((n as f64 * 0.2) as usize, (n as f64 * 0.85) as usize);
    let lim = &s[a..b.max(a + 2)];
    let (mut ia, mut dmax) = (0, -1.0f32);
    for i in 0..lim.len() - 1 {
        let d = lim[i + 1] - lim[i];
        if d > dmax {
            dmax = d;
            ia = i;
        }
    }
    let thr = 0.5 * (lim[ia] + lim[ia + 1]);
    let mut m: Vec<bool> = mean.iter().map(|&v| v >= thr).collect();
    let [nx, ny, nz] = dims;
    let idx = |i: usize, j: usize, k: usize| i + nx * (j + ny * k);
    let morph = |m: &Vec<bool>, erode: bool| -> Vec<bool> {
        (0..m.len())
            .map(|p| {
                let (i, j, k) = (p % nx, (p / nx) % ny, p / (nx * ny));
                let nb = [(i.wrapping_sub(1), j, k), (i + 1, j, k), (i, j.wrapping_sub(1), k), (i, j + 1, k), (i, j, k.wrapping_sub(1)), (i, j, k + 1)];
                let vals = nb.iter().map(|&(a, b, c)| if a < nx && b < ny && c < nz { m[idx(a, b, c)] } else { false });
                if erode { m[p] && vals.clone().all(|v| v) } else { m[p] || vals.clone().any(|v| v) }
            })
            .collect()
    };
    for _ in 0..2 {
        m = morph(&m, true);
    }
    for _ in 0..2 {
        m = morph(&m, false);
    }
    // largest connected component
    let mut comp = vec![0u32; m.len()];
    let mut best = (0u32, 0usize);
    let mut cid = 0u32;
    for p in 0..m.len() {
        if !m[p] || comp[p] != 0 {
            continue;
        }
        cid += 1;
        let mut stack = vec![p];
        comp[p] = cid;
        let mut size = 0;
        while let Some(q) = stack.pop() {
            size += 1;
            let (i, j, k) = (q % nx, (q / nx) % ny, q / (nx * ny));
            for (a, b, c) in [(i.wrapping_sub(1), j, k), (i + 1, j, k), (i, j.wrapping_sub(1), k), (i, j + 1, k), (i, j, k.wrapping_sub(1)), (i, j, k + 1)] {
                if a < nx && b < ny && c < nz {
                    let r = idx(a, b, c);
                    if m[r] && comp[r] == 0 {
                        comp[r] = cid;
                        stack.push(r);
                    }
                }
            }
        }
        if size > best.1 {
            best = (cid, size);
        }
    }
    comp.iter().map(|&c| c == best.0 && c != 0).collect()
}

/// Weights over the design columns for a contrast expression.
fn parse_contrast(expr: &str, names: &[String]) -> Res<Vec<f64>> {
    let mut w = vec![0.0; names.len()];
    let e = expr.replace('-', " - ").replace('+', " + ");
    let mut sign = 1.0;
    let mut any = false;
    for tok in e.split_whitespace() {
        match tok {
            "+" => sign = 1.0,
            "-" => sign = -1.0,
            t => {
                let (k, name) = match t.split_once('*') {
                    Some((a, b)) => (a.parse::<f64>().map_err(|_| format!("bad weight in \"{t}\""))?, b),
                    None => (1.0, t),
                };
                let j = names.iter().position(|n| n == name).ok_or(format!("no condition \"{name}\" in the design (have: {})", names.join(", ")))?;
                w[j] += sign * k;
                sign = 1.0;
                any = true;
            }
        }
    }
    if !any {
        return Err("empty contrast".into());
    }
    Ok(w)
}

impl Session {
    fn fmri(&self) -> Res<&FmriState> {
        self.fmri.as_ref().ok_or_else(|| "load an fMRI (BOLD) series first".to_string())
    }

    pub fn fmri_load(&mut self, buf: &[u8], name: &str, tr_override: f64) -> Res<Value> {
        let (v, nt, tr0) = crate::nifti::read_nifti_4d(buf)?;
        if nt < 10 {
            return Err(format!("this file has {nt} volume(s): an fMRI series needs a 4D NIfTI"));
        }
        let tr = if tr_override > 0.0 { tr_override } else { tr0 };
        if !(tr > 0.05 && tr < 20.0) {
            return Err("the repetition time is missing: give the TR (s) or the BIDS JSON sidecar".into());
        }
        let nv = v.dims[0] * v.dims[1] * v.dims[2];
        let mean = mean_frames(&v.data, nv, nt);
        let mask = epi_mask(&mean, v.dims);
        let n_mask = mask.iter().filter(|&&m| m).count();
        self.fmri = Some(FmriState {
            name: name.into(), dims: v.dims, vox: v.pixdim, affine: v.affine, tr, nt, data: v.data, mean, mask, motion: vec![[0.0; 6]; nt], fd: vec![0.0; nt],
            dvars: vec![], events: vec![], preproc_desc: "none".into(), epi_t1: None, tissue: None, design: None, glm: None, glm_vox: vec![], maps: vec![], conn: None,
        });
        self.fmri_qc();
        let f = self.fmri()?;
        Ok(json!({"dims": f.dims, "vox": f.vox, "nt": nt, "tr": tr, "duration": nt as f64 * tr, "n_mask": n_mask, "affine": f.affine}))
    }

    pub fn fmri_set_events(&mut self, ev: &Value) -> Res<Value> {
        let f = self.fmri.as_mut().ok_or("load an fMRI series first")?;
        f.events = ev
            .as_array()
            .ok_or("events must be a list")?
            .iter()
            .filter_map(|e| Some(Event { onset: e["onset"].as_f64()?, duration: e["duration"].as_f64().unwrap_or(0.0), trial_type: e["trial_type"].as_str().unwrap_or("task").to_string(), modulation: e["modulation"].as_f64().unwrap_or(1.0) }))
            .collect();
        let mut names: Vec<String> = f.events.iter().map(|e| e.trial_type.clone()).collect();
        names.sort();
        names.dedup();
        Ok(json!({"n": f.events.len(), "conditions": names}))
    }

    fn fmri_qc(&mut self) {
        let f = match self.fmri.as_mut() { Some(f) => f, None => return };
        let nv = f.dims[0] * f.dims[1] * f.dims[2];
        let mv: Vec<usize> = (0..nv).filter(|&v| f.mask[v]).collect();
        let gm = mv.iter().map(|&v| f.mean[v] as f64).sum::<f64>() / mv.len().max(1) as f64;
        // DVARS in % of the mean brain signal
        f.dvars = (0..f.nt)
            .map(|t| {
                if t == 0 {
                    return 0.0;
                }
                let s: f64 = mv.iter().map(|&v| { let d = (f.data[v + nv * t] - f.data[v + nv * (t - 1)]) as f64; d * d }).sum();
                100.0 * (s / mv.len().max(1) as f64).sqrt() / gm.max(1e-9)
            })
            .collect();
    }

    pub fn fmri_preprocess(&mut self, req: &FmriPreRequest) -> Res<Value> {
        let t0 = crate::clock::now_ms();
        let f = self.fmri.as_mut().ok_or("load an fMRI series first")?;
        let nv = f.dims[0] * f.dims[1] * f.dims[2];
        if req.dummy > 0 && req.dummy < f.nt - 10 {
            f.data.drain(..nv * req.dummy);
            f.nt -= req.dummy;
            for e in f.events.iter_mut() {
                e.onset -= req.dummy as f64 * f.tr;
            }
        }
        let nt = f.nt;
        let mut desc = vec![];
        let mut mc_ms = 0.0;
        if req.realign {
            let t1 = crate::clock::now_ms();
            let rf = nt / 2;
            let refv: Vec<f32> = f.data[nv * rf..nv * (rf + 1)].to_vec();
            let (dims, vox) = (f.dims, f.vox);
            // register outwards from the reference frame, each starting from its neighbour's estimate
            let mut params = vec![[0.0f64; 6]; nt];
            let order: Vec<(usize, usize)> = (rf + 1..nt).map(|t| (t, t - 1)).chain((0..rf).rev().map(|t| (t, t + 1))).collect();
            for (t, from) in order {
                let init = params[from];
                params[t] = fmri::register_rigid(&refv, &f.data[nv * t..nv * (t + 1)], dims, vox, init);
            }
            let frames: Vec<Vec<f32>> = (0..nt).into_par_iter().map(|t| if t == rf { f.data[nv * t..nv * (t + 1)].to_vec() } else { fmri::reslice(&f.data[nv * t..nv * (t + 1)], dims, vox, &params[t]) }).collect();
            for (t, fr) in frames.into_iter().enumerate() {
                f.data[nv * t..nv * (t + 1)].copy_from_slice(&fr);
            }
            f.fd = fmri::framewise_displacement(&params);
            f.motion = params;
            mc_ms = crate::clock::now_ms() - t1;
            desc.push(format!("rigid realignment to volume {rf}"));
        }
        f.mean = mean_frames(&f.data, nv, nt);
        f.mask = epi_mask(&f.mean, f.dims);
        if req.smooth_fwhm > 0.0 {
            let (dims, vox, fw) = (f.dims, f.vox, req.smooth_fwhm);
            f.data.par_chunks_mut(nv).for_each(|fr| fmri::smooth_volume(fr, dims, vox, fw));
            desc.push(format!("Gaussian smoothing FWHM {} mm", req.smooth_fwhm));
        }
        if req.dummy > 0 {
            desc.push(format!("{} initial volumes discarded", req.dummy));
        }
        f.preproc_desc = if desc.is_empty() { "none".into() } else { desc.join(", ") };
        f.glm = None;
        f.maps.clear();
        self.fmri_qc();
        let f = self.fmri()?;
        let fdm = f.fd.iter().sum::<f64>() / nt as f64;
        Ok(json!({"ms": crate::clock::now_ms() - t0, "mc_ms": mc_ms, "desc": f.preproc_desc, "nt": nt, "n_mask": f.mask.iter().filter(|&&m| m).count(),
            "fd_mean": fdm, "fd_max": f.fd.iter().cloned().fold(0.0, f64::max), "n_fd_05": f.fd.iter().filter(|&&v| v > 0.5).count()}))
    }

    pub fn fmri_qc_json(&self) -> Res<Value> {
        let f = self.fmri()?;
        Ok(json!({"tr": f.tr, "nt": f.nt, "motion": f.motion, "fd": f.fd, "dvars": f.dvars, "desc": f.preproc_desc}))
    }

    /// Volumes for display: "mean", "mask", "tissue" or a statistical map name.
    pub fn fmri_volume(&self, kind: &str) -> Res<Vec<f32>> {
        let f = self.fmri()?;
        Ok(match kind {
            "mean" => f.mean.clone(),
            "mask" => f.mask.iter().map(|&m| m as u8 as f32).collect(),
            "tissue" => f.tissue.as_ref().ok_or("register to the T1 first")?.iter().map(|&v| v as f32).collect(),
            k => f.maps.iter().find(|m| m.0 == k).ok_or(format!("no map {k}"))?.1.clone(),
        })
    }

    /// Carpet plot rows: masked voxels (grouped by tissue when known) z-scored,
    /// averaged into `rows` bands; returns (rows x nt, tissue per row).
    pub fn fmri_carpet(&self, rows: usize) -> Res<Value> {
        let f = self.fmri()?;
        let nv = f.dims[0] * f.dims[1] * f.dims[2];
        let mut vox: Vec<usize> = (0..nv).filter(|&v| f.mask[v]).collect();
        let tis = |v: usize| f.tissue.as_ref().map_or(1, |t| if t[v] == 0 { 1 } else { t[v] });
        vox.sort_by_key(|&v| (tis(v), v));
        let nt = f.nt;
        let rows = rows.clamp(10, 1000).min(vox.len().max(1));
        let per = (vox.len() as f64 / rows as f64).max(1.0);
        let out: Vec<(Vec<f32>, u8)> = (0..rows)
            .into_par_iter()
            .map(|r| {
                let a = (r as f64 * per) as usize;
                let b = (((r + 1) as f64 * per) as usize).min(vox.len()).max(a + 1);
                let mut acc = vec![0f64; nt];
                for &v in &vox[a..b] {
                    let ts: Vec<f64> = (0..nt).map(|t| f.data[v + nv * t] as f64).collect();
                    let m = ts.iter().sum::<f64>() / nt as f64;
                    let sd = (ts.iter().map(|x| (x - m).powi(2)).sum::<f64>() / nt as f64).sqrt().max(1e-9);
                    for t in 0..nt {
                        acc[t] += (ts[t] - m) / sd;
                    }
                }
                ((acc.iter().map(|v| (v / (b - a) as f64) as f32).collect()), tis(vox[a]))
            })
            .collect();
        Ok(json!({"rows": out.iter().map(|r| r.0.clone()).collect::<Vec<_>>(), "tissue": out.iter().map(|r| r.1).collect::<Vec<_>>(), "nt": nt, "tr": f.tr}))
    }

    /// Register the mean EPI to the session T1 (normalised mutual information)
    /// and map the segmentation into EPI space (grey matter, white matter, CSF).
    pub fn fmri_coreg(&mut self) -> Res<Value> {
        let t0 = crate::clock::now_ms();
        let cf = self.conformed.as_ref().ok_or("load a T1 image first (step 4)")?;
        let t1f: Vec<f32> = cf.data.iter().map(|&v| v as f32).collect();
        let d = crate::mri::D;
        let f = self.fmri.as_ref().ok_or("load an fMRI series first")?;
        let (m, score) = fmri::register_epi_to_t1(&fmri::VolRef { data: &f.mean, dims: f.dims, affine: f.affine }, &fmri::VolRef { data: &t1f, dims: [d, d, d], affine: cf.affine }, 0.2);
        let tissue = self.labels.as_ref().map(|lab| {
            let names = &self.seg_names;
            let cls: Vec<u16> = (0..=255usize)
                .map(|l| {
                    let n = names.get(l).map(|s| s.as_str()).unwrap_or("");
                    if l == 0 || n.is_empty() || n == "BG" { 0 } else if n.contains("White-Matter") || n.starts_with("CC_") { 2 } else if n.contains("Vent") || n == "CSF" { 3 } else { 1 }
                })
                .collect();
            let l16: Vec<u16> = lab.iter().map(|&v| cls[v as usize]).collect();
            fmri::labels_to_epi(&l16, [d, d, d], &cf.affine, f.dims, &f.affine, &m).iter().map(|&v| v as u8).collect::<Vec<u8>>()
        });
        let f = self.fmri.as_mut().unwrap();
        f.epi_t1 = Some(m);
        let counts = tissue.as_ref().map(|t| [1u8, 2, 3].map(|c| t.iter().zip(&f.mask).filter(|(&v, &mk)| v == c && mk).count()));
        f.tissue = tissue;
        Ok(json!({"ms": crate::clock::now_ms() - t0, "nmi": score, "epi_to_t1": m, "tissue_voxels": counts}))
    }

    /// Nuisance regressors (t x m) and their names.
    fn fmri_confounds(&self, which: &[String]) -> Res<(Vec<String>, Vec<Vec<f64>>)> {
        let f = self.fmri()?;
        let nt = f.nt;
        let nv = f.dims[0] * f.dims[1] * f.dims[2];
        let mut names = vec![];
        let mut cols: Vec<Vec<f64>> = vec![];
        let mot = ["trans_x", "trans_y", "trans_z", "rot_x", "rot_y", "rot_z"];
        for w in which {
            match w.as_str() {
                "motion6" | "motion24" => {
                    for (k, n) in mot.iter().enumerate() {
                        let c: Vec<f64> = f.motion.iter().map(|p| p[k]).collect();
                        if w == "motion24" {
                            let d: Vec<f64> = (0..nt).map(|t| if t == 0 { 0.0 } else { c[t] - c[t - 1] }).collect();
                            names.push(format!("{n}_derivative1"));
                            names.push(format!("{n}_power2"));
                            names.push(format!("{n}_derivative1_power2"));
                            cols.push(d.clone());
                            cols.push(c.iter().map(|v| v * v).collect());
                            cols.push(d.iter().map(|v| v * v).collect());
                        }
                        names.push(n.to_string());
                        cols.push(c);
                    }
                }
                "wm_csf" => {
                    let tis = f.tissue.as_ref().ok_or("white-matter / CSF signals need the EPI registered to a segmented T1 (Register to T1)")?;
                    for (cl, n) in [(2u8, "white_matter"), (3u8, "csf")] {
                        let vs: Vec<usize> = (0..nv).filter(|&v| tis[v] == cl && f.mask[v]).collect();
                        if vs.is_empty() {
                            continue;
                        }
                        names.push(n.into());
                        cols.push((0..nt).map(|t| vs.iter().map(|&v| f.data[v + nv * t] as f64).sum::<f64>() / vs.len() as f64).collect());
                    }
                }
                "global" => {
                    let vs: Vec<usize> = (0..nv).filter(|&v| f.mask[v]).collect();
                    names.push("global_signal".into());
                    cols.push((0..nt).map(|t| vs.iter().map(|&v| f.data[v + nv * t] as f64).sum::<f64>() / vs.len() as f64).collect());
                }
                "tcompcor" => {
                    let vs: Vec<usize> = (0..nv).filter(|&v| f.mask[v]).collect();
                    let n = vs.len();
                    let mut x = vec![0.0; nt * n];
                    for t in 0..nt {
                        for (j, &v) in vs.iter().enumerate() {
                            x[t * n + j] = f.data[v + nv * t] as f64;
                        }
                    }
                    let hv = fmri::high_variance_confounds(&x, nt, n, 5, 2.0, true);
                    for k in 0..5 {
                        names.push(format!("t_comp_cor_{k:02}"));
                        cols.push((0..nt).map(|t| hv[t * 5 + k]).collect());
                    }
                }
                _ => {}
            }
        }
        Ok((names, cols))
    }

    /// First-level GLM (nilearn FirstLevelModel semantics: mean scaling, SPM HRF,
    /// cosine drift, confounds in the design, OLS or AR(1)) and t contrasts → z maps.
    pub fn fmri_glm(&mut self, req: &FmriGlmRequest) -> Res<Value> {
        let t0 = crate::clock::now_ms();
        let (cn, cc) = self.fmri_confounds(&req.confounds)?;
        let f = self.fmri()?;
        if f.events.is_empty() {
            return Err("load the task events (events.tsv) first".into());
        }
        let nt = f.nt;
        let nv = f.dims[0] * f.dims[1] * f.dims[2];
        let ft: Vec<f64> = (0..nt).map(|i| i as f64 * f.tr).collect();
        let add: Vec<(String, Vec<f64>)> = cn.into_iter().zip(cc).collect();
        let (names, x) = fmri::design_matrix(&ft, &f.events, &add, req.high_pass);
        let p = names.len();
        let vox: Vec<usize> = (0..nv).filter(|&v| f.mask[v]).collect();
        let n = vox.len();
        // mean scaling (percent signal change)
        let mut y = vec![0.0f64; nt * n];
        vox.par_iter().enumerate().map(|(j, &v)| {
            let ts: Vec<f64> = (0..nt).map(|t| f.data[v + nv * t] as f64).collect();
            let m = (ts.iter().sum::<f64>() / nt as f64).max(1.0);
            (j, ts.iter().map(|x| 100.0 * (x / m - 1.0)).collect::<Vec<f64>>())
        }).collect::<Vec<_>>().into_iter().for_each(|(j, ts)| for t in 0..nt { y[t * n + j] = ts[t]; });
        let t1 = crate::clock::now_ms();
        let g = fmri::run_glm(&y, nt, n, &x, p, req.noise_model == "ar1");
        let glm_ms = crate::clock::now_ms() - t1;
        let n_cond = { let mut c: Vec<&String> = f.events.iter().map(|e| &e.trial_type).collect(); c.sort(); c.dedup(); c.len() };
        // default contrasts: each condition against baseline
        let specs: Vec<ContrastSpec> = if req.contrasts.is_empty() { names[..n_cond].iter().map(|c| ContrastSpec { name: c.clone(), expr: c.clone() }).collect() } else { req.contrasts.clone() };
        let mut maps = vec![];
        let mut summary = vec![];
        for s in &specs {
            let w = parse_contrast(&s.expr, &names)?;
            let (_, _, tt, z) = fmri::t_contrast(&g, &w);
            let mut vol = vec![0f32; nv];
            for (j, &v) in vox.iter().enumerate() {
                vol[v] = z[j] as f32;
            }
            let (jmax, zmax) = z.iter().enumerate().fold((0, 0.0f64), |b, (j, &v)| if v.abs() > b.1.abs() { (j, v) } else { b });
            let pv = vox[jmax];
            let ijk = [pv % f.dims[0], (pv / f.dims[0]) % f.dims[1], pv / (f.dims[0] * f.dims[1])];
            let mm = crate::fmri::apply_affine(&f.affine, [ijk[0] as f64, ijk[1] as f64, ijk[2] as f64]);
            let name = if s.name.is_empty() { s.expr.clone() } else { s.name.clone() };
            summary.push(json!({"name": name, "expr": s.expr, "weights": w, "peak_z": zmax, "peak_t": tt[jmax], "peak_ijk": ijk, "peak_mm": mm,
                "n_z31": z.iter().filter(|v| v.abs() > 3.09).count(), "n_z23": z.iter().filter(|v| v.abs() > 2.3).count()}));
            maps.push((name, vol));
        }
        let mean_rho = g.rho.iter().sum::<f64>() / n.max(1) as f64;
        let df = g.df;
        let fm = self.fmri.as_mut().unwrap();
        fm.design = Some((names.clone(), x.clone()));
        fm.glm = Some(g);
        fm.glm_vox = vox;
        fm.maps = maps;
        Ok(json!({"ms": crate::clock::now_ms() - t0, "glm_ms": glm_ms, "names": names, "design": x, "nt": nt, "n_vox": n, "df": df, "contrasts": summary, "mean_ar1": mean_rho, "noise_model": req.noise_model}))
    }

    /// Time course of a voxel (percent signal change) and, after a GLM, the model fit.
    pub fn fmri_voxel(&self, ijk: [usize; 3]) -> Res<Value> {
        let f = self.fmri()?;
        let [nx, ny, _] = f.dims;
        let v = ijk[0] + nx * (ijk[1] + ny * ijk[2]);
        let nv = f.data.len() / f.nt;
        if v >= nv {
            return Err("voxel out of range".into());
        }
        let ts: Vec<f64> = (0..f.nt).map(|t| f.data[v + nv * t] as f64).collect();
        let m = (ts.iter().sum::<f64>() / f.nt as f64).max(1.0);
        let psc: Vec<f64> = ts.iter().map(|x| 100.0 * (x / m - 1.0)).collect();
        let fit = match (&f.glm, &f.design) {
            (Some(g), Some((names, x))) => f.glm_vox.iter().position(|&q| q == v).map(|j| {
                let p = names.len();
                (0..f.nt).map(|t| (0..p).map(|i| x[t * p + i] * g.beta[i * g.n + j]).sum::<f64>()).collect::<Vec<f64>>()
            }),
            _ => None,
        };
        let mm = crate::fmri::apply_affine(&f.affine, [ijk[0] as f64, ijk[1] as f64, ijk[2] as f64]);
        let vals: Vec<(String, f32)> = f.maps.iter().map(|(n, mp)| (n.clone(), mp[v])).collect();
        Ok(json!({"psc": psc, "fit": fit, "mm": mm, "in_mask": f.mask[v], "maps": vals, "tissue": f.tissue.as_ref().map(|t| t[v])}))
    }

    /// Resting-state connectivity between atlas regions (mean cleaned signals),
    /// or a seed-correlation map (Fisher z) when a seed voxel is given.
    pub fn fmri_rest(&mut self, req: &FmriRestRequest) -> Res<Value> {
        let t0 = crate::clock::now_ms();
        let (cn, cc) = self.fmri_confounds(&req.confounds)?;
        let f = self.fmri()?;
        let nt = f.nt;
        let nv = f.dims[0] * f.dims[1] * f.dims[2];
        let m = cn.len();
        let mut conf = vec![0.0; nt * m];
        for (j, c) in cc.iter().enumerate() {
            for t in 0..nt {
                conf[t * m + j] = c[t];
            }
        }
        let opts = CleanOptions { detrend: true, standardize: true, high_pass: if req.high_pass > 0.0 { Some(req.high_pass) } else { None }, low_pass: if req.low_pass > 0.0 { Some(req.low_pass) } else { None }, t_r: f.tr };
        if let Some(seed) = req.seed {
            let vox: Vec<usize> = (0..nv).filter(|&v| f.mask[v]).collect();
            let n = vox.len();
            let mut x = vec![0.0; nt * n];
            for t in 0..nt {
                for (j, &v) in vox.iter().enumerate() {
                    x[t * n + j] = f.data[v + nv * t] as f64;
                }
            }
            fmri::clean(&mut x, nt, n, Some((&conf, m)), &opts)?;
            // seed: mean of the 3x3x3 neighbourhood inside the mask
            let [nxd, nyd, nzd] = f.dims;
            let mut sidx = vec![];
            for dk in -1i64..=1 {
                for dj in -1i64..=1 {
                    for di in -1i64..=1 {
                        let (a, b, c) = (seed[0] as i64 + di, seed[1] as i64 + dj, seed[2] as i64 + dk);
                        if a >= 0 && b >= 0 && c >= 0 && (a as usize) < nxd && (b as usize) < nyd && (c as usize) < nzd {
                            let v = a as usize + nxd * (b as usize + nyd * c as usize);
                            if let Ok(j) = vox.binary_search(&v) {
                                sidx.push(j);
                            }
                        }
                    }
                }
            }
            if sidx.is_empty() {
                return Err("the seed is outside the brain mask".into());
            }
            let s: Vec<f64> = (0..nt).map(|t| sidx.iter().map(|&j| x[t * n + j]).sum::<f64>() / sidx.len() as f64).collect();
            let sm = s.iter().sum::<f64>() / nt as f64;
            let sn = s.iter().map(|v| (v - sm).powi(2)).sum::<f64>().sqrt();
            let r: Vec<f64> = (0..n).into_par_iter().map(|j| {
                let col: Vec<f64> = (0..nt).map(|t| x[t * n + j]).collect();
                let cm = col.iter().sum::<f64>() / nt as f64;
                let cn2 = col.iter().map(|v| (v - cm).powi(2)).sum::<f64>().sqrt();
                if cn2 == 0.0 || sn == 0.0 { 0.0 } else { (0..nt).map(|t| (col[t] - cm) * (s[t] - sm)).sum::<f64>() / (cn2 * sn) }
            }).collect();
            let mut vol = vec![0f32; nv];
            for (j, &v) in vox.iter().enumerate() {
                vol[v] = r[j].clamp(-0.999999, 0.999999).atanh() as f32;
            }
            let name = format!("seed ({}, {}, {})", seed[0], seed[1], seed[2]);
            let fm = self.fmri.as_mut().unwrap();
            fm.maps.retain(|mp| !mp.0.starts_with("seed ("));
            fm.maps.push((name.clone(), vol));
            return Ok(json!({"ms": crate::clock::now_ms() - t0, "map": name, "n_seed": sidx.len(), "confounds": cn}));
        }
        // atlas regions in EPI space
        let mt = f.epi_t1.ok_or("register the EPI to the T1 first (atlas regions live in T1 space)")?;
        let cv = self.atlas_vols.get(req.atlas).and_then(|v| v.as_ref()).ok_or("this atlas has no volume map: choose a volumetric (MNI) atlas or the brainchop parcellation")?;
        let at = self.atlases.get(req.atlas).ok_or("no such atlas")?;
        let cf = self.conformed.as_ref().ok_or("no T1")?;
        let d = crate::mri::D;
        let lab = fmri::labels_to_epi(&cv.full(), [d, d, d], &cf.affine, f.dims, &f.affine, &mt);
        let nl = at.labels.len();
        let mut members: Vec<Vec<usize>> = vec![vec![]; nl];
        for v in 0..nv {
            let l = lab[v] as usize;
            if l > 0 && l <= nl && f.mask[v] {
                members[l - 1].push(v);
            }
        }
        let keep: Vec<usize> = (0..nl).filter(|&l| members[l].len() >= 3).collect();
        if keep.len() < 2 {
            return Err("fewer than 2 atlas regions fall inside the EPI brain mask".into());
        }
        let n = keep.len();
        let mut x = vec![0.0; nt * n];
        for t in 0..nt {
            for (j, &l) in keep.iter().enumerate() {
                x[t * n + j] = members[l].iter().map(|&v| f.data[v + nv * t] as f64).sum::<f64>() / members[l].len() as f64;
            }
        }
        fmri::clean(&mut x, nt, n, Some((&conf, m)), &opts)?;
        let kind = if req.kind == "partial correlation" { "partial correlation" } else { "correlation" };
        let mat = fmri::connectivity(&x, nt, n, kind);
        let names: Vec<String> = keep.iter().map(|&l| at.labels[l].clone()).collect();
        let sizes: Vec<usize> = keep.iter().map(|&l| members[l].len()).collect();
        let colors: Vec<[u8; 3]> = keep.iter().map(|&l| at.colors[l]).collect();
        let fm = self.fmri.as_mut().unwrap();
        fm.conn = Some((names.clone(), mat.clone()));
        Ok(json!({"ms": crate::clock::now_ms() - t0, "labels": names, "matrix": mat, "kind": kind, "sizes": sizes, "colors": colors, "atlas": req.atlas,
            "atlas_indices": keep, "confounds": cn, "series": (0..n).map(|j| (0..nt).map(|t| x[t * n + j] as f32).collect::<Vec<f32>>()).collect::<Vec<_>>()}))
    }
}

fn mean_frames(data: &[f32], nv: usize, nt: usize) -> Vec<f32> {
    (0..nv).into_par_iter().map(|v| ((0..nt).map(|t| data[v + nv * t] as f64).sum::<f64>() / nt as f64) as f32).collect()
}
