//! Multimodal MEG + fMRI.
//!
//! 1. fMRI-informed source priors: an fMRI statistical map (z) is sampled at every source
//!    point and turned into a source-variance weight (1 where the map passes the threshold,
//!    `off` elsewhere), the fMRI-weighted minimum norm of Liu, Belliveau & Dale (1998) as in
//!    MNE-C `mne_inverse_operator --fmri --fmrithresh --fmrioff`. The weights multiply the
//!    depth-weighted source covariance (inverse.rs `InverseParams::weights`).
//! 2. MEG / fMRI network comparison: the MEG source connectivity matrix and the fMRI
//!    region connectivity matrix are matched by region name, and their edges are compared
//!    (Pearson, Spearman, Mantel permutation test, per-region similarity).

use crate::anatomy;
use crate::fmri::{apply4, mat4_inv, mat4_mul};
use crate::hmm::Rng;
use crate::session::{InverseRequest, Res, Session};
use serde::Deserialize;
use serde_json::{json, Value};

#[derive(Clone, Default)]
pub struct FmriPrior {
    /// per-source variance weight (all sources of the source space, surface first)
    pub weights: Vec<f64>,
    /// fMRI value sampled at each source (NaN outside the EPI field of view)
    pub z: Vec<f32>,
    pub map: String,
    pub thr: f64,
    pub off: f64,
}

#[derive(Deserialize, Clone)]
#[serde(default)]
pub struct PriorRequest {
    /// fMRI map name (a GLM contrast or seed map); empty = first map
    pub map: String,
    pub thr: f64,
    pub off: f64,
    /// neighbourhood radius (mm) searched around each source for the map value
    pub radius_mm: f64,
    /// threshold |z| (activations and deactivations) instead of positive z
    pub two_sided: bool,
    /// atlas for the per-region summary
    pub atlas: usize,
    /// use the prior in every minimum-norm inverse from now on
    pub apply: bool,
}
impl Default for PriorRequest {
    fn default() -> Self {
        PriorRequest { map: String::new(), thr: 3.1, off: 0.1, radius_mm: 5.0, two_sided: false, atlas: 0, apply: true }
    }
}

#[derive(Deserialize, Clone)]
#[serde(default)]
pub struct CompareRequest {
    pub method: String,
    pub snr: f64,
    pub condition: usize,
    pub atlas: usize,
    pub mixed: bool,
}
impl Default for CompareRequest {
    fn default() -> Self {
        CompareRequest { method: "dSPM".into(), snr: 3.0, condition: 0, atlas: 0, mixed: false }
    }
}

#[derive(Deserialize, Clone)]
#[serde(default)]
pub struct NetRequest {
    pub n_perm: usize,
    pub seed: u64,
}
impl Default for NetRequest {
    fn default() -> Self {
        NetRequest { n_perm: 5000, seed: 1 }
    }
}

/// Pearson correlation.
pub fn pearson(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len() as f64;
    if a.len() < 2 {
        return f64::NAN;
    }
    let ma = a.iter().sum::<f64>() / n;
    let mb = b.iter().sum::<f64>() / n;
    let (mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        sab += (x - ma) * (y - mb);
        saa += (x - ma) * (x - ma);
        sbb += (y - mb) * (y - mb);
    }
    sab / (saa * sbb).sqrt()
}

/// Average ranks (ties share the mean rank), as scipy.stats.rankdata.
pub fn rankdata(a: &[f64]) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..a.len()).collect();
    idx.sort_by(|&i, &j| a[i].partial_cmp(&a[j]).unwrap_or(std::cmp::Ordering::Equal));
    let mut r = vec![0.0; a.len()];
    let mut i = 0;
    while i < idx.len() {
        let mut j = i;
        while j + 1 < idx.len() && a[idx[j + 1]] == a[idx[i]] {
            j += 1;
        }
        let avg = (i + j) as f64 / 2.0 + 1.0;
        for k in i..=j {
            r[idx[k]] = avg;
        }
        i = j + 1;
    }
    r
}

pub fn spearman(a: &[f64], b: &[f64]) -> f64 {
    pearson(&rankdata(a), &rankdata(b))
}

/// Mantel test between two symmetric n x n matrices (row-major): Pearson r of the upper
/// triangles, and a one-sided permutation p-value (rows and columns of `b` permuted together),
/// p = (1 + #{r_perm >= r}) / (1 + n_perm). Returns (r, p, null distribution).
pub fn mantel(a: &[f64], b: &[f64], n: usize, n_perm: usize, seed: u64) -> (f64, f64, Vec<f64>) {
    let tri = |m: &[f64], perm: &[usize]| -> Vec<f64> {
        let mut v = Vec::with_capacity(n * (n - 1) / 2);
        for i in 0..n {
            for j in i + 1..n {
                v.push(m[perm[i] * n + perm[j]]);
            }
        }
        v
    };
    let id: Vec<usize> = (0..n).collect();
    let ta = tri(a, &id);
    let r = pearson(&ta, &tri(b, &id));
    let mut rng = Rng::new(seed);
    let mut perm = id.clone();
    let mut null = Vec::with_capacity(n_perm);
    let mut ge = 0usize;
    for _ in 0..n_perm {
        for i in (1..n).rev() {
            let j = (rng.uniform() * (i + 1) as f64) as usize;
            perm.swap(i, j.min(i));
        }
        let rp = pearson(&ta, &tri(b, &perm));
        if rp >= r - 1e-12 {
            ge += 1;
        }
        null.push(rp);
    }
    (r, (1 + ge) as f64 / (1 + n_perm) as f64, null)
}

/// Normalize a region name for matching across atlases ("ctx-lh-precuneus" == "precuneus-lh").
fn norm_name(s: &str) -> String {
    s.to_ascii_lowercase().replace(['_', ' ', '.'], "-")
}

impl Session {
    /// Sample an fMRI map at the source points and build the source-variance prior.
    pub fn mm_prior(&mut self, req: &PriorRequest) -> Res<Value> {
        let t0 = crate::clock::now_ms();
        let f = self.fmri.as_ref().ok_or("load an fMRI series and fit a GLM (step 11) first")?;
        let m = f.epi_t1.ok_or("register the fMRI to the T1 first (step 11, Register to T1)")?;
        let (mname, map) = if req.map.is_empty() { f.maps.first() } else { f.maps.iter().find(|x| x.0 == req.map) }
            .ok_or("no fMRI map: fit a GLM or a seed map in step 11")?
            .clone();
        let an = self.anat.as_ref().ok_or("build the anatomy (step 4) first")?;
        let cf = self.conformed.as_ref().ok_or("no T1")?;
        // source (tkr mm) -> conformed voxel -> T1 scanner -> EPI scanner -> EPI voxel
        let t1_to_epi_vox = mat4_mul(&mat4_inv(&f.affine), &mat4_inv(&m));
        let to_epi = mat4_mul(&t1_to_epi_vox, &cf.affine);
        let [nx, ny, nz] = f.dims;
        let rad = req.radius_mm.max(0.0);
        let ri = [(rad / f.vox[0]).ceil() as i64, (rad / f.vox[1]).ceil() as i64, (rad / f.vox[2]).ceil() as i64];
        let ns = an.src.rr.len();
        let mut z = vec![f32::NAN; ns];
        for s in 0..ns {
            let r = an.src.rr[s];
            let v = crate::mri::tkr2vox([r[0] * 1e3, r[1] * 1e3, r[2] * 1e3]);
            let e = apply4(&to_epi, v);
            let c = [e[0].round() as i64, e[1].round() as i64, e[2].round() as i64];
            let mut best: Option<f32> = None;
            for dk in -ri[2]..=ri[2] {
                for dj in -ri[1]..=ri[1] {
                    for di in -ri[0]..=ri[0] {
                        let (i, j, k) = (c[0] + di, c[1] + dj, c[2] + dk);
                        if i < 0 || j < 0 || k < 0 || i >= nx as i64 || j >= ny as i64 || k >= nz as i64 {
                            continue;
                        }
                        let d2 = ((i as f64 - e[0]) * f.vox[0]).powi(2) + ((j as f64 - e[1]) * f.vox[1]).powi(2) + ((k as f64 - e[2]) * f.vox[2]).powi(2);
                        if d2 > rad * rad + 1e-9 && !(di == 0 && dj == 0 && dk == 0) {
                            continue;
                        }
                        let idx = i as usize + nx * (j as usize + ny * k as usize);
                        if !f.mask[idx] {
                            continue;
                        }
                        let val = map[idx];
                        best = Some(match best {
                            None => val,
                            Some(b) => {
                                if req.two_sided {
                                    if val.abs() > b.abs() { val } else { b }
                                } else if val > b {
                                    val
                                } else {
                                    b
                                }
                            }
                        });
                    }
                }
            }
            if let Some(b) = best {
                z[s] = b;
            }
        }
        let active = |v: f32| if req.two_sided { (v.abs() as f64) >= req.thr } else { v as f64 >= req.thr };
        let off = req.off.clamp(1e-6, 1.0);
        let weights: Vec<f64> = z.iter().map(|&v| if !v.is_nan() && active(v) { 1.0 } else { off }).collect();
        let n_active = weights.iter().filter(|&&w| w == 1.0).count();
        let n_fov = z.iter().filter(|v| !v.is_nan()).count();
        // per-region summary on the chosen atlas: fraction of active sources, max sampled z
        let regions = self.atlases.get(req.atlas).map(|a| {
            let nl = a.labels.len();
            let mut cnt = vec![0usize; nl];
            let mut act = vec![0usize; nl];
            let mut zmax = vec![f32::NAN; nl];
            for (s, &p) in a.src_parcel.iter().enumerate().take(ns) {
                if p == anatomy::NONE {
                    continue;
                }
                let p = p as usize;
                cnt[p] += 1;
                if weights[s] == 1.0 {
                    act[p] += 1;
                }
                if !z[s].is_nan() && (zmax[p].is_nan() || z[s] > zmax[p]) {
                    zmax[p] = z[s];
                }
            }
            let frac: Vec<f64> = (0..nl).map(|l| if cnt[l] > 0 { act[l] as f64 / cnt[l] as f64 } else { 0.0 }).collect();
            json!({"atlas": req.atlas, "fraction_active": frac, "max_z": zmax.iter().map(|v| if v.is_nan() { 0.0 } else { *v }).collect::<Vec<f32>>(), "n_sources": cnt})
        });
        self.fmri_prior = Some(FmriPrior { weights, z: z.clone(), map: mname.clone(), thr: req.thr, off, });
        self.prior_on = req.apply;
        Ok(json!({"ms": crate::clock::now_ms() - t0, "map": mname, "n_src": ns, "n_surf": an.src.n_surf, "n_active": n_active, "n_in_fov": n_fov,
            "thr": req.thr, "off": off, "two_sided": req.two_sided, "radius_mm": rad, "applied": req.apply,
            "z": z.iter().map(|v| if v.is_nan() { 0.0 } else { *v }).collect::<Vec<f32>>(), "regions": regions}))
    }

    /// Turn the fMRI prior on or off for later minimum-norm inverses.
    pub fn mm_prior_apply(&mut self, on: bool) -> Res<Value> {
        if on && self.fmri_prior.is_none() {
            return Err("make the fMRI prior first".into());
        }
        self.prior_on = on;
        Ok(json!({"applied": on}))
    }

    /// Run the same minimum-norm inverse without and with the fMRI prior and compare them.
    pub fn mm_compare(&mut self, req: &CompareRequest) -> Res<Value> {
        let t0 = crate::clock::now_ms();
        let prior = self.fmri_prior.clone().ok_or("make the fMRI prior first")?;
        if req.method.eq_ignore_ascii_case("lcmv") || req.method.eq_ignore_ascii_case("dics") {
            return Err("the fMRI prior applies to the minimum-norm family (MNE, dSPM, sLORETA, eLORETA)".into());
        }
        let keep = self.prior_on;
        let ireq = InverseRequest { method: req.method.clone(), snr: req.snr, condition: req.condition, mixed: req.mixed, ..Default::default() };
        // run in the order that leaves the session estimate matching the user's choice
        let order = if keep { [false, true] } else { [true, false] };
        let mut stcs: [Option<crate::session::Stc>; 2] = [None, None];
        for &on in &order {
            self.prior_on = on;
            let r = self.inverse(&ireq);
            if let Err(e) = r {
                self.prior_on = keep;
                return Err(e);
            }
            stcs[on as usize] = self.stc.clone();
        }
        self.prior_on = keep;
        let s0 = stcs[0].take().unwrap();
        let s1 = stcs[1].take().unwrap();
        let (ns, nt) = (s0.n_src, s0.nt);
        let w = &prior.weights;
        // time of maximum mean source amplitude (unweighted estimate)
        let mean_t = |s: &crate::session::Stc| -> Vec<f64> { (0..nt).map(|t| (0..ns).map(|i| s.data[i * nt + t].abs() as f64).sum::<f64>() / ns as f64).collect() };
        let g0 = mean_t(&s0);
        let g1 = mean_t(&s1);
        let tpk = (0..nt).fold(0, |b, t| if g0[t] > g0[b] { t } else { b });
        let col = |s: &crate::session::Stc| -> Vec<f64> { (0..ns).map(|i| s.data[i * nt + tpk].abs() as f64).collect() };
        let m0 = col(&s0);
        let m1 = col(&s1);
        let zs: Vec<f64> = prior.z.iter().take(ns).map(|&v| if v.is_nan() { 0.0 } else { v as f64 }).collect();
        let frac_in = |m: &[f64]| -> f64 {
            let tot: f64 = m.iter().map(|v| v * v).sum();
            let inn: f64 = m.iter().zip(w).filter(|(_, &wi)| wi == 1.0).map(|(v, _)| v * v).sum();
            if tot > 0.0 { inn / tot } else { 0.0 }
        };
        let argmax = |m: &[f64]| (0..m.len()).fold(0, |b, i| if m[i] > m[b] { i } else { b });
        let an = self.anat.as_ref().unwrap();
        let pos = |i: usize| [an.src.rr[i][0] * 1e3, an.src.rr[i][1] * 1e3, an.src.rr[i][2] * 1e3];
        let (p0, p1) = (argmax(&m0), argmax(&m1));
        let peak_shift = { let (a, b) = (pos(p0), pos(p1)); ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt() };
        // per-region values at the peak time and region time courses
        let a = self.atlases.get(req.atlas).ok_or("no atlas")?;
        let nl = a.labels.len();
        let mut cnt = vec![0f64; nl];
        let mut r0 = vec![0f64; nl];
        let mut r1 = vec![0f64; nl];
        let mut act = vec![0f64; nl];
        for (i, &p) in a.src_parcel.iter().enumerate().take(ns) {
            if p == anatomy::NONE {
                continue;
            }
            let p = p as usize;
            cnt[p] += 1.0;
            r0[p] += m0[i];
            r1[p] += m1[i];
            if w[i] == 1.0 {
                act[p] += 1.0;
            }
        }
        for l in 0..nl {
            let c = cnt[l].max(1.0);
            r0[l] /= c;
            r1[l] /= c;
            act[l] /= c;
        }
        // time courses: mean over the fMRI-active sources, and over the rest
        let tc = |s: &crate::session::Stc, inside: bool| -> Vec<f32> {
            let idx: Vec<usize> = (0..ns).filter(|&i| (w[i] == 1.0) == inside).collect();
            (0..nt).map(|t| (idx.iter().map(|&i| s.data[i * nt + t].abs() as f64).sum::<f64>() / idx.len().max(1) as f64) as f32).collect()
        };
        let peak_label: Vec<String> = [p0, p1].iter().map(|&p| if a.src_parcel[p] != anatomy::NONE { a.labels[a.src_parcel[p] as usize].clone() } else { String::new() }).collect();
        Ok(json!({"ms": crate::clock::now_ms() - t0, "method": req.method, "condition": s0.cond, "n_src": ns, "nt": nt, "tmin": s0.tmin, "tstep": s0.tstep,
            "peak_t": s0.tmin + tpk as f64 * s0.tstep, "map": prior.map, "thr": prior.thr, "off": prior.off,
            "n_active": w.iter().take(ns).filter(|&&x| x == 1.0).count(),
            "mean": [g0.iter().map(|&v| v as f32).collect::<Vec<_>>(), g1.iter().map(|&v| v as f32).collect::<Vec<_>>()],
            "active_tc": [tc(&s0, true), tc(&s1, true)], "rest_tc": [tc(&s0, false), tc(&s1, false)],
            "fraction_in_active": [frac_in(&m0), frac_in(&m1)],
            "corr_with_fmri": [pearson(&m0, &zs), pearson(&m1, &zs)], "corr_between": pearson(&m0, &m1),
            "peak_src": [p0, p1], "peak_mm": [pos(p0), pos(p1)], "peak_shift_mm": peak_shift,
            "peak_label": peak_label,
            "regions": {"atlas": req.atlas, "plain": r0, "weighted": r1, "fraction_active": act}}))
    }

    /// Compare the MEG source connectivity (last Connectivity run) with the fMRI region
    /// connectivity (last resting-state run in step 11), on the regions both contain.
    pub fn mm_networks(&self, req: &NetRequest) -> Res<Value> {
        let t0 = crate::clock::now_ms();
        let (mc, ai) = self.last_conn.as_ref().ok_or("compute MEG connectivity on an atlas first (Connectivity step)")?;
        let at = self.atlases.get(*ai).ok_or("no atlas")?;
        let (fnames, fmat) = self.fmri.as_ref().and_then(|f| f.conn.as_ref()).ok_or("compute fMRI region connectivity first (step 11, Regions)")?;
        let nf = fnames.len();
        let fidx: std::collections::HashMap<String, usize> = fnames.iter().enumerate().map(|(i, s)| (norm_name(s), i)).collect();
        let mut pairs: Vec<(usize, usize)> = vec![]; // (meg index, fmri index)
        for (i, l) in at.labels.iter().enumerate() {
            if let Some(&j) = fidx.get(&norm_name(l)) {
                pairs.push((i, j));
            }
        }
        let n = pairs.len();
        if n < 4 {
            return Err(format!("only {n} regions are shared by the MEG ({}) and fMRI connectivity: run both on the same atlas", at.name));
        }
        let nm = mc.n;
        let mut a = vec![0.0; n * n];
        let mut b = vec![0.0; n * n];
        for (x, &(mi, fi)) in pairs.iter().enumerate() {
            for (y, &(mj, fj)) in pairs.iter().enumerate() {
                if x == y {
                    continue;
                }
                // symmetrize a directed MEG measure
                a[x * n + y] = 0.5 * (mc.data[mi * nm + mj] + mc.data[mj * nm + mi]);
                b[x * n + y] = fmat[fi * nf + fj];
            }
        }
        let mut ea = vec![];
        let mut eb = vec![];
        for i in 0..n {
            for j in i + 1..n {
                ea.push(a[i * n + j]);
                eb.push(b[i * n + j]);
            }
        }
        let rho = spearman(&ea, &eb);
        let (r, p, null) = mantel(&a, &b, n, req.n_perm, req.seed);
        // per-region similarity: correlation of each region's connectivity profile
        let region_r: Vec<f64> = (0..n)
            .map(|i| {
                let (x, y): (Vec<f64>, Vec<f64>) = (0..n).filter(|&j| j != i).map(|j| (a[i * n + j], b[i * n + j])).unzip();
                pearson(&x, &y)
            })
            .collect();
        // histogram of the null distribution
        let nb = 40;
        let (lo, hi) = null.iter().chain(std::iter::once(&r)).fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), &v| (l.min(v), h.max(v)));
        let width = ((hi - lo) / nb as f64).max(1e-12);
        let mut hist = vec![0usize; nb];
        for &v in &null {
            hist[(((v - lo) / width) as usize).min(nb - 1)] += 1;
        }
        let labels: Vec<String> = pairs.iter().map(|&(mi, _)| at.labels[mi].clone()).collect();
        let colors: Vec<[u8; 3]> = pairs.iter().map(|&(mi, _)| at.colors[mi]).collect();
        let atlas_idx: Vec<usize> = pairs.iter().map(|&(mi, _)| mi).collect();
        Ok(json!({"ms": crate::clock::now_ms() - t0, "n": n, "labels": labels, "colors": colors, "atlas": ai, "atlas_indices": atlas_idx, "atlas_name": at.name,
            "meg": a, "fmri": b, "directed": mc.directed, "pearson": r, "spearman": rho, "mantel_p": p, "n_perm": req.n_perm, "n_edges": ea.len(),
            "region_r": region_r, "null_hist": {"lo": lo, "width": width, "counts": hist}}))
    }
}
