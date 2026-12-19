//! DBS registration QC, manual refinement, engine comparison cache, union VTA and state export
//! (see dbs/qc.rs for the measures).

use crate::clock::now_ms;
use crate::dbs::api::Transform;
use crate::dbs::leads::{LeadFit, LeadModel};
use crate::dbs::qc::{self, Grid};
use crate::dbs::volume::{mat4_invert, transform_pt, Volume, WarpField};
use crate::session::{Res, Session};
use crate::session_dbs::{Lead, Refine};
use serde_json::{json, Value};

fn inside_fov(v: &Volume, p: [f64; 3]) -> bool {
    let f = transform_pt(&v.inv_affine, p[0], p[1], p[2]);
    (0..3).all(|k| f[k] >= 0.0 && f[k] <= (v.shape[k] - 1) as f64)
}

fn det3(m: &[f64; 16]) -> f64 {
    m[0] * (m[5] * m[10] - m[6] * m[9]) - m[1] * (m[4] * m[10] - m[6] * m[8]) + m[2] * (m[4] * m[9] - m[5] * m[8])
}

fn label_at(lab: &[u8], inv: &[f64; 16], dims: [usize; 3], p: [f64; 3]) -> u8 {
    let f = transform_pt(inv, p[0], p[1], p[2]);
    let i = f.map(|x| x.round());
    if i.iter().enumerate().any(|(k, &x)| x < 0.0 || x >= dims[k] as f64) {
        return 0;
    }
    lab[i[0] as usize + dims[0] * (i[1] as usize + dims[1] * i[2] as usize)]
}

/// pass / check / fail from (value, good-if-at-most, acceptable-if-at-most) triples.
fn grade(items: &[(f64, f64, f64)]) -> &'static str {
    let mut worst = 0;
    for &(v, good, ok) in items {
        if !v.is_finite() {
            continue;
        }
        worst = worst.max(if v <= good { 0 } else if v <= ok { 1 } else { 2 });
    }
    ["pass", "check", "fail"][worst]
}

fn transform_json(t: &Transform) -> Value {
    json!({
        "matrix": t.matrix.to_vec(), "metric_before": t.metric_before, "metric_after": t.metric_after,
        "max_disp_mm": t.max_disp_mm, "mean_disp_mm": t.mean_disp_mm,
        "warp": t.warp.as_ref().map(|w| json!({"n": w.n, "center": w.center, "spacing": w.spacing, "dx": w.dx, "dy": w.dy, "dz": w.dz})),
    })
}

fn transform_from(v: &Value) -> Res<Transform> {
    let m: Vec<f64> = serde_json::from_value(v["matrix"].clone()).map_err(|e| e.to_string())?;
    if m.len() != 16 {
        return Err("bad transform matrix".into());
    }
    let mut matrix = [0.0; 16];
    matrix.copy_from_slice(&m);
    let warp = if v["warp"].is_object() {
        let w = &v["warp"];
        let f = |k: &str| -> Res<Vec<f32>> { serde_json::from_value(w[k].clone()).map_err(|e| e.to_string()) };
        let n = w["n"].as_u64().ok_or("warp n")? as usize;
        let (dx, dy, dz) = (f("dx")?, f("dy")?, f("dz")?);
        if dx.len() != n * n * n || dy.len() != dx.len() || dz.len() != dx.len() {
            return Err("bad warp field".into());
        }
        let c: Vec<f64> = serde_json::from_value(w["center"].clone()).map_err(|e| e.to_string())?;
        Some(WarpField { dx, dy, dz, n, center: [c[0], c[1], c[2]], spacing: w["spacing"].as_f64().unwrap_or(2.0) })
    } else {
        None
    };
    let g = |k: &str| v[k].as_f64().unwrap_or(0.0);
    Ok(Transform { matrix, warp, metric_before: g("metric_before"), metric_after: g("metric_after"), max_disp_mm: g("max_disp_mm"), mean_disp_mm: g("mean_disp_mm") })
}

impl Session {
    /// 1 mm MNI152NLin2009cAsym brain (QC reference).
    pub fn dbs_install_qc_template(&mut self, buf: &[u8]) -> Res<Value> {
        let v = crate::dbs::api::from_nifti(&crate::nifti::read_volume(buf)?);
        let out = json!({"shape": v.shape});
        self.dbs.qc_template = Some(v);
        Ok(out)
    }

    /// FreeSurfer aseg of MNI152NLin2009cAsym (TemplateFlow), for the Dice check of the normalisation.
    pub fn dbs_install_qc_aseg(&mut self, buf: &[u8]) -> Res<Value> {
        let v = crate::nifti::read_volume(buf)?;
        let out = json!({"dims": v.dims});
        self.dbs.qc_aseg = Some(v);
        Ok(out)
    }

    /// Manual local refinement of the normalisation (sigma <= 0 removes it). Moves patient anatomy by d (mm)
    /// around c (MNI) with a Gaussian falloff; contacts and QC follow.
    pub fn dbs_set_refine(&mut self, c: [f64; 3], d: [f64; 3], sigma: f64) -> Res<Value> {
        self.dbs.refine = if sigma > 0.0 && d.iter().any(|x| x.abs() > 1e-6) { Some(Refine { c, d, sigma }) } else { None };
        Ok(json!({"refine": self.dbs.refine}))
    }

    /// Switch to a transform computed earlier (engine comparison). domain: norm | coreg.
    pub fn dbs_use_cached(&mut self, domain: &str, method: &str) -> Res<Value> {
        match domain {
            "norm" => {
                let t = self.dbs.norm_cache.get(method).ok_or_else(|| format!("{method} has not been run"))?.clone();
                self.dbs.norm = Some(t);
                self.dbs.norm_method = method.into();
            }
            _ => {
                let t = self.dbs.coreg_cache.get(method).ok_or_else(|| format!("{method} has not been run"))?.clone();
                self.dbs.coreg = Some(t);
                self.dbs.coreg_method = method.into();
                // detected leads live in pre-op space: keep them, only their post-op positions change
            }
        }
        self.dbs.qc_vols.clear();
        Ok(json!({"norm": self.dbs.norm_method, "coreg": self.dbs.coreg_method}))
    }

    /// Registration QC. domain: "norm" (pre-op MRI, or post-op image with src = "ct", in MNI against the
    /// template) or "coreg" (post-op image against the pre-op MRI in pre-op space). fine: 1 mm grid and keep
    /// the u8 volumes for display (dbs_qc_volume); otherwise a 2 mm grid and metrics only.
    pub fn dbs_qc(&mut self, domain: &str, src: &str, fine: bool) -> Res<Value> {
        let t0 = now_ms();
        let sp = if fine { 1.0 } else { 2.0 };
        let st = &self.dbs;
        let mut vols: Vec<(&str, Vec<u8>)> = Vec::new();
        let out = if domain == "norm" {
            let norm = st.norm.as_ref().ok_or("run normalisation first")?;
            let tpl = st.qc_template.as_ref().or(st.template.as_ref()).ok_or("MNI template not installed")?;
            let through_coreg = src == "ct";
            let mv = if through_coreg { st.postop.as_ref().ok_or("no post-op image")? } else { st.preop_brain.as_ref().or(st.preop.as_ref()).ok_or("no pre-op MRI")? };
            let coreg = if through_coreg { Some(st.coreg.as_ref().ok_or("run co-registration first")?) } else { None };
            let g = Grid::from_bounds([-90.0, -126.0, -72.0], [90.0, 90.0, 108.0], sp, 400);
            let r = qc::resample(&g, |p| tpl.sample_world(p[0], p[1], p[2]));
            let to_mov = |p: [f64; 3]| { let q = st.mni_to_pre(p).unwrap(); match coreg { Some(c) => c.map_point(q), None => q } };
            let m = qc::resample(&g, |p| { let q = to_mov(p); if inside_fov(mv, q) { mv.sample_world(q[0], q[1], q[2]) } else { 0.0 } });
            let rhi = qc::quantile(&r, None, 0.999);
            let brain: Vec<bool> = r.iter().map(|&x| x > 0.05 * rhi).collect();
            let (mlo, mhi) = if through_coreg && st.postop_is_ct { (-50.0f32, 1250.0f32) } else { (qc::quantile(&m, Some(&brain), 0.02), qc::quantile(&m, Some(&brain), 0.98)) };
            let mov_thr = if through_coreg { f32::INFINITY } else { mlo + 0.05 * (mhi - mlo) };
            let emask: Vec<bool> = (0..r.len()).map(|i| brain[i] || m[i] > mov_thr).collect();
            let nmi = qc::nmi(&r, &m, &brain, 64);
            let ncc = qc::ncc(&r, &m, &brain);
            // subcortical box (the DBS targets)
            let sub: Vec<bool> = (0..r.len()).map(|i| {
                let [nx, ny, _] = g.shape;
                let p = g.world(i % nx, (i / nx) % ny, i / (nx * ny));
                brain[i] && p[0].abs() <= 32.0 && (-45.0..=25.0).contains(&p[1]) && (-30.0..=22.0).contains(&p[2])
            }).collect();
            let ncc_sub = qc::ncc(&r, &m, &sub);
            let nmi_sub = qc::nmi(&r, &m, &sub, 48);
            let shift = qc::residual_shift(&r, &m, &g, &brain, if fine { 4 } else { 2 });
            let shift_sub = qc::residual_shift(&r, &m, &g, &sub, if fine { 4 } else { 2 });
            let er = qc::edges(&r, g.shape, &emask, 0.85);
            let em = qc::edges(&m, g.shape, &emask, 0.85);
            let edge = qc::edge_agreement(&er, &em, g.shape, g.sp);
            let brain_dice = if !through_coreg && st.preop_brain.is_some() {
                let mb: Vec<bool> = m.iter().map(|&x| x > 0.0).collect();
                let (mut a, mut b, mut i2) = (0usize, 0usize, 0usize);
                for i in 0..r.len() { a += brain[i] as usize; b += mb[i] as usize; i2 += (brain[i] && mb[i]) as usize; }
                Some(2.0 * i2 as f64 / (a + b).max(1) as f64)
            } else { None };
            let det_aff = det3(&norm.matrix);
            let jac = qc::jacobian(|p| st.mni_to_pre(p).unwrap(), &g, &brain, if fine { 2 } else { 1 }, 1.0, det_aff);
            let disp: Vec<f32> = qc::resample(&g, |p| {
                let q = st.mni_to_pre(p).unwrap();
                let a = transform_pt(&norm.matrix, p[0], p[1], p[2]);
                ((q[0] - a[0]).powi(2) + (q[1] - a[1]).powi(2) + (q[2] - a[2]).powi(2)).sqrt() as f32
            });
            let dmax = disp.iter().cloned().fold(0f32, f32::max).max(1e-3);
            let dmean = disp.iter().zip(&brain).filter(|(_, &b)| b).map(|(&d, _)| d as f64).sum::<f64>() / brain.iter().filter(|&&b| b).count().max(1) as f64;
            // Dice of the patient's segmentation (warped to MNI) with the template's aseg
            let (mut dice_rows, mut have_lab) = (Vec::new(), false);
            if let (Some(asg), Some((lab, aff, dims))) = (st.qc_aseg.as_ref(), st.preop_aseg.as_ref()) {
                let ainv = mat4_invert(&{ let mut a = [0.0; 16]; for i in 0..4 { for j in 0..4 { a[i * 4 + j] = asg.affine[i][j]; } } a });
                let al: Vec<u8> = asg.data.iter().map(|&x| x.round().clamp(0.0, 255.0) as u8).collect();
                let rl: Vec<u8> = qc::resample(&g, |p| label_at(&al, &ainv, asg.dims, p) as f32).iter().map(|&x| x as u8).collect();
                let linv = mat4_invert(aff);
                let ml: Vec<u8> = qc::resample(&g, |p| label_at(lab, &linv, *dims, st.mni_to_pre(p).unwrap()) as f32).iter().map(|&x| x as u8).collect();
                dice_rows = qc::dice(&rl, &ml, &g);
                have_lab = true;
                if fine {
                    vols.push(("ref_lab", rl));
                    vols.push(("mov_lab", ml));
                }
            }
            let dice_mean = if dice_rows.is_empty() { f64::NAN } else { dice_rows.iter().map(|d| d.dice).sum::<f64>() / dice_rows.len() as f64 };
            let dice_rows_json: Vec<Value> = dice_rows.iter().map(|d| json!(d)).collect();
            // edges compare a template with a different brain, so they are shown but not graded
            let status = grade(&[(shift_sub.magnitude_mm, 1.5, 3.0), (jac.folding_pct, 0.05, 0.5), (1.0 - ncc_sub, 0.15, 0.25),
                (1.0 - if dice_mean.is_finite() { dice_mean } else { 1.0 }, 0.30, 0.40)]);
            if fine {
                vols.push(("ref", qc::to_u8(&r, 0.0, rhi)));
                vols.push(("mov", qc::to_u8(&m, mlo, mhi)));
                vols.push(("warp", qc::to_u8(&disp, 0.0, dmax)));
            }
            json!({
                "domain": "norm", "src": if through_coreg { "ct" } else { "mri" }, "method": st.norm_method, "refined": st.refine.is_some(),
                "grid": {"shape": g.shape, "origin": g.origin, "sp": g.sp}, "space": "MNI152NLin2009cAsym",
                "ref_name": "MNI152 template", "mov_name": if through_coreg { if st.postop_is_ct { "post-op CT" } else { "post-op MRI" } } else { "pre-op T1" },
                "nmi": nmi, "ncc": ncc, "nmi_subcortex": nmi_sub, "ncc_subcortex": ncc_sub,
                "residual": shift, "residual_subcortex": shift_sub, "edges": edge, "brain_dice": brain_dice,
                "jacobian": jac, "warp_max_mm": dmax, "warp_mean_mm": dmean,
                "dice": dice_rows_json, "dice_mean": if dice_mean.is_finite() { json!(dice_mean) } else { Value::Null }, "has_labels": have_lab,
                "pipeline_metric_before": norm.metric_before, "pipeline_metric_after": norm.metric_after,
                "status": status, "ms": now_ms() - t0,
            })
        } else {
            let coreg = st.coreg.as_ref().ok_or("run co-registration first")?;
            let pre = st.preop.as_ref().ok_or("no pre-op MRI")?;
            let post = st.postop.as_ref().ok_or("no post-op image")?;
            let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
            for c in 0..8 {
                let v = [0, 1, 2].map(|k| if c >> k & 1 == 1 { (pre.shape[k] - 1) as f64 } else { 0.0 });
                let w = transform_pt(&pre.affine, v[0], v[1], v[2]);
                for k in 0..3 { lo[k] = lo[k].min(w[k]); hi[k] = hi[k].max(w[k]); }
            }
            let g = Grid::from_bounds(lo, hi, sp, 260);
            let r = qc::resample(&g, |p| pre.sample_world(p[0], p[1], p[2]));
            let fov = |q: [f64; 3]| inside_fov(post, q);
            let m = qc::resample(&g, |p| { let q = coreg.map_point(p); if fov(q) { post.sample_world(q[0], q[1], q[2]) } else { f32::NAN } });
            let m0 = qc::resample(&g, |p| if fov(p) { post.sample_world(p[0], p[1], p[2]) } else { f32::NAN });
            let (rlo, rhi) = (pre.p2, pre.p98);
            let head: Vec<bool> = (0..r.len()).map(|i| r[i] > rlo + 0.1 * (rhi - rlo) && m[i].is_finite()).collect();
            let head0: Vec<bool> = (0..r.len()).map(|i| r[i] > rlo + 0.1 * (rhi - rlo) && m0[i].is_finite()).collect();
            let is_ct = st.postop_is_ct;
            let clean = |v: &[f32]| -> Vec<f32> { v.iter().map(|&x| if x.is_finite() { if is_ct { x.clamp(-200.0, 1600.0) } else { x } } else if is_ct { -1000.0 } else { 0.0 }).collect() };
            let (m, m0) = (clean(&m), clean(&m0));
            let nmi = qc::nmi(&r, &m, &head, 64);
            let nmi0 = qc::nmi(&r, &m0, &head0, 64);
            let ncc = qc::ncc(&r, &m, &head);
            let shift = qc::residual_shift(&r, &m, &g, &head, if fine { 4 } else { 2 });
            let emask: Vec<bool> = head.clone();
            let er = qc::edges(&r, g.shape, &emask, 0.85);
            let em = qc::edges(&m, g.shape, &emask, 0.85);
            let edge = qc::edge_agreement(&er, &em, g.shape, g.sp);
            let (mlo, mhi) = if is_ct { (-50.0f32, 1250.0f32) } else { (post.p2, post.p98) };
            // CT and T1 edges mark different tissue boundaries: only same-modality edges are graded
            let gain = if nmi > nmi0 { 0.0 } else { 1.0 };
            let status = grade(&[(shift.magnitude_mm, 1.0, 2.0), (gain, 0.5, 0.5), (if is_ct { f64::NAN } else { edge.mean_mm }, 1.2, 2.0)]);
            if fine {
                vols.push(("ref", qc::to_u8(&r, rlo, rhi)));
                vols.push(("mov", qc::to_u8(&m, mlo, mhi)));
            }
            // rigid parameters of the result (degrees, mm)
            let mm = &coreg.matrix;
            let rot = [mm[9].atan2(mm[10]).to_degrees(), (-mm[8]).clamp(-1.0, 1.0).asin().to_degrees(), mm[4].atan2(mm[0]).to_degrees()];
            json!({
                "domain": "coreg", "src": if is_ct { "ct" } else { "mri" }, "method": st.coreg_method,
                "grid": {"shape": g.shape, "origin": g.origin, "sp": g.sp}, "space": "pre-op",
                "ref_name": "pre-op T1", "mov_name": if is_ct { "post-op CT" } else { "post-op MRI" },
                "nmi": nmi, "nmi_header": nmi0, "ncc": ncc, "residual": shift, "edges": edge,
                "rotation_deg": rot, "translation_mm": [mm[3], mm[7], mm[11]], "nonlinear": coreg.warp.is_some(),
                "pipeline_metric_before": coreg.metric_before, "pipeline_metric_after": coreg.metric_after,
                "status": status, "ms": now_ms() - t0,
            })
        };
        if fine {
            self.dbs.qc_vols = vols.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
        }
        Ok(out)
    }

    /// A u8 volume of the last fine dbs_qc: ref | mov | warp | ref_lab | mov_lab.
    pub fn dbs_qc_volume(&self, name: &str) -> Res<Vec<u8>> {
        self.dbs.qc_vols.get(name).cloned().ok_or_else(|| format!("no QC volume {name}"))
    }

    /// Volume of tissue activated as the union of spheres per lead, and its overlap with every structure of a
    /// mesh atlas. spheres: [{"side": "left", "c": [x,y,z] (MNI), "r": mm}, ...].
    pub fn dbs_vta(&self, slug: &str, spheres: &Value) -> Res<Value> {
        let a = self.dbs.mesh_atlases.get(slug).ok_or_else(|| format!("atlas {slug} not installed"))?;
        let mut sides: Vec<String> = Vec::new();
        let arr = spheres.as_array().ok_or("spheres must be a list")?;
        for s in arr {
            let sd = s["side"].as_str().unwrap_or("").to_string();
            if !sides.contains(&sd) { sides.push(sd); }
        }
        let mut out = Vec::new();
        for sd in sides {
            let sp: Vec<([f64; 3], f64)> = arr.iter().filter(|s| s["side"].as_str() == Some(&sd)).filter_map(|s| {
                let c: Vec<f64> = serde_json::from_value(s["c"].clone()).ok()?;
                Some(([c[0], c[1], c[2]], s["r"].as_f64()?))
            }).collect();
            let (tot, per) = qc::sphere_union_overlap(&sp, a.structures.len(), &|i, p| a.structures[i].contains(p), &|i, c, r| a.structures[i].near_box(c, r));
            let mut hits: Vec<Value> = per.iter().enumerate().filter(|(_, &v)| v > 0.0).map(|(i, &v)| {
                let s = &a.structures[i];
                json!({"id": s.id, "mm3": v, "pct_structure": 100.0 * v / s.volume_mm3.max(1e-9), "pct_vta": 100.0 * v / tot.max(1e-9)})
            }).collect();
            hits.sort_by(|x, y| y["mm3"].as_f64().partial_cmp(&x["mm3"].as_f64()).unwrap());
            out.push(json!({"side": sd, "volume_mm3": tot, "hits": hits}));
        }
        Ok(json!({"atlas": slug, "sides": out}))
    }

    /// Set a lead by hand (pre-op mm) keeping a given rotation of segment A.
    pub fn dbs_set_lead_rot(&mut self, side: &str, tip: [f64; 3], entry: [f64; 3], model: &str, rotation: Option<f64>) -> Res<Value> {
        self.dbs_set_lead(side, tip, entry, model)?;
        if let Some(r) = rotation {
            self.dbs_set_rotation(side, r)?;
        }
        self.dbs_leads()
    }

    /// Transforms, refinement and leads (not the images) as JSON, for session files.
    pub fn dbs_export_state(&self) -> Res<Value> {
        let st = &self.dbs;
        Ok(json!({
            "format": "fixelmeg-dbs", "version": 1,
            "norm": st.norm.as_ref().map(transform_json), "norm_method": st.norm_method,
            "coreg": st.coreg.as_ref().map(transform_json), "coreg_method": st.coreg_method,
            "refine": st.refine, "postop_is_ct": st.postop_is_ct,
            "leads": st.leads.iter().map(|l| json!({
                "side": l.side, "model": l.model.name, "tip": l.fit.tip, "dir": l.fit.dir, "length_mm": l.fit.length_mm,
                "n_points": l.fit.n_points, "robust": l.fit.robust, "rotation_deg": l.rotation_deg,
                "orientation": l.orientation.as_ref().map(|o| { let mut o = o.clone(); if let Some(m) = o.as_object_mut() { m.remove("slice"); } o }),
            })).collect::<Vec<_>>(),
        }))
    }

    pub fn dbs_import_state(&mut self, v: &Value) -> Res<Value> {
        if v["format"] != "fixelmeg-dbs" {
            return Err("not a fixelMEG DBS state".into());
        }
        let st = &mut self.dbs;
        st.norm = if v["norm"].is_object() { Some(transform_from(&v["norm"])?) } else { None };
        st.coreg = if v["coreg"].is_object() { Some(transform_from(&v["coreg"])?) } else { None };
        st.norm_method = v["norm_method"].as_str().unwrap_or("").into();
        st.coreg_method = v["coreg_method"].as_str().unwrap_or("").into();
        st.refine = serde_json::from_value(v["refine"].clone()).ok();
        st.postop_is_ct = v["postop_is_ct"].as_bool().unwrap_or(true);
        st.leads.clear();
        for l in v["leads"].as_array().cloned().unwrap_or_default() {
            let model = LeadModel::by_name(l["model"].as_str().unwrap_or("")).ok_or("unknown lead model in state")?;
            let tip: [f64; 3] = serde_json::from_value(l["tip"].clone()).map_err(|e| e.to_string())?;
            let dir: [f64; 3] = serde_json::from_value(l["dir"].clone()).map_err(|e| e.to_string())?;
            st.leads.push(Lead {
                side: l["side"].as_str().unwrap_or("left").into(),
                fit: LeadFit { tip, dir, n_points: l["n_points"].as_u64().unwrap_or(0) as usize, robust: l["robust"].as_bool().unwrap_or(false), length_mm: l["length_mm"].as_f64().unwrap_or(30.0) },
                model, rotation_deg: l["rotation_deg"].as_f64(), orientation: if l["orientation"].is_object() { Some(l["orientation"].clone()) } else { None },
            });
        }
        st.qc_vols.clear();
        if let Some(t) = &st.norm { st.norm_cache.insert(st.norm_method.clone(), t.clone()); }
        if let Some(t) = &st.coreg { st.coreg_cache.insert(st.coreg_method.clone(), t.clone()); }
        self.dbs_leads()
    }
}

impl Session {
    /// The patient's FreeSurfer-style aseg (codes 10..60) in pre-op space, for the Dice check of the normalisation
    /// when the pre-op T1 did not come with brainchop labels.
    pub fn dbs_load_preop_aseg(&mut self, buf: &[u8]) -> Res<Value> {
        let v = crate::nifti::read_volume(buf)?;
        let mut a = [0.0; 16];
        for i in 0..4 {
            for j in 0..4 {
                a[i * 4 + j] = v.affine[i][j];
            }
        }
        let keep: Vec<u8> = qc::ASEG_DEEP.iter().map(|x| x.0).collect();
        let lab: Vec<u8> = v.data.iter().map(|&x| { let c = x.round(); if c > 0.0 && c < 256.0 && keep.contains(&(c as u8)) { c as u8 } else { 0 } }).collect();
        let n = keep.iter().filter(|&&k| lab.contains(&k)).count();
        if n == 0 {
            return Err("no deep structures (aseg codes 10-60) in this label image".into());
        }
        self.dbs.preop_aseg = Some((lab, a, v.dims));
        Ok(json!({"structures": n, "dims": v.dims}))
    }

    /// Testing aid: compose a translation (mm) into the normalisation or co-registration (x_moving = M (x + t)).
    pub fn dbs_perturb(&mut self, domain: &str, t: [f64; 3]) -> Res<()> {
        let tr = [1.0, 0.0, 0.0, t[0], 0.0, 1.0, 0.0, t[1], 0.0, 0.0, 1.0, t[2], 0.0, 0.0, 0.0, 1.0];
        let x = if domain == "norm" { self.dbs.norm.as_mut() } else { self.dbs.coreg.as_mut() }.ok_or("nothing to perturb")?;
        x.matrix = crate::dbs::volume::mat4_mul(&x.matrix, &tr);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dbs::volume::{MemoryOrder, Volume as V};

    fn blob(shift: [f64; 3]) -> V {
        let (n, sp, o) = (48, 4.0, -96.0);
        let a = [sp, 0.0, 0.0, o, 0.0, sp, 0.0, o, 0.0, 0.0, sp, o, 0.0, 0.0, 0.0, 1.0];
        let mut d = vec![0f32; n * n * n];
        for k in 0..n {
            for j in 0..n {
                for i in 0..n {
                    let (x, y, z) = (o + i as f64 * sp - shift[0], o + j as f64 * sp - shift[1], o + k as f64 * sp - shift[2]);
                    let r = (x / 60.0).powi(2) + ((y + 10.0) / 75.0).powi(2) + (z / 55.0).powi(2);
                    if r < 1.0 {
                        d[i + n * (j + n * k)] = (100.0 + 60.0 * (1.0 - r) + 20.0 * (x * 0.12).sin() * (y * 0.1).cos()) as f32;
                    }
                }
            }
        }
        V::from_raw_auto_stats([n, n, n], [sp; 3], a, d, MemoryOrder::F)
    }

    #[test]
    fn refine_state_and_qc() {
        let mut s = Session::new();
        s.dbs.template = Some(blob([0.0; 3]));
        s.dbs.preop = Some(blob([4.0, -3.0, 2.0]));
        s.dbs.postop = Some(blob([6.0, -1.0, 4.0]));
        s.dbs_normalize("ants_syn", 24).unwrap();
        s.dbs_coregister("rigid", 24, false).unwrap();
        s.dbs_set_lead("left", [-8.0, -16.0, -6.0], [-20.0, -4.0, 30.0], "Medtronic 3389").unwrap();
        s.dbs_set_rotation("left", 30.0).unwrap();
        let before: Value = s.dbs_leads().unwrap();
        // refinement moves contacts in MNI by ~d near c, and round-trips
        s.dbs_set_refine([-10.0, -15.0, -5.0], [1.5, 0.0, -1.0], 12.0).unwrap();
        let p = [-11.0, -14.0, -6.0];
        let q = s.dbs.mni_to_pre(p).unwrap();
        let b = s.dbs.pre_to_mni(q).unwrap();
        assert!((0..3).all(|k| (b[k] - p[k]).abs() < 1e-6), "{b:?}");
        let after = s.dbs_leads().unwrap();
        let m = |v: &Value| -> Vec<f64> { serde_json::from_value(v["leads"][0]["tip"]["mni"].clone()).unwrap() };
        let (m0, m1) = (m(&before), m(&after));
        assert!((m1[0] - m0[0] - 1.5).abs() < 0.3 && (m1[2] - m0[2] + 1.0).abs() < 0.3, "{m0:?} -> {m1:?}");
        // export / import restores transforms, refinement and leads
        let st = s.dbs_export_state().unwrap();
        let txt = serde_json::to_string(&st).unwrap();
        let mut s2 = Session::new();
        let l2 = s2.dbs_import_state(&serde_json::from_str(&txt).unwrap()).unwrap();
        assert_eq!(m(&l2), m1);
        assert_eq!(l2["leads"][0]["rotation_deg"], json!(30.0));
        // QC runs on both domains and the coarse grid
        let c = s.dbs_qc("coreg", "", false).unwrap();
        assert!(c["nmi"].as_f64().unwrap() > c["nmi_header"].as_f64().unwrap());
        let n = s.dbs_qc("norm", "mri", true).unwrap();
        assert!(n["jacobian"]["n"].as_u64().unwrap() > 100);
        assert_eq!(s.dbs_qc_volume("ref").unwrap().len(), n["grid"]["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).product::<usize>());
        // union VTA needs a mesh atlas: covered in dbs::qc tests
    }
}
