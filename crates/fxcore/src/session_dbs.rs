//! DBS lead localisation in the session (engine in dbs/, ported from FixeLead).
//!
//! The pre-op MRI is the session's conformed T1, skull-stripped with the brainchop labels;
//! a post-op CT or MRI is loaded separately. Normalisation maps MNI152NLin2009cAsym (the
//! template web/dbs ships, the space of the atlases) to the pre-op MRI, co-registration maps
//! the pre-op MRI to the post-op image, so MNI targets and atlas structures can be carried
//! into patient space and electrode contacts back to MNI.

use crate::clock::now_ms;
use crate::dbs::api::{self, Method, Transform};
use crate::dbs::leads::{self, LeadFit, LeadModel};
use crate::dbs::orientation::{estimate_lead_orientation_ct_rust, lead_orthonormal_basis};
use crate::dbs::volume::{mat4_invert, transform_pt, MemoryOrder, Volume};
use crate::session::{Res, Session};
use serde_json::{json, Value};

#[derive(Default)]
pub struct DbsState {
    pub template: Option<Volume>,
    /// pre-op T1 with the skull (CT co-registration relies on the skull)
    pub preop: Option<Volume>,
    /// skull-stripped pre-op T1 (normalisation to the brain template)
    pub preop_brain: Option<Volume>,
    pub postop: Option<Volume>,
    pub postop_is_ct: bool,
    /// MNI -> pre-op world mm
    pub norm: Option<Transform>,
    /// pre-op -> post-op world mm
    pub coreg: Option<Transform>,
    pub leads: Vec<Lead>,
    /// artefact voxels of the last detection (pre-op mm), for display
    pub cloud: Vec<[f32; 3]>,
    /// MNI label atlases installed for the DBS view (name -> volume)
    pub atlases: std::collections::HashMap<String, crate::nifti::Volume>,
    /// surface-mesh atlases of the DBS atlas library (slug -> structures)
    pub mesh_atlases: std::collections::HashMap<String, crate::dbs::meshatlas::MeshAtlas>,
    /// SynthMorph network (web/dbs/models/synthmorph_fp16.onnx), installed on demand
    pub synthmorph: Option<crate::dbs::synthmorph::SynthMorph>,
    /// method that produced `norm` / `coreg`
    pub norm_method: String,
    pub coreg_method: String,
    /// every normalisation / co-registration run since the inputs changed (method -> transform), so a
    /// comparison of engines can switch between them without re-running
    pub norm_cache: std::collections::HashMap<String, Transform>,
    pub coreg_cache: std::collections::HashMap<String, Transform>,
    /// manual local refinement of the normalisation (FixeLead's "Mini-WarpDrive")
    pub refine: Option<Refine>,
    /// 1 mm MNI152NLin2009cAsym brain and its aseg (QC only)
    pub qc_template: Option<Volume>,
    pub qc_aseg: Option<crate::nifti::Volume>,
    /// the patient's segmentation as aseg codes (session T1 + brainchop labels), conformed grid
    pub preop_aseg: Option<(Vec<u8>, [f64; 16], [usize; 3])>,
    /// resampled QC volumes of the last dbs_qc call (name -> u8 grid)
    pub qc_vols: std::collections::HashMap<String, Vec<u8>>,
}

/// Gaussian displacement added in MNI space before the normalisation: native(x) = norm(x - d g(x)),
/// g(x) = exp(-|x - c|^2 / 2 sigma^2), so patient anatomy moves by +d around c.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct Refine {
    pub c: [f64; 3],
    pub d: [f64; 3],
    pub sigma: f64,
}

impl Refine {
    pub fn g(&self, p: [f64; 3]) -> f64 {
        let r2 = (p[0] - self.c[0]).powi(2) + (p[1] - self.c[1]).powi(2) + (p[2] - self.c[2]).powi(2);
        (-r2 / (2.0 * self.sigma.max(2.0).powi(2))).exp()
    }
}

impl DbsState {
    /// MNI mm -> pre-op mm (normalisation and the manual refinement).
    pub fn mni_to_pre(&self, p: [f64; 3]) -> Option<[f64; 3]> {
        let n = self.norm.as_ref()?;
        let q = match &self.refine {
            Some(r) => { let w = r.g(p); [p[0] - r.d[0] * w, p[1] - r.d[1] * w, p[2] - r.d[2] * w] }
            None => p,
        };
        Some(n.map_point(q))
    }
    /// pre-op mm -> MNI mm (fixed-point inverse of mni_to_pre).
    pub fn pre_to_mni(&self, p: [f64; 3]) -> Option<[f64; 3]> {
        let q = invert_point(self.norm.as_ref()?, p);
        Some(match &self.refine {
            Some(r) => {
                let mut m = q;
                for _ in 0..40 {
                    let w = r.g(m);
                    m = [q[0] + r.d[0] * w, q[1] + r.d[1] * w, q[2] + r.d[2] * w];
                }
                m
            }
            None => q,
        })
    }
}

#[derive(Clone, Debug)]
pub struct Lead {
    /// "left" | "right"
    pub side: String,
    pub fit: LeadFit,
    pub model: &'static LeadModel,
    /// rotation of segment A from the lead basis' u0 axis, degrees (None until estimated)
    pub rotation_deg: Option<f64>,
    pub orientation: Option<Value>,
}

fn vol_info(v: &Volume) -> Value {
    json!({"shape": v.shape, "spacing": v.spacing, "p2": v.p2, "p98": v.p98, "min": v.min, "max": v.max})
}

fn summary(t: &Transform, ms: f64, method: &str) -> Value {
    json!({
        "method": method, "ms": ms, "matrix": t.matrix.to_vec(),
        "metric_before": t.metric_before, "metric_after": t.metric_after,
        "nonlinear": t.warp.is_some(), "max_disp_mm": t.max_disp_mm, "mean_disp_mm": t.mean_disp_mm,
    })
}

/// Inverse of x -> T(x) by fixed-point iteration on the warp (affine part inverted exactly).
pub(crate) fn invert_point(t: &Transform, y: [f64; 3]) -> [f64; 3] {
    let inv = mat4_invert(&t.matrix);
    let target = transform_pt(&inv, y[0], y[1], y[2]); // = x + warp(x)
    let mut x = target;
    if let Some(w) = &t.warp {
        for _ in 0..30 {
            let d = w.sample_world(x[0], x[1], x[2]);
            x = [target[0] - d[0], target[1] - d[1], target[2] - d[2]];
        }
    }
    x
}

impl Session {
    /// Install the MNI152 brain template (web/dbs/*.nii.gz).
    pub fn dbs_install_template(&mut self, buf: &[u8]) -> Res<Value> {
        let v = api::from_nifti(&crate::nifti::read_volume(buf)?);
        let out = vol_info(&v);
        self.dbs.template = Some(v);
        self.dbs.norm = None;
        Ok(out)
    }

    /// Use the session's T1 as the pre-op MRI: the full head for co-registration and, with brainchop labels,
    /// a skull-stripped copy for normalisation (the affine normalisation is unreliable with the skull on).
    pub fn dbs_use_session_mri(&mut self) -> Res<Value> {
        let c = self.conformed.as_ref().ok_or("load a T1 MRI first")?;
        let mut a = [0.0f64; 16];
        for r in 0..4 {
            for k in 0..4 {
                a[r * 4 + k] = c.affine[r][k];
            }
        }
        let d = crate::conform::DIM;
        let full: Vec<f32> = c.data.iter().map(|&v| v as f32).collect();
        let brain = self.labels.as_ref().map(|l| {
            let data: Vec<f32> = c.data.iter().zip(l).map(|(&v, &m)| if m > 0 { v as f32 } else { 0.0 }).collect();
            Volume::from_raw_auto_stats([d, d, d], [1.0, 1.0, 1.0], a, data, MemoryOrder::F)
        });
        let v = Volume::from_raw_auto_stats([d, d, d], [1.0, 1.0, 1.0], a, full, MemoryOrder::F);
        let mut out = vol_info(&v);
        out["skull_stripped"] = json!(brain.is_some());
        let codes: Vec<u8> = self.seg_names.iter().map(|n| crate::dbs::qc::aseg_code(n)).collect();
        let aseg = self.labels.as_ref().filter(|_| codes.iter().any(|&c| c > 0)).map(|l| (l.iter().map(|&x| codes.get(x as usize).copied().unwrap_or(0)).collect::<Vec<u8>>(), a, [d, d, d]));
        out["has_segmentation"] = json!(aseg.is_some());
        self.dbs.preop = Some(v);
        self.dbs.preop_brain = brain;
        self.dbs.preop_aseg = aseg;
        self.reset_dbs_results();
        Ok(out)
    }

    fn reset_dbs_results(&mut self) {
        self.dbs.norm = None;
        self.dbs.coreg = None;
        self.dbs.norm_cache.clear();
        self.dbs.coreg_cache.clear();
        self.dbs.refine = None;
        self.dbs.qc_vols.clear();
        self.dbs.leads.clear();
        self.dbs.cloud.clear();
    }

    /// Load the pre-op T1 (with skull) from NIfTI/MGZ.
    pub fn dbs_load_preop(&mut self, buf: &[u8]) -> Res<Value> {
        let v = api::from_nifti(&crate::nifti::read_volume(buf)?);
        let out = vol_info(&v);
        self.dbs.preop = Some(v);
        self.dbs.preop_brain = None;
        self.dbs.preop_aseg = None;
        self.reset_dbs_results();
        Ok(out)
    }

    /// Load a skull-stripped copy of the pre-op T1 (same space) for normalisation.
    pub fn dbs_load_preop_brain(&mut self, buf: &[u8]) -> Res<Value> {
        let v = api::from_nifti(&crate::nifti::read_volume(buf)?);
        let out = vol_info(&v);
        self.dbs.preop_brain = Some(v);
        self.dbs.norm = None;
        self.dbs.norm_cache.clear();
        Ok(out)
    }

    /// Load the post-op CT (Hounsfield units) or post-op MRI.
    pub fn dbs_load_postop(&mut self, buf: &[u8], is_ct: bool) -> Res<Value> {
        let v = api::from_nifti(&crate::nifti::read_volume(buf)?);
        let mut out = vol_info(&v);
        // CT is in HU: air ~ -1000, and electrodes are far above bone.
        let looks_ct = v.min < -500.0 && v.max > 1500.0;
        out["looks_ct"] = json!(looks_ct);
        self.dbs.postop = Some(v);
        self.dbs.postop_is_ct = is_ct;
        self.dbs.coreg = None;
        self.dbs.coreg_cache.clear();
        self.dbs.leads.clear();
        self.dbs.cloud.clear();
        Ok(out)
    }

    /// Pre-op MRI -> MNI. method: linear | ants_syn | fireants | elastix; grid: warp grid size (24-64).
    pub fn dbs_normalize(&mut self, method: &str, grid: usize) -> Res<Value> {
        let stripped = self.dbs.preop_brain.is_some();
        let pre = self.dbs.preop_brain.as_ref().or(self.dbs.preop.as_ref()).ok_or("no pre-op MRI")?;
        let tpl = self.dbs.template.as_ref().ok_or("MNI template not installed")?;
        let t0 = now_ms();
        let t = if method == "synthmorph" {
            let sm = self.dbs.synthmorph.as_ref().ok_or("SynthMorph model not installed")?;
            api::normalize_synthmorph(pre, tpl, sm, grid)
        } else {
            let m = Method::parse(method).ok_or_else(|| format!("unknown method {method}"))?;
            api::normalize(pre, tpl, m, grid)
        };
        let mut out = summary(&t, now_ms() - t0, method);
        out["skull_stripped"] = json!(stripped);
        self.dbs.norm_cache.insert(method.to_string(), t.clone());
        self.dbs.norm = Some(t);
        self.dbs.norm_method = method.to_string();
        Ok(out)
    }

    /// Post-op -> pre-op co-registration (rigid by default; a non-linear method adds a local refinement).
    pub fn dbs_coregister(&mut self, method: &str, grid: usize, brain_shift: bool) -> Res<Value> {
        let m = Method::parse(method).ok_or_else(|| format!("unknown method {method}"))?;
        let pre = self.dbs.preop.as_ref().ok_or("no pre-op MRI")?;
        let post = self.dbs.postop.as_ref().ok_or("no post-op image")?;
        let t0 = now_ms();
        let t = api::coregister(post, pre, self.dbs.postop_is_ct, brain_shift, m, grid);
        let out = summary(&t, now_ms() - t0, method);
        self.dbs.coreg_cache.insert(method.to_string(), t.clone());
        self.dbs.coreg = Some(t);
        self.dbs.coreg_method = method.to_string();
        self.dbs.leads.clear();
        self.dbs.cloud.clear();
        Ok(out)
    }

    /// Map points between spaces. from/to: "mni" | "preop" | "postop".
    pub fn dbs_map_points(&self, pts: &[[f64; 3]], from: &str, to: &str) -> Res<Value> {
        let st = &self.dbs;
        let need_norm = || st.norm.as_ref().map(|_| ()).ok_or_else(|| "run normalisation first".to_string());
        let need_coreg = || st.coreg.as_ref().ok_or_else(|| "run co-registration first".to_string());
        let to_pre = |p: [f64; 3]| -> Res<[f64; 3]> {
            Ok(match from {
                "mni" => { need_norm()?; st.mni_to_pre(p).unwrap() }
                "preop" => p,
                "postop" => invert_point(need_coreg()?, p),
                _ => return Err(format!("unknown space {from}")),
            })
        };
        let from_pre = |p: [f64; 3]| -> Res<[f64; 3]> {
            Ok(match to {
                "mni" => { need_norm()?; st.pre_to_mni(p).unwrap() }
                "preop" => p,
                "postop" => need_coreg()?.map_point(p),
                _ => return Err(format!("unknown space {to}")),
            })
        };
        let out: Res<Vec<[f64; 3]>> = pts.iter().map(|&p| from_pre(to_pre(p)?)).collect();
        Ok(json!({"points": out?}))
    }
}


fn add(a: [f64; 3], d: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] + d[0] * s, a[1] + d[1] * s, a[2] + d[2] * s]
}

impl Session {
    /// Lead models (geometry) the UI can offer.
    pub fn dbs_lead_models(&self) -> Value {
        json!(leads::LEAD_MODELS.iter().map(|m| json!({
            "name": m.name, "directional": m.levels.contains(&'s'), "marker_mm": m.marker_mm,
            "offsets": m.level_offsets(), "contact_len": m.contact_len, "radius": m.radius,
            "levels": m.levels.iter().map(|c| c.to_string()).collect::<Vec<_>>(),
        })).collect::<Vec<_>>())
    }

    /// Find both electrodes on the post-op image. threshold: HU for CT (default 2000), or the
    /// darkness cut-off (fraction of the intensity range, default 0.25) for MRI.
    pub fn dbs_detect_leads(&mut self, model: &str, threshold: Option<f64>) -> Res<Value> {
        let t0 = now_ms();
        let m = LeadModel::by_name(model).ok_or_else(|| format!("unknown lead model {model}"))?;
        let st = &self.dbs;
        st.norm.as_ref().ok_or("run normalisation first")?;
        let coreg = st.coreg.as_ref().ok_or("run co-registration first")?;
        let post = st.postop.as_ref().ok_or("no post-op image")?;
        let is_ct = st.postop_is_ct;
        let n2p = |p: [f64; 3]| st.mni_to_pre(p).unwrap();
        let thr = threshold.unwrap_or(if is_ct { 2000.0 } else { 0.25 });
        // Scan box: FixeLead's MNI ROI (subcortex + posterior fossa) carried into pre-op space.
        let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for &x in &[-32.0, 32.0] {
            for &y in &[-74.0, 18.0] {
                for &z in &[-48.0, 26.0] {
                    let q = n2p([x, y, z]);
                    for k in 0..3 {
                        lo[k] = lo[k].min(q[k]);
                        hi[k] = hi[k].max(q[k]);
                    }
                }
            }
        }
        let core = n2p([0.0, -25.0, -15.0]);
        let side = |p: [f64; 3]| -> i8 {
            let x = st.pre_to_mni(p).unwrap()[0];
            if x < -2.0 { -1 } else if x > 2.0 { 1 } else { 0 }
        };
        let (l, r, cloud) = leads::detect(post, &coreg.matrix, lo, hi, 0.8, is_ct, thr, core, &side);
        let mut out = Vec::new();
        for (name, f) in [("left", l), ("right", r)] {
            if let Some(f) = f {
                out.push(Lead { side: name.into(), fit: f, model: m, rotation_deg: None, orientation: None });
            }
        }
        self.dbs.leads = out;
        self.dbs.cloud = cloud;
        let mut v = self.dbs_leads()?;
        v["ms"] = json!(now_ms() - t0);
        v["threshold"] = json!(thr);
        v["n_artifact"] = json!(self.dbs.cloud.len());
        Ok(v)
    }

    /// Set a lead by hand (pre-op mm), replacing the detected one on that side.
    pub fn dbs_set_lead(&mut self, side: &str, tip: [f64; 3], entry: [f64; 3], model: &str) -> Res<Value> {
        let m = LeadModel::by_name(model).ok_or_else(|| format!("unknown lead model {model}"))?;
        let d = [entry[0] - tip[0], entry[1] - tip[1], entry[2] - tip[2]];
        let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        if l < 1.0 {
            return Err("tip and entry are too close".into());
        }
        let fit = LeadFit { tip, dir: [d[0] / l, d[1] / l, d[2] / l], n_points: 0, robust: false, length_mm: l };
        self.dbs.leads.retain(|x| x.side != side);
        self.dbs.leads.push(Lead { side: side.into(), fit, model: m, rotation_deg: None, orientation: None });
        self.dbs_leads()
    }

    /// Set the rotation of segment A by hand (degrees), e.g. from fluoroscopy.
    pub fn dbs_set_rotation(&mut self, side: &str, deg: f64) -> Res<Value> {
        let l = self.dbs.leads.iter_mut().find(|x| x.side == side).ok_or("no such lead")?;
        l.rotation_deg = Some(deg);
        self.dbs_leads()
    }

    /// Directional orientation from the CT marker artefact. method: diode_v3 | template_ncc | diode_v2 | com.
    pub fn dbs_orientation(&mut self, side: &str, method: &str) -> Res<Value> {
        self.dbs_orientation_marker(side, method, 0.0)
    }

    /// As dbs_orientation, with the marker's distance from the tip overridden (mm; 0 = the lead model's).
    pub fn dbs_orientation_marker(&mut self, side: &str, method: &str, marker_mm: f64) -> Res<Value> {
        let t0 = now_ms();
        if !self.dbs.postop_is_ct {
            return Err("orientation needs a post-op CT".into());
        }
        let coreg = self.dbs.coreg.as_ref().ok_or("run co-registration first")?.matrix;
        let ct = self.dbs.postop.as_ref().ok_or("no post-op image")?;
        let l = self.dbs.leads.iter().find(|x| x.side == side).ok_or("no such lead")?;
        if l.model.marker_mm <= 0.0 {
            return Err(format!("{} is not directional", l.model.name));
        }
        let (ring, arc) = leads::dir_to_ring_arc(l.fit.dir);
        let meth = match method { "diode_v3" => "diode_v3_rust", "template_ncc" => "template_ncc_rust", "diode_v2" => "diode_v2", _ => "com" };
        let mk = if marker_mm > 0.0 { marker_mm } else { l.model.marker_mm };
        let r = estimate_lead_orientation_ct_rust(ct, &coreg, l.fit.tip, ring, arc, mk, meth, None, None);
        let o = json!({
            "method": method, "angle_deg": r.angle_deg, "com_angle_deg": r.com_angle_deg, "diode_angle_deg": r.diode_angle_deg,
            "alt_angle_deg": r.alt_angle_deg, "polar_angle_deg": r.polar_angle_deg, "polar_quality": r.polar_quality,
            "confidence": r.confidence, "uncertainty_deg": r.uncertainty_deg, "marker_dist_mm": r.marker_dist_mm,
            "slice_size": r.slice_size, "slice_fov_mm": r.slice_fov_mm, "slice": r.slice_u8, "polar": r.polar_profile, "ms": now_ms() - t0,
        });
        let l = self.dbs.leads.iter_mut().find(|x| x.side == side).unwrap();
        l.rotation_deg = Some(r.angle_deg);
        l.orientation = Some(o.clone());
        Ok(o)
    }

    /// Leads with contacts in pre-op, post-op and MNI space.
    pub fn dbs_leads(&self) -> Res<Value> {
        let st = &self.dbs;
        let coreg = st.coreg.as_ref();
        let to_mni = |p: [f64; 3]| st.pre_to_mni(p);
        let to_post = |p: [f64; 3]| coreg.map(|c| c.map_point(p));
        let mut out = Vec::new();
        for l in &st.leads {
            let f = &l.fit;
            let (ring, arc) = leads::dir_to_ring_arc(f.dir);
            let (_, u0, v0) = lead_orthonormal_basis(ring, arc);
            let entry = add(f.tip, f.dir, f.length_mm.max(30.0));
            let mut contacts = Vec::new();
            for (lev, off) in l.model.level_offsets().iter().enumerate() {
                let c = add(f.tip, f.dir, *off);
                let segs: Vec<(String, [f64; 3])> = if l.model.levels[lev] == 's' {
                    // segment centres at rotation + 0/120/240 deg, 0.7 radius out (labels a, b, c)
                    let rot = l.rotation_deg.unwrap_or(0.0);
                    (0..3).map(|k| {
                        let a = (rot + 120.0 * k as f64).to_radians();
                        let dv = [u0[0] * a.cos() + v0[0] * a.sin(), u0[1] * a.cos() + v0[1] * a.sin(), u0[2] * a.cos() + v0[2] * a.sin()];
                        (format!("{}{}", lev, ["a", "b", "c"][k]), add(c, dv, l.model.radius * 0.7))
                    }).collect()
                } else {
                    vec![(format!("{lev}"), c)]
                };
                for (name, p) in segs {
                    contacts.push(json!({"name": name, "level": lev, "preop": p, "mni": to_mni(p), "postop": to_post(p)}));
                }
            }
            out.push(json!({
                "side": l.side, "model": l.model.name, "directional": l.model.levels.contains(&'s'),
                "tip": {"preop": f.tip, "mni": to_mni(f.tip), "postop": to_post(f.tip)},
                "entry": {"preop": entry, "mni": to_mni(entry)},
                "dir": f.dir, "ring_deg": ring, "arc_deg": arc, "n_points": f.n_points, "robust": f.robust, "length_mm": f.length_mm,
                "rotation_deg": l.rotation_deg, "orientation_conf": l.orientation.as_ref().map(|o| o["confidence"].clone()),
                "contacts": contacts,
            }));
        }
        Ok(json!({"leads": out}))
    }

    /// Artefact voxels of the last detection as flat MNI coordinates (for the 3D view).
    pub fn dbs_artifact_mni(&self) -> Res<Vec<f32>> {
        self.dbs.norm.as_ref().ok_or("run normalisation first")?;
        let step = (self.dbs.cloud.len() / 20000).max(1);
        Ok(self.dbs.cloud.iter().step_by(step).flat_map(|p| {
            let q = self.dbs.pre_to_mni([p[0] as f64, p[1] as f64, p[2] as f64]).unwrap();
            [q[0] as f32, q[1] as f32, q[2] as f32]
        }).collect())
    }
}


fn atlas_label_at(a: &crate::nifti::Volume, p: [f64; 3]) -> u32 {
    let inv = crate::geom::invert4(&a.affine);
    let v = [0, 1, 2].map(|r| inv[r][0] * p[0] + inv[r][1] * p[1] + inv[r][2] * p[2] + inv[r][3]);
    let [nx, ny, nz] = a.dims;
    let i = v.map(|x| x.round() as isize);
    if i[0] < 0 || i[1] < 0 || i[2] < 0 || i[0] as usize >= nx || i[1] as usize >= ny || i[2] as usize >= nz {
        return 0;
    }
    a.data[i[0] as usize + nx * (i[1] as usize + ny * i[2] as usize)].round() as u32
}

impl Session {
    /// Install an MNI label atlas (NIfTI) for the DBS view and contact labelling.
    pub fn dbs_install_atlas(&mut self, name: &str, buf: &[u8]) -> Res<Value> {
        let v = crate::nifti::read_volume(buf)?;
        let out = json!({"name": name, "dims": v.dims});
        self.dbs.atlases.insert(name.to_string(), v);
        Ok(out)
    }

    /// Smoothed surface meshes (MNI mm) of the given labels: [{value, pos:[...], idx:[...]}].
    pub fn dbs_atlas_meshes(&self, name: &str, values: &[u32]) -> Res<Value> {
        use rayon::prelude::*;
        let a = self.dbs.atlases.get(name).ok_or_else(|| format!("atlas {name} not installed"))?;
        let [nx, ny, nz] = a.dims;
        let meshes: Vec<Value> = values
            .par_iter()
            .filter_map(|&val| {
                let (mut lo, mut hi) = ([usize::MAX; 3], [0usize; 3]);
                for z in 0..nz {
                    for y in 0..ny {
                        for x in 0..nx {
                            if a.data[x + nx * (y + ny * z)].round() as u32 == val {
                                for (k, c) in [x, y, z].into_iter().enumerate() {
                                    lo[k] = lo[k].min(c);
                                    hi[k] = hi[k].max(c);
                                }
                            }
                        }
                    }
                }
                if lo[0] == usize::MAX {
                    return None;
                }
                let lo = lo.map(|c| c.saturating_sub(1));
                let hi = [(hi[0] + 1).min(nx - 1), (hi[1] + 1).min(ny - 1), (hi[2] + 1).min(nz - 1)];
                let d = [hi[0] - lo[0] + 1, hi[1] - lo[1] + 1, hi[2] - lo[2] + 1];
                let mut sub = vec![0u8; d[0] * d[1] * d[2]];
                for z in 0..d[2] {
                    for y in 0..d[1] {
                        for x in 0..d[0] {
                            if a.data[(x + lo[0]) + nx * ((y + lo[1]) + ny * (z + lo[2]))].round() as u32 == val {
                                sub[x + d[0] * (y + d[1] * z)] = 1;
                            }
                        }
                    }
                }
                let s = crate::mesh::marching_tetrahedra(&sub, d);
                let m = &a.affine;
                let rr: Vec<crate::geom::V3> = s
                    .rr
                    .iter()
                    .map(|p| {
                        let v = [p[0] + lo[0] as f64, p[1] + lo[1] as f64, p[2] + lo[2] as f64];
                        [0, 1, 2].map(|r| m[r][0] * v[0] + m[r][1] * v[1] + m[r][2] * v[2] + m[r][3])
                    })
                    .collect();
                let mut s = crate::mesh::Surface::new(rr, s.tris);
                crate::mesh::taubin_smooth(&mut s, 40, 0.5, -0.53);
                crate::mri::orient_outward(&mut s);
                let pos: Vec<f32> = s.rr.iter().flat_map(|p| p.map(|x| x as f32)).collect();
                let idx: Vec<u32> = s.tris.iter().flat_map(|t| t.map(|i| i as u32)).collect();
                Some(json!({"value": val, "pos": pos, "idx": idx}))
            })
            .collect();
        Ok(json!({"meshes": meshes}))
    }

    /// Atlas label at each contact (MNI): [{side, contact, value, nearest, dist_mm}], where `nearest` is the
    /// closest labelled voxel within 4 mm when the contact itself lies outside every structure.
    pub fn dbs_contact_regions(&self, name: &str) -> Res<Value> {
        let a = self.dbs.atlases.get(name).ok_or_else(|| format!("atlas {name} not installed"))?;
        let leads = self.dbs_leads()?;
        let mut out = Vec::new();
        for l in leads["leads"].as_array().unwrap() {
            for c in l["contacts"].as_array().unwrap() {
                let Some(m) = c["mni"].as_array() else { continue };
                let p = [m[0].as_f64().unwrap(), m[1].as_f64().unwrap(), m[2].as_f64().unwrap()];
                let v = atlas_label_at(a, p);
                let (mut best, mut bd) = (v, if v > 0 { 0.0 } else { f64::INFINITY });
                if v == 0 {
                    let st = 0.5;
                    let n = (4.0 / st) as i32;
                    for i in -n..=n {
                        for j in -n..=n {
                            for k in -n..=n {
                                let d = ((i * i + j * j + k * k) as f64).sqrt() * st;
                                if d > 4.0 || d >= bd {
                                    continue;
                                }
                                let w = atlas_label_at(a, [p[0] + i as f64 * st, p[1] + j as f64 * st, p[2] + k as f64 * st]);
                                if w > 0 {
                                    best = w;
                                    bd = d;
                                }
                            }
                        }
                    }
                }
                out.push(json!({"side": l["side"], "contact": c["name"], "value": v, "nearest": if bd.is_finite() { json!(best) } else { Value::Null }, "dist_mm": if bd.is_finite() { json!(bd) } else { Value::Null }}));
            }
        }
        Ok(json!({"atlas": name, "contacts": out}))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dbs::volume::Volume as V;

    fn blob(shift: [f64; 3]) -> V {
        let n = 48;
        let sp = 4.0;
        let o = -96.0;
        let a = [sp, 0.0, 0.0, o, 0.0, sp, 0.0, o, 0.0, 0.0, sp, o, 0.0, 0.0, 0.0, 1.0];
        let mut d = vec![0f32; n * n * n];
        for k in 0..n {
            for j in 0..n {
                for i in 0..n {
                    let (x, y, z) = (o + i as f64 * sp - shift[0], o + j as f64 * sp - shift[1], o + k as f64 * sp - shift[2]);
                    let r = (x / 60.0).powi(2) + ((y + 10.0) / 75.0).powi(2) + (z / 55.0).powi(2);
                    if r < 1.0 {
                        d[i + n * (j + n * k)] = (100.0 + 60.0 * (1.0 - r) + 20.0 * (x * 0.12).sin() * (y * 0.1).cos() + 15.0 * (z * 0.15).cos()) as f32;
                    }
                }
            }
        }
        V::from_raw_auto_stats([n, n, n], [sp; 3], a, d, MemoryOrder::F)
    }

    #[test]
    fn map_points_roundtrip() {
        let mut s = Session::new();
        s.dbs.template = Some(blob([0.0; 3]));
        s.dbs.preop = Some(blob([5.0, -4.0, 3.0]));
        s.dbs.postop = Some(blob([8.0, -1.0, 6.0]));
        s.dbs_normalize("ants_syn", 24).unwrap();
        s.dbs_coregister("rigid", 24, false).unwrap();
        let p = [[-12.0, -13.0, -7.0], [12.0, -13.0, -7.0]];
        let pre = s.dbs_map_points(&p, "mni", "preop").unwrap();
        let pre: Vec<[f64; 3]> = serde_json::from_value(pre["points"].clone()).unwrap();
        // the pre-op blob is the template shifted by (5,-4,3)
        for (a, b) in pre.iter().zip(&p) {
            let e = ((a[0] - b[0] - 5.0).powi(2) + (a[1] - b[1] + 4.0).powi(2) + (a[2] - b[2] - 3.0).powi(2)).sqrt();
            assert!(e < 1.5, "mni->preop error {e}");
        }
        let post = s.dbs_map_points(&p, "mni", "postop").unwrap();
        let back = s.dbs_map_points(&serde_json::from_value::<Vec<[f64; 3]>>(post["points"].clone()).unwrap(), "postop", "mni").unwrap();
        let back: Vec<[f64; 3]> = serde_json::from_value(back["points"].clone()).unwrap();
        for (a, b) in back.iter().zip(&p) {
            let e = ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();
            assert!(e < 0.05, "round trip error {e}");
        }
    }
}

impl Session {
    /// Install the SynthMorph network from its fp16 ONNX export.
    pub fn dbs_install_synthmorph(&mut self, buf: &[u8]) -> Res<Value> {
        let sm = crate::dbs::synthmorph::SynthMorph::from_onnx(buf)?;
        self.dbs.synthmorph = Some(sm);
        Ok(json!({"ok": true}))
    }

    /// Install one atlas of the DBS library (FixeLead mesh format: structure json + binary pack).
    pub fn dbs_install_mesh_atlas(&mut self, slug: &str, meta: &str, bin: &[u8]) -> Res<Value> {
        let a = crate::dbs::meshatlas::MeshAtlas::parse(meta, bin)?;
        let n = a.structures.len();
        self.dbs.mesh_atlases.insert(slug.to_string(), a);
        Ok(json!({"slug": slug, "n_structures": n}))
    }

    /// Contacts against a mesh atlas: structures containing each contact, the nearest surface within
    /// 5 mm when outside all of them, structures within `near_mm`, and the overlap of a spherical VTA of
    /// radius `vta_mm` (0 = skip) with each structure.
    pub fn dbs_mesh_regions(&self, slug: &str, near_mm: f64, vta_mm: f64) -> Res<Value> {
        use rayon::prelude::*;
        let a = self.dbs.mesh_atlases.get(slug).ok_or_else(|| format!("atlas {slug} not installed"))?;
        let leads = self.dbs_leads()?;
        let mut jobs = Vec::new();
        for l in leads["leads"].as_array().unwrap() {
            for c in l["contacts"].as_array().unwrap() {
                let Some(m) = c["mni"].as_array() else { continue };
                jobs.push((l["side"].clone(), c["name"].clone(), [m[0].as_f64().unwrap(), m[1].as_f64().unwrap(), m[2].as_f64().unwrap()]));
            }
        }
        let far = near_mm.max(5.0);
        let out: Vec<Value> = jobs
            .par_iter()
            .map(|(side, name, p)| {
                let mut inside = Vec::new();
                let mut near = Vec::new();
                let mut vta = Vec::new();
                let mut nearest: Option<(f64, usize)> = None;
                for (i, s) in a.structures.iter().enumerate() {
                    let ins = s.contains(*p);
                    if ins {
                        inside.push(json!(s.id));
                    }
                    if let Some(d) = s.surface_dist(*p, far) {
                        let d = if ins { 0.0 } else { d };
                        if d <= near_mm {
                            near.push(json!(s.id));
                        }
                        if !ins && nearest.map_or(true, |(bd, _)| d < bd) {
                            nearest = Some((d, i));
                        }
                    }
                    if vta_mm > 0.0 {
                        let mm3 = s.sphere_overlap(*p, vta_mm);
                        if mm3 > 0.0 {
                            vta.push(json!({"id": s.id, "mm3": mm3, "pct": 100.0 * mm3 / s.volume_mm3.max(1e-9)}));
                        }
                    }
                }
                let nearest = if inside.is_empty() { nearest.filter(|(d, _)| *d <= 5.0).map(|(d, i)| json!({"id": a.structures[i].id, "dist_mm": d})) } else { None };
                json!({"side": side, "contact": name, "inside": inside, "nearest": nearest, "near": near, "vta": vta})
            })
            .collect();
        Ok(json!({"atlas": slug, "contacts": out}))
    }
}
