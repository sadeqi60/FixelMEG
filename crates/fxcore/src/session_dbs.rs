//! DBS lead localisation in the session (engine in dbs/, ported from FixeLead).
//!
//! The pre-op MRI is the session's conformed T1, skull-stripped with the brainchop labels;
//! a post-op CT or MRI is loaded separately. Normalisation maps MNI152NLin2009cAsym (the
//! template web/dbs ships, the space of the atlases) to the pre-op MRI, co-registration maps
//! the pre-op MRI to the post-op image, so MNI targets and atlas structures can be carried
//! into patient space and electrode contacts back to MNI.

use crate::clock::now_ms;
use crate::dbs::api::{self, Method, Transform};
use crate::dbs::volume::{mat4_invert, transform_pt, MemoryOrder, Volume};
use crate::session::{Res, Session};
use serde_json::{json, Value};

#[derive(Default)]
pub struct DbsState {
    pub template: Option<Volume>,
    pub preop: Option<Volume>,
    pub postop: Option<Volume>,
    pub postop_is_ct: bool,
    /// MNI -> pre-op world mm
    pub norm: Option<Transform>,
    /// pre-op -> post-op world mm
    pub coreg: Option<Transform>,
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
fn invert_point(t: &Transform, y: [f64; 3]) -> [f64; 3] {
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

    /// Use the session's T1 as the pre-op MRI. With brainchop labels the volume is skull-stripped
    /// (the affine normalisation is unreliable with the skull on).
    pub fn dbs_use_session_mri(&mut self) -> Res<Value> {
        let c = self.conformed.as_ref().ok_or("load a T1 MRI first")?;
        let masked = self.labels.is_some();
        let data: Vec<f32> = match &self.labels {
            Some(l) => c.data.iter().zip(l).map(|(&v, &m)| if m > 0 { v as f32 } else { 0.0 }).collect(),
            None => c.data.iter().map(|&v| v as f32).collect(),
        };
        let mut a = [0.0f64; 16];
        for r in 0..4 {
            for k in 0..4 {
                a[r * 4 + k] = c.affine[r][k];
            }
        }
        let d = crate::conform::DIM;
        let v = Volume::from_raw_auto_stats([d, d, d], [1.0, 1.0, 1.0], a, data, MemoryOrder::F);
        let mut out = vol_info(&v);
        out["skull_stripped"] = json!(masked);
        self.dbs.preop = Some(v);
        self.dbs.norm = None;
        self.dbs.coreg = None;
        Ok(out)
    }

    /// Load a pre-op MRI that is already skull-stripped (NIfTI/MGZ), replacing the session T1 for DBS.
    pub fn dbs_load_preop(&mut self, buf: &[u8]) -> Res<Value> {
        let v = api::from_nifti(&crate::nifti::read_volume(buf)?);
        let out = vol_info(&v);
        self.dbs.preop = Some(v);
        self.dbs.norm = None;
        self.dbs.coreg = None;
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
        Ok(out)
    }

    /// Pre-op MRI -> MNI. method: linear | ants_syn | fireants | elastix; grid: warp grid size (24-64).
    pub fn dbs_normalize(&mut self, method: &str, grid: usize) -> Res<Value> {
        let m = Method::parse(method).ok_or_else(|| format!("unknown method {method}"))?;
        let pre = self.dbs.preop.as_ref().ok_or("no pre-op MRI")?;
        let tpl = self.dbs.template.as_ref().ok_or("MNI template not installed")?;
        let t0 = now_ms();
        let t = api::normalize(pre, tpl, m, grid);
        let out = summary(&t, now_ms() - t0, method);
        self.dbs.norm = Some(t);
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
        self.dbs.coreg = Some(t);
        Ok(out)
    }

    /// Map points between spaces. from/to: "mni" | "preop" | "postop".
    pub fn dbs_map_points(&self, pts: &[[f64; 3]], from: &str, to: &str) -> Res<Value> {
        let st = &self.dbs;
        let need_norm = || st.norm.as_ref().ok_or_else(|| "run normalisation first".to_string());
        let need_coreg = || st.coreg.as_ref().ok_or_else(|| "run co-registration first".to_string());
        let to_pre = |p: [f64; 3]| -> Res<[f64; 3]> {
            Ok(match from {
                "mni" => need_norm()?.map_point(p),
                "preop" => p,
                "postop" => invert_point(need_coreg()?, p),
                _ => return Err(format!("unknown space {from}")),
            })
        };
        let from_pre = |p: [f64; 3]| -> Res<[f64; 3]> {
            Ok(match to {
                "mni" => invert_point(need_norm()?, p),
                "preop" => p,
                "postop" => need_coreg()?.map_point(p),
                _ => return Err(format!("unknown space {to}")),
            })
        };
        let out: Res<Vec<[f64; 3]>> = pts.iter().map(|&p| from_pre(to_pre(p)?)).collect();
        Ok(json!({"points": out?}))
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
