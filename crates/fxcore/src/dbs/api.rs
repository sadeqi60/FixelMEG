//! High-level entry points used by fxwasm and fxcli (replaces FixeLead's raw `extern "C"` ABI).

use super::ants_syn::{run_ants_syn, SyNConfig};
use super::elastix::{run_elastix_bspline, ElastixConfig};
use super::fireants::{run_fireants, FireANTsConfig};
use super::rigid_affine::{coregister_rigid_6dof, normalize_affine_12dof};
use super::volume::{transform_pt, MemoryOrder, Volume, WarpField};

/// Convert a fixelMEG NIfTI/MGZ volume (x fastest, voxel->RAS affine) into an engine volume.
pub fn from_nifti(v: &crate::nifti::Volume) -> Volume {
    let mut a = [0.0f64; 16];
    for r in 0..4 {
        for c in 0..4 {
            a[r * 4 + c] = v.affine[r][c];
        }
    }
    Volume::from_raw_auto_stats(v.dims, v.pixdim, a, v.data.clone(), MemoryOrder::F)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    Linear,
    AntsSyn,
    FireAnts,
    Elastix,
}

impl Method {
    pub fn parse(s: &str) -> Option<Method> {
        Some(match s {
            "rigid" | "rigid_6dof" | "affine" | "affine12" | "linear" => Method::Linear,
            "ants_syn" | "syn" => Method::AntsSyn,
            "fireants" => Method::FireAnts,
            "elastix" => Method::Elastix,
            _ => return None,
        })
    }
}

/// A transform from a fixed space (MNI, or the pre-op MRI) to a moving space (native MRI, or post-op image):
/// x_moving = matrix * (x_fixed + warp(x_fixed)), all in world mm.
#[derive(Clone, Debug)]
pub struct Transform {
    pub matrix: [f64; 16],
    pub warp: Option<WarpField>,
    pub metric_before: f64,
    pub metric_after: f64,
    pub max_disp_mm: f64,
    pub mean_disp_mm: f64,
}

impl Transform {
    pub fn map_point(&self, p: [f64; 3]) -> [f64; 3] {
        let (mut x, mut y, mut z) = (p[0], p[1], p[2]);
        if let Some(w) = &self.warp {
            let d = w.sample_world(x, y, z);
            x += d[0];
            y += d[1];
            z += d[2];
        }
        transform_pt(&self.matrix, x, y, z)
    }
}

fn nonlinear(fixed: &Volume, moving: &Volume, init: &[f64; 16], method: Method, n: usize, center: Option<[f64; 3]>, clamp: Option<f64>, is_ct: bool) -> Option<(WarpField, f64, f64, f64, f64)> {
    let n = n.clamp(24, 64);
    Some(match method {
        Method::Linear => return None,
        Method::AntsSyn => {
            let mut c = SyNConfig::default();
            c.grid_n = n;
            if let Some(cc) = center { c.center = cc; }
            if let Some(cl) = clamp { c.clamp_mm = cl as f32; }
            let r = run_ants_syn(fixed, moving, init, &c, is_ct);
            (r.warp_field, r.lncc_before as f64, r.lncc_after as f64, r.max_disp_mm, r.mean_subcortex_disp_mm)
        }
        Method::FireAnts => {
            let mut c = FireANTsConfig::default();
            c.grid_n = n;
            if let Some(cc) = center { c.center = cc; }
            if let Some(cl) = clamp { c.clamp_mm = cl as f32; }
            let r = run_fireants(fixed, moving, init, &c, is_ct);
            (r.warp_field, r.lncc_before as f64, r.lncc_after as f64, r.max_disp_mm, r.mean_subcortex_disp_mm)
        }
        Method::Elastix => {
            let mut c = ElastixConfig::default();
            c.grid_n = n;
            if let Some(cc) = center { c.center = cc; }
            if let Some(cl) = clamp { c.clamp_mm = cl as f32; }
            let r = run_elastix_bspline(fixed, moving, init, &c, is_ct);
            (r.warp_field, r.lncc_before as f64, r.lncc_after as f64, r.max_disp_mm, r.mean_subcortex_disp_mm)
        }
    })
}

/// Pre-op MRI -> MNI152 template. Returns the MNI -> native transform.
pub fn normalize(mri: &Volume, mni: &Volume, method: Method, grid_n: usize) -> Transform {
    let aff = normalize_affine_12dof(mri, mni);
    match nonlinear(mni, mri, &aff.matrix, method, grid_n, None, None, false) {
        Some((w, mb, ma, mx, mn)) => Transform { matrix: aff.matrix, warp: Some(w), metric_before: mb, metric_after: ma, max_disp_mm: mx, mean_disp_mm: mn },
        None => Transform { matrix: aff.matrix, warp: None, metric_before: aff.nmi_before, metric_after: aff.nmi_after, max_disp_mm: 0.0, mean_disp_mm: 0.0 },
    }
}

/// Pre-op MRI -> MNI152 with a 12-DOF affine followed by SynthMorph on an n^3, 2 mm grid.
pub fn normalize_synthmorph(mri: &Volume, mni: &Volume, sm: &super::synthmorph::SynthMorph, n: usize) -> Transform {
    let aff = normalize_affine_12dof(mri, mni);
    let r = sm.register(mri, mni, &aff.matrix, n);
    Transform { matrix: aff.matrix, warp: Some(r.warp), metric_before: aff.nmi_before, metric_after: aff.nmi_after, max_disp_mm: r.max_disp_mm, mean_disp_mm: r.mean_disp_mm }
}

/// Post-op CT/MRI -> pre-op MRI. Returns the pre-op -> post-op transform.
pub fn coregister(post: &Volume, pre: &Volume, is_ct: bool, brain_shift: bool, method: Method, grid_n: usize) -> Transform {
    let rigid = coregister_rigid_6dof(post, pre, brain_shift, is_ct);
    let c = pre.estimate_centroid();
    match nonlinear(pre, post, &rigid.matrix, method, grid_n, Some(c), Some(6.0), is_ct) {
        Some((w, mb, ma, mx, mn)) => Transform { matrix: rigid.matrix, warp: Some(w), metric_before: mb, metric_after: ma, max_disp_mm: mx, mean_disp_mm: mn },
        None => Transform { matrix: rigid.matrix, warp: None, metric_before: rigid.nmi_before, metric_after: rigid.nmi_after, max_disp_mm: 0.0, mean_disp_mm: 0.0 },
    }
}
