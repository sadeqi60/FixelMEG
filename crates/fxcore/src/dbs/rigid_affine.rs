//! Ultra-fast Rust 6-DOF Rigid Co-Registration (Post-op CT/MRI -> Pre-op MRI)
//! and 12-DOF Multi-Resolution Infratentorial/Cerebellar Affine Normalization (MRI -> MNI152).

use super::volume::{
    build_affine_mat, compute_nmi, sample_fixed_grid, AffineParams, FixedSampleGrid, Roi3D, Volume,
};

#[derive(Clone, Debug)]
pub struct RigidAffineResult {
    pub params: AffineParams,
    pub matrix: [f64; 16],
    pub nmi_before: f64,
    pub nmi_after: f64,
}

fn optimize_pass(
    params: &mut AffineParams,
    grid: &FixedSampleGrid,
    moving: &Volume,
    keys: &[usize], // 0..3: tx,ty,tz; 3..6: rx,ry,rz; 6..9: sx,sy,sz; 9..12: shxy,shxz,shyz
    steps: &[(f64, f64, f64)], // (trans_mm, rot_deg, scale)
    n_bins: usize,
    mask_max: f32,
    is_ct: bool,
    best_score: &mut f64,
) {
    for &(st_t, st_r, st_s) in steps {
        for &k in keys {
            let delta = if k < 3 {
                st_t
            } else if k < 6 {
                st_r
            } else {
                st_s
            };
            let mut improved = true;
            let mut guard = 0;
            while improved && guard < 12 {
                improved = false;
                guard += 1;
                for &dir in &[-1.0, 1.0] {
                    add_param(params, k, dir * delta);
                    let sc = compute_nmi(
                        grid,
                        moving,
                        &build_affine_mat(params),
                        None,
                        n_bins,
                        mask_max,
                        is_ct,
                    );
                    if sc > *best_score + 1e-5 {
                        *best_score = sc;
                        improved = true;
                        break;
                    } else {
                        add_param(params, k, -dir * delta);
                    }
                }
            }
        }
    }
}

#[inline]
fn add_param(p: &mut AffineParams, k: usize, v: f64) {
    match k {
        0 => p.tx += v,
        1 => p.ty += v,
        2 => p.tz += v,
        3 => p.rx += v,
        4 => p.ry += v,
        5 => p.rz += v,
        6 => p.sx += v,
        7 => p.sy += v,
        8 => p.sz += v,
        9 => p.shxy += v,
        10 => p.shxz += v,
        11 => p.shyz += v,
        _ => {}
    }
}

/// 6-DOF Rigid Co-Registration (Post-op CT or MRI -> Pre-op MRI) with global basin search
/// + coarse-to-fine Powell/coordinate NMI optimization + optional subcortical/cerebellar brain-shift pass.
pub fn coregister_rigid_6dof(
    ct_vol: &Volume,
    mri_vol: &Volume,
    brain_shift_pass: bool,
    is_ct: bool,
) -> RigidAffineResult {
    let n_bins = 24usize;
    let max_mask = if is_ct { 1800.0f32 } else { f32::INFINITY };
    let c_mri = mri_vol.estimate_centroid();
    let c_ct = ct_vol.estimate_centroid();

    let mut params = AffineParams {
        tx: c_ct[0] - c_mri[0],
        ty: c_ct[1] - c_mri[1],
        tz: c_ct[2] - c_mri[2],
        cx: c_mri[0],
        cy: c_mri[1],
        cz: c_mri[2],
        ..Default::default()
    };

    let full_roi = Roi3D {
        xmin: c_mri[0] - 72.0,
        xmax: c_mri[0] + 72.0,
        ymin: c_mri[1] - 90.0,
        ymax: c_mri[1] + 80.0,
        zmin: c_mri[2] - 65.0,
        zmax: c_mri[2] + 75.0,
    };
    let very_coarse = sample_fixed_grid(mri_vol, 12.0, full_roi, n_bins);
    let coarse = sample_fixed_grid(mri_vol, 8.0, full_roi, n_bins);
    let nmi_before = compute_nmi(
        &coarse,
        ct_vol,
        &build_affine_mat(&params),
        None,
        n_bins,
        max_mask,
        is_ct,
    );

    // Global 3D translation basin search (+-45mm Z, +-30mm X/Y)
    let mut best_global = compute_nmi(
        &very_coarse,
        ct_vol,
        &build_affine_mat(&params),
        None,
        n_bins,
        max_mask,
        is_ct,
    );
    let (base_tx, base_ty, base_tz) = (params.tx, params.ty, params.tz);
    let (mut best_dx, mut best_dy, mut best_dz) = (0.0, 0.0, 0.0);
    for dz in (-45..=45).step_by(15) {
        for dy in (-30..=30).step_by(15) {
            for dx in (-30..=30).step_by(15) {
                params.tx = base_tx + dx as f64;
                params.ty = base_ty + dy as f64;
                params.tz = base_tz + dz as f64;
                let sc = compute_nmi(
                    &very_coarse,
                    ct_vol,
                    &build_affine_mat(&params),
                    None,
                    n_bins,
                    max_mask,
                    is_ct,
                );
                if sc > best_global {
                    best_global = sc;
                    best_dx = dx as f64;
                    best_dy = dy as f64;
                    best_dz = dz as f64;
                }
            }
        }
    }
    params.tx = base_tx + best_dx;
    params.ty = base_ty + best_dy;
    params.tz = base_tz + best_dz;

    let mut best_score = compute_nmi(
        &coarse,
        ct_vol,
        &build_affine_mat(&params),
        None,
        n_bins,
        max_mask,
        is_ct,
    );

    // Coarse 6-DOF
    optimize_pass(
        &mut params,
        &coarse,
        ct_vol,
        &[0, 1, 2, 3, 4, 5],
        &[(6.0, 4.5, 0.0), (2.5, 2.0, 0.0)],
        n_bins,
        max_mask,
        is_ct,
        &mut best_score,
    );

    // Fine 6-DOF
    let fine = sample_fixed_grid(mri_vol, 4.5, full_roi, n_bins);
    best_score = compute_nmi(
        &fine,
        ct_vol,
        &build_affine_mat(&params),
        None,
        n_bins,
        max_mask,
        is_ct,
    );
    optimize_pass(
        &mut params,
        &fine,
        ct_vol,
        &[0, 1, 2, 3, 4, 5],
        &[(1.0, 1.0, 0.0), (0.4, 0.4, 0.0), (0.2, 0.2, 0.0)],
        n_bins,
        max_mask,
        is_ct,
        &mut best_score,
    );

    // Final sub-millimetre pass on a dense 2.5 mm grid (smooth partial-volume NMI).
    let dense = sample_fixed_grid(mri_vol, 2.5, full_roi, n_bins);
    best_score = compute_nmi(&dense, ct_vol, &build_affine_mat(&params), None, n_bins, max_mask, is_ct);
    optimize_pass(
        &mut params,
        &dense,
        ct_vol,
        &[0, 1, 2, 3, 4, 5],
        &[(0.3, 0.3, 0.0), (0.12, 0.12, 0.0), (0.05, 0.05, 0.0)],
        n_bins,
        max_mask,
        is_ct,
        &mut best_score,
    );

    // Optional subcortical / infratentorial brain-shift refinement pass
    if brain_shift_pass {
        let sub_roi = Roi3D {
            xmin: c_mri[0] - 42.0,
            xmax: c_mri[0] + 42.0,
            ymin: c_mri[1] - 58.0,
            ymax: c_mri[1] + 24.0,
            zmin: c_mri[2] - 42.0,
            zmax: c_mri[2] + 24.0,
        };
        let sub = sample_fixed_grid(mri_vol, 3.5, sub_roi, n_bins);
        best_score = compute_nmi(
            &sub,
            ct_vol,
            &build_affine_mat(&params),
            None,
            n_bins,
            max_mask,
            is_ct,
        );
        optimize_pass(
            &mut params,
            &sub,
            ct_vol,
            &[0, 1, 2],
            &[(0.5, 0.3, 0.0), (0.25, 0.2, 0.0)],
            n_bins,
            max_mask,
            is_ct,
            &mut best_score,
        );
    }

    let matrix = build_affine_mat(&params);
    let nmi_after = compute_nmi(&coarse, ct_vol, &matrix, None, n_bins, max_mask, is_ct);
    RigidAffineResult {
        params,
        matrix,
        nmi_before: (nmi_before * 1000.0).round() / 1000.0,
        nmi_after: (nmi_after * 1000.0).round() / 1000.0,
    }
}

/// 3-stage 12-DOF Affine Normalization (Native Pre-op MRI -> MNI152) with Infratentorial/Cerebellar ROI refinement.
pub fn normalize_affine_12dof(mri_vol: &Volume, mni_ref: &Volume) -> RigidAffineResult {
    let n_bins = 24usize;
    let c_mni = mni_ref.estimate_centroid();
    let c_mri_full = mri_vol.estimate_centroid();
    let c_mri_head = mri_vol.estimate_head_centroid();

    let mut params = AffineParams {
        tx: c_mri_full[0] - c_mni[0],
        ty: c_mri_full[1] - c_mni[1],
        tz: c_mri_full[2] - c_mni[2],
        cx: c_mni[0],
        cy: c_mni[1],
        cz: c_mni[2],
        ..Default::default()
    };

    let whole_roi = Roi3D {
        xmin: -68.0,
        xmax: 68.0,
        ymin: -96.0,
        ymax: 70.0,
        zmin: -56.0,
        zmax: 76.0,
    };
    let very_coarse = sample_fixed_grid(mni_ref, 12.5, whole_roi, n_bins);
    let coarse = sample_fixed_grid(mni_ref, 8.5, whole_roi, n_bins);
    let mid = sample_fixed_grid(mni_ref, 5.5, whole_roi, n_bins);
    let sub_roi = Roi3D {
        xmin: -44.0,
        xmax: 44.0,
        ymin: -42.0,
        ymax: 22.0,
        zmin: -24.0,
        zmax: 24.0,
    };
    let sub = sample_fixed_grid(mni_ref, 3.2, sub_roi, n_bins);
    let cb_roi = Roi3D {
        xmin: -44.0,
        xmax: 44.0,
        ymin: -42.0,
        ymax: 22.0,
        zmin: -24.0,
        zmax: 24.0,
    };
    let cb_eval = sample_fixed_grid(mni_ref, 3.5, cb_roi, n_bins);

    let nmi_before = compute_nmi(
        &coarse,
        mri_vol,
        &build_affine_mat(&params),
        None,
        n_bins,
        f32::INFINITY,
        false,
    );

    // Evaluate both full-volume centroid and 175mm neck-cropped head centroid independently,
    // then select the converged candidate with the highest Whole-Brain + 2x Cerebellar ROI NMI.
    let starts = if (c_mri_full[2] - c_mri_head[2]).abs() > 4.0 {
        vec![
            [c_mri_full[0] - c_mni[0], c_mri_full[1] - c_mni[1], c_mri_full[2] - c_mni[2]],
            [c_mri_head[0] - c_mni[0], c_mri_head[1] - c_mni[1], c_mri_head[2] - c_mni[2]],
        ]
    } else {
        vec![[c_mri_full[0] - c_mni[0], c_mri_full[1] - c_mni[1], c_mri_full[2] - c_mni[2]]]
    };

    let mut best_candidate = params;
    let mut best_combined = f64::NEG_INFINITY;

    for st in &starts {
        let mut cand = AffineParams {
            tx: st[0],
            ty: st[1],
            tz: st[2],
            cx: c_mni[0],
            cy: c_mni[1],
            cz: c_mni[2],
            ..Default::default()
        };
        let mut best_global = f64::NEG_INFINITY;
        let mut best_t = [cand.tx, cand.ty, cand.tz];
        for dz in (-45..=45).step_by(15) {
            for dy in (-30..=30).step_by(15) {
                for dx in (-30..=30).step_by(15) {
                    cand.tx = st[0] + dx as f64;
                    cand.ty = st[1] + dy as f64;
                    cand.tz = st[2] + dz as f64;
                    let sc = compute_nmi(
                        &very_coarse,
                        mri_vol,
                        &build_affine_mat(&cand),
                        None,
                        n_bins,
                        f32::INFINITY,
                        false,
                    );
                    if sc > best_global {
                        best_global = sc;
                        best_t = [cand.tx, cand.ty, cand.tz];
                    }
                }
            }
        }
        cand.tx = best_t[0];
        cand.ty = best_t[1];
        cand.tz = best_t[2];

        // Stage 1: 6-DOF Rigid
        let mut score = compute_nmi(&coarse, mri_vol, &build_affine_mat(&cand), None, n_bins, f32::INFINITY, false);
        optimize_pass(
            &mut cand,
            &coarse,
            mri_vol,
            &[0, 1, 2, 3, 4, 5],
            &[(6.0, 4.5, 0.04), (2.5, 2.0, 0.02)],
            n_bins,
            f32::INFINITY,
            false,
            &mut score,
        );

        // Stage 2: 12-DOF Affine
        score = compute_nmi(&mid, mri_vol, &build_affine_mat(&cand), None, n_bins, f32::INFINITY, false);
        optimize_pass(
            &mut cand,
            &mid,
            mri_vol,
            &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
            &[(1.5, 1.2, 0.025), (0.6, 0.5, 0.01)],
            n_bins,
            f32::INFINITY,
            false,
            &mut score,
        );

        // Stage 3: Infratentorial & Cerebellar ROI Refinement
        score = compute_nmi(&sub, mri_vol, &build_affine_mat(&cand), None, n_bins, f32::INFINITY, false);
        optimize_pass(
            &mut cand,
            &sub,
            mri_vol,
            &[0, 1, 2, 3, 4, 5, 6, 7, 8],
            &[(0.5, 0.4, 0.01), (0.2, 0.2, 0.005)],
            n_bins,
            f32::INFINITY,
            false,
            &mut score,
        );

        let mat = build_affine_mat(&cand);
        let w_nmi = compute_nmi(&coarse, mri_vol, &mat, None, n_bins, f32::INFINITY, false);
        let cb_nmi = compute_nmi(&cb_eval, mri_vol, &mat, None, n_bins, f32::INFINITY, false);
        let combined = w_nmi + 2.0 * cb_nmi;
        if combined > best_combined {
            best_combined = combined;
            best_candidate = cand;
        }
    }
    params = best_candidate;

    let matrix = build_affine_mat(&params);
    let nmi_after = compute_nmi(&coarse, mri_vol, &matrix, None, n_bins, f32::INFINITY, false);
    RigidAffineResult {
        params,
        matrix,
        nmi_before: (nmi_before * 1000.0).round() / 1000.0,
        nmi_after: (nmi_after * 1000.0).round() / 1000.0,
    }
}
