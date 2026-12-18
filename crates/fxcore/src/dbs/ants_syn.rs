//! Native Rust ANTs SyN (Symmetric Normalization) Diffeomorphic Registration Engine
//! Reference: Avants et al., Medical Image Analysis (2008)
//!
//! Algorithm:
//!   - Multi-resolution Gaussian pyramid (coarse N/2 -> fine N)
//!   - Bidirectional diffeomorphic maps phi_1 (fixed -> midpoint) and phi_2 (moving -> midpoint)
//!   - Local Normalized Cross-Correlation (LNCC) similarity gradient at midpoint images
//!   - Separable 3D Gaussian update-field smoothing (sigma_grad) & total-field smoothing (sigma_total)
//!   - Fixed-point diffeomorphic inversion & composition: Phi = phi_2^{-1} o phi_1

use super::volume::{
    compose_fields_3d, compute_lncc_gradient_3d, downsample_3d_half, finalize_warp_field,
    gaussian_smooth_3d, invert_field_3d, sample_roi_pair, upsample_field_3d, warp_image_3d,
    Volume, WarpField,
};

#[derive(Clone, Debug)]
pub struct SyNConfig {
    pub grid_n: usize,
    pub spacing_mm: f64,
    pub center: [f64; 3],
    pub coarse_iters: usize,
    pub fine_iters: usize,
    pub step_size: f32,
    pub sigma_grad: f32,
    pub sigma_total: f32,
    pub clamp_mm: f32,
}

impl Default for SyNConfig {
    fn default() -> Self {
        Self {
            grid_n: 48,
            spacing_mm: 2.0,
            center: [0.0, -14.0, -4.0],
            coarse_iters: 18,
            fine_iters: 14,
            step_size: 0.25,
            sigma_grad: 2.2,
            sigma_total: 0.85,
            clamp_mm: 14.0,
        }
    }
}

pub struct SyNResult {
    pub warp_field: WarpField,
    pub lncc_before: f32,
    pub lncc_after: f32,
    pub max_disp_mm: f64,
    pub mean_subcortex_disp_mm: f64,
}

fn run_syn_level(
    fix: &[f32],
    mov: &[f32],
    n: usize,
    p1x: &mut [f32],
    p1y: &mut [f32],
    p1z: &mut [f32],
    p2x: &mut [f32],
    p2y: &mut [f32],
    p2z: &mut [f32],
    iters: usize,
    step: f32,
    sigma_grad: f32,
    sigma_total: f32,
) -> (f32, f32) {
    let nv = n * n * n;
    let mut lncc_init = 0.0f32;
    let mut lncc_last = 0.0f32;

    for it in 0..iters {
        // Warp both fixed and moving into the symmetric midpoint space
        let fix_mid = warp_image_3d(fix, p1x, p1y, p1z, n);
        let mov_mid = warp_image_3d(mov, p2x, p2y, p2z, n);

        // Forward force: align mov_mid -> fix_mid (updates p2)
        let (lncc_f, mut g2x, mut g2y, mut g2z) = compute_lncc_gradient_3d(&fix_mid, &mov_mid, n, None);
        // Inverse force: align fix_mid -> mov_mid (updates p1)
        let (_, mut g1x, mut g1y, mut g1z) = compute_lncc_gradient_3d(&mov_mid, &fix_mid, n, None);

        if it == 0 {
            lncc_init = lncc_f;
        }
        lncc_last = lncc_f;

        // Smooth velocity updates (fluid regularization)
        gaussian_smooth_3d(&mut g1x, n, sigma_grad);
        gaussian_smooth_3d(&mut g1y, n, sigma_grad);
        gaussian_smooth_3d(&mut g1z, n, sigma_grad);
        gaussian_smooth_3d(&mut g2x, n, sigma_grad);
        gaussian_smooth_3d(&mut g2y, n, sigma_grad);
        gaussian_smooth_3d(&mut g2z, n, sigma_grad);

        // Normalize max step magnitude for numerical stability
        let max_g1 = g1x
            .iter()
            .zip(g1y.iter())
            .zip(g1z.iter())
            .map(|((&x, &y), &z)| (x * x + y * y + z * z).sqrt())
            .fold(1e-5f32, f32::max);
        let max_g2 = g2x
            .iter()
            .zip(g2y.iter())
            .zip(g2z.iter())
            .map(|((&x, &y), &z)| (x * x + y * y + z * z).sqrt())
            .fold(1e-5f32, f32::max);

        // Damped step normalization: prevents amplifying noise when already well-aligned
        let s1 = step / max_g1.max(0.6);
        let s2 = step / max_g2.max(0.6);
        let mut u1x = vec![0.0f32; nv];
        let mut u1y = vec![0.0f32; nv];
        let mut u1z = vec![0.0f32; nv];
        let mut u2x = vec![0.0f32; nv];
        let mut u2y = vec![0.0f32; nv];
        let mut u2z = vec![0.0f32; nv];

        for i in 0..nv {
            u1x[i] = g1x[i] * s1;
            u1y[i] = g1y[i] * s1;
            u1z[i] = g1z[i] * s1;
            u2x[i] = g2x[i] * s2;
            u2y[i] = g2y[i] * s2;
            u2z[i] = g2z[i] * s2;
        }

        // Diffeomorphic composition update
        let (np1x, np1y, np1z) = compose_fields_3d(&u1x, &u1y, &u1z, p1x, p1y, p1z, n);
        let (np2x, np2y, np2z) = compose_fields_3d(&u2x, &u2y, &u2z, p2x, p2y, p2z, n);
        p1x.copy_from_slice(&np1x);
        p1y.copy_from_slice(&np1y);
        p1z.copy_from_slice(&np1z);
        p2x.copy_from_slice(&np2x);
        p2y.copy_from_slice(&np2y);
        p2z.copy_from_slice(&np2z);

        // Total-field elastic regularization
        if sigma_total > 0.2 {
            gaussian_smooth_3d(p1x, n, sigma_total);
            gaussian_smooth_3d(p1y, n, sigma_total);
            gaussian_smooth_3d(p1z, n, sigma_total);
            gaussian_smooth_3d(p2x, n, sigma_total);
            gaussian_smooth_3d(p2y, n, sigma_total);
            gaussian_smooth_3d(p2z, n, sigma_total);
        }
    }
    (lncc_init, lncc_last)
}

pub fn run_ants_syn(
    fixed: &Volume,
    moving: &Volume,
    fixed_to_moving: &[f64; 16],
    cfg: &SyNConfig,
    is_ct_moving: bool,
) -> SyNResult {
    let n = cfg.grid_n;
    let (fix_fine, mov_fine) = sample_roi_pair(
        fixed,
        moving,
        fixed_to_moving,
        n,
        cfg.center,
        cfg.spacing_mm,
        is_ct_moving,
    );
    let (lncc_before, _, _, _) = compute_lncc_gradient_3d(&fix_fine, &mov_fine, n, None);

    // Level 1: Coarse (N/2)^3
    let (mut fix_c, nc) = downsample_3d_half(&fix_fine, n);
    let (mut mov_c, _) = downsample_3d_half(&mov_fine, n);
    gaussian_smooth_3d(&mut fix_c, nc, 0.8);
    gaussian_smooth_3d(&mut mov_c, nc, 0.8);

    let nvc = nc * nc * nc;
    let mut p1x_c = vec![0.0f32; nvc];
    let mut p1y_c = vec![0.0f32; nvc];
    let mut p1z_c = vec![0.0f32; nvc];
    let mut p2x_c = vec![0.0f32; nvc];
    let mut p2y_c = vec![0.0f32; nvc];
    let mut p2z_c = vec![0.0f32; nvc];

    let (_, _) = run_syn_level(
        &fix_c,
        &mov_c,
        nc,
        &mut p1x_c,
        &mut p1y_c,
        &mut p1z_c,
        &mut p2x_c,
        &mut p2y_c,
        &mut p2z_c,
        cfg.coarse_iters,
        cfg.step_size * 1.2,
        cfg.sigma_grad * 0.75,
        cfg.sigma_total * 0.75,
    );

    // Upsample coarse midpoint warps to fine N^3
    let scale = (n as f32) / (nc as f32);
    let mut p1x = upsample_field_3d(&p1x_c, nc, n, scale);
    let mut p1y = upsample_field_3d(&p1y_c, nc, n, scale);
    let mut p1z = upsample_field_3d(&p1z_c, nc, n, scale);
    let mut p2x = upsample_field_3d(&p2x_c, nc, n, scale);
    let mut p2y = upsample_field_3d(&p2y_c, nc, n, scale);
    let mut p2z = upsample_field_3d(&p2z_c, nc, n, scale);

    // Level 2: Fine N^3
    let (_, lncc_after) = run_syn_level(
        &fix_fine,
        &mov_fine,
        n,
        &mut p1x,
        &mut p1y,
        &mut p1z,
        &mut p2x,
        &mut p2y,
        &mut p2z,
        cfg.fine_iters,
        cfg.step_size,
        cfg.sigma_grad,
        cfg.sigma_total,
    );

    // Compose full Fixed -> Moving diffeomorphism: Phi = phi_2 o phi_1^{-1}
    let (p1_inv_x, p1_inv_y, p1_inv_z) = invert_field_3d(&p1x, &p1y, &p1z, n, 6);
    let (ux, uy, uz) = compose_fields_3d(&p1_inv_x, &p1_inv_y, &p1_inv_z, &p2x, &p2y, &p2z, n);

    let warp_field = finalize_warp_field(&ux, &uy, &uz, n, cfg.center, cfg.spacing_mm, cfg.clamp_mm);
    let (max_disp_mm, mean_subcortex_disp_mm) = warp_field.compute_stats();

    SyNResult {
        warp_field,
        lncc_before,
        lncc_after,
        max_disp_mm,
        mean_subcortex_disp_mm,
    }
}
