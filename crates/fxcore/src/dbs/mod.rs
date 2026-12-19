//! DBS lead localisation engine, ported from FixeLead (sadeqi60/FixeLead `rust-engine`).
//!
//! Post-op CT/MRI -> pre-op MRI co-registration, pre-op MRI -> MNI152 normalisation
//! (affine + local diffeomorphic refinement around the subcortex), and directional
//! lead orientation from CT artefacts.
//!
//! FixeLead's CerebNet / uniGradICON / ACAPULCO modes were hand-written stand-ins for those
//! networks (the ONNX models were never shipped) and were no better than the affine on real data,
//! so they were not ported.

pub mod api;
pub mod ants_syn;
pub mod elastix;
pub mod fireants;
pub mod leads;
pub mod meshatlas;
pub mod qc;
pub mod orientation;
pub mod rigid_affine;
pub mod synthmorph;
pub mod volume;

#[cfg(test)]
mod tests {
    use super::volume::{MemoryOrder, Volume};
    use super::rigid_affine::normalize_affine_12dof;
    use super::ants_syn::{run_ants_syn, SyNConfig};
    use super::fireants::{run_fireants, FireANTsConfig};
    use super::elastix::{run_elastix_bspline, ElastixConfig};
    use super::orientation::{self, estimate_lead_orientation_ct_rust};
    use super::volume::{build_affine_mat, mat4_invert, AffineParams};

    fn make_synthetic_brain(shift_x: f64, shift_y: f64, shift_z: f64) -> Volume {
        let (nx, ny, nz) = (40, 40, 40);
        let sp = 4.0;
        let ox = -80.0;
        let oy = -100.0;
        let oz = -80.0;
        let affine = [
            sp, 0.0, 0.0, ox,
            0.0, sp, 0.0, oy,
            0.0, 0.0, sp, oz,
            0.0, 0.0, 0.0, 1.0,
        ];
        let mut data = vec![0.0f32; nx * ny * nz];
        for ix in 0..nx {
            let x = ox + ix as f64 * sp - shift_x;
            for iy in 0..ny {
                let y = oy + iy as f64 * sp - shift_y;
                for iz in 0..nz {
                    let z = oz + iz as f64 * sp - shift_z;
                    let r_brain = (x / 58.0).powi(2) + ((y + 10.0) / 72.0).powi(2) + ((z - 5.0) / 55.0).powi(2);
                    let r_cb = (x / 46.0).powi(2) + ((y + 54.0) / 28.0).powi(2) + ((z + 28.0) / 22.0).powi(2);
                    let r_dn_l = ((x + 14.0) / 6.0).powi(2) + ((y + 58.0) / 6.0).powi(2) + ((z + 34.0) / 6.0).powi(2);
                    let r_dn_r = ((x - 14.0) / 6.0).powi(2) + ((y + 58.0) / 6.0).powi(2) + ((z + 34.0) / 6.0).powi(2);
                    let mut v = 0.0f64;
                    if r_brain < 1.0 {
                        v = 120.0 + 40.0 * (1.0 - r_brain) + 25.0 * (x * 0.15).sin() * (y * 0.15).cos();
                    }
                    if r_cb < 1.0 {
                        v = 150.0 + 50.0 * (1.0 - r_cb) + 15.0 * (z * 0.35).cos();
                    }
                    if r_dn_l < 1.0 || r_dn_r < 1.0 {
                        v = 235.0;
                    }
                    data[ix * ny * nz + iy * nz + iz] = v as f32;
                }
            }
        }
        Volume::from_raw_auto_stats([nx, ny, nz], [sp, sp, sp], affine, data, MemoryOrder::C)
    }

    #[test]
    fn test_registration_engines() {
        let fixed = make_synthetic_brain(0.0, 0.0, 0.0);
        let moving = make_synthetic_brain(4.0, -3.5, 2.5);
        let aff = normalize_affine_12dof(&moving, &fixed);
        println!("Affine12 NMI: {:.3} -> {:.3}", aff.nmi_before, aff.nmi_after);
        assert!(aff.nmi_after >= aff.nmi_before, "Affine NMI must not decrease");

        let mut syn_cfg = SyNConfig::default();
        syn_cfg.grid_n = 24;
        let syn = run_ants_syn(&fixed, &moving, &aff.matrix, &syn_cfg, false);
        println!("ANTs SyN LNCC: {:.3} -> {:.3} (mean disp {} mm)", syn.lncc_before, syn.lncc_after, syn.mean_subcortex_disp_mm);
        assert!(syn.lncc_after >= syn.lncc_before - 0.02);

        let mut fa_cfg = FireANTsConfig::default();
        fa_cfg.grid_n = 24;
        let fa = run_fireants(&fixed, &moving, &aff.matrix, &fa_cfg, false);
        println!("FireANTs LNCC: {:.3} -> {:.3} (mean disp {} mm)", fa.lncc_before, fa.lncc_after, fa.mean_subcortex_disp_mm);
        assert!(fa.lncc_after >= fa.lncc_before - 0.02);

        let mut el_cfg = ElastixConfig::default();
        el_cfg.grid_n = 24;
        let el = run_elastix_bspline(&fixed, &moving, &aff.matrix, &el_cfg, false);
        println!("Elastix B-Spline LNCC: {:.3} -> {:.3} (mean disp {} mm)", el.lncc_before, el.lncc_after, el.mean_subcortex_disp_mm);
        assert!(el.lncc_after >= el.lncc_before - 0.02);

    }

    #[test]
    fn test_rust_orientation_diode_v3_and_template_ncc() {
        let (nx, ny, nz) = (48, 48, 48);
        let sp = 1.0;
        let ox = -38.0;
        let oy = -80.0;
        let oz = -50.0;
        let affine = [
            sp, 0.0, 0.0, ox,
            0.0, sp, 0.0, oy,
            0.0, 0.0, sp, oz,
            0.0, 0.0, 0.0, 1.0,
        ];
        let tip = [-14.0, -58.0, -34.0];
        let ring_deg = 75.0;
        let arc_deg = 8.0;
        let true_rot_deg = 42.0f64;
        let marker_dist = 10.75;
        let (dir, u0, v0) = orientation::lead_orthonormal_basis(ring_deg, arc_deg);
        let rr = true_rot_deg.to_radians();
        let m_dir = [
            rr.cos() * u0[0] + rr.sin() * v0[0],
            rr.cos() * u0[1] + rr.sin() * v0[1],
            rr.cos() * u0[2] + rr.sin() * v0[2],
        ];

        let mut data = vec![40.0f32; nx * ny * nz];
        for ix in 0..nx {
            let x = ox + ix as f64 * sp;
            for iy in 0..ny {
                let y = oy + iy as f64 * sp;
                for iz in 0..nz {
                    let z = oz + iz as f64 * sp;
                    let vx = x - tip[0];
                    let vy = y - tip[1];
                    let vz = z - tip[2];
                    let proj = vx * dir[0] + vy * dir[1] + vz * dir[2];
                    let mut val = 40.0f64;
                    if proj >= -0.6 && proj <= 35.0 {
                        let px = vx - proj * dir[0];
                        let py = vy - proj * dir[1];
                        let pz = vz - proj * dir[2];
                        let rad = (px * px + py * py + pz * pz).sqrt();
                        if rad < 1.55 {
                            val = val.max(2900.0 - rad * 520.0);
                        }
                        if (proj - marker_dist).abs() <= 2.2 && rad >= 0.2 && rad <= 5.2 {
                            let cos_a = (px * m_dir[0] + py * m_dir[1] + pz * m_dir[2]) / rad.max(1e-4);
                            let axial_w = (-((proj - marker_dist).powi(2)) / 2.2).exp();
                            if rad < 2.6 {
                                val += 950.0 * axial_w * cos_a * (-((rad - 1.5).powi(2)) / 1.4).exp();
                            } else {
                                val += 340.0 * axial_w * (0.75 * cos_a + 0.25 * (2.0 * cos_a * cos_a - 1.0)) * (-((rad - 3.3).powi(2)) / 2.5).exp();
                            }
                        }
                    }
                    data[ix * ny * nz + iy * nz + iz] = val as f32;
                }
            }
        }
        let ct_vol = Volume::from_raw_auto_stats([nx, ny, nz], [sp, sp, sp], affine, data, MemoryOrder::C);
        let id = build_affine_mat(&AffineParams::default());
        let id_inv = mat4_invert(&id);

        let r_v2 = estimate_lead_orientation_ct_rust(&ct_vol, &id_inv, tip, ring_deg, arc_deg, marker_dist, "diode_v2", None, None);
        let r_v3 = estimate_lead_orientation_ct_rust(&ct_vol, &id_inv, tip, ring_deg, arc_deg, marker_dist, "diode_v3_rust", None, None);
        let r_ncc = estimate_lead_orientation_ct_rust(&ct_vol, &id_inv, tip, ring_deg, arc_deg, marker_dist, "template_ncc_rust", None, None);
        println!("True: {true_rot_deg} deg | v2: {} (COM={}, DiODe={}) | v3: {} (COM={}, DiODe={}, dist={}) | NCC: {}",
            r_v2.angle_deg, r_v2.com_angle_deg, r_v2.diode_angle_deg,
            r_v3.angle_deg, r_v3.com_angle_deg, r_v3.diode_angle_deg, r_v3.marker_dist_mm,
            r_ncc.angle_deg);

        assert!((r_v3.angle_deg - true_rot_deg).abs() < 4.5, "DiODe v3 error too large: got {}", r_v3.angle_deg);
        assert!((r_ncc.angle_deg - true_rot_deg).abs() < 4.5, "Template NCC error too large: got {}", r_ncc.angle_deg);
    }
}
