//! MEG forward modelling: spherical conductor (Sarvas) and the single/multi-layer
//! boundary element method with linear collocation (a port of MNE's
//! `_fwd_bem_linear_collocation_solution` / `_bem_specify_coils`).
//!
//! All geometry is in metres in one common frame (we use the MRI frame).
//! The gain matrix is n_coils x (3 * n_sources), columns ordered (x,y,z) per source.

use crate::coils::PackedCoils;
use crate::geom::*;
use crate::linalg::{dot as vdot, lu_factor, lu_solve, Mat};
use crate::mesh::Surface;
use rayon::prelude::*;
use std::f64::consts::PI;

pub const MAG_FACTOR: f64 = 1e-7;

/// Sarvas spherical-conductor MEG forward solution.
pub fn sphere_field(rrs: &[V3], coils: &PackedCoils, r0: V3) -> Mat {
    let nc = coils.n_coils;
    let this_poss: Vec<V3> = coils.rmag.iter().map(|r| sub(*r, r0)).collect();
    let rlen: Vec<f64> = this_poss.iter().map(|p| norm(*p)).collect();
    // compute per source, columns 3 per source; build transposed (3n x nc) then transpose
    let cols: Vec<Vec<f64>> = rrs
        .par_iter()
        .map(|rr0| {
            let rr = sub(*rr0, r0);
            let mut out = vec![0.0; 3 * nc];
            if norm(rr) <= 1e-10 {
                return out;
            }
            for k in 0..this_poss.len() {
                let tp = this_poss[k];
                let r = rlen[k];
                let a_vec = sub(tp, rr);
                let a = norm(a_vec);
                let rr0 = dot(tp, rr);
                let ar = r * r - rr0;
                let ar0 = ar / a;
                let f = a * (r * a + ar);
                let gr = (a * a) / r + ar0 + 2.0 * (a + r);
                let g0 = a + 2.0 * r + ar0;
                let cm = coils.cosmag[k];
                let re = dot(tp, cm);
                let r0e = dot(rr, cm);
                let g = (g0 * r0e - gr * re) / (f * f);
                let v1 = cross(rr, cm);
                let v2 = cross(rr, tp);
                let w = coils.w[k];
                let b = coils.bins[k];
                for j in 0..3 {
                    out[3 * b + j] += w * (v1[j] / f + v2[j] * g);
                }
            }
            out
        })
        .collect();
    let ns = rrs.len();
    let mut g = Mat::zeros(nc, 3 * ns);
    for (si, col) in cols.iter().enumerate() {
        for c in 0..nc {
            for j in 0..3 {
                g.data[c * 3 * ns + 3 * si + j] = col[3 * c + j] * MAG_FACTOR;
            }
        }
    }
    g
}

/// Fit a sphere to a set of points (least squares). Returns (center, radius).
pub fn fit_sphere(pts: &[V3]) -> (V3, f64) {
    // linear LS: x^2+y^2+z^2 = 2ax+2by+2cz + d
    let mut ata = [[0.0f64; 4]; 4];
    let mut atb = [0.0f64; 4];
    for p in pts {
        let row = [2.0 * p[0], 2.0 * p[1], 2.0 * p[2], 1.0];
        let b = dot(*p, *p);
        for i in 0..4 {
            for j in 0..4 {
                ata[i][j] += row[i] * row[j];
            }
            atb[i] += row[i] * b;
        }
    }
    let inv = invert4(&ata);
    let mut x = [0.0; 4];
    for i in 0..4 {
        for j in 0..4 {
            x[i] += inv[i][j] * atb[j];
        }
    }
    let c = [x[0], x[1], x[2]];
    let r = (x[3] + dot(c, c)).max(0.0).sqrt();
    (c, r)
}

/// A BEM conductor model (surfaces ordered outermost first, as in MNE).
pub struct BemModel {
    pub surfs: Vec<Surface>,
    pub sigma: Vec<f64>,
    pub source_mult: Vec<f64>,
    pub field_mult: Vec<f64>,
    pub gamma: Vec<Vec<f64>>,
    /// LU of the collocation matrix (np_tot x np_tot)
    lu: Mat,
    piv: Vec<usize>,
}

fn calc_beta(rk: V3, rk_norm: f64, rk1: V3, rk1_norm: f64) -> f64 {
    let rkk1 = sub(rk1, rk);
    let size = norm(rkk1);
    let rkk1 = scale(rkk1, 1.0 / size);
    let num = rk_norm + dot(rk, rkk1);
    let den = rk1_norm + dot(rk1, rkk1);
    (num / den).ln() / size
}

/// Linear potential coefficients from one triangle to a field point.
fn lin_pot_coeff(fro: V3, tri_rr: [V3; 3], tri_nn: V3, tri_area: f64) -> [f64; 3] {
    let v1 = sub(tri_rr[0], fro);
    let v2 = sub(tri_rr[1], fro);
    let v3 = sub(tri_rr[2], fro);
    let triple = dot(cross(v1, v2), v3);
    let mut l1 = norm(v1);
    let mut l2 = norm(v2);
    let mut l3 = norm(v3);
    let ss = l1 * l2 * l3 + dot(v1, v2) * l3 + dot(v1, v3) * l2 + dot(v2, v3) * l1;
    let solid = triple.atan2(ss);
    let bad = solid.abs() < PI / 1e6;
    if bad {
        l1 = 1.0;
        l2 = 1.0;
        l3 = 1.0;
        let _ = (l1, l2, l3);
        return [0.0; 3];
    }
    let beta = [calc_beta(v1, l1, v2, l2), calc_beta(v2, l2, v3, l3), calc_beta(v3, l3, v1, l1)];
    let vec_omega = add(add(scale(v1, beta[2] - beta[0]), scale(v2, beta[0] - beta[1])), scale(v3, beta[1] - beta[2]));
    let area2 = 2.0 * tri_area;
    let n2 = 1.0 / (area2 * area2);
    let yys = [v1, v2, v3];
    let idx = [0usize, 1, 2, 0, 2];
    let mut omega = [0.0; 3];
    for k in 0..3 {
        let km1 = if k == 0 { 4 } else { k - 1 }; // python idx[k-1] with k-1=-1 -> idx[-1]=2
        let a = yys[idx[km1]];
        let b = yys[idx[k + 1]];
        let diff = sub(a, b);
        let zdots = dot(cross(b, a), tri_nn);
        omega[k] = -n2 * (area2 * zdots * 2.0 * solid - triple * dot(diff, vec_omega));
    }
    omega
}

fn bem_lin_pot_coeff(surfs: &[Surface]) -> Mat {
    let nps: Vec<usize> = surfs.iter().map(|s| s.rr.len()).collect();
    let np_tot: usize = nps.iter().sum();
    let mut offsets = vec![0usize];
    for n in &nps {
        offsets.push(offsets.last().unwrap() + n);
    }
    let mut coeff = Mat::zeros(np_tot, np_tot);
    for (s1, surf1) in surfs.iter().enumerate() {
        // rows belonging to surf1, computed in parallel
        let rows: Vec<Vec<f64>> = (0..nps[s1])
            .into_par_iter()
            .map(|j| {
                let mut row = vec![0.0; np_tot];
                let fro = surf1.rr[j];
                for (s2, surf2) in surfs.iter().enumerate() {
                    let off = offsets[s2];
                    for (k, tri) in surf2.tris.iter().enumerate() {
                        if s1 == s2 && (tri[0] == j || tri[1] == j || tri[2] == j) {
                            continue;
                        }
                        let c = lin_pot_coeff(fro, [surf2.rr[tri[0]], surf2.rr[tri[1]], surf2.rr[tri[2]]], surf2.tri_nn[k], surf2.tri_area[k]);
                        for v in 0..3 {
                            row[off + tri[v]] -= c[v];
                        }
                    }
                }
                row
            })
            .collect();
        for (j, row) in rows.into_iter().enumerate() {
            coeff.row_mut(offsets[s1] + j).copy_from_slice(&row);
        }
        // auto-element correction on the diagonal block
        let off = offsets[s1];
        let n = nps[s1];
        for j in 0..n {
            let r = off + j;
            let mut sum = 0.0;
            for c in off..off + n {
                sum += coeff.at(r, c);
            }
            let mut miss = 2.0 * PI - sum;
            let n_memb = surf1.neighbor_tri[j].len().max(1);
            coeff.set(r, r, miss / 2.0);
            miss /= 4.0 * n_memb as f64;
            for &ti in &surf1.neighbor_tri[j] {
                let t = surf1.tris[ti];
                for &v in &t {
                    if v != j {
                        let c = off + v;
                        let cur = coeff.at(r, c);
                        coeff.set(r, c, cur + miss);
                    }
                }
            }
        }
    }
    coeff
}

impl BemModel {
    /// Build and solve a BEM model. `surfs` outermost first (for MEG a single inner-skull surface).
    pub fn new(surfs: Vec<Surface>, conductivities: &[f64]) -> Self {
        assert_eq!(surfs.len(), conductivities.len());
        let mut sigma = vec![0.0];
        sigma.extend_from_slice(conductivities);
        let ns = surfs.len();
        let source_mult: Vec<f64> = (0..ns).map(|i| 2.0 / (sigma[i + 1] + sigma[i])).collect();
        let field_mult: Vec<f64> = (0..ns).map(|i| sigma[i + 1] - sigma[i]).collect();
        let gamma: Vec<Vec<f64>> = (0..ns)
            .map(|i| (0..ns).map(|j| (sigma[j + 1] - sigma[j]) / (sigma[i + 1] + sigma[i])).collect())
            .collect();
        let mut coeff = bem_lin_pot_coeff(&surfs);
        // multi solution matrix: I + defl - coeff * gamma/(2π)
        let nps: Vec<usize> = surfs.iter().map(|s| s.rr.len()).collect();
        let n_tot: usize = nps.iter().sum();
        let defl = 1.0 / n_tot as f64;
        let mut offsets = vec![0usize];
        for n in &nps {
            offsets.push(offsets.last().unwrap() + n);
        }
        let pi2 = 1.0 / (2.0 * PI);
        for s1 in 0..ns {
            for s2 in 0..ns {
                let mult = pi2 * gamma[s1][s2];
                for r in offsets[s1]..offsets[s1 + 1] {
                    for c in offsets[s2]..offsets[s2 + 1] {
                        let v = defl - coeff.at(r, c) * mult;
                        coeff.set(r, c, v);
                    }
                }
            }
        }
        for i in 0..n_tot {
            let v = coeff.at(i, i) + 1.0;
            coeff.set(i, i, v);
        }
        // we need X = C @ inv(M); factor M^T so that M^T X^T = C^T
        let mut mt = coeff.t();
        let piv = lu_factor(&mut mt);
        BemModel { surfs, sigma: conductivities.to_vec(), source_mult, field_mult, gamma, lu: mt, piv }
    }

    /// Precompute the coil-specific BEM solution (n_coils x n_bem_vertices), already
    /// multiplied by the source multipliers / (4π).
    pub fn specify_coils(&self, coils: &PackedCoils) -> Mat {
        let nc = coils.n_coils;
        let n_tot: usize = self.surfs.iter().map(|s| s.rr.len()).sum();
        let mut cmat = Mat::zeros(nc, n_tot);
        let mut off = 0;
        for (si, surf) in self.surfs.iter().enumerate() {
            let c = lin_field_coeff(surf, coils);
            let fm = self.field_mult[si];
            for r in 0..nc {
                for v in 0..surf.rr.len() {
                    cmat.data[r * n_tot + off + v] = c.at(r, v) * fm;
                }
            }
            off += surf.rr.len();
        }
        // sol = cmat @ inv(M)  ->  M^T sol^T = cmat^T
        let solt = lu_solve(&self.lu, &self.piv, &cmat.t());
        let mut sol = solt.t();
        // mults
        let mut mults = vec![];
        for (si, s) in self.surfs.iter().enumerate() {
            for _ in 0..s.rr.len() {
                mults.push(self.source_mult[si] / (4.0 * PI));
            }
        }
        sol.scale_cols(&mults);
        sol
    }

    /// MEG forward field for sources rrs (gain n_coils x 3n), using a coil solution
    /// from `specify_coils`.
    pub fn meg_field(&self, rrs: &[V3], coils: &PackedCoils, coil_sol: &Mat) -> Mat {
        let nc = coils.n_coils;
        let bem_rr: Vec<V3> = self.surfs.iter().flat_map(|s| s.rr.iter().cloned()).collect();
        let nb = bem_rr.len();
        let ns = rrs.len();
        let cols: Vec<[Vec<f64>; 3]> = rrs
            .par_iter()
            .map(|rr| {
                // infinite-medium potentials at BEM vertices, 3 directions
                let mut v0 = [vec![0.0; nb], vec![0.0; nb], vec![0.0; nb]];
                for (v, b) in bem_rr.iter().enumerate() {
                    let d = sub(*b, *rr);
                    let mut dn = dot(d, d);
                    dn *= dn.sqrt();
                    if dn == 0.0 {
                        dn = 1.0;
                    }
                    for j in 0..3 {
                        v0[j][v] = d[j] / dn;
                    }
                }
                let mut out = [vec![0.0; nc], vec![0.0; nc], vec![0.0; nc]];
                for c in 0..nc {
                    let srow = coil_sol.row(c);
                    for j in 0..3 {
                        out[j][c] = vdot(&v0[j], srow);
                    }
                }
                // primary currents
                for k in 0..coils.rmag.len() {
                    let d = sub(coils.rmag[k], *rr);
                    let mut dn = dot(d, d);
                    dn *= dn.sqrt();
                    if dn == 0.0 {
                        dn = 1.0;
                    }
                    let cm = coils.cosmag[k];
                    let x = [d[1] * cm[2] - d[2] * cm[1], d[2] * cm[0] - d[0] * cm[2], d[0] * cm[1] - d[1] * cm[0]];
                    let w = coils.w[k] / dn;
                    let b = coils.bins[k];
                    for j in 0..3 {
                        out[j][b] += x[j] * w;
                    }
                }
                out
            })
            .collect();
        let mut g = Mat::zeros(nc, 3 * ns);
        for (si, col) in cols.iter().enumerate() {
            for c in 0..nc {
                for j in 0..3 {
                    g.data[c * 3 * ns + 3 * si + j] = col[j][c] * MAG_FACTOR;
                }
            }
        }
        g
    }
}

/// Field coefficients (Mosher 1999 eq. 35) for one BEM surface: n_coils x n_vertices.
fn lin_field_coeff(surf: &Surface, coils: &PackedCoils) -> Mat {
    let nc = coils.n_coils;
    let nv = surf.rr.len();
    let npts = coils.rmag.len();
    // per-vertex: den[v][p] = 3 |rmag_p - rr_v|^3
    let wcos: Vec<V3> = coils.cosmag.iter().zip(coils.w.iter()).map(|(c, w)| scale(*c, *w)).collect();
    // accumulate per vertex over triangles: sum_t area_t * (diff_vp x n_t) . wcos_p / den_vp
    // = (diff_vp x (sum_t area_t n_t)) . wcos_p / den_vp   (linear in n_t)
    let mut an = vec![[0.0; 3]; nv];
    for (ti, t) in surf.tris.iter().enumerate() {
        let a = scale(surf.tri_nn[ti], surf.tri_area[ti]);
        for &v in t {
            an[v] = add(an[v], a);
        }
    }
    let colsv: Vec<Vec<f64>> = (0..nv)
        .into_par_iter()
        .map(|v| {
            let mut col = vec![0.0; nc];
            let rv = surf.rr[v];
            for p in 0..npts {
                let diff = sub(coils.rmag[p], rv);
                let mut den = dot(diff, diff);
                den *= den.sqrt();
                den *= 3.0;
                let c = cross(diff, an[v]);
                col[coils.bins[p]] += dot(c, wcos[p]) / den;
            }
            col
        })
        .collect();
    let mut m = Mat::zeros(nc, nv);
    for v in 0..nv {
        for c in 0..nc {
            m.data[c * nv + v] = colsv[v][c];
        }
    }
    m
}
