//! Distributed inverse solutions: MNE, dSPM, sLORETA (port of MNE-Python's
//! make_inverse_operator / prepare_inverse_operator / _assemble_kernel), eLORETA,
//! and the LCMV beamformer (unit-noise-gain, max-power orientation).

use crate::cov::{whitener, PreparedCov};
use crate::geom::*;
use crate::linalg::{eigh, eigh3, inv3, pinv_sym, svd_thin, Mat};
use rayon::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Method {
    MNE,
    DSPM,
    SLORETA,
    ELORETA,
}

impl Method {
    pub fn parse(s: &str) -> Method {
        match s.to_lowercase().as_str() {
            "mne" => Method::MNE,
            "sloreta" => Method::SLORETA,
            "eloreta" => Method::ELORETA,
            _ => Method::DSPM,
        }
    }
}

/// Orthonormal basis (t1, t2, n) with n the given normal (MNE `_normal_orth`).
pub fn normal_orth(nn: V3) -> [V3; 3] {
    let n = normalize(nn);
    // MNE: uses Householder-like construction; any orthonormal tangent pair works
    // for isotropic loose priors.
    let a = if n[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let t1 = normalize(cross(a, n));
    let t2 = cross(n, t1);
    [t1, t2, n]
}

pub struct InverseOperator {
    pub n_src: usize,
    pub n_chan: usize,
    pub proj: Mat,
    pub whitener: Mat,
    pub eigen_fields: Mat, // r x nch  (U^T)
    pub sing: Vec<f64>,
    pub eigen_leads: Mat, // 3n x r  (V)
    pub source_cov: Vec<f64>,
    pub loose: f64,
    pub bases: Vec<[V3; 3]>, // per source orientation basis (rows: t1, t2, n)
    pub depth_prior: Vec<f64>,
    /// Sources [0, n_surf) are surface (loose orientation); [n_surf, n_src)
    /// are volume sources with free orientation (MNE mixed source space).
    pub n_surf: usize,
}

pub struct InverseParams {
    pub loose: f64,
    pub depth: Option<f64>,
    pub depth_limit: f64,
    /// Optional per-source variance weights (fMRI-weighted minimum norm, Liu et al. 1998; MNE-C
    /// `mne_inverse_operator --fmri`): multiplied into the depth-weighted source covariance before
    /// the orientation prior and the trace normalization. Typically 1 inside fMRI-active cortex and
    /// a reduced value (0.1) elsewhere.
    pub weights: Option<Vec<f64>>,
}

impl Default for InverseParams {
    fn default() -> Self {
        InverseParams { loose: 0.2, depth: Some(0.8), depth_limit: 10.0, weights: None }
    }
}

/// Rotate a free-orientation gain (xyz per source) into per-source bases.
pub fn rotate_gain(g: &Mat, bases: &[[V3; 3]]) -> Mat {
    let nch = g.rows;
    let ns = bases.len();
    let mut out = Mat::zeros(nch, 3 * ns);
    out.data.par_chunks_mut(3 * ns).enumerate().for_each(|(c, orow)| {
        let row = g.row(c);
        for s in 0..ns {
            let gx = [row[3 * s], row[3 * s + 1], row[3 * s + 2]];
            for k in 0..3 {
                orow[3 * s + k] = dot(gx, bases[s][k]);
            }
        }
    });
    out
}

/// Make an inverse operator.
/// - `gain`: n_chan x 3n free-orientation gain (MRI/head xyz basis) for the good channels
/// - `normals`: per-source surface normals (same frame), or None for volume sources (free ori).
///   A mixed source space passes fewer normals than sources: the first `normals.len()` sources are
///   surface sources (loose orientation), the rest volume sources (free orientation, loose = 1),
///   like MNE's `loose=dict(surface=loose, volume=1.0)`.
/// - `depth_chs`: channel indices (rows of gain) to use for depth weighting (e.g. gradiometers)
pub fn make_inverse_operator(
    gain: &Mat,
    normals: Option<&[V3]>,
    noise: &PreparedCov,
    proj: &Mat,
    depth_chs: &[usize],
    params: &InverseParams,
) -> InverseOperator {
    let nch = gain.rows;
    let ns = gain.cols / 3;
    const EYE: [V3; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let (bases, loose, n_surf) = match normals {
        Some(nn) => {
            let n_surf = nn.len().min(ns);
            let mut b: Vec<[V3; 3]> = nn[..n_surf].iter().map(|n| normal_orth(*n)).collect();
            b.resize(ns, EYE);
            (b, params.loose, n_surf)
        }
        None => (vec![EYE; ns], 1.0, 0),
    };
    let g_rot = if n_surf > 0 { rotate_gain(gain, &bases) } else { gain.clone() };
    // depth prior (spectral norm of 3x3 Gram per source, restricted channels)
    let mut depth_prior = vec![1.0; 3 * ns];
    if let Some(exp) = params.depth {
        let gd = g_rot.select_rows(depth_chs);
        let d: Vec<f64> = (0..ns)
            .into_par_iter()
            .map(|s| {
                let mut m = [[0.0; 3]; 3];
                for r in 0..gd.rows {
                    let row = gd.row(r);
                    for i in 0..3 {
                        for j in 0..3 {
                            m[i][j] += row[3 * s + i] * row[3 * s + j];
                        }
                    }
                }
                let (vals, _) = eigh3(&m);
                vals[2]
            })
            .collect();
        let mut w: Vec<f64> = d.iter().map(|&v| 1.0 / v.max(1e-300)).collect();
        let mut ws = w.clone();
        ws.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let weight_limit = params.depth_limit * params.depth_limit;
        let mut limit = *ws.last().unwrap();
        if ws[ws.len() - 1] > weight_limit * ws[0] {
            if let Some(ind) = ws.iter().position(|&v| v > weight_limit * ws[0]) {
                limit = ws[ind];
            }
        }
        for v in w.iter_mut() {
            *v = (*v / limit).min(1.0);
        }
        for s in 0..ns {
            let p = w[s].powf(exp);
            for k in 0..3 {
                depth_prior[3 * s + k] = p;
            }
        }
    }
    if let Some(w) = &params.weights {
        for s in 0..ns {
            let ws = w.get(s).copied().unwrap_or(1.0);
            for k in 0..3 {
                depth_prior[3 * s + k] *= ws;
            }
        }
    }
    // orientation prior
    let mut source_std: Vec<f64> = depth_prior.clone();
    if loose < 1.0 {
        for s in 0..n_surf {
            source_std[3 * s] *= loose;
            source_std[3 * s + 1] *= loose;
        }
    }
    for v in source_std.iter_mut() {
        *v = v.sqrt();
    }
    let w = whitener(noise);
    let mut gw = w.matmul(&g_rot);
    gw.scale_cols(&source_std);
    let trace = gw.frob2();
    let n_nzero = noise.eig.iter().filter(|&&e| e > 0.0).count() as f64;
    let scale = (n_nzero / trace).sqrt();
    for v in source_std.iter_mut() {
        *v *= scale;
    }
    for v in gw.data.iter_mut() {
        *v *= scale;
    }
    let (u, s, vt) = svd_thin(&gw, 1e-12);
    let source_cov: Vec<f64> = source_std.iter().map(|v| v * v).collect();
    InverseOperator {
        n_src: ns,
        n_chan: nch,
        proj: proj.clone(),
        whitener: w,
        eigen_fields: u.t(),
        sing: s,
        eigen_leads: vt.t(),
        source_cov,
        loose,
        bases,
        depth_prior,
        n_surf,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PickOri {
    /// combine the three components (vector norm) -> positive amplitudes
    Norm,
    /// signed component normal to the cortex (loose surface operators only)
    Normal,
}

/// A ready-to-apply imaging kernel.
pub struct Kernel {
    /// rows: 3n (if combine) or n (normal pick; volume sources of a mixed
    /// space keep their three rows after the surface rows)
    pub k: Mat,
    pub noise_norm: Option<Vec<f64>>, // per source
    pub combine: bool,
    pub n_src: usize,
    /// first volume source (== n_src without volume sources)
    pub split: usize,
}

impl InverseOperator {
    fn pick_kernel(&self, k: Mat, noise_norm: Option<Vec<f64>>, pick: PickOri) -> Kernel {
        let ns = self.n_src;
        let split = self.n_surf.min(ns);
        match pick {
            PickOri::Norm => Kernel { k, noise_norm, combine: true, n_src: ns, split: ns },
            PickOri::Normal => {
                // surface sources: the component normal to the cortex; volume
                // sources (no normal) keep x, y, z and are combined on apply
                let mut idx: Vec<usize> = (0..split).map(|s| 3 * s + 2).collect();
                idx.extend(3 * split..3 * ns);
                Kernel { k: k.select_rows(&idx), noise_norm, combine: false, n_src: ns, split }
            }
        }
    }
    pub fn kernel(&self, lambda2: f64, method: Method, pick: PickOri) -> Kernel {
        self.kernel_nave(lambda2, method, pick, 1.0)
    }
    /// Kernel for data averaged over `nave` trials (noise covariance scaled by 1/nave).
    pub fn kernel_nave(&self, lambda2: f64, method: Method, pick: PickOri, nave: f64) -> Kernel {
        let r = self.sing.len();
        let reginv: Vec<f64> = self.sing.iter().map(|&s| if s > 0.0 { s / (s * s + lambda2) } else { 0.0 }).collect();
        // trans = diag(reginv) * eigen_fields * whitener * proj
        let wp = self.whitener.matmul(&self.proj);
        let mut trans = self.eigen_fields.matmul(&wp); // r x nch
        trans.scale_rows(&reginv);
        let ns = self.n_src;
        let (leads, src_cov) = if method == Method::ELORETA {
            // handled separately
            return self.eloreta_kernel(lambda2, pick);
        } else {
            (&self.eigen_leads, &self.source_cov)
        };
        let mut k = leads.matmul(&trans); // 3n x nch
        let sq: Vec<f64> = src_cov.iter().map(|v| v.sqrt()).collect();
        k.scale_rows(&sq);
        let noise_norm = match method {
            Method::MNE | Method::ELORETA => None,
            Method::DSPM | Method::SLORETA => {
                let nw: Vec<f64> = if method == Method::DSPM {
                    reginv.clone()
                } else {
                    reginv.iter().zip(self.sing.iter()).map(|(ri, s)| ri * (1.0 + s * s / lambda2).sqrt()).collect()
                };
                let nn: Vec<f64> = (0..3 * ns)
                    .into_par_iter()
                    .map(|row| {
                        let l = leads.row(row);
                        let sc = src_cov[row].sqrt();
                        let mut acc = 0.0;
                        for j in 0..r {
                            let v = sc * l[j] * nw[j];
                            acc += v * v;
                        }
                        acc
                    })
                    .collect();
                // combine_xyz over the three components
                Some((0..ns).map(|s| nave.sqrt() / (nn[3 * s] + nn[3 * s + 1] + nn[3 * s + 2]).sqrt()).collect())
            }
        };
        self.pick_kernel(k, noise_norm, pick)
    }

    /// eLORETA, a port of MNE's `_compute_eloreta` (independent orientation weights).
    fn eloreta_kernel(&self, lambda2: f64, pick: PickOri) -> Kernel {
        let ns = self.n_src;
        let n_nzero = self.sing.len();
        // G = U S V^T / sqrt(source_cov)
        let mut us = self.eigen_fields.t();
        us.scale_cols(&self.sing);
        let mut g = us.matmul(&self.eigen_leads.t());
        let inv_std: Vec<f64> = self.source_cov.iter().map(|v| if *v > 0.0 { 1.0 / v.sqrt() } else { 0.0 }).collect();
        g.scale_cols(&inv_std);
        let nch = g.rows;
        let lp = if self.loose < 1.0 { self.loose.sqrt() } else { 1.0 };
        let n_surf = self.n_surf.min(ns);
        let sstd_of = |s: usize| -> [f64; 3] { if s < n_surf { [lp, lp, 1.0] } else { [1.0, 1.0, 1.0] } };
        let src_std: Vec<f64> = (0..3 * ns).map(|i| sstd_of(i / 3)[i % 3]).collect();
        g.scale_cols(&src_std);
        let mut r: Vec<[[f64; 3]; 3]> = vec![[[0.0; 3]; 3]; ns];
        for (s, rs) in r.iter_mut().enumerate() {
            let sstd = sstd_of(s);
            for i in 0..3 {
                rs[i][i] = sstd[i] * sstd[i];
            }
        }
        // G R G^T with normalization
        let normalize_r = |g: &Mat, r: &mut Vec<[[f64; 3]; 3]>| -> Mat {
            let mut rgt = Mat::zeros(nch, 3 * ns); // (G R) laid out nch x 3n
            rgt.data.par_chunks_mut(3 * ns).enumerate().for_each(|(c, orow)| {
                let row = g.row(c);
                for s in 0..ns {
                    for i in 0..3 {
                        let mut v = 0.0;
                        for j in 0..3 {
                            v += row[3 * s + j] * r[s][j][i];
                        }
                        orow[3 * s + i] = v;
                    }
                }
            });
            let mut grg = rgt.matmul_t(g);
            let norm = grg.trace() / n_nzero as f64;
            for v in grg.data.iter_mut() {
                *v /= norm;
            }
            for rs in r.iter_mut() {
                for row in rs.iter_mut() {
                    for v in row.iter_mut() {
                        *v /= norm;
                    }
                }
            }
            grg
        };
        let sym_pow = |m: &[[f64; 3]; 3], p: f64| -> [[f64; 3]; 3] {
            let (vals, vecs) = eigh3(m);
            let smax = vals.iter().cloned().fold(0.0f64, |a, b| a.max(b.abs()));
            let mut out = [[0.0; 3]; 3];
            for k in 0..3 {
                let e = vals[k].abs();
                if e > smax * 1e-7 && e > 0.0 {
                    let w = e.powf(p);
                    for i in 0..3 {
                        for j in 0..3 {
                            out[i][j] += vecs[i][k] * w * vecs[j][k];
                        }
                    }
                }
            }
            out
        };
        let mut grg = normalize_r(&g, &mut r);
        for _ in 0..20 {
            let (vals, vecs) = crate::linalg::eigh(&grg);
            let mut order: Vec<usize> = (0..nch).collect();
            order.sort_by(|&a, &b| vals[b].abs().partial_cmp(&vals[a].abs()).unwrap());
            let mut nmat = Mat::zeros(nch, nch);
            for &k in order.iter().take(n_nzero) {
                let sv = vals[k].abs();
                if sv <= 0.0 {
                    continue;
                }
                let w = 1.0 / (sv + lambda2);
                for i in 0..nch {
                    let vi = vecs.at(i, k) * w;
                    for j in 0..nch {
                        nmat.data[i * nch + j] += vi * vecs.at(j, k);
                    }
                }
            }
            let ng = nmat.matmul(&g); // nch x 3n
            let r_last = r.clone();
            let new_r: Vec<[[f64; 3]; 3]> = (0..ns)
                .into_par_iter()
                .map(|s| {
                    let mut m = [[0.0; 3]; 3];
                    for c in 0..nch {
                        let gr = g.row(c);
                        let hr = ng.row(c);
                        for i in 0..3 {
                            for j in 0..3 {
                                m[i][j] += gr[3 * s + i] * hr[3 * s + j];
                            }
                        }
                    }
                    let mut rs = sym_pow(&m, -0.5);
                    let sstd = sstd_of(s);
                    for i in 0..3 {
                        for j in 0..3 {
                            rs[i][j] *= sstd[i] * sstd[j];
                        }
                    }
                    rs
                })
                .collect();
            r = new_r;
            grg = normalize_r(&g, &mut r);
            let mut num = 0.0;
            let mut den = 0.0;
            for s in 0..ns {
                for i in 0..3 {
                    for j in 0..3 {
                        num += (r[s][i][j] - r_last[s][i][j]).powi(2);
                        den += r_last[s][i][j].powi(2);
                    }
                }
            }
            if (num / den).sqrt() < 1e-6 {
                break;
            }
        }
        // undo biasing, renormalize
        let inv_sstd: Vec<f64> = src_std.iter().map(|v| 1.0 / v).collect();
        g.scale_cols(&inv_sstd);
        let _ = normalize_r(&g, &mut r);
        let r_sqrt: Vec<[[f64; 3]; 3]> = r.iter().map(|m| sym_pow(m, 0.5)).collect();
        // A = G R^1/2 (blockwise)
        let mut a = Mat::zeros(nch, 3 * ns);
        a.data.par_chunks_mut(3 * ns).enumerate().for_each(|(c, orow)| {
            let row = g.row(c);
            for s in 0..ns {
                for i in 0..3 {
                    let mut v = 0.0;
                    for j in 0..3 {
                        v += row[3 * s + j] * r_sqrt[s][j][i];
                    }
                    orow[3 * s + i] = v;
                }
            }
        });
        let (u, sing, vt) = svd_thin(&a, 1e-12);
        let reginv: Vec<f64> = sing.iter().map(|&s| if s > 0.0 { s / (s * s + lambda2) } else { 0.0 }).collect();
        // eigen_leads = (Vt R^1/2)^T : 3n x r
        let rr_ = vt.rows;
        let mut leads = Mat::zeros(3 * ns, rr_);
        for k in 0..rr_ {
            let v = vt.row(k);
            for s in 0..ns {
                for i in 0..3 {
                    let mut x = 0.0;
                    for j in 0..3 {
                        x += v[3 * s + j] * r_sqrt[s][j][i];
                    }
                    leads.data[(3 * s + i) * rr_ + k] = x;
                }
            }
        }
        let wp = self.whitener.matmul(&self.proj);
        let mut trans = u.t().matmul(&wp);
        trans.scale_rows(&reginv);
        let k = leads.matmul(&trans);
        self.pick_kernel(k, None, pick)
    }
}

impl Kernel {
    /// Apply to data (nch x nt, f32 channel-major). Returns n_src x nt.
    pub fn apply(&self, data: &[f32], nt: usize) -> Vec<f32> {
        let nch = self.k.cols;
        let ns = self.n_src;
        let mut out = vec![0f32; ns * nt];
        let k = &self.k;
        out.par_chunks_mut(nt).enumerate().for_each(|(s, orow)| {
            if self.combine {
                let mut acc = vec![[0.0f64; 3]; nt];
                for j in 0..3 {
                    let kr = k.row(3 * s + j);
                    for c in 0..nch {
                        let w = kr[c];
                        if w == 0.0 {
                            continue;
                        }
                        let d = &data[c * nt..(c + 1) * nt];
                        for t in 0..nt {
                            acc[t][j] += w * d[t] as f64;
                        }
                    }
                }
                let nn = self.noise_norm.as_ref().map(|v| v[s]).unwrap_or(1.0);
                for t in 0..nt {
                    let a = acc[t];
                    orow[t] = ((a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt() * nn) as f32;
                }
            } else if s >= self.split {
                // volume source of a mixed space: three rows after the surface rows, combined
                let base = self.split + 3 * (s - self.split);
                let mut acc = vec![[0.0f64; 3]; nt];
                for j in 0..3 {
                    let kr = k.row(base + j);
                    for c in 0..nch {
                        let w = kr[c];
                        if w == 0.0 {
                            continue;
                        }
                        let d = &data[c * nt..(c + 1) * nt];
                        for t in 0..nt {
                            acc[t][j] += w * d[t] as f64;
                        }
                    }
                }
                let nn = self.noise_norm.as_ref().map(|v| v[s]).unwrap_or(1.0);
                for t in 0..nt {
                    let a = acc[t];
                    orow[t] = ((a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt() * nn) as f32;
                }
            } else {
                let kr = k.row(s);
                let mut acc = vec![0.0f64; nt];
                for c in 0..nch {
                    let w = kr[c];
                    if w == 0.0 {
                        continue;
                    }
                    let d = &data[c * nt..(c + 1) * nt];
                    for t in 0..nt {
                        acc[t] += w * d[t] as f64;
                    }
                }
                let nn = self.noise_norm.as_ref().map(|v| v[s]).unwrap_or(1.0);
                for t in 0..nt {
                    orow[t] = (acc[t] * nn) as f32;
                }
            }
        });
        out
    }
    /// Effective linear operator rows for signed output (n_src x nch). Only for non-combined
    /// kernels without volume sources.
    pub fn signed_matrix(&self) -> Mat {
        let mut k = self.k.select_rows(&(0..self.split).collect::<Vec<_>>());
        if let Some(nn) = &self.noise_norm {
            k.scale_rows(&nn[..self.split]);
        }
        k
    }
    /// Noise-normalized operator rows of source `s`: one row (signed, normal pick) or
    /// three rows (x, y, z / loose components) for combined or volume sources.
    pub fn source_rows(&self, s: usize) -> Vec<Vec<f64>> {
        let nn = self.noise_norm.as_ref().map(|v| v[s]).unwrap_or(1.0);
        let rows: Vec<usize> = if self.combine {
            (3 * s..3 * s + 3).collect()
        } else if s >= self.split {
            let b = self.split + 3 * (s - self.split);
            (b..b + 3).collect()
        } else {
            vec![s]
        };
        rows.iter().map(|&r| self.k.row(r).iter().map(|v| v * nn).collect()).collect()
    }
}

/// LCMV beamformer (unit-noise-gain, max-power orientation, signs aligned with normals).
/// `gain`: nch x 3n; `data_cov`, `noise_w` (whitener incl. projection) nch x nch.
/// `rank`: number of eigenvalues kept when inverting the regularised whitened
/// data covariance (MNE `_reg_pinv` with the info rank; None = full).
/// Returns filters W (n x nch) such that s = W x.
pub fn lcmv(gain: &Mat, data_cov: &Mat, noise_w: &Mat, normals: Option<&[V3]>, reg: f64, rank: Option<usize>) -> Mat {
    let ns = gain.cols / 3;
    let gw = noise_w.matmul(gain);
    let cw = noise_w.matmul(data_cov).matmul(&noise_w.t());
    let n = cw.rows;
    let mut cr = cw.clone();
    let tr = cw.trace() / n as f64;
    for i in 0..n {
        let v = cr.at(i, i) + reg * tr;
        cr.set(i, i, v);
    }
    let cinv = match rank {
        Some(r) => {
            let (vals, vecs) = eigh(&cr);
            let mut ci = Mat::zeros(n, n);
            for k in (0..n).rev().take(r.min(n)) {
                if vals[k] <= 0.0 {
                    continue;
                }
                let iv = 1.0 / vals[k];
                for i in 0..n {
                    let a = vecs.at(i, k) * iv;
                    for j in 0..n {
                        ci.data[i * n + j] += a * vecs.at(j, k);
                    }
                }
            }
            ci
        }
        None => pinv_sym(&cr, 1e-10),
    };
    let cinv2 = cinv.matmul(&cinv);
    let cig = cinv.matmul(&gw); // nch x 3n
    let ci2g = cinv2.matmul(&gw);
    let rows: Vec<Vec<f64>> = (0..ns)
        .into_par_iter()
        .map(|s| {
            let mut a = [[0.0; 3]; 3];
            let mut b = [[0.0; 3]; 3];
            for c in 0..n {
                let g = gw.row(c);
                let h1 = cig.row(c);
                let h2 = ci2g.row(c);
                for i in 0..3 {
                    for j in 0..3 {
                        a[i][j] += g[3 * s + i] * h1[3 * s + j];
                        b[i][j] += g[3 * s + i] * h2[3 * s + j];
                    }
                }
            }
            // generalized eig: max eta^T a eta / eta^T b eta (MNE: eig of b^-1 a).
            // Symmetric form: b = L L^T, eig of L^-1 a L^-T, eta = L^-T v.
            let l = chol3(&b);
            let li = inv3(&l);
            let mut m = [[0.0; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    for k in 0..3 {
                        for q in 0..3 {
                            m[i][j] += li[i][k] * a[k][q] * li[j][q];
                        }
                    }
                }
            }
            let (vals, vecs) = eigh3(&m);
            let imax = (0..3).max_by(|&x, &y| vals[x].abs().partial_cmp(&vals[y].abs()).unwrap()).unwrap();
            let v = [vecs[0][imax], vecs[1][imax], vecs[2][imax]];
            let mut e = [0.0; 3];
            for i in 0..3 {
                for k in 0..3 {
                    e[i] += li[k][i] * v[k];
                }
            }
            let mut eta = normalize(e);
            if let Some(nn) = normals {
                if dot(eta, nn[s]) < 0.0 {
                    eta = scale(eta, -1.0);
                }
            }
            // filter
            let mut wv = vec![0.0; n];
            for c in 0..n {
                let h = cig.row(c);
                wv[c] = h[3 * s] * eta[0] + h[3 * s + 1] * eta[1] + h[3 * s + 2] * eta[2];
            }
            // unit-noise-gain normalization: w / sqrt(w^T w) (whitened noise = I)
            let nrm = wv.iter().map(|v| v * v).sum::<f64>().sqrt();
            for v in wv.iter_mut() {
                *v /= nrm;
            }
            wv
        })
        .collect();
    let mut w = Mat::zeros(ns, n);
    for (s, r) in rows.iter().enumerate() {
        w.row_mut(s).copy_from_slice(r);
    }
    w.matmul(noise_w)
}

/// Beamformer output power per source, diag(W C W^T), for real filters W
/// (DICS source power, MNE `apply_dics_csd` with real filters).
pub fn beam_power(w: &Mat, c: &Mat) -> Vec<f64> {
    let wc = w.matmul(c);
    (0..w.rows).into_par_iter().map(|s| crate::linalg::dot(wc.row(s), w.row(s))).collect()
}

/// Lower Cholesky factor of a symmetric positive-definite 3x3 matrix.
fn chol3(a: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut l = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..=i {
            let mut s = a[i][j];
            for k in 0..j {
                s -= l[i][k] * l[j][k];
            }
            l[i][j] = if i == j { s.max(1e-300).sqrt() } else { s / l[j][j] };
        }
    }
    l
}
