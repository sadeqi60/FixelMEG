//! Automatic electrode reconstruction on post-op CT (metal artefact) or post-op MRI (susceptibility void),
//! ported from FixeLead's `reconstructLeadsFromCT` / `selectLeadInliers` / `fitLeadPCA` (JavaScript) to Rust.
//!
//! The scan runs in pre-op MRI space (rigidly linked to the post-op image), so the fitted trajectory is not
//! distorted by the MNI warp; the caller supplies which hemisphere each point belongs to.

use super::volume::{transform_pt, Volume};
use rayon::prelude::*;

#[derive(Clone, Debug)]
pub struct LeadFit {
    /// distal tip, pre-op world mm
    pub tip: [f64; 3],
    /// unit vector tip -> entry
    pub dir: [f64; 3],
    pub n_points: usize,
    /// a straight run was found by RANSAC (otherwise PCA over all points)
    pub robust: bool,
    /// visible artefact length along the shaft, mm
    pub length_mm: f64,
}

/// Lead geometry. Contact centres are measured from the physical tip. Dimensions follow the OSS-DBS electrode
/// defaults; marker distances follow FixeLead.
#[derive(Clone, Copy, Debug)]
pub struct LeadModel {
    pub name: &'static str,
    pub tip_len: f64,
    pub contact_len: f64,
    pub spacing: f64,
    /// 'r' ring, 's' three segments
    pub levels: [char; 4],
    pub marker_mm: f64,
    pub radius: f64,
}

pub const LEAD_MODELS: [LeadModel; 5] = [
    LeadModel { name: "Boston Vercise Directed / Cartesia (1-3-3-1)", tip_len: 1.5, contact_len: 1.5, spacing: 0.5, levels: ['r', 's', 's', 'r'], marker_mm: 10.75, radius: 0.65 },
    LeadModel { name: "Abbott Infinity 6172 (1-3-3-1)", tip_len: 1.0, contact_len: 1.5, spacing: 0.5, levels: ['r', 's', 's', 'r'], marker_mm: 10.5, radius: 0.635 },
    LeadModel { name: "Medtronic SenSight B33005 (1-3-3-1)", tip_len: 1.0, contact_len: 1.5, spacing: 0.5, levels: ['r', 's', 's', 'r'], marker_mm: 10.25, radius: 0.68 },
    LeadModel { name: "Medtronic 3389 (1-1-1-1)", tip_len: 1.5, contact_len: 1.5, spacing: 0.5, levels: ['r', 'r', 'r', 'r'], marker_mm: 0.0, radius: 0.635 },
    LeadModel { name: "Medtronic 3387 (1-1-1-1)", tip_len: 1.5, contact_len: 1.5, spacing: 1.5, levels: ['r', 'r', 'r', 'r'], marker_mm: 0.0, radius: 0.635 },
];

impl LeadModel {
    pub fn by_name(n: &str) -> Option<&'static LeadModel> {
        LEAD_MODELS.iter().find(|m| m.name == n || m.name.starts_with(n))
    }
    /// distance of each contact level's centre from the tip
    pub fn level_offsets(&self) -> [f64; 4] {
        let mut o = [0.0; 4];
        for (i, v) in o.iter_mut().enumerate() {
            *v = self.tip_len + self.contact_len * 0.5 + i as f64 * (self.contact_len + self.spacing);
        }
        o
    }
}

/// (ring, arc) in degrees for FixeLead's lead basis (see orientation::lead_orthonormal_basis).
pub fn dir_to_ring_arc(d: [f64; 3]) -> (f64, f64) {
    let arc = d[0].clamp(-1.0, 1.0).asin().to_degrees();
    let ring = d[2].atan2(d[1]).to_degrees();
    (ring, arc)
}

/// Deterministic RANSAC line search: keeps the longest contiguous straight run (rejects extension wires,
/// loops, skull/dental metal). Points: [x, y, z, weight].
pub fn select_inliers(points: &[[f64; 4]], inlier_r: f64, min_len: f64, max_gap: f64, iterations: usize) -> Option<Vec<[f64; 4]>> {
    let n = points.len();
    if n < 8 {
        return None;
    }
    let mut seed: u64 = 1234567;
    let mut rnd = || {
        seed = (seed * 16807) % 2147483647;
        seed as f64 / 2147483647.0
    };
    let r2 = inlier_r * inlier_r;
    let iters = iterations.min(n * 25);
    let cands: Vec<([f64; 4], [f64; 3])> = (0..iters)
        .filter_map(|_| {
            let a = points[((rnd() * n as f64) as usize).min(n - 1)];
            let b = points[((rnd() * n as f64) as usize).min(n - 1)];
            let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let l = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
            if l < min_len {
                return None;
            }
            Some((a, [u[0] / l, u[1] / l, u[2] / l]))
        })
        .collect();
    let count = |a: &[f64; 4], u: &[f64; 3]| {
        points
            .iter()
            .filter(|p| {
                let d = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
                let t = d[0] * u[0] + d[1] * u[1] + d[2] * u[2];
                d[0] * d[0] + d[1] * d[1] + d[2] * d[2] - t * t < r2
            })
            .count()
    };
    let scores: Vec<usize> = cands.par_iter().map(|(a, u)| count(a, u)).collect();
    // first best (same tie-breaking as the sequential JavaScript version)
    let mut bi = None;
    for (i, &s) in scores.iter().enumerate() {
        if bi.map_or(true, |j: usize| s > scores[j]) {
            bi = Some(i);
        }
    }
    let (a, u) = cands[bi?];
    let mut inl: Vec<([f64; 4], f64)> = points
        .iter()
        .filter_map(|p| {
            let d = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
            let t = d[0] * u[0] + d[1] * u[1] + d[2] * u[2];
            (d[0] * d[0] + d[1] * d[1] + d[2] * d[2] - t * t < r2).then_some((*p, t))
        })
        .collect();
    inl.sort_by(|x, y| x.1.partial_cmp(&y.1).unwrap());
    let (mut best, mut start) = ((0usize, 0usize), 0usize);
    for i in 1..=inl.len() {
        if i == inl.len() || inl[i].1 - inl[i - 1].1 > max_gap {
            if i - start > best.1 - best.0 {
                best = (start, i);
            }
            start = i;
        }
    }
    if best.1 - best.0 < 8 || inl[best.1 - 1].1 - inl[best.0].1 < min_len {
        return None;
    }
    Some(inl[best.0..best.1].iter().map(|q| q.0).collect())
}

/// Weighted PCA line fit; the tip is the 4th-percentile end closest to `core` (deep brain reference).
pub fn fit_pca(points: &[[f64; 4]], core: [f64; 3]) -> Option<LeadFit> {
    if points.len() < 8 {
        return None;
    }
    let ws: f64 = points.iter().map(|p| p[3]).sum();
    let mut m = [0.0; 3];
    for p in points {
        for k in 0..3 {
            m[k] += p[k] * p[3] / ws;
        }
    }
    let mut c = [[0.0f64; 3]; 3];
    for p in points {
        let d = [p[0] - m[0], p[1] - m[1], p[2] - m[2]];
        for i in 0..3 {
            for j in 0..3 {
                c[i][j] += p[3] * d[i] * d[j];
            }
        }
    }
    let mut v = [0.0, 0.4, 0.9];
    for _ in 0..60 {
        let nv = [
            c[0][0] * v[0] + c[0][1] * v[1] + c[0][2] * v[2],
            c[1][0] * v[0] + c[1][1] * v[1] + c[1][2] * v[2],
            c[2][0] * v[0] + c[2][1] * v[1] + c[2][2] * v[2],
        ];
        let l = (nv[0] * nv[0] + nv[1] * nv[1] + nv[2] * nv[2]).sqrt().max(1e-12);
        v = [nv[0] / l, nv[1] / l, nv[2] / l];
    }
    let mut proj: Vec<f64> = points.iter().map(|p| (p[0] - m[0]) * v[0] + (p[1] - m[1]) * v[1] + (p[2] - m[2]) * v[2]).collect();
    proj.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let lo = proj[(proj.len() as f64 * 0.04) as usize];
    let hi = proj[((proj.len() as f64 * 0.96) as usize).min(proj.len() - 1)];
    let e_lo = [m[0] + v[0] * lo, m[1] + v[1] * lo, m[2] + v[2] * lo];
    let e_hi = [m[0] + v[0] * hi, m[1] + v[1] * hi, m[2] + v[2] * hi];
    let dist = |e: [f64; 3]| ((e[0] - core[0]).powi(2) + (e[1] - core[1]).powi(2) + (e[2] - core[2]).powi(2)).sqrt();
    let (tip, dir) = if dist(e_hi) < dist(e_lo) { (e_hi, [-v[0], -v[1], -v[2]]) } else { (e_lo, v) };
    Some(LeadFit { tip, dir, n_points: points.len(), robust: false, length_mm: hi - lo })
}

/// Collect artefact points on a grid in pre-op space and fit one lead per side.
/// `side(p)` returns -1 (left), +1 (right) or 0 (midline, ignored) for a pre-op point.
/// CT: voxels >= `threshold` HU. MRI: voxels darker than `threshold` (fraction of the p2..p98 range).
#[allow(clippy::too_many_arguments)]
pub fn detect(
    post: &Volume,
    pre_to_post: &[f64; 16],
    lo: [f64; 3],
    hi: [f64; 3],
    step: f64,
    is_ct: bool,
    threshold: f64,
    core: [f64; 3],
    side: &(dyn Fn([f64; 3]) -> i8 + Sync),
) -> (Option<LeadFit>, Option<LeadFit>, Vec<[f32; 3]>) {
    let nx = ((hi[0] - lo[0]) / step).ceil() as usize + 1;
    let ny = ((hi[1] - lo[1]) / step).ceil() as usize + 1;
    let nz = ((hi[2] - lo[2]) / step).ceil() as usize + 1;
    let (p_lo, p_inv) = (post.p2 as f64, 1.0 / ((post.p98 - post.p2) as f64).max(1e-5));
    let pts: Vec<[f64; 4]> = (0..nx)
        .into_par_iter()
        .flat_map_iter(|i| {
            let mut out = Vec::new();
            for j in 0..ny {
                for k in 0..nz {
                    let p = [lo[0] + i as f64 * step, lo[1] + j as f64 * step, lo[2] + k as f64 * step];
                    let q = transform_pt(pre_to_post, p[0], p[1], p[2]);
                    let v = post.sample_world(q[0], q[1], q[2]) as f64;
                    let w = if is_ct {
                        if v >= threshold { v - threshold + 100.0 } else { continue }
                    } else {
                        let nv = ((v - p_lo) * p_inv).clamp(0.0, 1.0);
                        if nv <= threshold && v > 0.0 { threshold - nv + 0.05 } else { continue }
                    };
                    out.push([p[0], p[1], p[2], w]);
                }
            }
            out
        })
        .collect();
    let sides: Vec<i8> = pts.par_iter().map(|p| side([p[0], p[1], p[2]])).collect();
    let sample = |p: [f64; 3]| {
        let q = transform_pt(pre_to_post, p[0], p[1], p[2]);
        post.sample_world(q[0], q[1], q[2]) as f64
    };
    let fit = |s: i8| {
        let sp: Vec<[f64; 4]> = pts.iter().zip(&sides).filter(|(_, &q)| q == s).map(|(p, _)| *p).collect();
        let r = if is_ct { 1.3 } else { 1.6 };
        let inl = select_inliers(&sp, r, 8.0, 2.5, 2500);
        let mut f = fit_pca(inl.as_deref().unwrap_or(&sp), core)?;
        f.robust = inl.is_some();
        // Re-fit on the points within the inlier radius of the current axis (the RANSAC line is only two samples),
        // with unit weights so a bright marker does not tilt the shaft.
        if let Some(inl) = &inl {
            for _ in 0..3 {
                let near: Vec<[f64; 4]> = inl
                    .iter()
                    .filter(|p| {
                        let d = [p[0] - f.tip[0], p[1] - f.tip[1], p[2] - f.tip[2]];
                        let t = d[0] * f.dir[0] + d[1] * f.dir[1] + d[2] * f.dir[2];
                        d[0] * d[0] + d[1] * d[1] + d[2] * d[2] - t * t < r * r
                    })
                    .map(|p| [p[0], p[1], p[2], 1.0])
                    .collect();
                match fit_pca(&near, core) {
                    Some(mut g) => {
                        g.robust = true;
                        g.n_points = inl.len();
                        f = g;
                    }
                    None => break,
                }
            }
        }
        Some(refine_tip(f, &sample, is_ct))
    };
    let cloud = pts.iter().map(|p| [p[0] as f32, p[1] as f32, p[2] as f32]).collect();
    (fit(-1), fit(1), cloud)
}

/// Place the tip where the intensity along the axis crosses half-way between the shaft median and the
/// background beyond the tip (PaCER-style half maximum), searching +-6 mm around the percentile end.
pub fn refine_tip(f: LeadFit, sample: &dyn Fn([f64; 3]) -> f64, is_ct: bool) -> LeadFit {
    let at = |s: f64| sample([f.tip[0] + f.dir[0] * s, f.tip[1] + f.dir[1] * s, f.tip[2] + f.dir[2] * s]);
    let mut shaft: Vec<f64> = (0..=24).map(|i| at(4.0 + i as f64 * 0.5)).collect();
    shaft.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = shaft[shaft.len() / 2];
    let mut bg: Vec<f64> = (0..=8).map(|i| at(-6.0 - i as f64 * 0.5)).collect();
    bg.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let bgm = bg[bg.len() / 2];
    if (med - bgm).abs() < if is_ct { 500.0 } else { 1e-6 } {
        return f;
    }
    let half = bgm + 0.5 * (med - bgm);
    // walk from beyond the tip towards the shaft; first crossing of the half level
    let mut s = -6.0;
    let mut prev = at(s);
    while s < 4.0 {
        let v = at(s + 0.05);
        let crossed = if med > bgm { prev < half && v >= half } else { prev > half && v <= half };
        if crossed {
            let frac = ((half - prev) / (v - prev)).clamp(0.0, 1.0);
            let st = s + 0.05 * frac;
            return LeadFit { tip: [f.tip[0] + f.dir[0] * st, f.tip[1] + f.dir[1] * st, f.tip[2] + f.dir[2] * st], length_mm: f.length_mm - st, ..f };
        }
        prev = v;
        s += 0.05;
    }
    f
}
