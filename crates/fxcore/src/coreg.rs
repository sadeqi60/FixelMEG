//! Automatic MEG<->MRI coregistration: robust point-to-plane ICP of the
//! digitized head-shape points onto the MRI scalp surface, multi-start.

use crate::fif::DigPoint;
use crate::geom::*;
use crate::mesh::Surface;
use crate::mri::PointGrid;
use rayon::prelude::*;
use serde::Serialize;

pub const FRAME_HEAD: i32 = 4;
pub const FRAME_MRI: i32 = 5;

#[derive(Clone, Debug, Serialize)]
pub struct CoregResult {
    pub head_mri_t: Transform,
    /// distances (mm) of each used dig point to the scalp after fit
    pub dists_mm: Vec<f64>,
    pub median_mm: f64,
    pub rms_mm: f64,
    pub n_points: usize,
    pub n_inliers: usize,
}

fn rodrigues(w: V3) -> [[f64; 3]; 3] {
    let th = norm(w);
    if th < 1e-12 {
        return [[1.0, -w[2], w[1]], [w[2], 1.0, -w[0]], [-w[1], w[0], 1.0]];
    }
    let k = scale(w, 1.0 / th);
    let (s, c) = th.sin_cos();
    let v = 1.0 - c;
    [
        [c + k[0] * k[0] * v, k[0] * k[1] * v - k[2] * s, k[0] * k[2] * v + k[1] * s],
        [k[1] * k[0] * v + k[2] * s, c + k[1] * k[1] * v, k[1] * k[2] * v - k[0] * s],
        [k[2] * k[0] * v - k[1] * s, k[2] * k[1] * v + k[0] * s, c + k[2] * k[2] * v],
    ]
}

fn mat_vec(r: &[[f64; 3]; 3], p: V3) -> V3 {
    [dot(r[0], p), dot(r[1], p), dot(r[2], p)]
}

const NP: usize = 7;
fn solve6(a: &mut [[f64; NP]; NP], b: &mut [f64; NP]) -> Option<[f64; NP]> {
    for c in 0..NP {
        let piv = (c..NP).max_by(|&i, &j| a[i][c].abs().partial_cmp(&a[j][c].abs()).unwrap())?;
        if a[piv][c].abs() < 1e-14 {
            return None;
        }
        a.swap(c, piv);
        b.swap(c, piv);
        for r in c + 1..NP {
            let f = a[r][c] / a[c][c];
            for k in c..NP {
                a[r][k] -= f * a[c][k];
            }
            b[r] -= f * b[c];
        }
    }
    let mut x = [0.0; NP];
    for c in (0..NP).rev() {
        let mut s = b[c];
        for k in c + 1..NP {
            s -= a[c][k] * x[k];
        }
        x[c] = s / a[c][c];
    }
    Some(x)
}

struct Scalp {
    grid: PointGrid,
    rr: Vec<V3>,
    nn: Vec<V3>,
}

impl Scalp {
    /// signed point-to-plane distance and normal of the closest vertex
    fn dist(&self, p: V3) -> (f64, V3, f64) {
        let (i, d) = self.grid.nearest(p).unwrap();
        let n = self.nn[i];
        (dot(sub(p, self.rr[i]), n), n, d)
    }
}

/// ICP from an initial rotation/translation (mm). Returns (R, t, cost).
fn icp(sc: &Scalp, pts: &[V3], pw: &[f64], r0: [[f64; 3]; 3], t0: V3, iters: usize) -> ([[f64; 3]; 3], V3, f64) {
    let (mut r, mut t) = (r0, t0);
    let mut off = 0.0f64; // global scalp offset (threshold bias / hair), mm
    let mut cost = f64::MAX;
    for it in 0..iters {
        let res: Vec<(f64, V3, f64, V3)> = pts
            .par_iter()
            .map(|p| {
                let q = add(mat_vec(&r, *p), t);
                let (d, n, e) = sc.dist(q);
                (d, n, e, q)
            })
            .collect();
        // robust scale (MAD of euclidean distance)
        let mut ad: Vec<f64> = res.iter().map(|x| x.2).collect();
        ad.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = ad[ad.len() / 2];
        let thr = if it < 5 { 40.0 } else { (3.0 * med).max(4.0).min(20.0) };
        let mut a = [[0.0; NP]; NP];
        let mut b = [0.0; NP];
        let mut c = 0.0;
        for (k, (d, n, e, q)) in res.iter().enumerate() {
            if *e > thr {
                continue;
            }
            // Huber weight on the point-to-plane residual
            let d = &(d - off);
            let w = pw[k] * if d.abs() < 2.0 { 1.0 } else { 2.0 / d.abs() };
            let j = { let x = cross(*q, *n); [x[0], x[1], x[2], n[0], n[1], n[2], -1.0] };
            for u in 0..NP {
                for v in 0..NP {
                    a[u][v] += w * j[u] * j[v];
                }
                b[u] -= w * j[u] * d;
            }
            c += w * d * d;
        }
        // tiny damping
        for u in 0..NP {
            a[u][u] += 1e-6 * if u < 3 { 1e4 } else { 1.0 };
        }
        // keep the offset small (prior: |off| ~ 3 mm)
        a[6][6] += c_prior(&res);
        b[6] -= c_prior(&res) * off;
        cost = c;
        let x = match solve6(&mut a, &mut b) {
            Some(x) => x,
            None => break,
        };
        let dr = rodrigues([x[0], x[1], x[2]]);
        r = mat3_mul(&dr, &r);
        t = add(mat_vec(&dr, t), [x[3], x[4], x[5]]);
        if allow_offset() {
            off += x[6];
        }
        if norm([x[3], x[4], x[5]]) < 1e-3 && norm([x[0], x[1], x[2]]) < 1e-5 {
            break;
        }
    }
    (r, t, cost)
}

fn c_prior<T>(res: &[T]) -> f64 {
    if allow_offset() { 0.1 * res.len() as f64 / 9.0 } else { 1e12 }
}
fn allow_offset() -> bool {
    std::env::var("FX_NOOFF").is_err()
}

/// Coregister digitized points (head frame, metres) to the scalp surface (MRI tkr, mm).
pub fn coregister(dig: &[DigPoint], scalp: &Surface) -> Option<CoregResult> {
    let used: Vec<&DigPoint> = dig.iter().filter(|d| d.coord_frame == FRAME_HEAD || d.coord_frame == 0).filter(|d| d.kind >= 1 && d.kind <= 4).collect();
    let pts: Vec<V3> = used.iter().map(|d| scale(d.r, 1e3)).collect();
    let fw: f64 = std::env::var("FX_FIDW").ok().and_then(|v| v.parse().ok()).unwrap_or(10.0);
    let pw: Vec<f64> = used.iter().map(|d| if d.kind == 1 { fw } else { 1.0 }).collect();
    if pts.len() < 4 || scalp.rr.is_empty() {
        return None;
    }
    let sc = Scalp { grid: PointGrid::new(&scalp.rr, 6.0), rr: scalp.rr.clone(), nn: scalp.nn.clone() };
    // initial translation: align the scalp vertex (top) with the highest digitized
    // point, and the centroid of the scalp cap spanning the same vertical extent
    // as the digitized points in x/y. Multi-start over small rotations/shifts;
    // the head frame (x: LPA->RPA, y: nasion, z: up) is close to the MRI RAS axes,
    // so solutions with large rotations are penalized.
    let zmin = pts.iter().map(|p| p[2]).fold(f64::MAX, f64::min);
    let zmax = pts.iter().map(|p| p[2]).fold(f64::MIN, f64::max);
    let smax = scalp.rr.iter().map(|p| p[2]).fold(f64::MIN, f64::max);
    let cap: Vec<&V3> = scalp.rr.iter().filter(|p| p[2] > smax - (zmax - zmin)).collect();
    let cc = scale(cap.iter().fold([0.0; 3], |a, p| add(a, **p)), 1.0 / cap.len() as f64);
    let dcap: Vec<&V3> = pts.iter().collect();
    let dc = scale(dcap.iter().fold([0.0; 3], |a, p| add(a, **p)), 1.0 / dcap.len() as f64);
    let mut best: Option<([[f64; 3]; 3], V3, f64)> = None;
    let deg = std::f64::consts::PI / 180.0;
    for pitch in [-15.0, 0.0, 15.0] {
        for yaw in [-10.0, 0.0, 10.0] {
            for dz in [-10.0, 0.0, 10.0, 20.0] {
                let r0 = rot_xyz(pitch * deg, 0.0, yaw * deg);
                let rtop = pts.iter().map(|p| mat_vec(&r0, *p)[2]).fold(f64::MIN, f64::max);
                let rc = mat_vec(&r0, dc);
                let t0 = [cc[0] - rc[0], cc[1] - rc[1], smax - rtop + dz];
                let (r, t, _) = icp(&sc, &pts, &pw, r0, t0, 40);
                let mut d: Vec<f64> = pts.iter().map(|p| sc.dist(add(mat_vec(&r, *p), t)).2).collect();
                d.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let ntrim = (d.len() * 7) / 10;
                let tm = d[..ntrim].iter().sum::<f64>() / ntrim as f64;
                let tr = (r[0][0] + r[1][1] + r[2][2] - 1.0) / 2.0;
                let ang = tr.clamp(-1.0, 1.0).acos() / deg;
                let score = tm + 0.04 * ang + if ang > 35.0 { 100.0 } else { 0.0 };
                if best.as_ref().map_or(true, |b| score < b.2) {
                    best = Some((r, t, score));
                }
            }
        }
    }
    let (r, t, _) = best?;
    let (r, t, _) = icp(&sc, &pts, &pw, r, t, 60);
    let dists: Vec<f64> = pts.iter().map(|p| sc.dist(add(mat_vec(&r, *p), t)).0.abs()).collect();
    let mut sd = dists.clone();
    sd.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = sd[sd.len() / 2];
    let inl: Vec<f64> = dists.iter().cloned().filter(|d| *d < 10.0).collect();
    let rms = (inl.iter().map(|d| d * d).sum::<f64>() / inl.len().max(1) as f64).sqrt();
    let mut m = [[0.0; 4]; 4];
    for i in 0..3 {
        for j in 0..3 {
            m[i][j] = r[i][j];
        }
        m[i][3] = t[i] * 1e-3;
    }
    m[3][3] = 1.0;
    Some(CoregResult { head_mri_t: Transform { from: FRAME_HEAD, to: FRAME_MRI, m }, dists_mm: dists, median_mm: median, rms_mm: rms, n_points: pts.len(), n_inliers: inl.len() })
}

/// Distances (mm) of dig points to the scalp for a given head->MRI transform.
pub fn dig_distances(dig: &[DigPoint], scalp: &Surface, t: &Transform) -> Vec<f64> {
    let grid = PointGrid::new(&scalp.rr, 6.0);
    dig.iter()
        .filter(|d| d.kind >= 1 && d.kind <= 4)
        .map(|d| {
            let q = scale(t.apply(d.r), 1e3);
            let (i, _) = grid.nearest(q).unwrap();
            dot(sub(q, scalp.rr[i]), scalp.nn[i]).abs()
        })
        .collect()
}
