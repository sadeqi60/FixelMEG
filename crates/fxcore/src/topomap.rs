//! Sensor topomaps: azimuthal-equidistant 2D layout and biharmonic-spline
//! interpolation (Sandwell 1987) precomputed as a matrix so each frame is one
//! matrix-vector product.

use crate::fif::MeasInfo;
use crate::forward::fit_sphere;
use crate::geom::*;
use crate::linalg::{lu_factor, lu_solve, Mat};
use rayon::prelude::*;

pub struct Topo {
    pub pos: Vec<[f64; 2]>,
    pub names: Vec<String>,
    /// channel indices (into info.chs) per position; 2 for planar-gradiometer pairs (RMS)
    pub groups: Vec<Vec<usize>>,
    pub grid: usize,
    pub radius: f64,
    /// grid*grid x n interpolation matrix (row-major), NaN rows outside the head
    pub interp: Vec<f32>,
    pub inside: Vec<bool>,
}

fn green(r: f64) -> f64 {
    if r < 1e-12 {
        0.0
    } else {
        r * r * (r.ln() - 1.0)
    }
}

pub fn build(info: &MeasInfo, kind: &str, grid: usize) -> Option<Topo> {
    let dev = info.dev_head_t;
    let mut groups: Vec<Vec<usize>> = vec![];
    let mut locs: Vec<V3> = vec![];
    for (i, c) in info.chs.iter().enumerate() {
        if c.type_str() != kind || info.bads.contains(&c.name) {
            continue;
        }
        let mut p = [c.loc[0] as f64, c.loc[1] as f64, c.loc[2] as f64];
        if c.is_meg() {
            if let Some(t) = dev {
                p = t.apply(p);
            }
        }
        if norm(p) == 0.0 {
            continue;
        }
        if kind == "grad" {
            if let Some(k) = locs.iter().position(|q| norm(sub(*q, p)) < 1e-4) {
                groups[k].push(i);
                continue;
            }
        }
        locs.push(p);
        groups.push(vec![i]);
    }
    if locs.len() < 4 {
        return None;
    }
    // origin: sphere fit to head-shape points, else default
    let hsp: Vec<V3> = info.dig.iter().filter(|d| d.kind == 4 || d.kind == 3).map(|d| d.r).collect();
    let origin = if hsp.len() >= 10 { let (c, _) = fit_sphere(&hsp); c } else { [0.0, 0.0, 0.04] };
    let pos: Vec<[f64; 2]> = locs
        .iter()
        .map(|p| {
            let v = sub(*p, origin);
            let r = norm(v);
            let th = (v[2] / r).clamp(-1.0, 1.0).acos();
            let ph = v[1].atan2(v[0]);
            [th * ph.cos(), th * ph.sin()]
        })
        .collect();
    let n = pos.len();
    let radius = pos.iter().map(|p| (p[0] * p[0] + p[1] * p[1]).sqrt()).fold(0.0, f64::max) * 1.08;
    // normalized coordinates for conditioning
    let pn: Vec<[f64; 2]> = pos.iter().map(|p| [p[0] / radius, p[1] / radius]).collect();
    let mut a = Mat::zeros(n + 1, n + 1);
    for i in 0..n {
        for j in 0..n {
            let d = ((pn[i][0] - pn[j][0]).powi(2) + (pn[i][1] - pn[j][1]).powi(2)).sqrt();
            a.set(i, j, green(d));
        }
        a.set(i, n, 1.0);
        a.set(n, i, 1.0);
    }
    let piv = lu_factor(&mut a);
    // A^-1 (we need rows of grid x (n+1) times A^-1): solve A^T X = B^T  -> since A symmetric, X = A^-1 B^T
    let g2 = grid * grid;
    let inside: Vec<bool> = (0..g2)
        .map(|k| {
            let (x, y) = ((k % grid) as f64 / (grid - 1) as f64 * 2.0 - 1.0, (k / grid) as f64 / (grid - 1) as f64 * 2.0 - 1.0);
            x * x + y * y <= 1.0
        })
        .collect();
    let mut b = Mat::zeros(n + 1, g2);
    for k in 0..g2 {
        let (x, y) = ((k % grid) as f64 / (grid - 1) as f64 * 2.0 - 1.0, (k / grid) as f64 / (grid - 1) as f64 * 2.0 - 1.0);
        for i in 0..n {
            let d = ((x - pn[i][0]).powi(2) + (y - pn[i][1]).powi(2)).sqrt();
            b.set(i, k, green(d));
        }
        b.set(n, k, 1.0);
    }
    let x = lu_solve(&a, &piv, &b); // (n+1) x g2 ; value(k) = sum_i v_i x[i][k]
    let mut interp = vec![0f32; g2 * n];
    interp.par_chunks_mut(n).enumerate().for_each(|(k, row)| {
        for i in 0..n {
            row[i] = x.at(i, k) as f32;
        }
    });
    let names = groups.iter().map(|g| info.chs[g[0]].name.clone()).collect();
    Some(Topo { pos, names, groups, grid, radius, interp, inside })
}

impl Topo {
    /// vals: per channel (full info.chs indexing). Returns the grid*grid image
    /// (values outside the head circle are extrapolated; callers clip to the circle).
    /// Like [`Topo::render`] but gradiometer pairs are summed (keeps the sign;
    /// right for additive quantities such as band power).
    pub fn render_sum(&self, vals: &[f64]) -> Vec<f32> {
        let v: Vec<f32> = self.groups.iter().map(|g| g.iter().map(|&c| vals[c]).sum::<f64>() as f32).collect();
        let n = v.len();
        (0..self.grid * self.grid)
            .map(|k| self.interp[k * n..(k + 1) * n].iter().zip(v.iter()).map(|(a, b)| a * b).sum())
            .collect()
    }

    pub fn render(&self, vals: &[f64]) -> Vec<f32> {
        let v: Vec<f32> = self
            .groups
            .iter()
            .map(|g| if g.len() == 1 { vals[g[0]] as f32 } else { (g.iter().map(|&c| vals[c] * vals[c]).sum::<f64>() / g.len() as f64).sqrt() as f32 })
            .collect();
        let n = v.len();
        (0..self.grid * self.grid)
            .map(|k| self.interp[k * n..(k + 1) * n].iter().zip(v.iter()).map(|(a, b)| a * b).sum())
            .collect()
    }
}
