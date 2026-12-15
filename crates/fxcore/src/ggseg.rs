//! ggseg-style 2-D cortical atlas schematics computed from the subject's own
//! surfaces: each hemisphere is smoothed (semi-inflated), projected
//! orthographically from the lateral and medial sides, rasterized with a
//! z-buffer into a parcel-label image, and every parcel is vectorized into
//! closed polygons (marching squares + Douglas-Peucker). The result is a
//! compact vector map whose regions can be filled with any per-ROI value.

use crate::geom::V3;
use serde::Serialize;

#[derive(Serialize, Clone, Debug)]
pub struct Region {
    /// parcel index in the atlas
    pub p: u32,
    /// closed loops as flat [x0, y0, x1, y1, ...] in view pixels (even-odd fill)
    pub loops: Vec<Vec<f32>>,
}

#[derive(Serialize, Clone, Debug)]
pub struct View {
    pub id: String,
    pub hemi: u8,
    pub side: String,
    pub w: u32,
    pub h: u32,
    pub silhouette: Vec<Vec<f32>>,
    pub regions: Vec<Region>,
}

/// Laplacian smoothing (semi-inflation) of a surface.
fn smooth(rr: &[V3], tris: &[[usize; 3]], iters: usize) -> Vec<V3> {
    let n = rr.len();
    let mut nb: Vec<Vec<u32>> = vec![vec![]; n];
    for t in tris {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            if !nb[a].contains(&(b as u32)) {
                nb[a].push(b as u32);
            }
            if !nb[b].contains(&(a as u32)) {
                nb[b].push(a as u32);
            }
        }
    }
    let mut x = rr.to_vec();
    let mut y = x.clone();
    for _ in 0..iters {
        for i in 0..n {
            if nb[i].is_empty() {
                continue;
            }
            let mut c = [0.0; 3];
            for &j in &nb[i] {
                let p = x[j as usize];
                c[0] += p[0];
                c[1] += p[1];
                c[2] += p[2];
            }
            let k = nb[i].len() as f64;
            for a in 0..3 {
                y[i][a] = 0.5 * x[i][a] + 0.5 * c[a] / k;
            }
        }
        std::mem::swap(&mut x, &mut y);
    }
    x
}

/// Rasterize projected triangles into a label image (u32::MAX = background).
fn raster(uv: &[(f64, f64, f64)], tris: &[[usize; 3]], lab: &[u32], w: usize, h: usize) -> Vec<u32> {
    let mut z = vec![f64::INFINITY; w * h];
    let mut out = vec![u32::MAX; w * h];
    for t in tris {
        let (a, b, c) = (uv[t[0]], uv[t[1]], uv[t[2]]);
        let minx = a.0.min(b.0).min(c.0).floor().max(0.0) as i64;
        let maxx = a.0.max(b.0).max(c.0).ceil().min(w as f64 - 1.0) as i64;
        let miny = a.1.min(b.1).min(c.1).floor().max(0.0) as i64;
        let maxy = a.1.max(b.1).max(c.1).ceil().min(h as f64 - 1.0) as i64;
        let den = (b.1 - c.1) * (a.0 - c.0) + (c.0 - b.0) * (a.1 - c.1);
        if den.abs() < 1e-12 {
            continue;
        }
        for py in miny..=maxy {
            for px in minx..=maxx {
                let (x, y) = (px as f64 + 0.5, py as f64 + 0.5);
                let l0 = ((b.1 - c.1) * (x - c.0) + (c.0 - b.0) * (y - c.1)) / den;
                let l1 = ((c.1 - a.1) * (x - c.0) + (a.0 - c.0) * (y - c.1)) / den;
                let l2 = 1.0 - l0 - l1;
                if l0 < -1e-6 || l1 < -1e-6 || l2 < -1e-6 {
                    continue;
                }
                let d = l0 * a.2 + l1 * b.2 + l2 * c.2;
                let k = py as usize * w + px as usize;
                if d < z[k] {
                    z[k] = d;
                    let v = if l0 >= l1 && l0 >= l2 { t[0] } else if l1 >= l2 { t[1] } else { t[2] };
                    out[k] = lab[v];
                }
            }
        }
    }
    out
}

/// Majority filter that removes isolated label speckles (one pass, 3x3).
fn despeckle(img: &mut [u32], w: usize, h: usize) {
    let src = img.to_vec();
    for y in 1..h.saturating_sub(1) {
        for x in 1..w.saturating_sub(1) {
            let c = src[y * w + x];
            if c == u32::MAX {
                continue;
            }
            let mut same = 0;
            let mut counts: [(u32, u8); 8] = [(u32::MAX, 0); 8];
            for dy in [-1i64, 0, 1] {
                for dx in [-1i64, 0, 1] {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let v = src[(y as i64 + dy) as usize * w + (x as i64 + dx) as usize];
                    if v == c {
                        same += 1;
                    } else if v != u32::MAX {
                        if let Some(e) = counts.iter_mut().find(|e| e.0 == v || e.1 == 0) {
                            e.0 = v;
                            e.1 += 1;
                        }
                    }
                }
            }
            if same <= 1 {
                if let Some(best) = counts.iter().filter(|e| e.1 > 0).max_by_key(|e| e.1) {
                    img[y * w + x] = best.0;
                }
            }
        }
    }
}

/// Marching squares on a binary mask: closed boundary loops in pixel coordinates.
fn contours(mask: &[bool], w: usize, h: usize) -> Vec<Vec<(f32, f32)>> {
    let at = |x: i64, y: i64| x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h && mask[y as usize * w + x as usize];
    // edge midpoints keyed by doubled integer coordinates
    let mut segs: std::collections::BTreeMap<(i32, i32), Vec<(i32, i32)>> = std::collections::BTreeMap::new();
    let mut add = |a: (i32, i32), b: (i32, i32)| {
        segs.entry(a).or_default().push(b);
    };
    for y in -1..h as i64 {
        for x in -1..w as i64 {
            // corners: pixel centers (x,y) (x+1,y) (x+1,y+1) (x,y+1)
            let tl = at(x, y) as u8;
            let tr = at(x + 1, y) as u8;
            let br = at(x + 1, y + 1) as u8;
            let bl = at(x, y + 1) as u8;
            let code = tl << 3 | tr << 2 | br << 1 | bl;
            if code == 0 || code == 15 {
                continue;
            }
            let (x2, y2) = (2 * x as i32 + 1, 2 * y as i32 + 1); // cell center doubled
            let top = (x2, y2 - 1);
            let right = (x2 + 1, y2);
            let bottom = (x2, y2 + 1);
            let left = (x2 - 1, y2);
            // directed so that the inside is on the left (consistent orientation)
            match code {
                1 => add(bottom, left),
                2 => add(right, bottom),
                3 => add(right, left),
                4 => add(top, right),
                5 => {
                    add(top, left);
                    add(bottom, right);
                }
                6 => add(top, bottom),
                7 => add(top, left),
                8 => add(left, top),
                9 => add(bottom, top),
                10 => {
                    add(left, bottom);
                    add(right, top);
                }
                11 => add(right, top),
                12 => add(left, right),
                13 => add(bottom, right),
                14 => add(left, bottom),
                _ => {}
            }
        }
    }
    let mut loops = vec![];
    let keys: Vec<(i32, i32)> = segs.keys().cloned().collect();
    for k in keys {
        while let Some(start_next) = segs.get_mut(&k).and_then(|v| v.pop()) {
            let mut lp = vec![k, start_next];
            let mut cur = start_next;
            let mut guard = 0;
            while cur != k && guard < 1_000_000 {
                guard += 1;
                match segs.get_mut(&cur).and_then(|v| v.pop()) {
                    Some(n) => {
                        lp.push(n);
                        cur = n;
                    }
                    None => break,
                }
            }
            if lp.len() >= 4 {
                // the cell grid is offset by half a pixel: doubled coords / 2 = pixel-center space; +0.5 = image space
                loops.push(lp.iter().map(|&(a, b)| (a as f32 * 0.5 + 0.5, b as f32 * 0.5 + 0.5)).collect());
            }
        }
    }
    loops
}

fn dp(pts: &[(f32, f32)], eps: f32) -> Vec<(f32, f32)> {
    if pts.len() < 3 {
        return pts.to_vec();
    }
    let (a, b) = (pts[0], pts[pts.len() - 1]);
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let len = (dx * dx + dy * dy).sqrt().max(1e-9);
    let (mut imax, mut dmax) = (0, 0.0);
    for (i, p) in pts.iter().enumerate().take(pts.len() - 1).skip(1) {
        let d = ((p.0 - a.0) * dy - (p.1 - a.1) * dx).abs() / len;
        let d = if len < 1e-6 { ((p.0 - a.0).powi(2) + (p.1 - a.1).powi(2)).sqrt() } else { d };
        if d > dmax {
            dmax = d;
            imax = i;
        }
    }
    if dmax > eps {
        let mut l = dp(&pts[..=imax], eps);
        let r = dp(&pts[imax..], eps);
        l.pop();
        l.extend(r);
        l
    } else {
        vec![a, b]
    }
}

fn simplify_loop(lp: &[(f32, f32)], eps: f32) -> Vec<f32> {
    // split the closed loop at its farthest point from the start to keep corners
    let n = lp.len();
    let s = lp[0];
    let far = (0..n).max_by(|&i, &j| {
        let di = (lp[i].0 - s.0).powi(2) + (lp[i].1 - s.1).powi(2);
        let dj = (lp[j].0 - s.0).powi(2) + (lp[j].1 - s.1).powi(2);
        di.partial_cmp(&dj).unwrap()
    }).unwrap_or(0);
    let mut a = dp(&lp[..=far], eps);
    let b = dp(&lp[far..], eps);
    a.pop();
    a.extend(b);
    a.pop(); // closing duplicate
    a.iter().flat_map(|p| [(p.0 * 10.0).round() / 10.0, (p.1 * 10.0).round() / 10.0]).collect()
}

/// Build lateral and medial views of both hemispheres.
/// `surfs`: [lh, rh] (positions in mm, RAS), `vlab`: per-vertex parcel per hemisphere.
pub fn build(surfs: [(&[V3], &[[usize; 3]]); 2], vlab: [&[u32]; 2], n_parcels: usize, px_per_mm: f64) -> Vec<View> {
    let mut views = vec![];
    for h in 0..2 {
        let (rr, tris) = surfs[h];
        if rr.is_empty() {
            continue;
        }
        let sm = smooth(rr, tris, 24);
        for side in ["lateral", "medial"] {
            // viewing direction: lateral lh / medial rh look from -x
            let from_neg_x = (h == 0) == (side == "lateral");
            let proj: Vec<(f64, f64, f64)> = sm.iter().map(|p| if from_neg_x { (-p[1], -p[2], p[0]) } else { (p[1], -p[2], -p[0]) }).collect();
            let (mut x0, mut x1, mut y0, mut y1) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
            for p in &proj {
                x0 = x0.min(p.0);
                x1 = x1.max(p.0);
                y0 = y0.min(p.1);
                y1 = y1.max(p.1);
            }
            let pad = 3.0;
            let w = ((x1 - x0) * px_per_mm + 2.0 * pad).ceil() as usize;
            let hh = ((y1 - y0) * px_per_mm + 2.0 * pad).ceil() as usize;
            let uv: Vec<(f64, f64, f64)> = proj.iter().map(|p| ((p.0 - x0) * px_per_mm + pad, (p.1 - y0) * px_per_mm + pad, p.2)).collect();
            let mut img = raster(&uv, tris, vlab[h], w, hh);
            despeckle(&mut img, w, hh);
            let sil: Vec<bool> = img.iter().map(|&v| v != u32::MAX).collect();
            let silhouette: Vec<Vec<f32>> = contours(&sil, w, hh).iter().filter(|l| l.len() > 12).map(|l| simplify_loop(l, 0.7)).collect();
            let mut present = vec![0usize; n_parcels];
            for &v in &img {
                if (v as usize) < n_parcels {
                    present[v as usize] += 1;
                }
            }
            let mut regions = vec![];
            for p in 0..n_parcels {
                if present[p] < 6 {
                    continue;
                }
                let mask: Vec<bool> = img.iter().map(|&v| v == p as u32).collect();
                let loops: Vec<Vec<f32>> = contours(&mask, w, hh).iter().filter(|l| l.len() >= 8).map(|l| simplify_loop(l, 0.8)).filter(|l| l.len() >= 6).collect();
                if !loops.is_empty() {
                    regions.push(Region { p: p as u32, loops });
                }
            }
            views.push(View { id: format!("{}-{}", if h == 0 { "lh" } else { "rh" }, side), hemi: h as u8, side: side.into(), w: w as u32, h: hh as u32, silhouette, regions });
        }
    }
    views
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn square_contour() {
        let (w, h) = (6, 5);
        let mut m = vec![false; w * h];
        for y in 1..4 {
            for x in 1..5 {
                m[y * w + x] = true;
            }
        }
        let c = contours(&m, w, h);
        assert_eq!(c.len(), 1);
        let s = simplify_loop(&c[0], 0.1);
        // a rectangle with chamfered corners: 8 vertices
        assert!(s.len() / 2 >= 4 && s.len() / 2 <= 8, "{:?}", s);
    }
}
