//! Anatomical pipeline from a conformed T1 and a brainchop label volume:
//! head (scalp) surface, hemisphere white/pial surfaces, cortical source space
//! with patch-averaged normals, atlas labels, inner-skull BEM surface, distance
//! fields and nearest-label maps.
//!
//! Coordinates: "MRI" frame = FreeSurfer surface RAS (tkr) of the conformed
//! 256^3 LIA grid, in millimetres (converted to metres where MEG code needs it).

use crate::geom::*;
use crate::mesh::{self, Surface};
use rayon::prelude::*;
use std::collections::VecDeque;

pub const D: usize = 256;
pub const NV: usize = D * D * D;

#[inline]
pub fn vidx(x: usize, y: usize, z: usize) -> usize {
    x + D * (y + D * z)
}

/// Conformed voxel (i,j,k) -> tkr RAS mm
#[inline]
pub fn vox2tkr(p: V3) -> V3 {
    [-p[0] + 128.0, p[2] - 128.0, -p[1] + 128.0]
}
/// tkr RAS mm -> conformed voxel (continuous)
#[inline]
pub fn tkr2vox(r: V3) -> V3 {
    [128.0 - r[0], 128.0 - r[2], r[1] + 128.0]
}

// ------------------------------------------------------------------ morphology
pub fn dilate(mask: &[u8], r: usize) -> Vec<u8> {
    let mut m = mask.to_vec();
    for _ in 0..r {
        let src = m.clone();
        m.par_chunks_mut(D * D).enumerate().for_each(|(z, slab)| {
            for y in 0..D {
                for x in 0..D {
                    if src[vidx(x, y, z)] != 0 {
                        continue;
                    }
                    let mut hit = false;
                    for (dx, dy, dz) in [(-1i32, 0i32, 0i32), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)] {
                        let (xx, yy, zz) = (x as i32 + dx, y as i32 + dy, z as i32 + dz);
                        if xx >= 0 && yy >= 0 && zz >= 0 && xx < D as i32 && yy < D as i32 && zz < D as i32 && src[vidx(xx as usize, yy as usize, zz as usize)] != 0 {
                            hit = true;
                            break;
                        }
                    }
                    if hit {
                        slab[x + D * y] = 1;
                    }
                }
            }
        });
    }
    m
}

pub fn erode(mask: &[u8], r: usize) -> Vec<u8> {
    let inv: Vec<u8> = mask.par_iter().map(|&v| (v == 0) as u8).collect();
    dilate(&inv, r).par_iter().map(|&v| (v == 0) as u8).collect()
}

/// Fill interior holes: background not connected to the volume border becomes foreground.
pub fn fill_holes(mask: &[u8]) -> Vec<u8> {
    let mut outside = vec![0u8; NV];
    let mut q = VecDeque::new();
    for z in 0..D {
        for y in 0..D {
            for x in 0..D {
                if (x == 0 || y == 0 || z == 0 || x == D - 1 || y == D - 1 || z == D - 1) && mask[vidx(x, y, z)] == 0 {
                    outside[vidx(x, y, z)] = 1;
                    q.push_back((x, y, z));
                }
            }
        }
    }
    while let Some((x, y, z)) = q.pop_front() {
        for (dx, dy, dz) in [(-1i32, 0i32, 0i32), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)] {
            let (xx, yy, zz) = (x as i32 + dx, y as i32 + dy, z as i32 + dz);
            if xx < 0 || yy < 0 || zz < 0 || xx >= D as i32 || yy >= D as i32 || zz >= D as i32 {
                continue;
            }
            let i = vidx(xx as usize, yy as usize, zz as usize);
            if outside[i] == 0 && mask[i] == 0 {
                outside[i] = 1;
                q.push_back((xx as usize, yy as usize, zz as usize));
            }
        }
    }
    outside.par_iter().map(|&o| (o == 0) as u8).collect()
}

/// Largest 6-connected component of a binary mask.
pub fn largest_component(mask: &[u8]) -> Vec<u8> {
    let mut lab = vec![0u32; NV];
    let mut sizes = vec![0usize];
    let mut q = VecDeque::new();
    for start in 0..NV {
        if mask[start] == 0 || lab[start] != 0 {
            continue;
        }
        let id = sizes.len() as u32;
        sizes.push(0);
        lab[start] = id;
        q.push_back(start);
        while let Some(i) = q.pop_front() {
            sizes[id as usize] += 1;
            let (x, y, z) = (i % D, (i / D) % D, i / (D * D));
            for (dx, dy, dz) in [(-1i32, 0i32, 0i32), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)] {
                let (xx, yy, zz) = (x as i32 + dx, y as i32 + dy, z as i32 + dz);
                if xx < 0 || yy < 0 || zz < 0 || xx >= D as i32 || yy >= D as i32 || zz >= D as i32 {
                    continue;
                }
                let j = vidx(xx as usize, yy as usize, zz as usize);
                if mask[j] != 0 && lab[j] == 0 {
                    lab[j] = id;
                    q.push_back(j);
                }
            }
        }
    }
    let best = (1..sizes.len()).max_by_key(|&i| sizes[i]).unwrap_or(0) as u32;
    lab.par_iter().map(|&l| (l == best && best != 0) as u8).collect()
}

// --------------------------------------------------------- distance transform
fn edt_1d(f: &[f64], d: &mut [f64], v: &mut [usize], z: &mut [f64]) {
    let n = f.len();
    let mut k = 0usize;
    v[0] = 0;
    z[0] = f64::NEG_INFINITY;
    z[1] = f64::INFINITY;
    for q in 1..n {
        loop {
            let p = v[k];
            let s = ((f[q] + (q * q) as f64) - (f[p] + (p * p) as f64)) / (2.0 * q as f64 - 2.0 * p as f64);
            if s <= z[k] {
                if k == 0 {
                    v[0] = q;
                    z[0] = f64::NEG_INFINITY;
                    z[1] = f64::INFINITY;
                    break;
                }
                k -= 1;
                continue;
            }
            k += 1;
            v[k] = q;
            z[k] = s;
            z[k + 1] = f64::INFINITY;
            break;
        }
    }
    k = 0;
    for q in 0..n {
        while z[k + 1] < q as f64 {
            k += 1;
        }
        let p = v[k];
        d[q] = (q as f64 - p as f64).powi(2) + f[p];
    }
}

/// Euclidean distance (in voxels) from every voxel to the nearest voxel where `seed != 0`.
pub fn edt(seed: &[u8]) -> Vec<f32> {
    let inf = 1e20f64;
    let mut g: Vec<f64> = seed.par_iter().map(|&s| if s != 0 { 0.0 } else { inf }).collect();
    // pass along x
    g.par_chunks_mut(D).for_each(|row| {
        let f = row.to_vec();
        let mut d = vec![0.0; D];
        let mut v = vec![0usize; D];
        let mut z = vec![0.0; D + 1];
        edt_1d(&f, &mut d, &mut v, &mut z);
        row.copy_from_slice(&d);
    });
    // along y
    g.par_chunks_mut(D * D).for_each(|slab| {
        let mut f = vec![0.0; D];
        let mut d = vec![0.0; D];
        let mut v = vec![0usize; D];
        let mut z = vec![0.0; D + 1];
        for x in 0..D {
            for y in 0..D {
                f[y] = slab[x + D * y];
            }
            edt_1d(&f, &mut d, &mut v, &mut z);
            for y in 0..D {
                slab[x + D * y] = d[y];
            }
        }
    });
    // along z (process one y-plane of columns at a time to bound memory)
    let mut out = vec![0f32; NV];
    for y in 0..D {
        let cols: Vec<Vec<f64>> = (0..D)
            .into_par_iter()
            .map(|x| {
                let mut f = vec![0.0; D];
                let mut d = vec![0.0; D];
                let mut v = vec![0usize; D];
                let mut z = vec![0.0; D + 1];
                for zz in 0..D {
                    f[zz] = g[vidx(x, y, zz)];
                }
                edt_1d(&f, &mut d, &mut v, &mut z);
                d
            })
            .collect();
        for x in 0..D {
            for zz in 0..D {
                out[vidx(x, y, zz)] = cols[x][zz].sqrt() as f32;
            }
        }
    }
    out
}

/// Signed distance to the boundary of `mask` (negative inside), in voxels (=mm).
pub fn signed_distance(mask: &[u8]) -> Vec<f32> {
    let inside = edt(&mask.iter().map(|&m| (m == 0) as u8).collect::<Vec<_>>());
    let outside = edt(mask);
    inside.par_iter().zip(outside.par_iter()).zip(mask.par_iter()).map(|((&i, &o), &m)| if m != 0 { -(i - 0.5) } else { o - 0.5 }).collect()
}

pub fn trilinear(vol: &[f32], p: V3) -> f32 {
    let x = p[0].clamp(0.0, (D - 2) as f64);
    let y = p[1].clamp(0.0, (D - 2) as f64);
    let z = p[2].clamp(0.0, (D - 2) as f64);
    let (ix, iy, iz) = (x.floor() as usize, y.floor() as usize, z.floor() as usize);
    let (fx, fy, fz) = ((x - ix as f64) as f32, (y - iy as f64) as f32, (z - iz as f64) as f32);
    let v = |a: usize, b: usize, c: usize| vol[vidx(ix + a, iy + b, iz + c)];
    let c00 = v(0, 0, 0) * (1.0 - fx) + v(1, 0, 0) * fx;
    let c10 = v(0, 1, 0) * (1.0 - fx) + v(1, 1, 0) * fx;
    let c01 = v(0, 0, 1) * (1.0 - fx) + v(1, 0, 1) * fx;
    let c11 = v(0, 1, 1) * (1.0 - fx) + v(1, 1, 1) * fx;
    let c0 = c00 * (1.0 - fy) + c10 * fy;
    let c1 = c01 * (1.0 - fy) + c11 * fy;
    c0 * (1.0 - fz) + c1 * fz
}

/// Propagate labels from seed voxels (label != 0) to all voxels by BFS (nearest label map).
pub fn nearest_label_map(seeds: &[u16]) -> Vec<u16> {
    let mut out = seeds.to_vec();
    let mut q: VecDeque<usize> = (0..NV).filter(|&i| seeds[i] != 0).collect();
    while let Some(i) = q.pop_front() {
        let (x, y, z) = (i % D, (i / D) % D, i / (D * D));
        for (dx, dy, dz) in [(-1i32, 0i32, 0i32), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)] {
            let (xx, yy, zz) = (x as i32 + dx, y as i32 + dy, z as i32 + dz);
            if xx < 0 || yy < 0 || zz < 0 || xx >= D as i32 || yy >= D as i32 || zz >= D as i32 {
                continue;
            }
            let j = vidx(xx as usize, yy as usize, zz as usize);
            if out[j] == 0 {
                out[j] = out[i];
                q.push_back(j);
            }
        }
    }
    out
}

// --------------------------------------------------------------- surfaces
/// Mesh a binary mask; returns a smoothed, decimated surface in tkr mm.
pub fn mask_to_surface(mask: &[u8], decim_mm: f64, smooth_iter: usize) -> Surface {
    // crop to bounding box (+1 voxel) for speed
    let (mut lo, mut hi) = ([D; 3], [0usize; 3]);
    for z in 0..D {
        for y in 0..D {
            let row = &mask[vidx(0, y, z)..vidx(0, y, z) + D];
            if let Some(x0) = row.iter().position(|&v| v != 0) {
                let x1 = D - 1 - row.iter().rev().position(|&v| v != 0).unwrap();
                lo = [lo[0].min(x0), lo[1].min(y), lo[2].min(z)];
                hi = [hi[0].max(x1), hi[1].max(y), hi[2].max(z)];
            }
        }
    }
    if lo[0] > hi[0] {
        return Surface::default();
    }
    let lo = [lo[0].saturating_sub(1), lo[1].saturating_sub(1), lo[2].saturating_sub(1)];
    let hi = [(hi[0] + 1).min(D - 1), (hi[1] + 1).min(D - 1), (hi[2] + 1).min(D - 1)];
    let dims = [hi[0] - lo[0] + 1, hi[1] - lo[1] + 1, hi[2] - lo[2] + 1];
    let mut sub = vec![0u8; dims[0] * dims[1] * dims[2]];
    for z in 0..dims[2] {
        for y in 0..dims[1] {
            for x in 0..dims[0] {
                sub[x + dims[0] * (y + dims[1] * z)] = mask[vidx(x + lo[0], y + lo[1], z + lo[2])];
            }
        }
    }
    let s = mesh::marching_tetrahedra(&sub, dims);
    let s = mesh::largest_component(&s);
    let rr: Vec<V3> = s.rr.iter().map(|p| vox2tkr([p[0] + lo[0] as f64, p[1] + lo[1] as f64, p[2] + lo[2] as f64])).collect();
    let s = Surface::new(rr, s.tris);
    let mut s2 = if decim_mm > 0.0 { mesh::decimate_cluster(&s, decim_mm) } else { s };
    if smooth_iter > 0 {
        mesh::taubin_smooth(&mut s2, smooth_iter, 0.5, -0.53);
    }
    orient_outward(&mut s2);
    s2
}

/// Make triangle winding produce outward normals (signed volume > 0).
pub fn orient_outward(s: &mut Surface) {
    let mut vol = 0.0;
    for t in &s.tris {
        vol += dot(s.rr[t[0]], cross(s.rr[t[1]], s.rr[t[2]]));
    }
    if vol < 0.0 {
        for t in s.tris.iter_mut() {
            t.swap(1, 2);
        }
        s.complete();
    }
}

/// Otsu threshold on a uint8 histogram (ignoring zeros).
pub fn otsu(data: &[u8]) -> u8 {
    let mut h = [0f64; 256];
    for &v in data {
        h[v as usize] += 1.0;
    }
    h[0] = 0.0;
    let total: f64 = h.iter().sum();
    let sum: f64 = h.iter().enumerate().map(|(i, c)| i as f64 * c).sum();
    let (mut wb, mut sb, mut best, mut thr) = (0.0, 0.0, 0.0, 0u8);
    for t in 0..256 {
        wb += h[t];
        if wb == 0.0 {
            continue;
        }
        let wf = total - wb;
        if wf == 0.0 {
            break;
        }
        sb += t as f64 * h[t];
        let mb = sb / wb;
        let mf = (sum - sb) / wf;
        let between = wb * wf * (mb - mf) * (mb - mf);
        if between > best {
            best = between;
            thr = t as u8;
        }
    }
    thr
}

/// Head mask from the T1 intensity (threshold, largest component, hole fill, closing).
pub fn head_mask(t1: &[u8]) -> Vec<u8> {
    let thr = (otsu(t1) as f64 * 0.35).max(5.0) as u8;
    let m: Vec<u8> = t1.par_iter().map(|&v| (v > thr) as u8).collect();
    let m = largest_component(&m);
    let m = erode(&dilate(&m, 3), 3);
    fill_holes(&m)
}

/// Shrink-wrap an icosphere onto a (roughly star-shaped) mask: radial projection
/// from the mask centroid + radius smoothing. Returns surface in tkr mm.
pub fn shrinkwrap(mask: &[u8], grade: usize, smooth_iter: usize) -> Surface {
    let (mut c, mut n): (V3, f64) = ([0.0; 3], 0.0);
    for z in 0..D {
        for y in 0..D {
            for x in 0..D {
                if mask[vidx(x, y, z)] != 0 {
                    c = add(c, [x as f64, y as f64, z as f64]);
                    n += 1.0;
                }
            }
        }
    }
    let c = scale(c, 1.0 / n.max(1.0));
    let mut ico = mesh::icosphere(grade);
    let inside = |p: V3| -> bool {
        let (x, y, z) = (p[0].round() as isize, p[1].round() as isize, p[2].round() as isize);
        x >= 0 && y >= 0 && z >= 0 && (x as usize) < D && (y as usize) < D && (z as usize) < D && mask[vidx(x as usize, y as usize, z as usize)] != 0
    };
    // direction in voxel space: ico vertex directions are in tkr frame; map to voxel dir
    let mut radii: Vec<f64> = ico
        .rr
        .par_iter()
        .map(|d| {
            let dv = [-d[0], -d[2], d[1]];
            let mut r = 0.0;
            let mut t = 0.0;
            while t < 180.0 {
                if inside(add(c, scale(dv, t))) {
                    r = t;
                }
                t += 0.25;
            }
            r.max(5.0)
        })
        .collect();
    let nb = ico.vertex_neighbors();
    for _ in 0..smooth_iter {
        let old = radii.clone();
        for i in 0..radii.len() {
            let m: f64 = nb[i].iter().map(|&j| old[j]).sum::<f64>() / nb[i].len() as f64;
            radii[i] = 0.5 * old[i] + 0.5 * m;
        }
    }
    let ctkr = vox2tkr(c);
    for (i, d) in ico.rr.clone().iter().enumerate() {
        ico.rr[i] = add(ctkr, scale(*d, radii[i]));
    }
    ico.complete();
    orient_outward(&mut ico);
    ico
}

/// Outer skull and scalp shells for a 3-layer EEG BEM, sharing the inner skull's
/// icosphere topology so the three surfaces are nested vertex by vertex.
/// The scalp is found by casting rays from the inner-skull centre through each
/// inner-skull vertex to the edge of the head mask; the outer skull sits midway
/// (2–8 mm out from the inner skull, at least 3 mm inside the scalp).
pub fn bem_shells(inner: &Surface, head_mask: &[u8]) -> (Surface, Surface) {
    let n = inner.rr.len();
    let mut c = [0.0; 3];
    for r in &inner.rr {
        c = add(c, *r);
    }
    let c = scale(c, 1.0 / n.max(1) as f64);
    let inside = |p: V3| -> bool {
        let v = tkr2vox(p);
        let (x, y, z) = (v[0].round() as isize, v[1].round() as isize, v[2].round() as isize);
        x >= 0 && y >= 0 && z >= 0 && (x as usize) < D && (y as usize) < D && (z as usize) < D && head_mask[vidx(x as usize, y as usize, z as usize)] != 0
    };
    let r_in: Vec<f64> = inner.rr.iter().map(|r| norm(sub(*r, c))).collect();
    let mut r_sc: Vec<f64> = inner
        .rr
        .par_iter()
        .zip(r_in.par_iter())
        .map(|(r, &ri)| {
            let d = scale(sub(*r, c), 1.0 / ri.max(1e-9));
            // first exit from the head mask beyond the inner skull
            let mut t = ri;
            while t < ri + 40.0 && inside(add(c, scale(d, t))) {
                t += 0.25;
            }
            t.clamp(ri + 6.0, ri + 25.0)
        })
        .collect();
    let nb = inner.vertex_neighbors();
    for _ in 0..6 {
        let old = r_sc.clone();
        for i in 0..n {
            let m: f64 = nb[i].iter().map(|&j| old[j]).sum::<f64>() / nb[i].len().max(1) as f64;
            r_sc[i] = (0.5 * old[i] + 0.5 * m).max(r_in[i] + 6.0);
        }
    }
    let mut outer = inner.clone();
    let mut scalp = inner.clone();
    for i in 0..n {
        let d = scale(sub(inner.rr[i], c), 1.0 / r_in[i].max(1e-9));
        let gap = r_sc[i] - r_in[i];
        let ro = r_in[i] + (0.5 * gap).clamp(2.0, 8.0).min(gap - 3.0);
        outer.rr[i] = add(c, scale(d, ro));
        scalp.rr[i] = add(c, scale(d, r_sc[i]));
    }
    outer.complete();
    scalp.complete();
    (outer, scalp)
}

// --------------------------------------------------------- spatial hashing
pub struct PointGrid {
    cell: f64,
    map: std::collections::HashMap<(i32, i32, i32), Vec<usize>>,
    pts: Vec<V3>,
}

impl PointGrid {
    pub fn new(pts: &[V3], cell: f64) -> Self {
        let mut map: std::collections::HashMap<(i32, i32, i32), Vec<usize>> = std::collections::HashMap::new();
        for (i, p) in pts.iter().enumerate() {
            map.entry(Self::key(*p, cell)).or_default().push(i);
        }
        PointGrid { cell, map, pts: pts.to_vec() }
    }
    fn key(p: V3, cell: f64) -> (i32, i32, i32) {
        ((p[0] / cell).floor() as i32, (p[1] / cell).floor() as i32, (p[2] / cell).floor() as i32)
    }
    pub fn nearest(&self, p: V3) -> Option<(usize, f64)> {
        let k = Self::key(p, self.cell);
        let mut best: Option<(usize, f64)> = None;
        for r in 0i32..20 {
            for dx in -r..=r {
                for dy in -r..=r {
                    for dz in -r..=r {
                        if dx.abs() != r && dy.abs() != r && dz.abs() != r {
                            continue;
                        }
                        if let Some(v) = self.map.get(&(k.0 + dx, k.1 + dy, k.2 + dz)) {
                            for &i in v {
                                let d = norm(sub(self.pts[i], p));
                                if best.map_or(true, |b| d < b.1) {
                                    best = Some((i, d));
                                }
                            }
                        }
                    }
                }
            }
            if let Some(b) = best {
                if b.1 < r as f64 * self.cell {
                    break;
                }
            }
        }
        best
    }
}

/// Greedy Poisson-disk subsampling of mesh vertices with minimum spacing.
pub fn poisson_subsample(pts: &[V3], spacing: f64) -> Vec<usize> {
    let mut chosen: Vec<usize> = vec![];
    let mut grid: std::collections::HashMap<(i32, i32, i32), Vec<usize>> = std::collections::HashMap::new();
    let key = |p: V3| ((p[0] / spacing).floor() as i32, (p[1] / spacing).floor() as i32, (p[2] / spacing).floor() as i32);
    for (i, p) in pts.iter().enumerate() {
        let k = key(*p);
        let mut ok = true;
        'outer: for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(v) = grid.get(&(k.0 + dx, k.1 + dy, k.2 + dz)) {
                        for &j in v {
                            if norm(sub(pts[chosen[j]], *p)) < spacing {
                                ok = false;
                                break 'outer;
                            }
                        }
                    }
                }
            }
        }
        if ok {
            grid.entry(k).or_default().push(chosen.len());
            chosen.push(i);
        }
    }
    chosen
}

/// Coarser icosphere-topology surface from one built on `icosphere(g)` with g >= grade:
/// subdivision appends vertices, so the first 10·4^grade + 2 vertices are the
/// vertices of `icosphere(grade)`.
pub fn ico_subset(s: &Surface, grade: usize) -> Surface {
    let ico = mesh::icosphere(grade);
    let n = ico.rr.len();
    if s.rr.len() < n {
        return s.clone();
    }
    let mut out = Surface::new(s.rr[..n].to_vec(), ico.tris.clone());
    orient_outward(&mut out);
    out
}
