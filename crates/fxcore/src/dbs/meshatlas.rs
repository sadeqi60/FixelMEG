//! Surface-mesh atlases (FixeLead's atlas library: Lead-DBS-derived MNI152 atlases stored as one .json of
//! structure records and one .bin with float32 vertices/normals, uint32 faces and float32 interior sample
//! points per structure). Point-in-structure tests by ray parity, distance to the surface by exact
//! point-triangle distance, and spherical-VTA overlap from the interior sample points.

use serde_json::Value;

#[derive(Clone, Debug)]
pub struct Structure {
    pub id: String,
    pub code: String,
    pub name: String,
    pub hemi: String,
    pub zone: String,
    pub volume_mm3: f64,
    pub lo: [f64; 3],
    pub hi: [f64; 3],
    pub verts: Vec<[f32; 3]>,
    pub faces: Vec<[u32; 3]>,
    pub pts: Vec<[f32; 3]>,
    /// triangles bucketed by their (y, z) extent, for +x ray casting (built on first use)
    yz: std::sync::OnceLock<YzGrid>,
}

#[derive(Clone, Debug)]
struct YzGrid {
    y0: f64,
    z0: f64,
    h: f64,
    ny: usize,
    nz: usize,
    cells: Vec<Vec<u32>>,
}

pub struct MeshAtlas {
    pub structures: Vec<Structure>,
}

fn f32s(bin: &[u8], off: usize, n: usize) -> Result<Vec<[f32; 3]>, String> {
    let b = bin.get(off..off + n * 12).ok_or("atlas .bin is shorter than its .json says")?;
    Ok(b.chunks_exact(12).map(|c| [0, 1, 2].map(|k| f32::from_le_bytes(c[4 * k..4 * k + 4].try_into().unwrap()))).collect())
}

impl MeshAtlas {
    pub fn parse(meta: &str, bin: &[u8]) -> Result<MeshAtlas, String> {
        let j: Value = serde_json::from_str(meta).map_err(|e| format!("atlas json: {e}"))?;
        let arr = j["structures"].as_array().ok_or("atlas json has no structures")?;
        let mut structures = Vec::with_capacity(arr.len());
        let u = |s: &Value, k: &str| s[k].as_u64().unwrap_or(0) as usize;
        let st = |s: &Value, k: &str| s[k].as_str().unwrap_or("").to_string();
        for s in arr {
            let nv = u(s, "nVerts");
            let nf = u(s, "nFaces");
            let verts = f32s(bin, u(s, "vOff"), nv)?;
            let fb = bin.get(u(s, "fOff")..u(s, "fOff") + nf * 12).ok_or("atlas .bin too short (faces)")?;
            let faces: Vec<[u32; 3]> = fb.chunks_exact(12).map(|c| [0, 1, 2].map(|k| u32::from_le_bytes(c[4 * k..4 * k + 4].try_into().unwrap()))).collect();
            if faces.iter().any(|f| f.iter().any(|&i| i as usize >= nv)) {
                return Err(format!("atlas structure {} has a face index out of range", st(s, "id")));
            }
            let pts = f32s(bin, u(s, "pOff"), u(s, "nPts"))?;
            let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
            for v in &verts {
                for k in 0..3 {
                    lo[k] = lo[k].min(v[k] as f64);
                    hi[k] = hi[k].max(v[k] as f64);
                }
            }
            structures.push(Structure {
                id: st(s, "id"),
                code: st(s, "code"),
                name: st(s, "name"),
                hemi: st(s, "hemi"),
                zone: st(s, "zone"),
                volume_mm3: s["volumeMm3"].as_f64().unwrap_or(0.0),
                lo,
                hi,
                verts,
                faces,
                pts,
                yz: Default::default(),
            });
        }
        Ok(MeshAtlas { structures })
    }
}

impl Structure {
    pub fn near_box(&self, p: [f64; 3], r: f64) -> bool {
        (0..3).all(|k| p[k] >= self.lo[k] - r && p[k] <= self.hi[k] + r)
    }

    fn grid(&self) -> &YzGrid {
        self.yz.get_or_init(|| {
            let h = 0.5;
            let (y0, z0) = (self.lo[1] - h, self.lo[2] - h);
            let ny = ((self.hi[1] - y0) / h).ceil() as usize + 2;
            let nz = ((self.hi[2] - z0) / h).ceil() as usize + 2;
            let mut cells = vec![Vec::new(); ny * nz];
            for (t, f) in self.faces.iter().enumerate() {
                let v = f.map(|i| self.verts[i as usize]);
                let (ylo, yhi) = (v.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min) as f64, v.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max) as f64);
                let (zlo, zhi) = (v.iter().map(|p| p[2]).fold(f32::INFINITY, f32::min) as f64, v.iter().map(|p| p[2]).fold(f32::NEG_INFINITY, f32::max) as f64);
                let (a0, a1) = (((ylo - y0) / h).floor() as usize, ((yhi - y0) / h).floor() as usize);
                let (b0, b1) = (((zlo - z0) / h).floor() as usize, ((zhi - z0) / h).floor() as usize);
                for a in a0..=a1.min(ny - 1) {
                    for b in b0..=b1.min(nz - 1) {
                        cells[a * nz + b].push(t as u32);
                    }
                }
            }
            YzGrid { y0, z0, h, ny, nz, cells }
        })
    }

    /// Inside test: parity of crossings of a +x ray (origin nudged by a few 1e-5 mm so it cannot
    /// pass exactly through a vertex or edge), using only the triangles bucketed at the ray's (y, z).
    pub fn contains(&self, p: [f64; 3]) -> bool {
        if !self.near_box(p, 0.0) || self.faces.is_empty() {
            return false;
        }
        let g = self.grid();
        let (oy, oz) = (p[1] + 1.37e-5, p[2] + 2.91e-5);
        let (a, b) = (((oy - g.y0) / g.h).floor(), ((oz - g.z0) / g.h).floor());
        if a < 0.0 || b < 0.0 || a as usize >= g.ny || b as usize >= g.nz {
            return false;
        }
        let mut n = 0usize;
        for &t in &g.cells[a as usize * g.nz + b as usize] {
            let [v0, v1, v2] = self.faces[t as usize].map(|i| self.verts[i as usize].map(|x| x as f64));
            // barycentric coordinates of (oy, oz) in the triangle projected on the y-z plane
            let d = (v1[1] - v0[1]) * (v2[2] - v0[2]) - (v2[1] - v0[1]) * (v1[2] - v0[2]);
            if d.abs() < 1e-14 {
                continue;
            }
            let l1 = ((oy - v0[1]) * (v2[2] - v0[2]) - (v2[1] - v0[1]) * (oz - v0[2])) / d;
            let l2 = ((v1[1] - v0[1]) * (oz - v0[2]) - (oy - v0[1]) * (v1[2] - v0[2])) / d;
            if l1 < 0.0 || l2 < 0.0 || l1 + l2 > 1.0 {
                continue;
            }
            let x = v0[0] + l1 * (v1[0] - v0[0]) + l2 * (v2[0] - v0[0]);
            if x > p[0] {
                n += 1;
            }
        }
        n % 2 == 1
    }

    /// Distance from p to the surface (mm), or None when farther than `max` (bbox test).
    pub fn surface_dist(&self, p: [f64; 3], max: f64) -> Option<f64> {
        if !self.near_box(p, max) {
            return None;
        }
        let mut best = f64::INFINITY;
        for f in &self.faces {
            let [a, b, c] = f.map(|i| self.verts[i as usize].map(|x| x as f64));
            best = best.min(point_tri_dist2(p, a, b, c));
        }
        let d = best.sqrt();
        (d <= max).then_some(d)
    }

    /// Volume (mm^3) of this structure inside a sphere of radius r around p: inside tests on a cubic
    /// grid of spacing r/6 (~900 samples, a few % error). The atlas' own interior samples are too sparse
    /// for small spheres in large structures.
    pub fn sphere_overlap(&self, p: [f64; 3], r: f64) -> f64 {
        if r <= 0.0 || !self.near_box(p, r) {
            return 0.0;
        }
        let h = r / 6.0;
        let mut n = 0usize;
        for i in -6i32..=6 {
            for j in -6i32..=6 {
                for k in -6i32..=6 {
                    if (i * i + j * j + k * k) as f64 > 36.0 {
                        continue;
                    }
                    let q = [p[0] + i as f64 * h, p[1] + j as f64 * h, p[2] + k as f64 * h];
                    if self.contains(q) {
                        n += 1;
                    }
                }
            }
        }
        n as f64 * h * h * h
    }
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// Squared distance from p to triangle abc (Ericson, Real-Time Collision Detection 5.1.5).
fn point_tri_dist2(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(p, a);
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    let q = |x: [f64; 3]| {
        let d = sub(p, x);
        dot(d, d)
    };
    if d1 <= 0.0 && d2 <= 0.0 {
        return q(a);
    }
    let bp = sub(p, b);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return q(b);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return q([a[0] + v * ab[0], a[1] + v * ab[1], a[2] + v * ab[2]]);
    }
    let cp = sub(p, c);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return q(c);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return q([a[0] + w * ac[0], a[1] + w * ac[1], a[2] + w * ac[2]]);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return q([b[0] + w * (c[0] - b[0]), b[1] + w * (c[1] - b[1]), b[2] + w * (c[2] - b[2])]);
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    q([a[0] + ab[0] * v + ac[0] * w, a[1] + ab[1] * v + ac[1] * w, a[2] + ab[2] * v + ac[2] * w])
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cube_inside_and_distance() {
        // unit cube [0,2]^3, 12 triangles
        let v: Vec<[f32; 3]> = (0..8).map(|i| [(i & 1) as f32 * 2.0, ((i >> 1) & 1) as f32 * 2.0, ((i >> 2) & 1) as f32 * 2.0]).collect();
        let f = vec![[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]];
        let s = Structure { id: "c".into(), code: "c".into(), name: "c".into(), hemi: "lh".into(), zone: "".into(), volume_mm3: 8.0, lo: [0.0; 3], hi: [2.0; 3], verts: v, faces: f, pts: vec![[1.0, 1.0, 1.0]], yz: Default::default() };
        assert!(s.contains([1.0, 1.0, 1.0]));
        assert!(s.contains([0.1, 1.9, 0.5]));
        assert!(!s.contains([2.1, 1.0, 1.0]));
        assert!((s.surface_dist([3.0, 1.0, 1.0], 5.0).unwrap() - 1.0).abs() < 1e-9);
        assert!((s.surface_dist([1.0, 1.0, 1.5], 5.0).unwrap() - 0.5).abs() < 1e-9);
        assert!((s.surface_dist([3.0, 3.0, 1.0], 5.0).unwrap() - 2f64.sqrt()).abs() < 1e-9);
        // sphere fully inside: 4/3 pi r^3 within the grid error
        let v = s.sphere_overlap([1.0, 1.0, 1.0], 0.6);
        assert!((v / (4.0 / 3.0 * std::f64::consts::PI * 0.216) - 1.0).abs() < 0.08, "{v}");
        // half outside
        let v = s.sphere_overlap([2.0, 1.0, 1.0], 0.6);
        assert!((v / (2.0 / 3.0 * std::f64::consts::PI * 0.216) - 1.0).abs() < 0.12, "{v}");
    }
}

#[cfg(test)]
mod library_tests {
    /// Every interior sample point of a library structure should test inside its own mesh.
    #[test]
    fn focus_interior_points_inside() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../web/dbs/atlases/");
        let (Ok(meta), Ok(bin)) = (std::fs::read_to_string(format!("{dir}focus_2026.json")), std::fs::read(format!("{dir}focus_2026.bin"))) else { return };
        let a = super::MeshAtlas::parse(&meta, &bin).unwrap();
        let (mut tot, mut ok) = (0usize, 0usize);
        let t0 = std::time::Instant::now();
        for s in &a.structures {
            for p in s.pts.iter() {
                tot += 1;
                ok += s.contains([p[0] as f64, p[1] as f64, p[2] as f64]) as usize;
            }
        }
        let frac = ok as f64 / tot as f64;
        eprintln!("FOCUS: {} structures, {ok}/{tot} interior points inside ({:.0} ms)", a.structures.len(), t0.elapsed().as_secs_f64() * 1e3);
        assert!(frac > 0.97, "only {frac} of interior points inside");
    }
}
