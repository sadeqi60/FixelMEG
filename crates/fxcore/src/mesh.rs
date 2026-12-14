//! Triangle surface meshes: geometry info, icospheres, smoothing, decimation,
//! FreeSurfer surface IO and marching cubes on label volumes.

use crate::geom::*;
use rayon::prelude::*;
use std::collections::HashMap;

#[derive(Clone, Debug, Default)]
pub struct Surface {
    pub rr: Vec<V3>,
    pub tris: Vec<[usize; 3]>,
    pub nn: Vec<V3>,
    pub tri_nn: Vec<V3>,
    pub tri_area: Vec<f64>,
    pub neighbor_tri: Vec<Vec<usize>>,
}

impl Surface {
    pub fn new(rr: Vec<V3>, tris: Vec<[usize; 3]>) -> Self {
        let mut s = Surface { rr, tris, ..Default::default() };
        s.complete();
        s
    }
    /// Compute triangle normals/areas, vertex normals and vertex->triangle adjacency.
    pub fn complete(&mut self) {
        let n = self.rr.len();
        self.tri_nn = Vec::with_capacity(self.tris.len());
        self.tri_area = Vec::with_capacity(self.tris.len());
        self.nn = vec![[0.0; 3]; n];
        self.neighbor_tri = vec![vec![]; n];
        for (ti, t) in self.tris.iter().enumerate() {
            let r1 = self.rr[t[0]];
            let r2 = self.rr[t[1]];
            let r3 = self.rr[t[2]];
            let c = cross(sub(r2, r1), sub(r3, r1));
            let size = norm(c);
            self.tri_area.push(size / 2.0);
            let tn = if size > 0.0 { scale(c, 1.0 / size) } else { c };
            self.tri_nn.push(tn);
            for &v in t {
                self.nn[v] = add(self.nn[v], c);
                self.neighbor_tri[v].push(ti);
            }
        }
        for v in self.nn.iter_mut() {
            *v = normalize(*v);
        }
    }
    pub fn vertex_neighbors(&self) -> Vec<Vec<usize>> {
        let mut nb: Vec<Vec<usize>> = vec![vec![]; self.rr.len()];
        for t in &self.tris {
            for k in 0..3 {
                let a = t[k];
                let b = t[(k + 1) % 3];
                if !nb[a].contains(&b) {
                    nb[a].push(b);
                }
                if !nb[b].contains(&a) {
                    nb[b].push(a);
                }
            }
        }
        nb
    }
    pub fn transform(&mut self, t: &Transform) {
        for r in self.rr.iter_mut() {
            *r = t.apply(*r);
        }
        self.complete();
    }
    pub fn scale(&mut self, s: f64) {
        for r in self.rr.iter_mut() {
            *r = scale(*r, s);
        }
        self.complete();
    }
    /// Solid-angle sum test: is point inside closed surface?
    pub fn contains(&self, p: V3) -> bool {
        let mut tot = 0.0;
        for t in &self.tris {
            tot += solid_angle(p, self.rr[t[0]], self.rr[t[1]], self.rr[t[2]]);
        }
        (tot / (2.0 * std::f64::consts::PI)).abs() > 1.5
    }
    /// Minimum distance from p to any vertex.
    pub fn min_vertex_dist(&self, p: V3) -> f64 {
        self.rr.iter().map(|r| norm(sub(*r, p))).fold(f64::INFINITY, f64::min)
    }
    pub fn centroid(&self) -> V3 {
        let mut c = [0.0; 3];
        for r in &self.rr {
            c = add(c, *r);
        }
        scale(c, 1.0 / self.rr.len() as f64)
    }
    pub fn flat_positions_f32(&self) -> Vec<f32> {
        self.rr.iter().flat_map(|r| [r[0] as f32, r[1] as f32, r[2] as f32]).collect()
    }
    pub fn flat_normals_f32(&self) -> Vec<f32> {
        self.nn.iter().flat_map(|r| [r[0] as f32, r[1] as f32, r[2] as f32]).collect()
    }
    pub fn flat_tris_u32(&self) -> Vec<u32> {
        self.tris.iter().flat_map(|t| [t[0] as u32, t[1] as u32, t[2] as u32]).collect()
    }
}

pub fn solid_angle(p: V3, a: V3, b: V3, c: V3) -> f64 {
    let v1 = sub(a, p);
    let v2 = sub(b, p);
    let v3 = sub(c, p);
    let l1 = norm(v1);
    let l2 = norm(v2);
    let l3 = norm(v3);
    let triple = dot(v1, cross(v2, v3));
    let s = l1 * l2 * l3 + dot(v1, v2) * l3 + dot(v1, v3) * l2 + dot(v2, v3) * l1;
    2.0 * triple.atan2(s)
}

/// Icosahedron subdivided `grade` times, projected onto the unit sphere
/// (vertex count 10*4^grade + 2; grade 4 -> 2562 vertices / 5120 triangles).
pub fn icosphere(grade: usize) -> Surface {
    let t = (1.0 + 5f64.sqrt()) / 2.0;
    let mut rr: Vec<V3> = vec![
        [-1.0, t, 0.0], [1.0, t, 0.0], [-1.0, -t, 0.0], [1.0, -t, 0.0],
        [0.0, -1.0, t], [0.0, 1.0, t], [0.0, -1.0, -t], [0.0, 1.0, -t],
        [t, 0.0, -1.0], [t, 0.0, 1.0], [-t, 0.0, -1.0], [-t, 0.0, 1.0],
    ];
    for r in rr.iter_mut() {
        *r = normalize(*r);
    }
    let mut tris: Vec<[usize; 3]> = vec![
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ];
    for _ in 0..grade {
        let mut cache: HashMap<(usize, usize), usize> = HashMap::new();
        let mut new_tris = Vec::with_capacity(tris.len() * 4);
        let mut mid = |a: usize, b: usize, rr: &mut Vec<V3>| -> usize {
            let key = if a < b { (a, b) } else { (b, a) };
            if let Some(&i) = cache.get(&key) {
                return i;
            }
            let m = normalize(scale(add(rr[a], rr[b]), 0.5));
            rr.push(m);
            cache.insert(key, rr.len() - 1);
            rr.len() - 1
        };
        for tr in &tris {
            let a = mid(tr[0], tr[1], &mut rr);
            let b = mid(tr[1], tr[2], &mut rr);
            let c = mid(tr[2], tr[0], &mut rr);
            new_tris.push([tr[0], a, c]);
            new_tris.push([tr[1], b, a]);
            new_tris.push([tr[2], c, b]);
            new_tris.push([a, b, c]);
        }
        tris = new_tris;
    }
    let mut s = Surface::new(rr, tris);
    // ensure outward normals
    let c = s.centroid();
    let mut out = 0.0;
    for (i, n) in s.nn.iter().enumerate() {
        out += dot(*n, sub(s.rr[i], c));
    }
    if out < 0.0 {
        for t in s.tris.iter_mut() {
            t.swap(1, 2);
        }
        s.complete();
    }
    s
}

/// Read a FreeSurfer triangle surface (e.g. inner_skull.surf). Returns vertices in mm.
pub fn read_freesurfer_surface(buf: &[u8]) -> Result<Surface, String> {
    if buf.len() < 3 {
        return Err("too short".into());
    }
    let magic = ((buf[0] as u32) << 16) | ((buf[1] as u32) << 8) | buf[2] as u32;
    if magic != 16777214 {
        return Err("unsupported FreeSurfer surface (only triangle format)".into());
    }
    let mut p = 3;
    // two newline-terminated lines
    let mut nl = 0;
    while p < buf.len() && nl < 2 {
        if buf[p] == b'\n' {
            nl += 1;
        }
        p += 1;
    }
    let rd = |p: usize| i32::from_be_bytes([buf[p], buf[p + 1], buf[p + 2], buf[p + 3]]);
    let rf = |p: usize| f32::from_be_bytes([buf[p], buf[p + 1], buf[p + 2], buf[p + 3]]);
    let nv = rd(p) as usize;
    let nf = rd(p + 4) as usize;
    p += 8;
    let mut rr = Vec::with_capacity(nv);
    for i in 0..nv {
        let q = p + 12 * i;
        rr.push([rf(q) as f64, rf(q + 4) as f64, rf(q + 8) as f64]);
    }
    p += 12 * nv;
    let mut tris = Vec::with_capacity(nf);
    for i in 0..nf {
        let q = p + 12 * i;
        tris.push([rd(q) as usize, rd(q + 4) as usize, rd(q + 8) as usize]);
    }
    Ok(Surface::new(rr, tris))
}

/// Taubin (lambda/mu) smoothing — smooths without shrinking.
pub fn taubin_smooth(s: &mut Surface, iterations: usize, lambda: f64, mu: f64) {
    let nb = s.vertex_neighbors();
    for _ in 0..iterations {
        for &f in &[lambda, mu] {
            let old = s.rr.clone();
            s.rr.par_iter_mut().enumerate().for_each(|(i, r)| {
                let n = &nb[i];
                if n.is_empty() {
                    return;
                }
                let mut c = [0.0; 3];
                for &j in n {
                    c = add(c, old[j]);
                }
                c = scale(c, 1.0 / n.len() as f64);
                *r = add(old[i], scale(sub(c, old[i]), f));
            });
        }
    }
    s.complete();
}

/// Marching cubes (tetrahedral decomposition variant for robustness and a closed,
/// consistently oriented mesh) on a binary mask. `mask[x + nx*(y + ny*z)]`.
/// Vertices are returned in voxel coordinates; triangles oriented with normals
/// pointing from inside (mask=1) to outside.
pub fn marching_tetrahedra(mask: &[u8], dims: [usize; 3]) -> Surface {
    let [nx, ny, nz] = dims;
    let idx = |x: usize, y: usize, z: usize| x + nx * (y + ny * z);
    let val = |x: isize, y: isize, z: isize| -> f64 {
        if x < 0 || y < 0 || z < 0 || x as usize >= nx || y as usize >= ny || z as usize >= nz {
            0.0
        } else if mask[idx(x as usize, y as usize, z as usize)] != 0 {
            1.0
        } else {
            0.0
        }
    };
    // cube corners
    const C: [[isize; 3]; 8] = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]];
    // 6 tetrahedra sharing the diagonal 0-6
    const T: [[usize; 4]; 6] = [[0, 5, 1, 6], [0, 1, 2, 6], [0, 2, 3, 6], [0, 3, 7, 6], [0, 7, 4, 6], [0, 4, 5, 6]];
    // per z-slab parallel generation with edge keys (global grid edge ids)
    let slabs: Vec<(Vec<(u64, V3)>, Vec<[u64; 3]>)> = (-1..nz as isize)
        .into_par_iter()
        .map(|z| {
            let mut verts: Vec<(u64, V3)> = vec![];
            let mut tris: Vec<[u64; 3]> = vec![];
            let gx = nx as u64 + 2;
            let gy = ny as u64 + 2;
            let gid = |p: [isize; 3]| -> u64 { ((p[0] + 1) as u64) + gx * (((p[1] + 1) as u64) + gy * ((p[2] + 1) as u64)) };
            for y in -1..ny as isize {
                for x in -1..nx as isize {
                    let mut v = [0.0; 8];
                    let mut any_in = false;
                    let mut any_out = false;
                    for k in 0..8 {
                        v[k] = val(x + C[k][0], y + C[k][1], z + C[k][2]);
                        if v[k] > 0.5 {
                            any_in = true
                        } else {
                            any_out = true
                        }
                    }
                    if !(any_in && any_out) {
                        continue;
                    }
                    let corner = |k: usize| -> [isize; 3] { [x + C[k][0], y + C[k][1], z + C[k][2]] };
                    for t in &T {
                        let inside: Vec<usize> = t.iter().cloned().filter(|&k| v[k] > 0.5).collect();
                        let outside: Vec<usize> = t.iter().cloned().filter(|&k| v[k] <= 0.5).collect();
                        if inside.is_empty() || outside.is_empty() {
                            continue;
                        }
                        let mut edge = |a: usize, b: usize| -> u64 {
                            let (pa, pb) = (corner(a), corner(b));
                            let (ga, gb) = (gid(pa), gid(pb));
                            let key = if ga < gb { ga * 8_000_000_000 + gb } else { gb * 8_000_000_000 + ga };
                            let pos = [
                                (pa[0] + pb[0]) as f64 * 0.5,
                                (pa[1] + pb[1]) as f64 * 0.5,
                                (pa[2] + pb[2]) as f64 * 0.5,
                            ];
                            verts.push((key, pos));
                            key
                        };
                        // orientation: compute with tetra orientation sign
                        let p = |k: usize| -> V3 {
                            let c = corner(k);
                            [c[0] as f64, c[1] as f64, c[2] as f64]
                        };
                        let mut emit = |a: u64, b: u64, c: u64, pa: V3, pb: V3, pc: V3, inside_pt: V3| {
                            let n = cross(sub(pb, pa), sub(pc, pa));
                            let centroid = scale(add(add(pa, pb), pc), 1.0 / 3.0);
                            if dot(n, sub(centroid, inside_pt)) >= 0.0 {
                                tris.push([a, b, c]);
                            } else {
                                tris.push([a, c, b]);
                            }
                        };
                        let mid = |a: usize, b: usize| -> V3 { scale(add(p(a), p(b)), 0.5) };
                        match inside.len() {
                            1 => {
                                let i = inside[0];
                                let (o0, o1, o2) = (outside[0], outside[1], outside[2]);
                                let (e0, e1, e2) = (edge(i, o0), edge(i, o1), edge(i, o2));
                                emit(e0, e1, e2, mid(i, o0), mid(i, o1), mid(i, o2), p(i));
                            }
                            3 => {
                                let o = outside[0];
                                let (i0, i1, i2) = (inside[0], inside[1], inside[2]);
                                let (e0, e1, e2) = (edge(o, i0), edge(o, i1), edge(o, i2));
                                let ic = scale(add(add(p(i0), p(i1)), p(i2)), 1.0 / 3.0);
                                emit(e0, e1, e2, mid(o, i0), mid(o, i1), mid(o, i2), ic);
                            }
                            2 => {
                                let (i0, i1) = (inside[0], inside[1]);
                                let (o0, o1) = (outside[0], outside[1]);
                                let a = edge(i0, o0);
                                let b = edge(i0, o1);
                                let c = edge(i1, o1);
                                let d = edge(i1, o0);
                                let ic = scale(add(p(i0), p(i1)), 0.5);
                                let (pa, pb, pc, pd) = (mid(i0, o0), mid(i0, o1), mid(i1, o1), mid(i1, o0));
                                emit(a, b, c, pa, pb, pc, ic);
                                emit(a, c, d, pa, pc, pd, ic);
                            }
                            _ => {}
                        }
                    }
                }
            }
            (verts, tris)
        })
        .collect();
    let mut map: HashMap<u64, usize> = HashMap::new();
    let mut rr: Vec<V3> = vec![];
    let mut tris: Vec<[usize; 3]> = vec![];
    for (verts, ts) in slabs {
        for (k, p) in verts {
            map.entry(k).or_insert_with(|| {
                rr.push(p);
                rr.len() - 1
            });
        }
        for t in ts {
            let a = map[&t[0]];
            let b = map[&t[1]];
            let c = map[&t[2]];
            if a != b && b != c && a != c {
                tris.push([a, b, c]);
            }
        }
    }
    Surface::new(rr, tris)
}

/// Keep only the largest connected component (by vertex count) of a mesh.
pub fn largest_component(s: &Surface) -> Surface {
    let n = s.rr.len();
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(p: &mut Vec<usize>, mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    for t in &s.tris {
        for k in 0..2 {
            let a = find(&mut parent, t[k]);
            let b = find(&mut parent, t[k + 1]);
            if a != b {
                parent[a] = b;
            }
        }
    }
    let mut count: HashMap<usize, usize> = HashMap::new();
    for i in 0..n {
        let r = find(&mut parent, i);
        *count.entry(r).or_insert(0) += 1;
    }
    let best = count.iter().max_by_key(|(_, &c)| c).map(|(&r, _)| r).unwrap_or(0);
    let mut remap = vec![usize::MAX; n];
    let mut rr = vec![];
    for i in 0..n {
        if find(&mut parent, i) == best {
            remap[i] = rr.len();
            rr.push(s.rr[i]);
        }
    }
    let tris = s
        .tris
        .iter()
        .filter(|t| remap[t[0]] != usize::MAX)
        .map(|t| [remap[t[0]], remap[t[1]], remap[t[2]]])
        .collect();
    Surface::new(rr, tris)
}

/// Vertex-clustering decimation onto a grid of `cell` size (same units as rr).
pub fn decimate_cluster(s: &Surface, cell: f64) -> Surface {
    let mut map: HashMap<(i64, i64, i64), usize> = HashMap::new();
    let mut acc: Vec<(V3, usize)> = vec![];
    let mut vmap = vec![0usize; s.rr.len()];
    for (i, r) in s.rr.iter().enumerate() {
        let key = ((r[0] / cell).floor() as i64, (r[1] / cell).floor() as i64, (r[2] / cell).floor() as i64);
        let id = *map.entry(key).or_insert_with(|| {
            acc.push(([0.0; 3], 0));
            acc.len() - 1
        });
        acc[id].0 = add(acc[id].0, *r);
        acc[id].1 += 1;
        vmap[i] = id;
    }
    let rr: Vec<V3> = acc.iter().map(|(p, c)| scale(*p, 1.0 / *c as f64)).collect();
    let mut seen = std::collections::HashSet::new();
    let mut tris = vec![];
    for t in &s.tris {
        let a = vmap[t[0]];
        let b = vmap[t[1]];
        let c = vmap[t[2]];
        if a == b || b == c || a == c {
            continue;
        }
        let mut k = [a, b, c];
        k.sort();
        if seen.insert(k) {
            tris.push([a, b, c]);
        }
    }
    // drop unused vertices
    let mut used = vec![false; rr.len()];
    for t in &tris {
        for &v in t {
            used[v] = true;
        }
    }
    let mut remap = vec![0usize; rr.len()];
    let mut nrr = vec![];
    for i in 0..rr.len() {
        if used[i] {
            remap[i] = nrr.len();
            nrr.push(rr[i]);
        }
    }
    let tris = tris.iter().map(|t| [remap[t[0]], remap[t[1]], remap[t[2]]]).collect();
    Surface::new(nrr, tris)
}
