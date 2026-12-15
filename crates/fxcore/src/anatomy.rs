//! Brainchop label volume (mindsnap, 104 classes, DK atlas) + conformed T1 ->
//! subject anatomy: head surface, inner skull, white/pial surfaces, cortical
//! source space with patch normals and multi-atlas parcellations.

use crate::geom::*;
use crate::mesh::Surface;
use crate::mri::*;
use rayon::prelude::*;
use serde::Serialize;

pub const N_DK: usize = 34;

pub const DK_NAMES: [&str; N_DK] = [
    "bankssts", "caudalanteriorcingulate", "caudalmiddlefrontal", "cuneus", "entorhinal", "fusiform",
    "inferiorparietal", "inferiortemporal", "isthmuscingulate", "lateraloccipital", "lateralorbitofrontal",
    "lingual", "medialorbitofrontal", "middletemporal", "parahippocampal", "paracentral", "parsopercularis",
    "parsorbitalis", "parstriangularis", "pericalcarine", "postcentral", "posteriorcingulate", "precentral",
    "precuneus", "rostralanteriorcingulate", "rostralmiddlefrontal", "superiorfrontal", "superiorparietal",
    "superiortemporal", "supramarginal", "frontalpole", "temporalpole", "transversetemporal", "insula",
];

/// Lobe of each DK region (index into LOBE_NAMES).
pub const LOBE_NAMES: [&str; 6] = ["frontal", "parietal", "temporal", "occipital", "cingulate", "insula"];
pub const DK_LOBE: [u8; N_DK] = [
    2, 4, 0, 3, 2, 2, 1, 2, 4, 3, 0, 3, 0, 2, 2, 0, 0, 0, 0, 3, 1, 4, 0, 1, 4, 0, 0, 1, 2, 1, 0, 2, 2, 5,
];

/// mindsnap label sets
const L_WHITE: [u8; 11] = [85, 69, 71, 73, 75, 77, 79, 81, 83, 87, 88];
const R_WHITE: [u8; 11] = [86, 70, 72, 74, 76, 78, 80, 82, 84, 89, 90];
const MIDLINE: [u8; 6] = [91, 99, 100, 101, 102, 103];

/// Parcel index of sources that an atlas does not cover (e.g. volume sources
/// for a cortical atlas, cortical sources for a subcortical atlas).
pub const NONE: u32 = u32::MAX;

#[derive(Clone, Debug, Serialize)]
pub struct Parcellation {
    pub name: String,
    pub labels: Vec<String>,
    /// per-source parcel index (NONE = not covered)
    pub src_parcel: Vec<u32>,
    /// RGB per parcel
    pub colors: Vec<[u8; 3]>,
    /// 0 left, 1 right, 2 midline
    pub hemi: Vec<u8>,
    /// "cortical", "subcortical", "cerebellum" or "whole-brain"
    pub kind: String,
    /// per pial vertex parcel (display), when sampled at the vertices
    #[serde(skip)]
    pub vert_parcel: Option<[Vec<u32>; 2]>,
    /// short id ("dk", "schaefer200_7n", ...)
    pub id: String,
    pub citation: String,
}

impl Parcellation {
    pub fn new(id: &str, name: &str, kind: &str, labels: Vec<String>, src_parcel: Vec<u32>, colors: Vec<[u8; 3]>, hemi: Vec<u8>) -> Self {
        Parcellation { name: name.into(), labels, src_parcel, colors, hemi, kind: kind.into(), vert_parcel: None, id: id.into(), citation: String::new() }
    }
    /// Number of sources per parcel.
    pub fn counts(&self) -> Vec<usize> {
        let mut c = vec![0usize; self.labels.len()];
        for &p in &self.src_parcel {
            if p != NONE {
                c[p as usize] += 1;
            }
        }
        c
    }
    /// Remove parcels without sources (indices are compacted).
    pub fn drop_empty(self) -> Self {
        self.drop_empty_remap().0
    }
    /// As `drop_empty`, also returning old index -> new index (NONE if dropped).
    pub fn drop_empty_remap(mut self) -> (Self, Vec<u32>) {
        let cnt = self.counts();
        let mut remap = vec![NONE; self.labels.len()];
        let (mut l2, mut h2, mut c2) = (vec![], vec![], vec![]);
        for i in 0..self.labels.len() {
            if cnt[i] > 0 {
                remap[i] = l2.len() as u32;
                l2.push(self.labels[i].clone());
                h2.push(self.hemi[i]);
                c2.push(self.colors[i]);
            }
        }
        let rm = |p: &mut u32| {
            if *p != NONE {
                *p = remap[*p as usize]
            }
        };
        self.src_parcel.iter_mut().for_each(rm);
        if let Some(vp) = self.vert_parcel.as_mut() {
            vp[0].iter_mut().for_each(rm);
            vp[1].iter_mut().for_each(rm);
        }
        self.labels = l2;
        self.hemi = h2;
        self.colors = c2;
        (self, remap)
    }
    /// True when some covered sources are volume sources.
    pub fn has_volume(&self, n_surf: usize) -> bool {
        self.src_parcel[n_surf.min(self.src_parcel.len())..].iter().any(|&p| p != NONE)
    }
}

#[derive(Clone, Debug)]
pub struct SourceSpace {
    /// positions in metres, MRI (tkr) frame
    pub rr: Vec<V3>,
    pub nn: Vec<V3>,
    pub hemi: Vec<u8>,
    /// DK index 0..68 (lh 0..33, rh 34..67); u16::MAX for volume sources
    pub dk: Vec<u16>,
    /// sources [0, n_surf) lie on the cortex, [n_surf, len) form the volume
    /// (subcortical + cerebellar) part of a mixed source space
    pub n_surf: usize,
    /// brainchop (aseg) label of each volume source
    pub vol_label: Vec<u8>,
}

/// brainchop / FreeSurfer aseg structures that receive volume sources:
/// thalamus, caudate, putamen, pallidum, hippocampus, amygdala, accumbens,
/// ventral DC (both sides), brain stem, cerebellar white matter and cortex.
pub const DEEP_LABELS: [u8; 21] = [69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 94, 95, 96, 97, 98];

/// Hemisphere of a brainchop label (0 left, 1 right, 2 midline).
pub fn label_hemi(l: u8) -> u8 {
    match l {
        1..=34 => 0,
        35..=68 => 1,
        69..=86 => if l % 2 == 1 { 0 } else { 1 },
        87 | 88 => 0,
        89 | 90 => 1,
        95 | 97 => 0,
        96 | 98 => 1,
        _ => 2,
    }
}

pub struct Anatomy {
    /// scalp surface used for coregistration (3 mm clusters)
    pub head: Surface,
    /// finer scalp mesh for display (same as `head` unless an HD mesh was requested)
    pub head_display: Surface,
    pub inner_skull: Surface,
    /// 3-layer EEG BEM shells (same topology as `inner_skull`)
    pub outer_skull: Surface,
    pub scalp: Surface,
    /// [lh, rh] pial (display) surfaces in mm
    pub pial: [Surface; 2],
    pub white: [Surface; 2],
    pub src: SourceSpace,
    /// For each pial vertex (lh then rh), index of nearest source
    pub pial_to_src: [Vec<u32>; 2],
    /// For each pial vertex, DK label (0..68)
    pub pial_dk: [Vec<u16>; 2],
    /// display meshes of deep structures: (brainchop label, surface in mm)
    pub deep: Vec<(u8, Surface)>,
    pub timings: Vec<(String, f64)>,
}

pub struct AnatomyParams {
    pub spacing_mm: f64,
    pub bem_ico: usize,
    pub display_decim_mm: f64,
    /// grid spacing of the subcortical / cerebellar volume sources (0 = none)
    pub vol_spacing_mm: f64,
    /// build smooth meshes of the subcortical structures for display
    pub deep_meshes: bool,
}

impl Default for AnatomyParams {
    fn default() -> Self {
        AnatomyParams { spacing_mm: 5.0, bem_ico: 4, display_decim_mm: 1.2, vol_spacing_mm: 5.0, deep_meshes: true }
    }
}

fn now() -> f64 {
    crate::clock::now_ms()
}

fn hemi_masks(labels: &[u8]) -> [Vec<u8>; 2] {
    // assign midline structures to the nearest hemisphere WM
    let seeds: Vec<u16> = labels.par_iter().map(|&l| if l == 85 { 1 } else if l == 86 { 2 } else { 0 }).collect();
    let near = nearest_label_map(&seeds);
    let mut out = [vec![0u8; NV], vec![0u8; NV]];
    let (a, b) = out.split_at_mut(1);
    a[0].par_iter_mut().zip(b[0].par_iter_mut()).enumerate().for_each(|(i, (l, r))| {
        let lab = labels[i];
        if L_WHITE.contains(&lab) {
            *l = 1;
        } else if R_WHITE.contains(&lab) {
            *r = 1;
        } else if MIDLINE.contains(&lab) {
            if near[i] == 1 {
                *l = 1
            } else {
                *r = 1
            }
        }
    });
    out
}

fn close(mask: &[u8], r: usize) -> Vec<u8> {
    erode(&dilate(mask, r), r)
}

/// Build the anatomy from conformed T1 (uint8 256^3) and mindsnap labels.
pub fn build(t1: &[u8], labels: &[u8], p: &AnatomyParams, progress: &dyn Fn(&str, f64)) -> Anatomy {
    let mut timings = vec![];
    let mut t0 = now();
    let mut lap = |name: &str, timings: &mut Vec<(String, f64)>| {
        let t = now();
        timings.push((name.to_string(), t - t0));
        t0 = t;
    };

    // ---- head surface
    progress("head surface", 0.05);
    let hm = head_mask(t1);
    let head = mask_to_surface(&hm, 3.0, 8);
    let head_display = if p.display_decim_mm < 1.2 { mask_to_surface(&hm, (p.display_decim_mm * 1.5).max(1.0), 12) } else { head.clone() };
    lap("head surface", &mut timings);

    // ---- white / pial
    progress("white matter surfaces", 0.15);
    let wm = hemi_masks(labels);
    let mut white = [Surface::default(), Surface::default()];
    let mut pial = [Surface::default(), Surface::default()];
    for h in 0..2 {
        let m = fill_holes(&largest_component(&close(&wm[h], 1)));
        white[h] = mask_to_surface(&m, 0.0, 6);
        progress("pial surfaces", 0.3 + 0.15 * h as f64);
        let (lo, hi) = if h == 0 { (1u8, 34u8) } else { (35, 68) };
        let pm: Vec<u8> = m.par_iter().zip(labels.par_iter()).map(|(&w, &l)| (w != 0 || (l >= lo && l <= hi)) as u8).collect();
        let pm = fill_holes(&largest_component(&close(&pm, 1)));
        // HD meshes keep more vertices: smooth a little more to remove voxel terracing
        pial[h] = mask_to_surface(&pm, p.display_decim_mm, if p.display_decim_mm <= 0.0 { 30 } else if p.display_decim_mm < 1.0 { 18 } else { 10 });
    }
    drop(wm);
    lap("cortical surfaces", &mut timings);

    // ---- cortical labels: nearest cortex label for any voxel
    progress("cortical labels", 0.6);
    let seeds: Vec<u16> = labels.par_iter().map(|&l| if (1..=68).contains(&l) { l as u16 } else { 0 }).collect();
    let near = nearest_label_map(&seeds);
    drop(seeds);
    let dk_at = |r_mm: V3, hemi: usize| -> u16 {
        let v = tkr2vox(r_mm);
        let (x, y, z) = (v[0].round().clamp(0.0, 255.0) as usize, v[1].round().clamp(0.0, 255.0) as usize, v[2].round().clamp(0.0, 255.0) as usize);
        let mut l = near[vidx(x, y, z)];
        if l == 0 {
            return (hemi * N_DK) as u16;
        }
        l -= 1; // 0..67
        let lh = (l as usize) < N_DK;
        if lh && hemi == 1 {
            l += N_DK as u16
        } else if !lh && hemi == 0 {
            l -= N_DK as u16
        }
        l
    };
    lap("label map", &mut timings);

    // ---- inner skull: closed brain mask dilated, shrink-wrapped icosphere
    progress("inner skull", 0.7);
    let mut brain: Vec<u8> = labels.par_iter().map(|&l| (l != 0) as u8).collect();
    // trim brainstem below the cerebellum
    let mut min_cb = usize::MAX; // max voxel j (inferior) of cerebellum
    let mut max_j = 0usize;
    for i in 0..NV {
        let l = labels[i];
        if (95..=98).contains(&l) {
            let j = (i / D) % D;
            max_j = max_j.max(j);
            min_cb = 0;
        }
    }
    if min_cb == 0 {
        for i in 0..NV {
            if (i / D) % D > max_j {
                brain[i] = 0;
            }
        }
    }
    let brain = fill_holes(&erode(&dilate(&largest_component(&brain), 6), 3));
    let inner_skull = shrinkwrap(&brain, p.bem_ico, 4);
    drop(brain);
    let (outer_skull, scalp) = bem_shells(&inner_skull, &hm);
    drop(hm);
    lap("inner skull", &mut timings);

    // ---- source space from white surfaces
    progress("source space", 0.85);
    let mut rr = vec![];
    let mut nn = vec![];
    let mut hemi = vec![];
    let mut dk = vec![];
    for h in 0..2 {
        let w = &white[h];
        let chosen = poisson_subsample(&w.rr, p.spacing_mm);
        let pts: Vec<V3> = chosen.iter().map(|&i| w.rr[i]).collect();
        let grid = PointGrid::new(&pts, p.spacing_mm);
        // vertex areas
        let mut va = vec![0.0; w.rr.len()];
        for (ti, t) in w.tris.iter().enumerate() {
            for &v in t {
                va[v] += w.tri_area[ti] / 3.0;
            }
        }
        let assign: Vec<usize> = w.rr.par_iter().map(|r| grid.nearest(*r).map(|x| x.0).unwrap_or(0)).collect();
        let mut acc = vec![[0.0; 3]; pts.len()];
        for (vi, &s) in assign.iter().enumerate() {
            acc[s] = add(acc[s], scale(w.nn[vi], va[vi]));
        }
        let keep: Vec<bool> = chosen.par_iter().map(|&vi| {
            let r = w.rr[vi];
            inner_skull.contains(r) && inner_skull.min_vertex_dist(r) >= 3.0
        }).collect();
        for (k, &vi) in chosen.iter().enumerate() {
            let n = if norm(acc[k]) > 0.0 { normalize(acc[k]) } else { w.nn[vi] };
            let r = w.rr[vi];
            // exclude sources outside / too close to the inner skull
            if !keep[k] {
                continue;
            }
            rr.push(scale(r, 1e-3));
            nn.push(n);
            hemi.push(h as u8);
            dk.push(dk_at(add(r, scale(n, 1.5)), h));
        }
    }
    let n_surf = rr.len();
    // ---- volume sources: regular grid inside the deep grey structures and the cerebellum
    let mut vol_label = vec![];
    if p.vol_spacing_mm > 0.0 {
        progress("volume sources", 0.88);
        let step = p.vol_spacing_mm.max(2.0);
        let n = (256.0 / step).ceil() as usize;
        let off = (256.0 - (n - 1) as f64 * step) / 2.0;
        let mut cand = vec![];
        for kz in 0..n {
            for ky in 0..n {
                for kx in 0..n {
                    let v = [off + kx as f64 * step, off + ky as f64 * step, off + kz as f64 * step];
                    let (x, y, z) = (v[0].round() as usize, v[1].round() as usize, v[2].round() as usize);
                    if x >= D || y >= D || z >= D {
                        continue;
                    }
                    let l = labels[vidx(x, y, z)];
                    if DEEP_LABELS.contains(&l) {
                        cand.push((vox2tkr([x as f64, y as f64, z as f64]), l));
                    }
                }
            }
        }
        let keep: Vec<bool> = cand.par_iter().map(|(r, _)| inner_skull.contains(*r) && inner_skull.min_vertex_dist(*r) >= 3.0).collect();
        for ((r, l), k) in cand.into_iter().zip(keep) {
            if !k {
                continue;
            }
            rr.push(scale(r, 1e-3));
            nn.push([0.0, 0.0, 1.0]);
            let h = label_hemi(l);
            hemi.push(if h == 2 { (r[0] > 0.0) as u8 } else { h });
            dk.push(u16::MAX);
            vol_label.push(l);
        }
    }
    let src = SourceSpace { rr, nn, hemi, dk, n_surf, vol_label };

    // pial -> source mapping and pial DK labels (display)
    let mut pial_to_src = [vec![], vec![]];
    let mut pial_dk = [vec![], vec![]];
    for h in 0..2 {
        let idx: Vec<usize> = (0..src.n_surf).filter(|&i| src.hemi[i] as usize == h).collect();
        let pts: Vec<V3> = idx.iter().map(|&i| scale(src.rr[i], 1e3)).collect();
        let grid = PointGrid::new(&pts, p.spacing_mm);
        // map via white: nearest source to pial vertex pushed inward 1.5mm
        pial_to_src[h] = pial[h].rr.par_iter().zip(pial[h].nn.par_iter()).map(|(r, n)| idx[grid.nearest(sub(*r, scale(*n, 1.5))).map(|x| x.0).unwrap_or(0)] as u32).collect();
        pial_dk[h] = pial[h].rr.par_iter().zip(pial[h].nn.par_iter()).map(|(r, n)| dk_at(sub(*r, scale(*n, 0.7)), h)).collect();
    }
    lap("source space", &mut timings);
    // ---- smooth display meshes of the deep structures
    let mut deep = vec![];
    if p.deep_meshes {
        progress("subcortical meshes", 0.93);
        let set: Vec<u8> = DEEP_LABELS.iter().cloned().filter(|l| !(95..=96).contains(l)).collect();
        deep = set
            .par_iter()
            .map(|&l| {
                let m: Vec<u8> = labels.iter().map(|&v| (v == l || (l >= 97 && v == l - 2)) as u8).collect();
                // full-resolution mesh; 40 Taubin iterations remove the voxel terraces while keeping volume
                (l, mask_to_surface(&m, 0.0, 40))
            })
            .filter(|(_, s)| !s.rr.is_empty())
            .collect();
        lap("subcortical meshes", &mut timings);
    }
    progress("done", 1.0);
    Anatomy { head, head_display, inner_skull, outer_skull, scalp, pial, white, src, pial_to_src, pial_dk, deep, timings }
}

// ---------------------------------------------------------------- atlases
fn hsv(h: f64, s: f64, v: f64) -> [u8; 3] {
    let i = (h * 6.0).floor();
    let f = h * 6.0 - i;
    let (p, q, t) = (v * (1.0 - s), v * (1.0 - f * s), v * (1.0 - (1.0 - f) * s));
    let (r, g, b) = match (i as i64).rem_euclid(6) {
        0 => (v, t, p),
        1 => (q, v, p),
        2 => (p, v, t),
        3 => (p, q, v),
        4 => (t, p, v),
        _ => (v, p, q),
    };
    [(r * 255.0) as u8, (g * 255.0) as u8, (b * 255.0) as u8]
}

pub fn dk_parcellation(src: &SourceSpace, dk_colors: &[[u8; 3]]) -> Parcellation {
    let mut labels = vec![];
    let mut hemi = vec![];
    for h in 0..2 {
        for n in DK_NAMES {
            labels.push(format!("{}-{}", n, if h == 0 { "lh" } else { "rh" }));
            hemi.push(h as u8);
        }
    }
    let src_parcel = src.dk.iter().map(|&d| if d == u16::MAX { NONE } else { d as u32 }).collect();
    let mut p = Parcellation::new("dk", "Desikan-Killiany (68)", "cortical", labels, src_parcel, dk_colors.to_vec(), hemi);
    p.citation = "Desikan RS et al. (2006) NeuroImage 31:968; labels from brainchop (mindsnap)".into();
    p
}

pub fn lobe_parcellation(src: &SourceSpace) -> Parcellation {
    let n = LOBE_NAMES.len();
    let mut labels = vec![];
    let mut hemi = vec![];
    let mut colors = vec![];
    let base: [[u8; 3]; 6] = [[230, 97, 70], [90, 160, 230], [110, 200, 120], [240, 200, 70], [190, 120, 220], [240, 150, 190]];
    for h in 0..2 {
        for (i, l) in LOBE_NAMES.iter().enumerate() {
            labels.push(format!("{}-{}", l, if h == 0 { "lh" } else { "rh" }));
            hemi.push(h as u8);
            let c = base[i];
            colors.push(if h == 0 { c } else { [(c[0] as f64 * 0.8) as u8, (c[1] as f64 * 0.8) as u8, (c[2] as f64 * 0.8) as u8] });
        }
    }
    let src_parcel = src
        .dk
        .iter()
        .map(|&d| {
            if d == u16::MAX {
                return NONE;
            }
            let h = d as usize / N_DK;
            (h * n + DK_LOBE[d as usize % N_DK] as usize) as u32
        })
        .collect();
    Parcellation::new("lobes", "Lobes (12)", "cortical", labels, src_parcel, colors, hemi)
}

/// Subdivide each DK region into compact sub-parcels of roughly equal size
/// (k-means on source positions, k proportional to region area), giving a
/// Lausanne-style multi-scale atlas with approximately `target` parcels.
pub fn subdivided_parcellation(src: &SourceSpace, target: usize) -> Parcellation {
    let n_dk = 2 * N_DK;
    let mut members: Vec<Vec<usize>> = vec![vec![]; n_dk];
    for (i, &d) in src.dk.iter().enumerate() {
        if d != u16::MAX {
            members[d as usize].push(i);
        }
    }
    let total: usize = members.iter().map(|m| m.len()).sum();
    let mut labels = vec![];
    let mut hemi = vec![];
    let mut colors = vec![];
    let mut src_parcel = vec![NONE; src.rr.len()];
    let golden = 0.618_033_988_75;
    let mut hue = 0.1;
    for d in 0..n_dk {
        let m = &members[d];
        if m.is_empty() {
            continue;
        }
        let k = ((m.len() as f64 / total as f64 * target as f64).round() as usize).clamp(1, m.len());
        // k-means++ style deterministic init: farthest point sampling
        let mut cent: Vec<V3> = vec![src.rr[m[0]]];
        while cent.len() < k {
            let far = m.iter().max_by(|&&a, &&b| {
                let da = cent.iter().map(|c| norm(sub(src.rr[a], *c))).fold(f64::MAX, f64::min);
                let db = cent.iter().map(|c| norm(sub(src.rr[b], *c))).fold(f64::MAX, f64::min);
                da.partial_cmp(&db).unwrap()
            });
            cent.push(src.rr[*far.unwrap()]);
        }
        let mut asg = vec![0usize; m.len()];
        for _ in 0..15 {
            for (j, &i) in m.iter().enumerate() {
                asg[j] = (0..k).min_by(|&a, &b| norm(sub(src.rr[i], cent[a])).partial_cmp(&norm(sub(src.rr[i], cent[b]))).unwrap()).unwrap();
            }
            let mut acc = vec![([0.0; 3], 0usize); k];
            for (j, &i) in m.iter().enumerate() {
                acc[asg[j]].0 = add(acc[asg[j]].0, src.rr[i]);
                acc[asg[j]].1 += 1;
            }
            for c in 0..k {
                if acc[c].1 > 0 {
                    cent[c] = scale(acc[c].0, 1.0 / acc[c].1 as f64);
                }
            }
        }
        let base = labels.len();
        let h = (d / N_DK) as u8;
        for c in 0..k {
            labels.push(format!("{}_{}-{}", DK_NAMES[d % N_DK], c + 1, if h == 0 { "lh" } else { "rh" }));
            hemi.push(h);
            hue = (hue + golden) % 1.0;
            colors.push(hsv(hue, 0.55 + 0.3 * ((c % 3) as f64 / 2.0), 0.95));
        }
        for (j, &i) in m.iter().enumerate() {
            src_parcel[i] = (base + asg[j]) as u32;
        }
    }
    let mut p = Parcellation::new(&format!("dk_sub{}", target), "", "cortical", labels, src_parcel, colors, hemi).drop_empty();
    p.name = format!("DK subdivided (~{})", p.labels.len());
    p
}

/// Subcortical structures and cerebellum from the brainchop segmentation
/// (volume sources only).
pub fn deep_parcellation(src: &SourceSpace, names: &[String], colors: &[[u8; 3]]) -> Parcellation {
    let set: Vec<u8> = DEEP_LABELS.iter().cloned().filter(|l| !(95..=96).contains(l)).collect();
    let mut labels = vec![];
    let mut cols = vec![];
    let mut hemi = vec![];
    for &l in &set {
        labels.push(names.get(l as usize).cloned().unwrap_or(format!("label {}", l)).replace('*', ""));
        cols.push(colors.get(l as usize).cloned().unwrap_or([200, 200, 200]));
        hemi.push(label_hemi(l));
    }
    let mut src_parcel = vec![NONE; src.rr.len()];
    for (k, &l) in src.vol_label.iter().enumerate() {
        // cerebellar white matter sources join the cerebellar cortex of their side
        let l = if l == 95 || l == 96 { l + 2 } else { l };
        if let Some(i) = set.iter().position(|&x| x == l) {
            src_parcel[src.n_surf + k] = i as u32;
        }
    }
    let mut p = Parcellation::new("aseg_deep", "", "subcortical", labels, src_parcel, cols, hemi).drop_empty();
    p.name = format!("Subcortical + cerebellum, brainchop ({})", p.labels.len());
    p.citation = "Fischl B. et al. (2002) Neuron 33:341 (aseg structures); labels from brainchop (mindsnap)".into();
    p
}

/// Cortical atlas `a` (cortical sources) + deep atlas `b` (volume sources).
pub fn combine(a: &Parcellation, b: &Parcellation, n_surf: usize) -> Parcellation {
    let na = a.labels.len() as u32;
    let src_parcel: Vec<u32> = (0..a.src_parcel.len())
        .map(|i| if i < n_surf { a.src_parcel[i] } else if b.src_parcel[i] != NONE { b.src_parcel[i] + na } else { NONE })
        .collect();
    let mut labels = a.labels.clone();
    labels.extend(b.labels.iter().cloned());
    let mut colors = a.colors.clone();
    colors.extend(b.colors.iter().cloned());
    let mut hemi = a.hemi.clone();
    hemi.extend(b.hemi.iter().cloned());
    let mut p = Parcellation::new(&format!("{}+{}", a.id, b.id), &format!("{} + {}", a.name, b.name), "whole-brain", labels, src_parcel, colors, hemi);
    p.vert_parcel = a.vert_parcel.clone();
    p.citation = format!("{}; {}", a.citation, b.citation);
    p.drop_empty()
}

/// Parcel centroids (metres) for connectome display.
pub fn parcel_centroids(src: &SourceSpace, p: &Parcellation) -> Vec<V3> {
    let mut acc = vec![([0.0; 3], 0usize); p.labels.len()];
    for (i, &k) in p.src_parcel.iter().enumerate() {
        if k == NONE {
            continue;
        }
        acc[k as usize].0 = add(acc[k as usize].0, src.rr[i]);
        acc[k as usize].1 += 1;
    }
    acc.iter().map(|(s, c)| if *c > 0 { scale(*s, 1.0 / *c as f64) } else { [0.0; 3] }).collect()
}
