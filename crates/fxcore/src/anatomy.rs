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

#[derive(Clone, Debug, Serialize)]
pub struct Parcellation {
    pub name: String,
    pub labels: Vec<String>,
    /// per-source parcel index
    pub src_parcel: Vec<u32>,
    /// RGB per parcel
    pub colors: Vec<[u8; 3]>,
    pub hemi: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct SourceSpace {
    /// positions in metres, MRI (tkr) frame
    pub rr: Vec<V3>,
    pub nn: Vec<V3>,
    pub hemi: Vec<u8>,
    /// DK index 0..68 (lh 0..33, rh 34..67)
    pub dk: Vec<u16>,
}

pub struct Anatomy {
    pub head: Surface,
    pub inner_skull: Surface,
    /// [lh, rh] pial (display) surfaces in mm
    pub pial: [Surface; 2],
    pub white: [Surface; 2],
    pub src: SourceSpace,
    /// For each pial vertex (lh then rh), index of nearest source
    pub pial_to_src: [Vec<u32>; 2],
    /// For each pial vertex, DK label (0..68)
    pub pial_dk: [Vec<u16>; 2],
    pub timings: Vec<(String, f64)>,
}

pub struct AnatomyParams {
    pub spacing_mm: f64,
    pub bem_ico: usize,
    pub display_decim_mm: f64,
}

impl Default for AnatomyParams {
    fn default() -> Self {
        AnatomyParams { spacing_mm: 5.0, bem_ico: 4, display_decim_mm: 1.2 }
    }
}

fn now() -> f64 {
    #[cfg(target_arch = "wasm32")]
    {
        js_sys_now()
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        use std::time::{SystemTime, UNIX_EPOCH};
        SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs_f64() * 1000.0
    }
}
#[cfg(target_arch = "wasm32")]
fn js_sys_now() -> f64 {
    0.0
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
    drop(hm);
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
        pial[h] = mask_to_surface(&pm, p.display_decim_mm, 10);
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
    let src = SourceSpace { rr, nn, hemi, dk };

    // pial -> source mapping and pial DK labels (display)
    let mut pial_to_src = [vec![], vec![]];
    let mut pial_dk = [vec![], vec![]];
    for h in 0..2 {
        let idx: Vec<usize> = (0..src.rr.len()).filter(|&i| src.hemi[i] as usize == h).collect();
        let pts: Vec<V3> = idx.iter().map(|&i| scale(src.rr[i], 1e3)).collect();
        let grid = PointGrid::new(&pts, p.spacing_mm);
        // map via white: nearest source to pial vertex pushed inward 1.5mm
        pial_to_src[h] = pial[h].rr.par_iter().zip(pial[h].nn.par_iter()).map(|(r, n)| idx[grid.nearest(sub(*r, scale(*n, 1.5))).map(|x| x.0).unwrap_or(0)] as u32).collect();
        pial_dk[h] = pial[h].rr.par_iter().zip(pial[h].nn.par_iter()).map(|(r, n)| dk_at(sub(*r, scale(*n, 0.7)), h)).collect();
    }
    lap("source space", &mut timings);
    progress("done", 1.0);
    Anatomy { head, inner_skull, pial, white, src, pial_to_src, pial_dk, timings }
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
    Parcellation { name: "Desikan-Killiany (68)".into(), labels, src_parcel: src.dk.iter().map(|&d| d as u32).collect(), colors: dk_colors.to_vec(), hemi }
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
            let h = d as usize / N_DK;
            (h * n + DK_LOBE[d as usize % N_DK] as usize) as u32
        })
        .collect();
    Parcellation { name: "Lobes (12)".into(), labels, src_parcel, colors, hemi }
}

/// Subdivide each DK region into compact sub-parcels of roughly equal size
/// (k-means on source positions, k proportional to region area), giving a
/// Lausanne-style multi-scale atlas with approximately `target` parcels.
pub fn subdivided_parcellation(src: &SourceSpace, target: usize) -> Parcellation {
    let n_dk = 2 * N_DK;
    let mut members: Vec<Vec<usize>> = vec![vec![]; n_dk];
    for (i, &d) in src.dk.iter().enumerate() {
        members[d as usize].push(i);
    }
    let total: usize = members.iter().map(|m| m.len()).sum();
    let mut labels = vec![];
    let mut hemi = vec![];
    let mut colors = vec![];
    let mut src_parcel = vec![0u32; src.rr.len()];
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
    // drop empty parcels
    let mut cnt = vec![0usize; labels.len()];
    for &p in &src_parcel {
        cnt[p as usize] += 1;
    }
    let mut remap = vec![u32::MAX; labels.len()];
    let (mut l2, mut h2, mut c2) = (vec![], vec![], vec![]);
    for i in 0..labels.len() {
        if cnt[i] > 0 {
            remap[i] = l2.len() as u32;
            l2.push(labels[i].clone());
            h2.push(hemi[i]);
            c2.push(colors[i]);
        }
    }
    for p in src_parcel.iter_mut() {
        *p = remap[*p as usize];
    }
    Parcellation { name: format!("DK subdivided (~{})", l2.len()), labels: l2, src_parcel, colors: c2, hemi: h2 }
}

/// Parcel centroids (metres) for connectome display.
pub fn parcel_centroids(src: &SourceSpace, p: &Parcellation) -> Vec<V3> {
    let mut acc = vec![([0.0; 3], 0usize); p.labels.len()];
    for (i, &k) in p.src_parcel.iter().enumerate() {
        acc[k as usize].0 = add(acc[k as usize].0, src.rr[i]);
        acc[k as usize].1 += 1;
    }
    acc.iter().map(|(s, c)| if *c > 0 { scale(*s, 1.0 / *c as f64) } else { [0.0; 3] }).collect()
}
