//! Registration quality control for the DBS pipeline (co-registration and normalisation).
//!
//! Both images of a registration are resampled onto one world-aligned grid (RAS mm, x fastest), so the
//! browser can slice, wipe, checkerboard and edge-overlay them without further maths, and the agreement
//! is measured on the same samples:
//! * normalised mutual information (Studholme: (H(A)+H(B))/H(A,B)) and Pearson correlation;
//! * edge agreement: thin edges (gradient maxima after a 1-voxel Gaussian) of each image, the symmetric
//!   distance of every edge voxel to the other image's nearest edge (exact Euclidean distance transform,
//!   Felzenszwalb & Huttenlocher 2012): mean, 95th percentile and the share within 2 mm;
//! * residual shift: the translation along each axis that would still raise NMI (±4 mm search, parabolic
//!   peak), i.e. how far the result is from a local optimum of the similarity;
//! * for normalisation, the Jacobian determinant of the MNI -> native map (folding = det <= 0), the warp
//!   magnitude, and the Dice overlap of the patient's own segmentation carried to MNI with the template's.

use rayon::prelude::*;

#[derive(Clone, Debug)]
pub struct Grid {
    pub shape: [usize; 3],
    pub origin: [f64; 3],
    pub sp: f64,
}

impl Grid {
    pub fn len(&self) -> usize {
        self.shape[0] * self.shape[1] * self.shape[2]
    }
    #[inline(always)]
    pub fn world(&self, i: usize, j: usize, k: usize) -> [f64; 3] {
        [self.origin[0] + i as f64 * self.sp, self.origin[1] + j as f64 * self.sp, self.origin[2] + k as f64 * self.sp]
    }
    /// Grid covering [lo, hi] with spacing sp (at most max_n samples per axis).
    pub fn from_bounds(lo: [f64; 3], hi: [f64; 3], sp: f64, max_n: usize) -> Grid {
        let shape = [0, 1, 2].map(|a| (((hi[a] - lo[a]) / sp).floor() as usize + 1).clamp(2, max_n));
        let origin = [0, 1, 2].map(|a| {
            let span = (shape[a] - 1) as f64 * sp;
            (lo[a] + hi[a]) * 0.5 - span * 0.5
        });
        Grid { shape, origin, sp }
    }
}

/// Evaluate f at every grid point (x fastest), in parallel over axial slices.
pub fn resample<F: Fn([f64; 3]) -> f32 + Sync>(g: &Grid, f: F) -> Vec<f32> {
    let [nx, ny, _] = g.shape;
    let mut out = vec![0f32; g.len()];
    out.par_chunks_mut(nx * ny).enumerate().for_each(|(k, sl)| {
        for j in 0..ny {
            for i in 0..nx {
                sl[i + nx * j] = f(g.world(i, j, k));
            }
        }
    });
    out
}

pub fn to_u8(v: &[f32], lo: f32, hi: f32) -> Vec<u8> {
    let s = 255.0 / (hi - lo).max(1e-6);
    v.iter().map(|&x| ((x - lo) * s).round().clamp(0.0, 255.0) as u8).collect()
}

/// q-quantile (0..1) of the masked values (every `stride`-th sample).
pub fn quantile(v: &[f32], mask: Option<&[bool]>, q: f64) -> f32 {
    let stride = (v.len() / 400_000).max(1);
    let mut s: Vec<f32> = v.iter().enumerate().step_by(stride).filter(|(i, _)| mask.map_or(true, |m| m[*i])).map(|(_, &x)| x).collect();
    if s.is_empty() {
        return 0.0;
    }
    let k = ((s.len() - 1) as f64 * q.clamp(0.0, 1.0)).round() as usize;
    let (_, m, _) = s.select_nth_unstable_by(k, |a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    *m
}

fn bin_index(v: &[f32], mask: &[bool], bins: usize) -> Vec<u16> {
    let lo = quantile(v, Some(mask), 0.01);
    let hi = quantile(v, Some(mask), 0.99);
    let s = (bins as f32 - 1e-3) / (hi - lo).max(1e-6);
    v.iter().map(|&x| ((x - lo) * s).clamp(0.0, bins as f32 - 1.0) as u16).collect()
}

fn entropy(h: &[f64], n: f64) -> f64 {
    h.iter().filter(|&&c| c > 0.0).map(|&c| {
        let p = c / n;
        -p * p.ln()
    }).sum()
}

fn nmi_bins(a: &[u16], b: &[u16], idx: &[usize], bins: usize, off: isize) -> f64 {
    let mut j = vec![0f64; bins * bins];
    let mut n = 0.0;
    for &i in idx {
        let k = i as isize + off;
        if k < 0 || k as usize >= b.len() {
            continue;
        }
        j[a[i] as usize * bins + b[k as usize] as usize] += 1.0;
        n += 1.0;
    }
    if n < 50.0 {
        return 0.0;
    }
    let mut ha = vec![0f64; bins];
    let mut hb = vec![0f64; bins];
    for x in 0..bins {
        for y in 0..bins {
            ha[x] += j[x * bins + y];
            hb[y] += j[x * bins + y];
        }
    }
    let hj = entropy(&j, n);
    if hj <= 0.0 {
        return 0.0;
    }
    (entropy(&ha, n) + entropy(&hb, n)) / hj
}

/// Studholme NMI with `bins` equal-width bins between each image's 1st and 99th percentile in the mask.
pub fn nmi(a: &[f32], b: &[f32], mask: &[bool], bins: usize) -> f64 {
    let ba = bin_index(a, mask, bins);
    let bb = bin_index(b, mask, bins);
    let idx: Vec<usize> = (0..a.len()).filter(|&i| mask[i]).collect();
    nmi_bins(&ba, &bb, &idx, bins, 0)
}

/// Pearson correlation over the mask.
pub fn ncc(a: &[f32], b: &[f32], mask: &[bool]) -> f64 {
    let (mut n, mut sa, mut sb) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..a.len() {
        if mask[i] {
            n += 1.0;
            sa += a[i] as f64;
            sb += b[i] as f64;
        }
    }
    if n < 2.0 {
        return 0.0;
    }
    let (ma, mb) = (sa / n, sb / n);
    let (mut c, mut va, mut vb) = (0.0, 0.0, 0.0);
    for i in 0..a.len() {
        if mask[i] {
            let (x, y) = (a[i] as f64 - ma, b[i] as f64 - mb);
            c += x * y;
            va += x * x;
            vb += y * y;
        }
    }
    if va <= 0.0 || vb <= 0.0 { 0.0 } else { c / (va * vb).sqrt() }
}

/// Separable Gaussian (sigma in voxels, kernel radius 3 sigma), edges clamped.
pub fn smooth(v: &[f32], shape: [usize; 3], sigma: f64) -> Vec<f32> {
    let r = (3.0 * sigma).ceil() as isize;
    let k: Vec<f32> = (-r..=r).map(|x| (-(x * x) as f64 / (2.0 * sigma * sigma)).exp() as f32).collect();
    let ks: f32 = k.iter().sum();
    let k: Vec<f32> = k.iter().map(|x| x / ks).collect();
    let [nx, ny, nz] = shape;
    let mut cur = v.to_vec();
    for axis in 0..3 {
        let (n, stride) = match axis { 0 => (nx, 1), 1 => (ny, nx), _ => (nz, nx * ny) };
        let src = cur.clone();
        let lines: Vec<usize> = (0..nx * ny * nz).filter(|&i| (i / stride) % n == 0).collect();
        let res: Vec<(usize, Vec<f32>)> = lines.par_iter().map(|&s0| {
            let mut out = vec![0f32; n];
            for t in 0..n {
                let mut acc = 0f32;
                for (q, w) in k.iter().enumerate() {
                    let u = (t as isize + q as isize - r).clamp(0, n as isize - 1) as usize;
                    acc += w * src[s0 + u * stride];
                }
                out[t] = acc;
            }
            (s0, out)
        }).collect();
        for (s0, out) in res {
            for (t, x) in out.into_iter().enumerate() {
                cur[s0 + t * stride] = x;
            }
        }
    }
    cur
}

/// Thin edges: gradient magnitude (central differences of the smoothed image) that is a local maximum along
/// the gradient direction and above the `q`-quantile of the magnitude inside the mask.
pub fn edges(v: &[f32], shape: [usize; 3], mask: &[bool], q: f64) -> Vec<bool> {
    let s = smooth(v, shape, 1.0);
    let [nx, ny, nz] = shape;
    let (sy, sz) = (nx, nx * ny);
    let mut g = vec![[0f32; 3]; s.len()];
    let mut m = vec![0f32; s.len()];
    g.par_iter_mut().zip(m.par_iter_mut()).enumerate().for_each(|(i, (gi, mi))| {
        let (x, y, z) = (i % nx, (i / nx) % ny, i / sz);
        if x == 0 || y == 0 || z == 0 || x + 1 >= nx || y + 1 >= ny || z + 1 >= nz {
            return;
        }
        let d = [(s[i + 1] - s[i - 1]) * 0.5, (s[i + sy] - s[i - sy]) * 0.5, (s[i + sz] - s[i - sz]) * 0.5];
        *gi = d;
        *mi = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    });
    let thr = quantile(&m, Some(mask), q);
    (0..s.len()).into_par_iter().map(|i| {
        if !mask[i] || m[i] <= thr || m[i] <= 0.0 {
            return false;
        }
        let d = g[i];
        let st = d.map(|c| (c / m[i]).round() as isize);
        let off = st[0] + st[1] * sy as isize + st[2] * sz as isize;
        let (a, b) = (i as isize + off, i as isize - off);
        if a < 0 || b < 0 || a as usize >= m.len() || b as usize >= m.len() {
            return false;
        }
        m[i] >= m[a as usize] && m[i] >= m[b as usize]
    }).collect()
}

/// 1D squared distance transform (lower envelope of parabolas); entries >= BIG are not sites.
fn dt1d(f: &[f64], d: &mut [f64], big: f64) {
    let n = f.len();
    let sites: Vec<usize> = (0..n).filter(|&q| f[q] < big).collect();
    if sites.is_empty() {
        d.iter_mut().for_each(|x| *x = big);
        return;
    }
    let mut v: Vec<usize> = Vec::with_capacity(sites.len());
    let mut z: Vec<f64> = Vec::with_capacity(sites.len() + 1);
    let inter = |q: usize, p: usize| ((f[q] + (q * q) as f64) - (f[p] + (p * p) as f64)) / (2.0 * (q as f64 - p as f64));
    v.push(sites[0]);
    z.push(f64::NEG_INFINITY);
    for &q in &sites[1..] {
        let mut s = inter(q, *v.last().unwrap());
        while s <= *z.last().unwrap() {
            v.pop();
            z.pop();
            s = inter(q, *v.last().unwrap());
        }
        v.push(q);
        z.push(s);
    }
    let mut k = 0usize;
    for q in 0..n {
        while k + 1 < v.len() && z[k + 1] < q as f64 {
            k += 1;
        }
        let p = v[k];
        d[q] = (q as f64 - p as f64).powi(2) + f[p];
    }
}

/// Exact Euclidean distance (mm) from every voxel to the nearest `true` voxel (isotropic spacing sp).
pub fn edt(feat: &[bool], shape: [usize; 3], sp: f64) -> Vec<f32> {
    const BIG: f64 = 1e30;
    let [nx, ny, nz] = shape;
    let mut cur: Vec<f64> = feat.iter().map(|&b| if b { 0.0 } else { BIG }).collect();
    for axis in 0..3 {
        let (n, stride) = match axis { 0 => (nx, 1), 1 => (ny, nx), _ => (nz, nx * ny) };
        let lines: Vec<usize> = (0..nx * ny * nz).filter(|&i| (i / stride) % n == 0).collect();
        let src = &cur;
        let res: Vec<(usize, Vec<f64>)> = lines.par_iter().map(|&s0| {
            let f: Vec<f64> = (0..n).map(|t| src[s0 + t * stride]).collect();
            let mut d = vec![0f64; n];
            dt1d(&f, &mut d, BIG);
            (s0, d)
        }).collect();
        for (s0, d) in res {
            for (t, x) in d.into_iter().enumerate() {
                cur[s0 + t * stride] = x;
            }
        }
    }
    cur.into_iter().map(|d| (d.min(1e12).sqrt() * sp) as f32).collect()
}

#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct EdgeStats {
    pub mean_mm: f64,
    pub hd95_mm: f64,
    pub within_2mm_pct: f64,
    pub n_ref: usize,
    pub n_mov: usize,
}

/// Symmetric edge-to-edge distances between two edge maps (distances capped at 20 mm).
pub fn edge_agreement(ea: &[bool], eb: &[bool], shape: [usize; 3], sp: f64) -> EdgeStats {
    let da = edt(ea, shape, sp);
    let db = edt(eb, shape, sp);
    let mut d: Vec<f32> = Vec::new();
    let (mut na, mut nb) = (0, 0);
    for i in 0..ea.len() {
        if ea[i] {
            na += 1;
            d.push(db[i].min(20.0));
        }
        if eb[i] {
            nb += 1;
            d.push(da[i].min(20.0));
        }
    }
    if d.is_empty() {
        return EdgeStats::default();
    }
    let mean = d.iter().map(|&x| x as f64).sum::<f64>() / d.len() as f64;
    let w2 = d.iter().filter(|&&x| x <= 2.0).count() as f64 / d.len() as f64 * 100.0;
    let k = ((d.len() - 1) as f64 * 0.95).round() as usize;
    let (_, h, _) = d.select_nth_unstable_by(k, |a, b| a.partial_cmp(b).unwrap());
    EdgeStats { mean_mm: mean, hd95_mm: *h as f64, within_2mm_pct: w2, n_ref: na, n_mov: nb }
}

#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct Shift {
    /// translation (mm) of the moving image's content relative to the reference: mov(x + s) matches ref(x)
    pub shift_mm: [f64; 3],
    pub magnitude_mm: f64,
    pub nmi_at_zero: f64,
    pub nmi_at_peak: f64,
    /// NMI along each axis at -max..max (for plotting)
    pub profiles: Vec<Vec<f64>>,
    pub step_mm: f64,
}

/// NMI of ref(x) against mov(x + s e_a) for s in [-max, max] (grid steps) along each axis; a parabola through
/// the best sample and its neighbours gives the sub-voxel optimum. Samples: every second voxel in the mask.
pub fn residual_shift(r: &[f32], m: &[f32], g: &Grid, mask: &[bool], max_steps: usize) -> Shift {
    let bins = 48;
    let br = bin_index(r, mask, bins);
    let bm = bin_index(m, mask, bins);
    let [nx, ny, nz] = g.shape;
    let ms = max_steps as isize;
    let mut idx = Vec::new();
    for z in (max_steps..nz.saturating_sub(max_steps)).step_by(2) {
        for y in (max_steps..ny.saturating_sub(max_steps)).step_by(2) {
            for x in (max_steps..nx.saturating_sub(max_steps)).step_by(2) {
                let i = x + nx * (y + ny * z);
                if mask[i] {
                    idx.push(i);
                }
            }
        }
    }
    let strides = [1isize, nx as isize, (nx * ny) as isize];
    let mut shift = [0.0; 3];
    let mut profiles = Vec::new();
    let nmi0 = nmi_bins(&br, &bm, &idx, bins, 0);
    let mut peak = nmi0;
    for a in 0..3 {
        let prof: Vec<f64> = (-ms..=ms).into_par_iter().map(|s| nmi_bins(&br, &bm, &idx, bins, s * strides[a])).collect();
        let (kb, &best) = prof.iter().enumerate().max_by(|x, y| x.1.partial_cmp(y.1).unwrap()).unwrap();
        let mut s = kb as f64 - ms as f64;
        if kb > 0 && kb + 1 < prof.len() {
            let (f0, f1, f2) = (prof[kb - 1], prof[kb], prof[kb + 1]);
            let den = f0 - 2.0 * f1 + f2;
            if den < 0.0 {
                s += (0.5 * (f0 - f2) / den).clamp(-0.5, 0.5);
            }
        }
        shift[a] = s * g.sp;
        peak = peak.max(best);
        profiles.push(prof);
    }
    let magnitude_mm = (shift[0] * shift[0] + shift[1] * shift[1] + shift[2] * shift[2]).sqrt();
    Shift { shift_mm: shift, magnitude_mm, nmi_at_zero: nmi0, nmi_at_peak: peak, profiles, step_mm: g.sp }
}

#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct JacStats {
    /// determinant of the affine part (global volume ratio native / MNI)
    pub det_affine: f64,
    /// statistics of det(J) / det_affine (1 = no local volume change)
    pub min: f64,
    pub p1: f64,
    pub median: f64,
    pub p99: f64,
    pub max: f64,
    pub folding_pct: f64,
    pub n: usize,
}

/// Jacobian determinant of a map phi by central differences (h mm) at every `stride`-th grid point in the mask.
pub fn jacobian<F: Fn([f64; 3]) -> [f64; 3] + Sync>(phi: F, g: &Grid, mask: &[bool], stride: usize, h: f64, det_affine: f64) -> JacStats {
    let [nx, ny, nz] = g.shape;
    let pts: Vec<[f64; 3]> = (0..nz).step_by(stride).flat_map(|k| (0..ny).step_by(stride).flat_map(move |j| (0..nx).step_by(stride).map(move |i| (i, j, k))))
        .filter(|&(i, j, k)| mask[i + nx * (j + ny * k)]).map(|(i, j, k)| g.world(i, j, k)).collect();
    let mut dets: Vec<f64> = pts.par_iter().map(|&p| {
        let mut c = [[0.0; 3]; 3];
        for a in 0..3 {
            let mut lo = p;
            let mut hi = p;
            lo[a] -= h;
            hi[a] += h;
            let (pl, ph) = (phi(lo), phi(hi));
            for r in 0..3 {
                c[r][a] = (ph[r] - pl[r]) / (2.0 * h);
            }
        }
        let d = c[0][0] * (c[1][1] * c[2][2] - c[1][2] * c[2][1]) - c[0][1] * (c[1][0] * c[2][2] - c[1][2] * c[2][0]) + c[0][2] * (c[1][0] * c[2][1] - c[1][1] * c[2][0]);
        d / det_affine
    }).collect();
    if dets.is_empty() {
        return JacStats { det_affine, ..Default::default() };
    }
    let n = dets.len();
    let fold = dets.iter().filter(|&&d| d <= 0.0).count() as f64 / n as f64 * 100.0;
    dets.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let q = |f: f64| dets[((n - 1) as f64 * f).round() as usize];
    JacStats { det_affine, min: dets[0], p1: q(0.01), median: q(0.5), p99: q(0.99), max: dets[n - 1], folding_pct: fold, n }
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct DiceRow {
    pub code: u8,
    pub name: &'static str,
    pub dice: f64,
    /// distance between the structure's centroids in the two label maps (mm)
    pub centroid_mm: f64,
    pub vol_ref_mm3: f64,
    pub vol_mov_mm3: f64,
}

/// FreeSurfer aseg codes of the deep structures compared after normalisation.
pub const ASEG_DEEP: [(u8, &str); 17] = [
    (10, "Left thalamus"), (49, "Right thalamus"), (11, "Left caudate"), (50, "Right caudate"), (12, "Left putamen"), (51, "Right putamen"),
    (13, "Left pallidum"), (52, "Right pallidum"), (17, "Left hippocampus"), (53, "Right hippocampus"), (18, "Left amygdala"), (54, "Right amygdala"),
    (26, "Left accumbens"), (58, "Right accumbens"), (28, "Left ventral DC"), (60, "Right ventral DC"), (16, "Brain stem"),
];

/// aseg code of a segmentation label name (FreeSurfer / brainchop colour-table names), 0 if not a compared structure.
pub fn aseg_code(name: &str) -> u8 {
    let n: String = name.to_lowercase().chars().filter(|c| c.is_ascii_alphanumeric()).collect();
    let left = n.starts_with("left") || n.starts_with("lh");
    let right = n.starts_with("right") || n.starts_with("rh");
    let pick = |l: u8, r: u8| if left { l } else if right { r } else { 0 };
    if n.contains("thalamus") { pick(10, 49) }
    else if n.contains("caudate") { pick(11, 50) }
    else if n.contains("putamen") { pick(12, 51) }
    else if n.contains("pallidum") { pick(13, 52) }
    else if n.contains("hippocampus") { pick(17, 53) }
    else if n.contains("amygdala") { pick(18, 54) }
    else if n.contains("accumbens") { pick(26, 58) }
    else if n.contains("ventraldc") { pick(28, 60) }
    else if n == "brainstem" { 16 }
    else { 0 }
}

pub fn dice(a: &[u8], b: &[u8], g: &Grid) -> Vec<DiceRow> {
    let v = g.sp.powi(3);
    ASEG_DEEP.par_iter().filter_map(|&(code, name)| {
        let (mut na, mut nb, mut ni) = (0usize, 0usize, 0usize);
        let (mut ca, mut cb) = ([0.0f64; 3], [0.0f64; 3]);
        let [nx, ny, _] = g.shape;
        for i in 0..a.len() {
            let (ia, ib) = (a[i] == code, b[i] == code);
            if !(ia || ib) {
                continue;
            }
            let p = g.world(i % nx, (i / nx) % ny, i / (nx * ny));
            if ia {
                na += 1;
                for k in 0..3 { ca[k] += p[k]; }
            }
            if ib {
                nb += 1;
                for k in 0..3 { cb[k] += p[k]; }
            }
            if ia && ib {
                ni += 1;
            }
        }
        if na == 0 || nb == 0 {
            return None;
        }
        let d = (0..3).map(|k| (ca[k] / na as f64 - cb[k] / nb as f64).powi(2)).sum::<f64>().sqrt();
        Some(DiceRow { code, name, dice: 2.0 * ni as f64 / (na + nb) as f64, centroid_mm: d, vol_ref_mm3: na as f64 * v, vol_mov_mm3: nb as f64 * v })
    }).collect()
}

/// Volume (mm^3) of the union of spheres, and of its intersection with each structure (inside-test closure per
/// structure), on a cubic grid of spacing h (default: smallest radius / 6).
pub fn sphere_union_overlap(spheres: &[([f64; 3], f64)], n_struct: usize, inside: &(dyn Fn(usize, [f64; 3]) -> bool + Sync), near: &(dyn Fn(usize, [f64; 3], f64) -> bool + Sync)) -> (f64, Vec<f64>) {
    let sp: Vec<&([f64; 3], f64)> = spheres.iter().filter(|s| s.1 > 0.0).collect();
    if sp.is_empty() {
        return (0.0, vec![0.0; n_struct]);
    }
    let h = sp.iter().map(|s| s.1).fold(f64::INFINITY, f64::min) / 6.0;
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for (c, r) in sp.iter().map(|s| (s.0, s.1)) {
        for k in 0..3 {
            lo[k] = lo[k].min(c[k] - r);
            hi[k] = hi[k].max(c[k] + r);
        }
    }
    let n = [0, 1, 2].map(|k| ((hi[k] - lo[k]) / h).ceil() as usize + 1);
    let pts: Vec<[f64; 3]> = (0..n[2]).flat_map(|k| (0..n[1]).flat_map(move |j| (0..n[0]).map(move |i| [lo[0] + (i as f64 + 0.5) * h, lo[1] + (j as f64 + 0.5) * h, lo[2] + (k as f64 + 0.5) * h])))
        .filter(|p| sp.iter().any(|(c, r)| (p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2) + (p[2] - c[2]).powi(2) <= r * r)).collect();
    let v = h * h * h;
    let total = pts.len() as f64 * v;
    let cen = [(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, (lo[2] + hi[2]) * 0.5];
    let rad = ((hi[0] - lo[0]).powi(2) + (hi[1] - lo[1]).powi(2) + (hi[2] - lo[2]).powi(2)).sqrt() * 0.5;
    let per: Vec<f64> = (0..n_struct).into_par_iter().map(|s| {
        if !near(s, cen, rad) {
            return 0.0;
        }
        pts.iter().filter(|&&p| inside(s, p)).count() as f64 * v
    }).collect();
    (total, per)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edt_matches_brute_force() {
        let shape = [17, 13, 11];
        let n = shape[0] * shape[1] * shape[2];
        let mut f = vec![false; n];
        for &i in &[5usize, 300, 1111, 2000, 2400] {
            f[i] = true;
        }
        let d = edt(&f, shape, 1.5);
        let pos = |i: usize| [(i % 17) as f64, ((i / 17) % 13) as f64, (i / (17 * 13)) as f64];
        for i in (0..n).step_by(7) {
            let p = pos(i);
            let b = (0..n).filter(|&j| f[j]).map(|j| { let q = pos(j); ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt() }).fold(f64::INFINITY, f64::min) * 1.5;
            assert!((d[i] as f64 - b).abs() < 1e-3, "{i}: {} vs {b}", d[i]);
        }
    }

    fn blob(g: &Grid, c: [f64; 3]) -> Vec<f32> {
        resample(g, |p| {
            let r = ((p[0] - c[0]) / 20.0).powi(2) + ((p[1] - c[1]) / 26.0).powi(2) + ((p[2] - c[2]) / 18.0).powi(2);
            let inner = ((p[0] - c[0] - 6.0) / 6.0).powi(2) + ((p[1] - c[1]) / 9.0).powi(2) + ((p[2] - c[2] + 3.0) / 5.0).powi(2);
            if inner < 1.0 { 40.0 } else if r < 1.0 { 100.0 + 20.0 * (1.0 - r) as f32 as f64 as f32 } else { 0.0 }
        })
    }

    #[test]
    fn residual_shift_recovers_translation() {
        let g = Grid { shape: [64, 72, 60], origin: [-32.0, -36.0, -30.0], sp: 1.0 };
        let r = blob(&g, [0.0, 0.0, 0.0]);
        let m = blob(&g, [1.6, -2.3, 0.8]);
        let mask: Vec<bool> = r.iter().zip(&m).map(|(a, b)| *a > 0.0 || *b > 0.0).collect();
        let s = residual_shift(&r, &m, &g, &mask, 4);
        let t = [1.6, -2.3, 0.8];
        for k in 0..3 {
            assert!((s.shift_mm[k] - t[k]).abs() < 0.45, "axis {k}: {:?}", s.shift_mm);
        }
        let ea = edges(&r, g.shape, &mask, 0.5);
        let eb = edges(&m, g.shape, &mask, 0.5);
        let e = edge_agreement(&ea, &eb, g.shape, g.sp);
        let e0 = edge_agreement(&ea, &ea, g.shape, g.sp);
        assert!(e0.mean_mm < 1e-6 && e.mean_mm > 0.8, "{e:?}");
        assert!(nmi(&r, &r, &mask, 32) > nmi(&r, &m, &mask, 32));
    }

    #[test]
    fn jacobian_of_affine_is_one() {
        let g = Grid { shape: [20, 20, 20], origin: [-10.0; 3], sp: 1.0 };
        let mask = vec![true; g.len()];
        let j = jacobian(|p| [1.1 * p[0] + 0.2 * p[1], 0.9 * p[1], 1.2 * p[2] + 3.0], &g, &mask, 3, 1.0, 1.1 * 0.9 * 1.2);
        assert!((j.min - 1.0).abs() < 1e-9 && (j.max - 1.0).abs() < 1e-9 && j.folding_pct == 0.0);
    }

    #[test]
    fn union_overlap_of_two_spheres() {
        let s = [([0.0, 0.0, 0.0], 2.0), ([2.0, 0.0, 0.0], 2.0)];
        let (tot, per) = sphere_union_overlap(&s, 1, &|_, p| p[0] < 0.0, &|_, _, _| true);
        // union of two r=2 spheres at distance 2: 2*(4/3 pi 8) - lens; lens = pi (4r+d)(2r-d)^2 / 12
        let lens = std::f64::consts::PI * (8.0 + 2.0) * 4.0 / 12.0;
        let exact = 2.0 * 4.0 / 3.0 * std::f64::consts::PI * 8.0 - lens;
        assert!((tot / exact - 1.0).abs() < 0.04, "{tot} vs {exact}");
        assert!((per[0] / (0.5 * 4.0 / 3.0 * std::f64::consts::PI * 8.0) - 1.0).abs() < 0.05, "{}", per[0]);
    }
}
