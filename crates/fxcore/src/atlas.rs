//! MNI atlas library: subject -> MNI registration driven by the brainchop
//! labels, and sampling of MNI label volumes (Schaefer, Yeo, Harvard-Oxford,
//! thalamic nuclei, MASSP, cerebellar lobules and networks) into the
//! subject's cortex, deep grey structures and cerebellum.
//!
//! Registration: the centroids of ~95 brainchop structures (DK cortical
//! regions + aseg structures) are matched to the same structures of the
//! FreeSurfer aparc+aseg of the MNI152NLin2009cAsym template. A robust
//! weighted affine is fitted, then a smooth Gaussian radial-basis warp
//! absorbs the remaining (non-linear) residuals.

use crate::anatomy::{label_hemi, Parcellation, SourceSpace, NONE};
use crate::geom::*;
use crate::linalg::{lu_factor, lu_solve, Mat};
use crate::mri::*;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::Value;

static REF_JSON: &str = include_str!("mni_ref.json");

/// brainchop labels excluded from the registration (ventricles, CSF: shape
/// varies too much between subjects).
const SKIP: [u8; 7] = [87, 88, 89, 90, 91, 92, 93];

#[derive(Clone, Debug, Serialize)]
pub struct MniReg {
    /// subject tkr mm -> MNI mm (affine part)
    pub aff: [[f64; 4]; 4],
    #[serde(skip)]
    pub centers: Vec<V3>,
    #[serde(skip)]
    pub w: Vec<V3>,
    pub sigma_mm: f64,
    pub n_pairs: usize,
    pub n_inliers: usize,
    /// RMS centroid residual after the affine / after the warp (mm)
    pub rms_affine_mm: f64,
    pub rms_warp_mm: f64,
    /// leave-one-out RMS of the warp (generalization estimate, mm)
    pub loo_warp_mm: f64,
}

impl MniReg {
    pub fn affine_only(&self, p: V3) -> V3 {
        apply(&self.aff, p)
    }
    /// subject tkr mm -> MNI mm
    pub fn map(&self, p: V3) -> V3 {
        let mut q = apply(&self.aff, p);
        let s2 = 2.0 * self.sigma_mm * self.sigma_mm;
        for (c, w) in self.centers.iter().zip(self.w.iter()) {
            let d = sub(p, *c);
            let g = (-(dot(d, d)) / s2).exp();
            if g > 1e-6 {
                q = add(q, scale(*w, g));
            }
        }
        q
    }
}

fn apply(m: &[[f64; 4]; 4], p: V3) -> V3 {
    [
        m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2] + m[0][3],
        m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2] + m[1][3],
        m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2] + m[2][3],
    ]
}

/// Centroids (tkr mm) and voxel counts of every brainchop label.
pub fn label_centroids(labels: &[u8]) -> Vec<(V3, usize)> {
    let acc = labels
        .par_chunks(D * D)
        .enumerate()
        .fold(
            || vec![([0.0f64; 3], 0usize); 256],
            |mut acc, (z, sl)| {
                for (k, &l) in sl.iter().enumerate() {
                    if l != 0 {
                        let (x, y) = (k % D, k / D);
                        let a = &mut acc[l as usize];
                        a.0[0] += x as f64;
                        a.0[1] += y as f64;
                        a.0[2] += z as f64;
                        a.1 += 1;
                    }
                }
                acc
            },
        )
        .reduce(
            || vec![([0.0f64; 3], 0usize); 256],
            |mut a, b| {
                for i in 0..256 {
                    a[i].0 = add(a[i].0, b[i].0);
                    a[i].1 += b[i].1;
                }
                a
            },
        );
    acc.iter().map(|(s, n)| if *n > 0 { (vox2tkr(scale(*s, 1.0 / *n as f64)), *n) } else { ([0.0; 3], 0) }).collect()
}

fn fit_affine(src: &[V3], dst: &[V3], w: &[f64]) -> [[f64; 4]; 4] {
    // minimize sum w |A [p;1] - q|^2  ->  A^T = (X^T W X)^-1 X^T W Q
    let mut m = Mat::zeros(4, 4);
    let mut b = Mat::zeros(4, 3);
    for ((p, q), &wi) in src.iter().zip(dst).zip(w) {
        let x = [p[0], p[1], p[2], 1.0];
        for i in 0..4 {
            for j in 0..4 {
                m.data[i * 4 + j] += wi * x[i] * x[j];
            }
            for j in 0..3 {
                b.data[i * 3 + j] += wi * x[i] * q[j];
            }
        }
    }
    let piv = lu_factor(&mut m);
    let at = lu_solve(&m, &piv, &b); // 4 x 3
    let mut a = [[0.0; 4]; 4];
    for i in 0..3 {
        for j in 0..4 {
            a[i][j] = at.data[j * 3 + i];
        }
    }
    a[3][3] = 1.0;
    a
}

fn rbf_solve(centers: &[V3], res: &[V3], sigma: f64, lambda: f64) -> Vec<V3> {
    let n = centers.len();
    let s2 = 2.0 * sigma * sigma;
    let mut k = Mat::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            let d = sub(centers[i], centers[j]);
            k.data[i * n + j] = (-dot(d, d) / s2).exp() + if i == j { lambda } else { 0.0 };
        }
    }
    let mut b = Mat::zeros(n, 3);
    for i in 0..n {
        for j in 0..3 {
            b.data[i * 3 + j] = res[i][j];
        }
    }
    let piv = lu_factor(&mut k);
    let x = lu_solve(&k, &piv, &b);
    (0..n).map(|i| [x.data[i * 3], x.data[i * 3 + 1], x.data[i * 3 + 2]]).collect()
}

/// Register the subject (brainchop mindsnap labels, conformed space) to MNI152NLin2009cAsym.
pub fn register(labels: &[u8]) -> Result<MniReg, String> {
    let r: Value = serde_json::from_str(REF_JSON).map_err(|e| e.to_string())?;
    let cref = r["centroids"].as_object().ok_or("bad reference")?;
    let sub_c = label_centroids(labels);
    let (mut ps, mut qs, mut ws) = (vec![], vec![], vec![]);
    for (k, v) in cref {
        let l: usize = k.parse().map_err(|_| "bad reference key")?;
        if SKIP.contains(&(l as u8)) || l >= 256 {
            continue;
        }
        let a = v.as_array().ok_or("bad reference")?;
        let q = [a[0].as_f64().unwrap_or(0.0), a[1].as_f64().unwrap_or(0.0), a[2].as_f64().unwrap_or(0.0)];
        let nref = a[3].as_f64().unwrap_or(0.0);
        let (p, n) = sub_c[l];
        if n < 40 {
            continue;
        }
        ps.push(p);
        qs.push(q);
        ws.push((n as f64).min(nref).sqrt());
    }
    let np = ps.len();
    if np < 20 {
        return Err(format!("only {} structures to register (need the 104-region brainchop model)", np));
    }
    // robust affine: iteratively down-weight outliers (Tukey biweight on residuals)
    let mut w = ws.clone();
    let mut aff = fit_affine(&ps, &qs, &w);
    for _ in 0..6 {
        let res: Vec<f64> = ps.iter().zip(&qs).map(|(p, q)| norm(sub(apply(&aff, *p), *q))).collect();
        let mut sr = res.clone();
        sr.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mad = (sr[np / 2] * 1.4826).max(1.0);
        let c = 4.685 * mad;
        w = ws.iter().zip(&res).map(|(&w0, &r)| if r < c { w0 * (1.0 - (r / c).powi(2)).powi(2) } else { 0.0 }).collect();
        aff = fit_affine(&ps, &qs, &w);
    }
    let inl: Vec<usize> = (0..np).filter(|&i| w[i] > 0.0).collect();
    let res_aff: Vec<V3> = inl.iter().map(|&i| sub(qs[i], apply(&aff, ps[i]))).collect();
    let rms = |v: &[V3]| (v.iter().map(|d| dot(*d, *d)).sum::<f64>() / v.len().max(1) as f64).sqrt();
    let rms_affine = rms(&res_aff);
    // smooth residual warp
    let sigma = 22.0;
    let lambda = 0.5;
    let centers: Vec<V3> = inl.iter().map(|&i| ps[i]).collect();
    let wts = rbf_solve(&centers, &res_aff, sigma, lambda);
    let mut reg = MniReg { aff, centers: centers.clone(), w: wts, sigma_mm: sigma, n_pairs: np, n_inliers: inl.len(), rms_affine_mm: rms_affine, rms_warp_mm: 0.0, loo_warp_mm: 0.0 };
    let fit: Vec<V3> = inl.iter().map(|&i| sub(qs[i], reg.map(ps[i]))).collect();
    reg.rms_warp_mm = rms(&fit);
    // leave-one-out estimate of the warp's accuracy at unseen points
    let loo: Vec<V3> = (0..centers.len())
        .into_par_iter()
        .map(|k| {
            let c2: Vec<V3> = centers.iter().enumerate().filter(|(i, _)| *i != k).map(|(_, c)| *c).collect();
            let r2: Vec<V3> = res_aff.iter().enumerate().filter(|(i, _)| *i != k).map(|(_, c)| *c).collect();
            let w2 = rbf_solve(&c2, &r2, sigma, lambda);
            let t = MniReg { aff, centers: c2, w: w2, sigma_mm: sigma, n_pairs: 0, n_inliers: 0, rms_affine_mm: 0.0, rms_warp_mm: 0.0, loo_warp_mm: 0.0 };
            sub(qs[inl[k]], t.map(centers[k]))
        })
        .collect();
    reg.loo_warp_mm = rms(&loo);
    Ok(reg)
}

// ------------------------------------------------------------ MNI atlases
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct AtlasLabel {
    pub value: u32,
    pub name: String,
    pub color: [u8; 3],
    pub hemi: u8,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct AtlasMeta {
    pub id: String,
    pub name: String,
    /// cortical | subcortical | cerebellum
    pub group: String,
    /// subject tissue the atlas is sampled into: cortex | deep | thalamus | cerebellum
    pub restrict: String,
    pub labels: Vec<AtlasLabel>,
    #[serde(default)]
    pub citation: String,
    #[serde(default)]
    pub license: String,
    #[serde(default)]
    pub space: String,
}

pub struct MniAtlas {
    pub meta: AtlasMeta,
    dims: [usize; 3],
    /// MNI mm -> voxel
    inv: [[f64; 4]; 4],
    /// label index + 1 per voxel (0 = background)
    data: Vec<u16>,
}

impl MniAtlas {
    pub fn load(buf: &[u8], meta: AtlasMeta) -> Result<Self, String> {
        let v = crate::nifti::read_volume(buf)?;
        let mut lut = std::collections::HashMap::new();
        for (i, l) in meta.labels.iter().enumerate() {
            lut.insert(l.value, (i + 1) as u16);
        }
        let data = v.data.iter().map(|&x| if x > 0.0 { *lut.get(&(x.round() as u32)).unwrap_or(&0) } else { 0 }).collect();
        Ok(MniAtlas { meta, dims: v.dims, inv: invert4(&v.affine), data })
    }

    /// Label index (0-based) at an MNI position: the nearest labelled voxel within
    /// `radius` voxels whose hemisphere is compatible with `hemi` (2 = any).
    pub fn sample(&self, mni: V3, hemi: u8, offs: &[(i32, i32, i32)]) -> Option<usize> {
        let v = apply(&self.inv, mni);
        let (x, y, z) = (v[0].round() as i32, v[1].round() as i32, v[2].round() as i32);
        let [nx, ny, nz] = self.dims;
        for &(dx, dy, dz) in offs {
            let (a, b, c) = (x + dx, y + dy, z + dz);
            if a < 0 || b < 0 || c < 0 || a >= nx as i32 || b >= ny as i32 || c >= nz as i32 {
                continue;
            }
            let l = self.data[a as usize + nx * (b as usize + ny * c as usize)];
            if l == 0 {
                continue;
            }
            let lh = self.meta.labels[l as usize - 1].hemi;
            if hemi == 2 || lh == 2 || lh == hemi {
                return Some(l as usize - 1);
            }
        }
        None
    }
}

/// Integer offsets within `r` voxels, nearest first.
pub fn sphere_offsets(r: i32) -> Vec<(i32, i32, i32)> {
    let mut o = vec![];
    for dz in -r..=r {
        for dy in -r..=r {
            for dx in -r..=r {
                if dx * dx + dy * dy + dz * dz <= r * r {
                    o.push((dx, dy, dz));
                }
            }
        }
    }
    o.sort_by_key(|&(a, b, c)| a * a + b * b + c * c);
    o
}

fn in_restrict(restrict: &str, l: u8) -> bool {
    match restrict {
        "cortex" => (1..=68).contains(&l),
        "thalamus" => l == 69 || l == 70,
        "cerebellum" => (95..=98).contains(&l),
        // deep grey: thalamus .. ventral DC, brain stem
        _ => (69..=84).contains(&l) || l == 94,
    }
}

/// Sample an MNI atlas into the subject: returns per-voxel label index + 1
/// (u16, conformed 256^3), restricted to the tissue class of the atlas.
pub fn subject_volume(at: &MniAtlas, reg: &MniReg, labels: &[u8]) -> Vec<u16> {
    let radius = match at.meta.restrict.as_str() {
        "cortex" => 5,
        "cerebellum" => 4,
        _ => 3,
    };
    let offs = sphere_offsets(radius);
    let restrict = at.meta.restrict.clone();
    let mut out = vec![0u16; NV];
    out.par_chunks_mut(D * D).enumerate().for_each(|(z, sl)| {
        for (k, o) in sl.iter_mut().enumerate() {
            let l = labels[z * D * D + k];
            if l == 0 || !in_restrict(&restrict, l) {
                continue;
            }
            let (x, y) = (k % D, k / D);
            let p = vox2tkr([x as f64, y as f64, z as f64]);
            if let Some(i) = at.sample(reg.map(p), label_hemi(l), &offs) {
                *o = (i + 1) as u16;
            }
        }
    });
    if restrict == "cortex" {
        // every cortical voxel gets a label of its hemisphere: grow the labels
        // through the cortical ribbon (nearest labelled voxel)
        grow_within(&mut out, |i| { let l = labels[i]; (1..=68).contains(&l) });
    }
    out
}

/// BFS label growth restricted to voxels where `mask(i)` holds.
fn grow_within(vol: &mut [u16], mask: impl Fn(usize) -> bool) {
    use std::collections::VecDeque;
    let mut q: VecDeque<usize> = (0..NV).filter(|&i| vol[i] != 0).collect();
    while let Some(i) = q.pop_front() {
        let (x, y, z) = (i % D, (i / D) % D, i / (D * D));
        for (dx, dy, dz) in [(-1i32, 0i32, 0i32), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)] {
            let (xx, yy, zz) = (x as i32 + dx, y as i32 + dy, z as i32 + dz);
            if xx < 0 || yy < 0 || zz < 0 || xx >= D as i32 || yy >= D as i32 || zz >= D as i32 {
                continue;
            }
            let j = vidx(xx as usize, yy as usize, zz as usize);
            if vol[j] == 0 && mask(j) {
                vol[j] = vol[i];
                q.push_back(j);
            }
        }
    }
}

/// Nearest-label map of a cortical label volume, computed per hemisphere so
/// that points of one hemisphere never take labels of the other.
fn hemi_nearest(vol: &[u16], labels: &[u8], lab_hemi: &[u8]) -> [Vec<u16>; 2] {
    let mut out = [vec![], vec![]];
    for h in 0..2u8 {
        let seeds: Vec<u16> = vol.par_iter().zip(labels.par_iter()).map(|(&v, &l)| if v != 0 && label_hemi(l) == h && lab_hemi[v as usize - 1] != 1 - h { v } else { 0 }).collect();
        out[h as usize] = nearest_label_map(&seeds);
    }
    out
}

/// Build a source-space parcellation from a subject-space label volume.
/// Cortical atlases label the cortical sources (sampled 1.5 mm outside the
/// white surface) and the pial display vertices; deep / cerebellar atlases
/// label the volume sources.
pub fn parcellate(
    meta: &AtlasMeta,
    vol: &[u16],
    labels: &[u8],
    src: &SourceSpace,
    pial: [(&[V3], &[V3]); 2],
) -> Parcellation {
    let n = meta.labels.len();
    let names: Vec<String> = meta.labels.iter().map(|l| l.name.clone()).collect();
    let colors: Vec<[u8; 3]> = meta.labels.iter().map(|l| l.color).collect();
    let hemi: Vec<u8> = meta.labels.iter().map(|l| l.hemi).collect();
    let mut src_parcel = vec![NONE; src.rr.len()];
    let at = |m: &[u16], r: V3| -> u32 {
        let v = tkr2vox(r);
        let (x, y, z) = (v[0].round().clamp(0.0, 255.0) as usize, v[1].round().clamp(0.0, 255.0) as usize, v[2].round().clamp(0.0, 255.0) as usize);
        let l = m[vidx(x, y, z)];
        if l == 0 { NONE } else { l as u32 - 1 }
    };
    let mut vert_parcel = None;
    if meta.restrict == "cortex" {
        let near = hemi_nearest(vol, labels, &hemi);
        for i in 0..src.n_surf {
            let r = scale(src.rr[i], 1e3);
            src_parcel[i] = at(&near[src.hemi[i] as usize], add(r, scale(src.nn[i], 1.5)));
        }
        let mut vp = [vec![], vec![]];
        for h in 0..2 {
            let (rr, nn) = pial[h];
            vp[h] = rr.par_iter().zip(nn.par_iter()).map(|(r, nv)| at(&near[h], sub(*r, scale(*nv, 0.7)))).collect();
        }
        vert_parcel = Some(vp);
    } else {
        for (k, _) in src.vol_label.iter().enumerate() {
            let i = src.n_surf + k;
            src_parcel[i] = at(vol, scale(src.rr[i], 1e3));
        }
    }
    let kind = match meta.group.as_str() {
        "cortical" => "cortical",
        "cerebellum" => "cerebellum",
        _ => "subcortical",
    };
    let mut p = Parcellation::new(&meta.id, &meta.name, kind, names, src_parcel, colors, hemi);
    p.vert_parcel = vert_parcel;
    p.citation = meta.citation.clone();
    let _ = n;
    p
}
