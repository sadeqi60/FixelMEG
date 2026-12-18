//! MedSigLIP on the T1 MRI (MRI step): slices of the conformed volume are
//! rendered at the model's resolution, embedded (fxcore::fm::siglip on the
//! CPU or fxgpu::vit on WebGPU; the model itself lives with the caller) and
//! analysed:
//!
//! - **left–right asymmetry**: 1 − cos between a slice and its mirror image
//!   (axial and coronal), a reference-free flag for one-sided findings;
//! - **unusual slices**: 1 − cos between a slice and the mean of its two
//!   neighbours, as a robust z within each plane;
//! - **zero-shot labels**: sigmoid probability of each text prompt per slice
//!   (`exp(s)·cos + b`, the model's own calibration);
//! - **text search**: slices ranked by similarity to a free-text query.
//!
//! None of this is a diagnosis: MedSigLIP is a research model (Health AI
//! Developer Foundations terms), not a medical device.

use crate::clock::now_ms;
use crate::session::{Res, Session};
use serde::Deserialize;
use serde_json::{json, Value};

pub const PLANES: [&str; 3] = ["axial", "coronal", "sagittal"];

#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct SliceRequest {
    pub planes: Vec<String>,
    pub per_plane: usize,
    /// also embed mirrored axial/coronal slices (asymmetry score)
    pub mirror: bool,
    /// zero the voxels outside the brainchop brain mask
    pub brain_only: bool,
    /// fraction of the brain's extent along each axis to sample (centred)
    pub coverage: f64,
    pub size: usize,
    /// pixel normalisation: "siglip" (to [-1, 1]) or "clip" (CLIP mean/std)
    pub norm: String,
}

impl Default for SliceRequest {
    fn default() -> Self {
        SliceRequest { planes: vec!["axial".into()], per_plane: 16, mirror: true, brain_only: false, coverage: 0.7, size: 448, norm: "siglip".into() }
    }
}

#[derive(Clone, Debug)]
pub struct SliceMeta {
    pub plane: usize,
    /// voxel index along the plane's axis (conformed 256³ grid)
    pub index: usize,
    /// world (RAS, mm) coordinate of the slice centre
    pub ras: [f64; 3],
    /// image index of the mirrored copy, if embedded
    pub mirror: Option<usize>,
}

#[derive(Default)]
pub struct MslState {
    pub slices: Vec<SliceMeta>,
    /// images embedded: the slices, then the mirrored copies
    pub n_img: usize,
    pub size: usize,
    /// 96x96 grey thumbnails (u8) of each slice, for the UI
    pub thumbs: Vec<Vec<u8>>,
    /// normalised image embeddings (n_img x d)
    pub emb: Option<(Vec<f32>, usize)>,
    pub last: Option<Value>,
}

const THUMB: usize = 96;

/// Bilinear sample of a u8 volume (x fastest) at fractional voxel coords.
fn sample(v: &[u8], dim: usize, x: f64, y: f64, z: f64) -> f32 {
    if x < 0.0 || y < 0.0 || z < 0.0 || x > (dim - 1) as f64 || y > (dim - 1) as f64 || z > (dim - 1) as f64 {
        return 0.0;
    }
    let (x0, y0, z0) = (x.floor() as usize, y.floor() as usize, z.floor() as usize);
    let (x1, y1, z1) = ((x0 + 1).min(dim - 1), (y0 + 1).min(dim - 1), (z0 + 1).min(dim - 1));
    let (fx, fy, fz) = ((x - x0 as f64) as f32, (y - y0 as f64) as f32, (z - z0 as f64) as f32);
    let g = |a: usize, b: usize, c: usize| v[(c * dim + b) * dim + a] as f32;
    let c00 = g(x0, y0, z0) * (1.0 - fx) + g(x1, y0, z0) * fx;
    let c10 = g(x0, y1, z0) * (1.0 - fx) + g(x1, y1, z0) * fx;
    let c01 = g(x0, y0, z1) * (1.0 - fx) + g(x1, y0, z1) * fx;
    let c11 = g(x0, y1, z1) * (1.0 - fx) + g(x1, y1, z1) * fx;
    let c0 = c00 * (1.0 - fy) + c10 * fy;
    let c1 = c01 * (1.0 - fy) + c11 * fy;
    c0 * (1.0 - fz) + c1 * fz
}

/// Voxel coordinates (i, j, k) of image pixel (row, col) in [0, 1)² for a
/// slice of `plane` at `idx`, displayed radiologically on the conformed LIA
/// grid (i → left, j → inferior, k → anterior): axial = anterior up, patient
/// right on the image left; coronal = superior up; sagittal = anterior left.
/// `c` = in-plane centre and `half` = half the field of view, in voxels.
fn pix_to_vox(plane: usize, idx: f64, u: f64, w: f64, c: [f64; 2], half: f64) -> (f64, f64, f64) {
    let a = c[0] - half + 2.0 * half * w; // across (columns)
    let b = c[1] - half + 2.0 * half * u; // down (rows)
    match plane {
        0 => (a, idx, b), // axial: cols = i, rows = k
        1 => (a, b, idx), // coronal: cols = i, rows = j
        _ => (idx, b, a), // sagittal: cols = k, rows = j
    }
}

impl Session {
    /// Render the requested slices: returns normalised pixels
    /// (n_img, 3, S, S) in [-1, 1] (grey copied to the three channels).
    pub fn msl_slices(&mut self, req: &SliceRequest) -> Res<(Vec<f32>, Value)> {
        let t0 = now_ms();
        let c = self.conformed.as_ref().ok_or("load a T1 MRI first")?;
        let dim = crate::conform::DIM;
        let vol = &c.data;
        let mask: Option<&Vec<u8>> = if req.brain_only { Some(self.labels.as_ref().ok_or("brain-only slices need the brainchop segmentation (Segment first)")?) } else { None };
        // extent: brain mask when segmented, else voxels above 10% of the 99th percentile
        let mut hist = [0usize; 256];
        vol.iter().for_each(|&v| hist[v as usize] += 1);
        let total: usize = hist[1..].iter().sum();
        let mut acc = 0;
        let mut p99 = 255;
        for (v, h) in hist.iter().enumerate().skip(1) {
            acc += h;
            if acc as f64 >= 0.99 * total as f64 {
                p99 = v;
                break;
            }
        }
        let thr = (p99 as f64 * 0.1).max(1.0) as u8;
        let inside = |i: usize| -> bool {
            match (&self.labels, mask) {
                (_, Some(m)) => m[i] > 0,
                (Some(l), None) => l[i] > 0,
                (None, None) => vol[i] >= thr,
            }
        };
        let mut lo = [dim; 3];
        let mut hi = [0usize; 3];
        for k in 0..dim {
            for j in 0..dim {
                for i in 0..dim {
                    if inside((k * dim + j) * dim + i) {
                        let p = [i, j, k];
                        for a in 0..3 {
                            lo[a] = lo[a].min(p[a]);
                            hi[a] = hi[a].max(p[a]);
                        }
                    }
                }
            }
        }
        if lo[0] > hi[0] {
            return Err("the MRI looks empty".into());
        }
        // head extent for the field of view (always the whole head)
        let mut hlo = [dim; 3];
        let mut hhi = [0usize; 3];
        for k in 0..dim {
            for j in 0..dim {
                for i in 0..dim {
                    if vol[(k * dim + j) * dim + i] >= thr {
                        let p = [i, j, k];
                        for a in 0..3 {
                            hlo[a] = hlo[a].min(p[a]);
                            hhi[a] = hhi[a].max(p[a]);
                        }
                    }
                }
            }
        }
        let s = req.size.max(32);
        let n_per = req.per_plane.clamp(1, 64);
        let cov = req.coverage.clamp(0.1, 1.0);
        let planes: Vec<usize> = req.planes.iter().filter_map(|p| PLANES.iter().position(|q| q == p)).collect();
        if planes.is_empty() {
            return Err("choose at least one plane".into());
        }
        // plane -> slicing axis (voxel), and the two in-plane axes (cols, rows)
        let axes = |p: usize| match p {
            0 => (1usize, 0usize, 2usize),
            1 => (2, 0, 1),
            _ => (0, 2, 1),
        };
        let mut metas = Vec::new();
        for &p in &planes {
            let (ax, _, _) = axes(p);
            let (a0, a1) = (lo[ax] as f64, hi[ax] as f64);
            let mid = 0.5 * (a0 + a1);
            let half = 0.5 * (a1 - a0) * cov;
            for t in 0..n_per {
                let f = if n_per == 1 { 0.5 } else { t as f64 / (n_per - 1) as f64 };
                let idx = (mid - half + 2.0 * half * f).round() as usize;
                let mut v = [128.0f64; 3];
                v[ax] = idx as f64;
                let a = &c.affine;
                let ras = [0, 1, 2].map(|r| a[r][0] * v[0] + a[r][1] * v[1] + a[r][2] * v[2] + a[r][3]);
                metas.push(SliceMeta { plane: p, index: idx, ras, mirror: None });
            }
        }
        let n = metas.len();
        let mut n_img = n;
        if req.mirror {
            for m in metas.iter_mut() {
                if m.plane != 2 {
                    m.mirror = Some(n_img);
                    n_img += 1;
                }
            }
        }
        let per = 3 * s * s;
        let mut pix = vec![0.0f32; n_img * per];
        let mut thumbs = Vec::with_capacity(n);
        for (si, m) in metas.iter().enumerate() {
            let (_, ca, ra) = axes(m.plane);
            let cen = [0.5 * (hlo[ca] + hhi[ca]) as f64, 0.5 * (hlo[ra] + hhi[ra]) as f64];
            let half = 0.5 * ((hhi[ca] - hlo[ca]).max(hhi[ra] - hlo[ra]) as f64) * 1.08 + 2.0;
            let mut img = vec![0.0f32; s * s];
            for r in 0..s {
                for col in 0..s {
                    let u = (r as f64 + 0.5) / s as f64;
                    let w = (col as f64 + 0.5) / s as f64;
                    // display flips: axial anterior (k high) at the top; sagittal anterior on the left
                    let (u2, w2) = match m.plane {
                        0 => (1.0 - u, w),
                        2 => (u, 1.0 - w),
                        _ => (u, w),
                    };
                    let (x, y, z) = pix_to_vox(m.plane, m.index as f64, u2, w2, cen, half);
                    let mut val = sample(vol, dim, x, y, z);
                    if let Some(mk) = mask {
                        let (xi, yi, zi) = (x.round() as isize, y.round() as isize, z.round() as isize);
                        let ok = xi >= 0 && yi >= 0 && zi >= 0 && (xi as usize) < dim && (yi as usize) < dim && (zi as usize) < dim && mk[((zi as usize) * dim + yi as usize) * dim + xi as usize] > 0;
                        if !ok {
                            val = 0.0;
                        }
                    }
                    img[r * s + col] = (val / 255.0).clamp(0.0, 1.0);
                }
            }
            let clip = req.norm == "clip";
            let put = |pix: &mut [f32], k: usize, mirror: bool| {
                for r in 0..s {
                    for col in 0..s {
                        let g = img[r * s + if mirror { s - 1 - col } else { col }];
                        for ch in 0..3 {
                            pix[k * per + (ch * s + r) * s + col] = if clip {
                                (g - crate::fm::biomedclip::MEAN[ch]) / crate::fm::biomedclip::STD[ch]
                            } else {
                                g * 2.0 - 1.0
                            };
                        }
                    }
                }
            };
            put(&mut pix, si, false);
            if let Some(mi) = m.mirror {
                put(&mut pix, mi, true);
            }
            let mut th = vec![0u8; THUMB * THUMB];
            for r in 0..THUMB {
                for col in 0..THUMB {
                    let (r0, c0) = (r * s / THUMB, col * s / THUMB);
                    th[r * THUMB + col] = (img[r0 * s + c0] * 255.0).round() as u8;
                }
            }
            thumbs.push(th);
        }
        let info = json!({
            "n_slices": n, "n_images": n_img, "size": s, "ms": now_ms() - t0,
            "planes": planes.iter().map(|&p| PLANES[p]).collect::<Vec<_>>(),
        });
        self.msl = MslState { slices: metas, n_img, size: s, thumbs, emb: None, last: None };
        Ok((pix, info))
    }

    pub fn msl_set_embeddings(&mut self, emb: Vec<f32>) -> Res<Value> {
        let n = self.msl.n_img;
        if n == 0 || emb.len() % n != 0 {
            return Err("embeddings do not match the rendered slices".into());
        }
        let d = emb.len() / n;
        self.msl.emb = Some((emb, d));
        Ok(json!({"n": n, "d": d}))
    }

    /// Thumbnails (n x 96 x 96 u8, row-major) for the UI.
    pub fn msl_thumbs(&self) -> Vec<u8> {
        self.msl.thumbs.concat()
    }
}

#[derive(Clone, Debug, Deserialize, Default)]
#[serde(default)]
pub struct AnalyzeRequest {
    pub prompts: Vec<String>,
    pub query: String,
    /// robust-z threshold for "unusual"
    pub z: f64,
}

fn cos(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (*x as f64) * (*y as f64)).sum()
}

fn robust_z(v: &[f64]) -> Vec<f64> {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = if s.is_empty() { 0.0 } else { s[s.len() / 2] };
    let mut dev: Vec<f64> = v.iter().map(|x| (x - med).abs()).collect();
    dev.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mad = if dev.is_empty() { 0.0 } else { dev[dev.len() / 2] } * 1.4826;
    v.iter().map(|x| if mad > 1e-12 { (x - med) / mad } else { 0.0 }).collect()
}

/// Analyse the embedded slices. `text` = normalised embeddings of the prompts
/// followed by the query (when non-empty), each `d` wide; `scale` the model's
/// logit scale (log). With a `bias` (SigLIP) each prompt gets its own sigmoid
/// probability; without (CLIP) the prompts compete in a softmax and the query
/// score is its cosine rescaled to 0–1 across the slices.
pub fn analyze(st: &MslState, req: &AnalyzeRequest, text: &[f32], scale: f32, bias: Option<f32>) -> Res<Value> {
    let (emb, d) = st.emb.as_ref().ok_or("embed the slices first")?;
    let d = *d;
    let n = st.slices.len();
    let e = |i: usize| &emb[i * d..(i + 1) * d];
    let np = req.prompts.len();
    let has_q = !req.query.trim().is_empty();
    if text.len() != (np + has_q as usize) * d {
        return Err("text embeddings do not match the prompts".into());
    }
    let t = |i: usize| &text[i * d..(i + 1) * d];
    let es = (scale as f64).exp();
    let sig = |c: f64| 1.0 / (1.0 + (-(c * es + bias.unwrap_or(0.0) as f64)).exp());
    let qcos: Vec<f64> = if has_q { (0..n).map(|i| cos(e(i), t(np))).collect() } else { vec![] };
    let (qlo, qhi) = qcos.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &c| (a.min(c), b.max(c)));
    let qscore = |c: f64| if bias.is_some() { sig(c) } else if qhi > qlo { (c - qlo) / (qhi - qlo) } else { 0.5 };
    let prompt_probs = |i: usize| -> Vec<f64> {
        let c: Vec<f64> = (0..np).map(|k| cos(e(i), t(k))).collect();
        if bias.is_some() {
            c.into_iter().map(sig).collect()
        } else {
            let m = c.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let ex: Vec<f64> = c.iter().map(|v| ((v - m) * es).exp()).collect();
            let z: f64 = ex.iter().sum();
            ex.into_iter().map(|v| v / z).collect()
        }
    };
    // asymmetry
    let asym: Vec<Option<f64>> = st.slices.iter().enumerate().map(|(i, m)| m.mirror.map(|mi| 1.0 - cos(e(i), e(mi)))).collect();
    // neighbour novelty within each plane (slices are in order along the axis)
    let mut novelty = vec![f64::NAN; n];
    for p in 0..3 {
        let idx: Vec<usize> = (0..n).filter(|&i| st.slices[i].plane == p).collect();
        for (k, &i) in idx.iter().enumerate() {
            let nb: Vec<usize> = [k.checked_sub(1), Some(k + 1)].into_iter().flatten().filter(|&q| q < idx.len()).map(|q| idx[q]).collect();
            if nb.is_empty() {
                continue;
            }
            let mut m = vec![0.0f64; d];
            for &q in &nb {
                for (a, b) in m.iter_mut().zip(e(q)) {
                    *a += *b as f64;
                }
            }
            let nm = m.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
            novelty[i] = 1.0 - e(i).iter().zip(&m).map(|(a, b)| *a as f64 * b / nm).sum::<f64>();
        }
    }
    // robust z per plane, for both scores
    let mut nov_z = vec![0.0; n];
    let mut asym_z = vec![f64::NAN; n];
    for p in 0..3 {
        let idx: Vec<usize> = (0..n).filter(|&i| st.slices[i].plane == p && novelty[i].is_finite()).collect();
        let z = robust_z(&idx.iter().map(|&i| novelty[i]).collect::<Vec<_>>());
        idx.iter().zip(z).for_each(|(&i, v)| nov_z[i] = v);
        let idx: Vec<usize> = (0..n).filter(|&i| st.slices[i].plane == p && asym[i].is_some()).collect();
        let z = robust_z(&idx.iter().map(|&i| asym[i].unwrap()).collect::<Vec<_>>());
        idx.iter().zip(z).for_each(|(&i, v)| asym_z[i] = v);
    }
    let mut rows = Vec::with_capacity(n);
    let mut probs_all = Vec::with_capacity(n);
    for (i, m) in st.slices.iter().enumerate() {
        let probs: Vec<f64> = prompt_probs(i);
        let top = probs.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).map(|(k, p)| (k, *p));
        let q = if has_q { Some(cos(e(i), t(np))) } else { None };
        let flag_nov = nov_z[i] >= req.z;
        let flag_asym = asym_z[i].is_finite() && asym_z[i] >= req.z;
        rows.push(json!({
            "plane": PLANES[m.plane], "index": m.index, "ras": m.ras,
            "asymmetry": asym[i], "asymmetry_z": if asym_z[i].is_finite() { Some(asym_z[i]) } else { None },
            "novelty": if novelty[i].is_finite() { Some(novelty[i]) } else { None }, "novelty_z": nov_z[i],
            "top": top.map(|(k, p)| json!({"prompt": req.prompts[k], "p": p})),
            "query_cos": q, "query_p": q.map(qscore),
            "unusual": flag_nov || flag_asym,
        }));
        probs_all.push(probs);
    }
    // query ranking
    let ranking: Vec<usize> = if has_q {
        let mut r: Vec<usize> = (0..n).collect();
        r.sort_by(|&a, &b| cos(e(b), t(np)).partial_cmp(&cos(e(a), t(np))).unwrap());
        r
    } else {
        vec![]
    };
    // mean prompt probability per plane
    let mean_probs: Vec<f64> = (0..np).map(|k| probs_all.iter().map(|p| p[k]).sum::<f64>() / n.max(1) as f64).collect();
    let unusual: Vec<usize> = (0..n).filter(|&i| rows[i]["unusual"].as_bool().unwrap_or(false)).collect();
    Ok(json!({
        "slices": rows, "prompts": req.prompts, "probs": probs_all, "mean_probs": mean_probs,
        "query": req.query, "ranking": ranking, "unusual": unusual, "z": req.z, "d": d,
        "prob_kind": if bias.is_some() { "sigmoid" } else { "softmax" },
    }))
}
