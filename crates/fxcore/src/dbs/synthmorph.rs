//! SynthMorph deformable registration (Hoffmann et al., "SynthMorph: learning
//! contrast-invariant registration without acquired images", IEEE TMI 2022),
//! run in Rust from the fp16 ONNX export that FixeLead ships
//! (`web/dbs/models/synthmorph_fp16.onnx`).
//!
//! The network is a 3-D U-Net with 256 channels per level: four encoder
//! convolutions with 2x max pooling, four decoder convolutions with nearest
//! 2x upsampling and skip concatenation, three more full-resolution
//! convolutions and a 3-channel stationary velocity field (SVF) head. All
//! convolutions are 3x3x3, padding 1, followed by LeakyReLU(0.2) except the
//! head. Pre- and post-processing follow FixeLead's `pipeline.js` (an N^3,
//! 2 mm LIA grid, here centred on MNI (0, -18, 2) instead of (0, -44, -22)), min-max normalised inputs, a
//! symmetric SVF 0.5 (svf(mov, fix) - svf(fix, mov)), five scaling-and-squaring
//! steps, conversion to RAS mm with a 3-voxel edge taper and a 16 mm clamp.
//!
//! Memory stays bounded: convolutions run on tiles of output voxels (im2col of
//! one tile at a time) and feature maps are dropped as soon as they are used.

use super::volume::{integrate_svf_3d, transform_pt, Volume, WarpField};
use crate::fm::onnx::Model;
use rayon::prelude::*;

struct Conv {
    /// (cout, cin*27) row-major
    w: Vec<f32>,
    b: Vec<f32>,
    cin: usize,
    cout: usize,
}

pub struct SynthMorph {
    layers: Vec<Conv>, // enc0..3, dec0..3, add0..3, svf
}

const NAMES: [&str; 13] = ["enc0", "enc1", "enc2", "enc3", "dec0", "dec1", "dec2", "dec3", "add0", "add1", "add2", "add3", "svf"];

pub struct SynthMorphResult {
    pub warp: WarpField,
    pub max_disp_mm: f64,
    pub mean_disp_mm: f64,
}

impl SynthMorph {
    pub fn from_onnx(bytes: &[u8]) -> Result<SynthMorph, String> {
        let m = Model::parse(bytes)?;
        let mut layers = Vec::new();
        for n in NAMES {
            let w = m.initializer(&format!("{n}.weight")).ok_or_else(|| format!("SynthMorph: {n}.weight missing"))?;
            let b = m.initializer(&format!("{n}.bias")).ok_or_else(|| format!("SynthMorph: {n}.bias missing"))?;
            if w.shape.len() != 5 || w.shape[2..] != [3, 3, 3] {
                return Err(format!("SynthMorph: {n}.weight has shape {:?}", w.shape));
            }
            layers.push(Conv { w: w.f.clone(), b: b.f.clone(), cout: w.shape[0], cin: w.shape[1] });
        }
        let chk = |i: usize, cin: usize| layers[i].cin == cin;
        let c = layers[0].cout;
        if !(chk(0, 2) && chk(1, c) && chk(4, c) && chk(5, 2 * c) && chk(8, 2 * c) && chk(9, c) && layers[12].cout == 3) {
            return Err("SynthMorph: unexpected layer sizes (not the SynthMorph U-Net?)".into());
        }
        Ok(SynthMorph { layers })
    }

    /// Network forward pass. `x` is (2, n, n, n) (moving, fixed), n divisible by 16.
    /// Returns the SVF (3, n, n, n) in voxel units of the input grid.
    pub fn forward(&self, x: &[f32], n: usize) -> Vec<f32> {
        assert!(n % 16 == 0 && x.len() == 2 * n * n * n);
        let l = &self.layers;
        let mut skips: Vec<(Vec<f32>, usize)> = Vec::new();
        let mut cur = x.to_vec();
        let mut s = n;
        for i in 0..4 {
            let a = conv3d(&cur, s, &l[i], true);
            cur = maxpool2(&a, l[i].cout, s);
            skips.push((a, s));
            s /= 2;
        }
        cur = conv3d(&cur, s, &l[4], true);
        for i in 0..4 {
            let (skip, ss) = skips.pop().unwrap();
            let up = upsample2(&cur, l[4 + i].cout, s);
            s = ss;
            let cat = [up, skip].concat();
            cur = conv3d(&cat, s, &l[5 + i], true);
        }
        for i in 9..12 {
            cur = conv3d(&cur, s, &l[i], true);
        }
        conv3d(&cur, s, &l[12], false)
    }

    /// Deformable refinement of an affine MNI -> native transform (`affine`, row-major 4x4).
    /// Returns the MNI-space displacement field: x_native = affine * (x + warp(x)).
    pub fn register(&self, mri: &Volume, mni: &Volume, affine: &[f64; 16], n: usize) -> SynthMorphResult {
        let n = (n.clamp(32, 96) / 16) * 16;
        let sp = 2.0f64;
        // FixeLead centres the grid on (0, -44, -22); a 96 mm cube there misses the striatum. Centred on
        // the basal ganglia it scores better on the aseg benchmark (Dice 0.732 vs 0.696 at 48^3).
        let center = [0.0, -18.0, 2.0];
        let half = (n as f64 - 1.0) * 0.5;
        let nn = n * n;
        let nv = nn * n;
        let mut fix = vec![0f32; nv];
        let mut mov = vec![0f32; nv];
        fix.par_chunks_mut(nn).zip(mov.par_chunks_mut(nn)).enumerate().for_each(|(i0, (fr, mr))| {
            let wx = center[0] + (half - i0 as f64) * sp;
            for i1 in 0..n {
                let wz = center[2] + (half - i1 as f64) * sp;
                for i2 in 0..n {
                    let wy = center[1] + (i2 as f64 - half) * sp;
                    fr[i1 * n + i2] = mni.sample_world(wx, wy, wz);
                    let p = transform_pt(affine, wx, wy, wz);
                    mr[i1 * n + i2] = mri.sample_world(p[0], p[1], p[2]);
                }
            }
        });
        let norm = |a: &mut [f32]| {
            let (lo, hi) = a.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(l, h), &v| (l.min(v), h.max(v)));
            let inv = 1.0 / (hi - lo).max(1e-5);
            a.iter_mut().for_each(|v| *v = (*v - lo) * inv);
        };
        norm(&mut fix);
        norm(&mut mov);
        let fw = self.forward(&[mov.as_slice(), fix.as_slice()].concat(), n);
        let bw = self.forward(&[fix.as_slice(), mov.as_slice()].concat(), n);
        let v: Vec<f32> = fw.iter().zip(&bw).map(|(a, b)| 0.5 * (a - b)).collect();
        let (dl, di, da) = integrate_svf_3d(&v[..nv], &v[nv..2 * nv], &v[2 * nv..], n, 5);
        let mut w = WarpField::zeros(n, center, sp);
        let (clamp, spf) = (16.0f32, sp as f32);
        let (mut mx, mut sum, mut cnt) = (0f64, 0f64, 0usize);
        let taper = |i: usize| ((i.min(n - 1 - i)) as f32 / 3.0).min(1.0);
        for i0 in 0..n {
            let ix = n - 1 - i0;
            for i1 in 0..n {
                let iz = n - 1 - i1;
                for i2 in 0..n {
                    let iy = i2;
                    let t = taper(i0) * taper(i1) * taper(i2);
                    let li = i0 * nn + i1 * n + i2;
                    let ri = ix * nn + iy * n + iz;
                    w.dx[ri] = (-spf * dl[li]).clamp(-clamp, clamp) * t;
                    w.dy[ri] = (spf * da[li]).clamp(-clamp, clamp) * t;
                    w.dz[ri] = (-spf * di[li]).clamp(-clamp, clamp) * t;
                    let m = ((w.dx[ri] * w.dx[ri] + w.dy[ri] * w.dy[ri] + w.dz[ri] * w.dz[ri]) as f64).sqrt();
                    mx = mx.max(m);
                    let c = |i: usize| (i as f64 - half).abs() <= 12.0;
                    if c(ix) && c(iy) && c(iz) {
                        sum += m;
                        cnt += 1;
                    }
                }
            }
        }
        SynthMorphResult { warp: w, max_disp_mm: mx, mean_disp_mm: sum / cnt.max(1) as f64 }
    }
}

/// 3x3x3 convolution, padding 1, on a (cin, s, s, s) volume; optional LeakyReLU(0.2).
fn conv3d(x: &[f32], s: usize, c: &Conv, leaky: bool) -> Vec<f32> {
    let (cin, cout) = (c.cin, c.cout);
    let ss = s * s;
    let nv = ss * s;
    debug_assert_eq!(x.len(), cin * nv);
    let k = cin * 27;
    // tiles of whole rows (along the fastest axis), ~256 voxels each
    let rows_per_tile = (256 / s).max(1);
    let n_rows = ss; // (z, y) rows
    let n_tiles = n_rows.div_ceil(rows_per_tile);
    let tiles: Vec<(usize, Vec<f32>)> = (0..n_tiles)
        .into_par_iter()
        .map(|t| {
            let r0 = t * rows_per_tile;
            let r1 = (r0 + rows_per_tile).min(n_rows);
            let nc = (r1 - r0) * s;
            let mut col = vec![0f32; k * nc];
            for ci in 0..cin {
                let xc = &x[ci * nv..(ci + 1) * nv];
                for kz in 0..3 {
                    for ky in 0..3 {
                        for kx in 0..3 {
                            let row = &mut col[((ci * 3 + kz) * 9 + ky * 3 + kx) * nc..][..nc];
                            for r in r0..r1 {
                                let (z, y) = (r / s, r % s);
                                let (iz, iy) = (z as isize + kz as isize - 1, y as isize + ky as isize - 1);
                                let o = &mut row[(r - r0) * s..(r - r0 + 1) * s];
                                if iz < 0 || iz >= s as isize || iy < 0 || iy >= s as isize {
                                    continue; // zero
                                }
                                let src = &xc[iz as usize * ss + iy as usize * s..][..s];
                                match kx {
                                    0 => o[1..].copy_from_slice(&src[..s - 1]),
                                    1 => o.copy_from_slice(src),
                                    _ => o[..s - 1].copy_from_slice(&src[1..]),
                                }
                            }
                        }
                    }
                }
            }
            let mut out = vec![0f32; cout * nc];
            gemm_tile(&c.w, &col, &mut out, cout, k, nc);
            for (co, row) in out.chunks_mut(nc).enumerate() {
                let b = c.b[co];
                for v in row.iter_mut() {
                    *v += b;
                    if leaky && *v < 0.0 {
                        *v *= 0.2;
                    }
                }
            }
            (r0 * s, out)
        })
        .collect();
    let mut y = vec![0f32; cout * nv];
    for (off, out) in tiles {
        let nc = out.len() / cout;
        for co in 0..cout {
            y[co * nv + off..co * nv + off + nc].copy_from_slice(&out[co * nc..(co + 1) * nc]);
        }
    }
    y
}

/// Serial C (m x n) = A (m x k) B (k x n): 4 x 16 register tiles over k blocks.
fn gemm_tile(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    const KB: usize = 256;
    const NR: usize = 16;
    let mut k0 = 0;
    while k0 < k {
        let k1 = (k0 + KB).min(k);
        let mut i = 0;
        while i < m {
            let mr = (m - i).min(4);
            let mut j = 0;
            while j < n {
                let nr = (n - j).min(NR);
                let mut acc = [[0f32; NR]; 4];
                if mr == 4 && nr == NR {
                    let (a0, a1, a2, a3) = (&a[i * k..], &a[(i + 1) * k..], &a[(i + 2) * k..], &a[(i + 3) * k..]);
                    for p in k0..k1 {
                        let bv: &[f32; NR] = b[p * n + j..p * n + j + NR].try_into().unwrap();
                        let (x0, x1, x2, x3) = (a0[p], a1[p], a2[p], a3[p]);
                        for q in 0..NR {
                            acc[0][q] += x0 * bv[q];
                            acc[1][q] += x1 * bv[q];
                            acc[2][q] += x2 * bv[q];
                            acc[3][q] += x3 * bv[q];
                        }
                    }
                } else {
                    for r in 0..mr {
                        for p in k0..k1 {
                            let x = a[(i + r) * k + p];
                            for q in 0..nr {
                                acc[r][q] += x * b[p * n + j + q];
                            }
                        }
                    }
                }
                for r in 0..mr {
                    for q in 0..nr {
                        c[(i + r) * n + j + q] += acc[r][q];
                    }
                }
                j += NR;
            }
            i += 4;
        }
        k0 = k1;
    }
}

fn maxpool2(x: &[f32], c: usize, s: usize) -> Vec<f32> {
    let h = s / 2;
    let mut y = vec![0f32; c * h * h * h];
    y.par_chunks_mut(h * h * h).enumerate().for_each(|(ci, yc)| {
        let xc = &x[ci * s * s * s..(ci + 1) * s * s * s];
        for z in 0..h {
            for yy in 0..h {
                for xx in 0..h {
                    let mut m = f32::NEG_INFINITY;
                    for dz in 0..2 {
                        for dy in 0..2 {
                            for dx in 0..2 {
                                m = m.max(xc[(2 * z + dz) * s * s + (2 * yy + dy) * s + 2 * xx + dx]);
                            }
                        }
                    }
                    yc[(z * h + yy) * h + xx] = m;
                }
            }
        }
    });
    y
}

/// Nearest-neighbour 2x upsampling (ONNX Resize nearest, asymmetric, floor).
fn upsample2(x: &[f32], c: usize, s: usize) -> Vec<f32> {
    let d = 2 * s;
    let mut y = vec![0f32; c * d * d * d];
    y.par_chunks_mut(d * d * d).enumerate().for_each(|(ci, yc)| {
        let xc = &x[ci * s * s * s..(ci + 1) * s * s * s];
        for z in 0..d {
            for yy in 0..d {
                for xx in 0..d {
                    yc[(z * d + yy) * d + xx] = xc[(z / 2) * s * s + (yy / 2) * s + xx / 2];
                }
            }
        }
    });
    y
}
