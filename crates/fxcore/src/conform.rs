//! FreeSurfer-style conform to a 256^3 1 mm LIA uint8 volume, ported from
//! brainchop-core's conform.c (niimath conform, f_high = 0.98).

use crate::geom::invert4;
use crate::nifti::Volume;
use rayon::prelude::*;

pub const DIM: usize = 256;

#[derive(Clone, Debug)]
pub struct Conformed {
    /// voxel -> RAS mm affine of the conformed grid (LIA orientation)
    pub affine: [[f64; 4]; 4],
    pub data: Vec<u8>, // 256^3, x fastest
}

fn scale_intensity(img: &mut [f32]) {
    let n = img.len();
    let mut src_min = f32::INFINITY;
    let mut src_max = f32::NEG_INFINITY;
    let mut nz = 0usize;
    let mut nltz = 0usize;
    for v in img.iter_mut() {
        if !v.is_finite() {
            *v = 0.0;
        }
        let x = *v;
        if x < src_min {
            src_min = x;
        }
        if x > src_max {
            src_max = x;
        }
        if x.abs() >= 1e-15 {
            nz += 1;
        }
        if x < 0.0 {
            nltz += 1;
        }
    }
    if src_min < 0.0 && (100.0 * nltz as f64 / n as f64) < 2.0 {
        src_min = 0.0;
    }
    let fspan = src_max - src_min;
    let bin_size = if fspan.is_finite() { fspan / 1000.0 } else { ((src_max as f64 - src_min as f64) / 1000.0) as f32 };
    if !bin_size.is_finite() || !(bin_size > 0.0) {
        for v in img.iter_mut() {
            *v = v.max(0.0).min(255.0);
        }
        return;
    }
    let mut hist = vec![0usize; 1000];
    for &v in img.iter() {
        let raw = (v - src_min) / bin_size;
        let bin = if !(raw > 0.0) { 0 } else if !(raw < 999.0) { 999 } else { raw as usize };
        hist[bin] += 1;
    }
    let nth = n - (0.02 * nz as f64) as usize;
    let mut cumulative = 0usize;
    let mut idx = 0usize;
    while idx < 999 {
        cumulative += hist[idx];
        if cumulative + hist[idx + 1] >= nth {
            break;
        }
        idx += 1;
    }
    let src_max2 = idx as f32 * bin_size + src_min;
    let scale = if src_min != src_max2 { 255.0 / (src_max2 - src_min) } else { 1.0 };
    img.par_iter_mut().for_each(|v| {
        *v = (0.0 + scale * (*v - src_min)).max(0.0).min(255.0);
    });
}

/// Output affine of the conformed LIA grid centred on the input volume centre.
pub fn conform_affine(in_dims: [usize; 3], in_affine: &[[f64; 4]; 4]) -> [[f64; 4]; 4] {
    let half = [in_dims[0] as f64 / 2.0, in_dims[1] as f64 / 2.0, in_dims[2] as f64 / 2.0];
    let mut center = [0.0; 3];
    for r in 0..3 {
        center[r] = in_affine[r][0] * half[0] + in_affine[r][1] * half[1] + in_affine[r][2] * half[2] + in_affine[r][3];
    }
    let mut out = [[-1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
    let oc = [-256.0, 256.0, -256.0]; // out_affine applied to (256,256,256) without translation
    for i in 0..3 {
        out[i][3] = center[i] - 0.5 * oc[i];
    }
    out
}

fn mat_mul(a: &[[f64; 4]; 4], b: &[[f64; 4]; 4]) -> [[f64; 4]; 4] {
    let mut m = [[0.0; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            for k in 0..4 {
                m[i][j] += a[i][k] * b[k][j];
            }
        }
    }
    m
}

/// Conform an input volume (any orientation/resolution) to 256^3 1 mm LIA uint8.
pub fn conform(vol: &Volume) -> Conformed {
    let mut img = vol.data.clone();
    scale_intensity(&mut img);
    let out_affine = conform_affine(vol.dims, &vol.affine);
    let in_to_out = mat_mul(&invert4(&out_affine), &vol.affine);
    let o2i = invert4(&in_to_out);
    // f32 like the reference implementation
    let m: [[f32; 4]; 3] = [
        [o2i[0][0] as f32, o2i[0][1] as f32, o2i[0][2] as f32, o2i[0][3] as f32],
        [o2i[1][0] as f32, o2i[1][1] as f32, o2i[1][2] as f32, o2i[1][3] as f32],
        [o2i[2][0] as f32, o2i[2][1] as f32, o2i[2][2] as f32, o2i[2][3] as f32],
    ];
    let [nx, ny, nz] = vol.dims;
    let nxy = nx * ny;
    // identity grid shortcut
    let mut same = nx == DIM && ny == DIM && nz == DIM;
    if same {
        for r in 0..3 {
            let mut shift = o2i[r][3].abs();
            for c in 0..3 {
                shift += (o2i[r][c] - if r == c { 1.0 } else { 0.0 }).abs() * 255.0;
            }
            if shift >= 1e-3 {
                same = false;
            }
        }
    }
    let out_f: Vec<f32> = if same {
        img
    } else {
        let mn = img.iter().cloned().fold(f32::INFINITY, f32::min);
        let mut out = vec![mn; DIM * DIM * DIM];
        out.par_chunks_mut(DIM * DIM).enumerate().for_each(|(z, slab)| {
            for y in 0..DIM {
                let bx = y as f32 * m[0][1] + z as f32 * m[0][2] + m[0][3];
                let by = y as f32 * m[1][1] + z as f32 * m[1][2] + m[1][3];
                let bz = y as f32 * m[2][1] + z as f32 * m[2][2] + m[2][3];
                for x in 0..DIM {
                    let fx = x as f32 * m[0][0] + bx;
                    let fy = x as f32 * m[1][0] + by;
                    let fz = x as f32 * m[2][0] + bz;
                    let ix = fx.floor() as isize;
                    let iy = fy.floor() as isize;
                    let iz = fz.floor() as isize;
                    if ix < 0 || iy < 0 || iz < 0 || ix + 1 >= nx as isize || iy + 1 >= ny as isize || iz + 1 >= nz as isize {
                        continue;
                    }
                    let dx = fx - ix as f32;
                    let dy = fy - iy as f32;
                    let dz = fz - iz as f32;
                    let (wx0, wy0, wz0) = (1.0 - dx, 1.0 - dy, 1.0 - dz);
                    let p = ix as usize + iy as usize * nx + iz as usize * nxy;
                    let mut v = 0.0f32;
                    v += img[p] * wx0 * wy0 * wz0;
                    v += img[p + nxy] * wx0 * wy0 * dz;
                    v += img[p + nx] * wx0 * dy * wz0;
                    v += img[p + nx + nxy] * wx0 * dy * dz;
                    v += img[p + 1] * dx * wy0 * wz0;
                    v += img[p + 1 + nxy] * dx * wy0 * dz;
                    v += img[p + 1 + nx] * dx * dy * wz0;
                    v += img[p + 1 + nx + nxy] * dx * dy * dz;
                    slab[x + y * DIM] = v;
                }
            }
        });
        out
    };
    let data: Vec<u8> = out_f
        .par_iter()
        .map(|&v| if !(v > 0.0) { 0 } else if v >= 255.0 { 255 } else { v.round() as u8 })
        .collect();
    Conformed { affine: out_affine, data }
}

/// Nearest-neighbour resample of a conformed label volume back to a native grid.
pub fn labels_to_native(labels: &[u8], conf_affine: &[[f64; 4]; 4], dims: [usize; 3], affine: &[[f64; 4]; 4]) -> Vec<u8> {
    let m = mat_mul(&invert4(conf_affine), affine);
    let [nx, ny, nz] = dims;
    let mut out = vec![0u8; nx * ny * nz];
    out.par_chunks_mut(nx * ny).enumerate().for_each(|(z, slab)| {
        for y in 0..ny {
            for x in 0..nx {
                let p = [x as f64, y as f64, z as f64];
                let mut q = [0.0; 3];
                for r in 0..3 {
                    q[r] = m[r][0] * p[0] + m[r][1] * p[1] + m[r][2] * p[2] + m[r][3];
                }
                let (i, j, k) = (q[0].round() as isize, q[1].round() as isize, q[2].round() as isize);
                if i >= 0 && j >= 0 && k >= 0 && (i as usize) < DIM && (j as usize) < DIM && (k as usize) < DIM {
                    slab[x + nx * y] = labels[i as usize + DIM * (j as usize + DIM * k as usize)];
                }
            }
        }
    });
    out
}
