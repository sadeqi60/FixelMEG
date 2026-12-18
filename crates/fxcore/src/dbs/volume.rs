//! Core 3D neuroimaging volume, affine math, trilinear interpolation,
//! 3D separable Gaussian smoothing, warp-field integration, and similarity metrics.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryOrder {
    /// Fortran order: idx = x + nx * (y + ny * z) (NIfTI, DICOM, NRRD, MGH)
    F,
    /// C order: idx = x * ny * nz + y * nz + z (MNI cache, synthetic)
    C,
}

#[derive(Clone, Debug)]
pub struct Volume {
    pub shape: [usize; 3],
    pub spacing: [f64; 3],
    pub affine: [f64; 16],
    pub inv_affine: [f64; 16],
    pub data: Vec<f32>,
    pub order: MemoryOrder,
    pub min: f32,
    pub max: f32,
    pub p2: f32,
    pub p98: f32,
}

#[derive(Clone, Debug)]
pub struct WarpField {
    pub dx: Vec<f32>,
    pub dy: Vec<f32>,
    pub dz: Vec<f32>,
    pub n: usize,
    pub center: [f64; 3],
    pub spacing: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct Roi3D {
    pub xmin: f64,
    pub xmax: f64,
    pub ymin: f64,
    pub ymax: f64,
    pub zmin: f64,
    pub zmax: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct AffineParams {
    pub tx: f64,
    pub ty: f64,
    pub tz: f64,
    pub rx: f64,
    pub ry: f64,
    pub rz: f64,
    pub sx: f64,
    pub sy: f64,
    pub sz: f64,
    pub shxy: f64,
    pub shxz: f64,
    pub shyz: f64,
    pub cx: f64,
    pub cy: f64,
    pub cz: f64,
}

impl Default for AffineParams {
    fn default() -> Self {
        Self {
            tx: 0.0, ty: 0.0, tz: 0.0,
            rx: 0.0, ry: 0.0, rz: 0.0,
            sx: 1.0, sy: 1.0, sz: 1.0,
            shxy: 0.0, shxz: 0.0, shyz: 0.0,
            cx: 0.0, cy: 0.0, cz: 0.0,
        }
    }
}

#[inline]
pub fn mat4_identity() -> [f64; 16] {
    [
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]
}

#[inline]
pub fn mat4_mul(a: &[f64; 16], b: &[f64; 16]) -> [f64; 16] {
    let mut out = [0.0f64; 16];
    for r in 0..4 {
        let r4 = r * 4;
        for c in 0..4 {
            out[r4 + c] = a[r4] * b[c]
                + a[r4 + 1] * b[4 + c]
                + a[r4 + 2] * b[8 + c]
                + a[r4 + 3] * b[12 + c];
        }
    }
    out
}

pub fn mat4_invert(m: &[f64; 16]) -> [f64; 16] {
    let mut a = *m;
    let mut inv = mat4_identity();
    for col in 0..4 {
        let mut pivot_row = col;
        let mut max_val = a[col * 4 + col].abs();
        for r in (col + 1)..4 {
            let v = a[r * 4 + col].abs();
            if v > max_val {
                max_val = v;
                pivot_row = r;
            }
        }
        if max_val < 1e-12 {
            return mat4_identity();
        }
        if pivot_row != col {
            for c in 0..4 {
                a.swap(col * 4 + c, pivot_row * 4 + c);
                inv.swap(col * 4 + c, pivot_row * 4 + c);
            }
        }
        let diag = a[col * 4 + col];
        for c in 0..4 {
            a[col * 4 + c] /= diag;
            inv[col * 4 + c] /= diag;
        }
        for r in 0..4 {
            if r == col {
                continue;
            }
            let f = a[r * 4 + col];
            for c in 0..4 {
                a[r * 4 + c] -= f * a[col * 4 + c];
                inv[r * 4 + c] -= f * inv[col * 4 + c];
            }
        }
    }
    inv
}

pub fn build_affine_mat(p: &AffineParams) -> [f64; 16] {
    let deg = std::f64::consts::PI / 180.0;
    let (sxr, cxr) = (p.rx * deg).sin_cos();
    let (syr, cyr) = (p.ry * deg).sin_cos();
    let (szr, czr) = (p.rz * deg).sin_cos();

    let rx = [
        1.0, 0.0, 0.0, 0.0,
        0.0, cxr, -sxr, 0.0,
        0.0, sxr, cxr, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ];
    let ry = [
        cyr, 0.0, syr, 0.0,
        0.0, 1.0, 0.0, 0.0,
        -syr, 0.0, cyr, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ];
    let rz = [
        czr, -szr, 0.0, 0.0,
        szr, czr, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ];
    let s = [
        p.sx, p.shxy, p.shxz, 0.0,
        0.0, p.sy, p.shyz, 0.0,
        0.0, 0.0, p.sz, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ];
    let r = mat4_mul(&rz, &mat4_mul(&ry, &rx));
    let mut rs = mat4_mul(&r, &s);
    rs[3] = p.tx + p.cx - (rs[0] * p.cx + rs[1] * p.cy + rs[2] * p.cz);
    rs[7] = p.ty + p.cy - (rs[4] * p.cx + rs[5] * p.cy + rs[6] * p.cz);
    rs[11] = p.tz + p.cz - (rs[8] * p.cx + rs[9] * p.cy + rs[10] * p.cz);
    rs
}

#[inline]
pub fn transform_pt(m: &[f64; 16], x: f64, y: f64, z: f64) -> [f64; 3] {
    [
        m[0] * x + m[1] * y + m[2] * z + m[3],
        m[4] * x + m[5] * y + m[6] * z + m[7],
        m[8] * x + m[9] * y + m[10] * z + m[11],
    ]
}

impl Volume {
    pub fn from_raw(
        shape: [usize; 3],
        spacing: [f64; 3],
        affine: [f64; 16],
        data: Vec<f32>,
        order: MemoryOrder,
        p2: f32,
        p98: f32,
        min: f32,
        max: f32,
    ) -> Self {
        let inv_affine = mat4_invert(&affine);
        Self {
            shape,
            spacing,
            affine,
            inv_affine,
            data,
            order,
            min,
            max,
            p2,
            p98,
        }
    }

    pub fn from_raw_auto_stats(
        shape: [usize; 3],
        spacing: [f64; 3],
        affine: [f64; 16],
        data: Vec<f32>,
        order: MemoryOrder,
    ) -> Self {
        let step = (data.len() / 25000).max(1);
        let mut samples = Vec::with_capacity(26000);
        let mut min = f32::INFINITY;
        let mut max = f32::NEG_INFINITY;
        let mut i = 0;
        while i < data.len() {
            let v = data[i];
            if v.is_finite() {
                if v < min { min = v; }
                if v > max { max = v; }
                if v > 0.0 { samples.push(v); }
            }
            i += step;
        }
        samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let p2 = if !samples.is_empty() {
            samples[(samples.len() as f64 * 0.02) as usize]
        } else {
            min
        };
        let p98 = if !samples.is_empty() {
            samples[((samples.len() as f64 * 0.98) as usize).min(samples.len() - 1)]
        } else {
            max
        };
        Self::from_raw(shape, spacing, affine, data, order, p2, p98, min, max)
    }

    #[inline(always)]
    pub fn sample_world(&self, wx: f64, wy: f64, wz: f64) -> f32 {
        let m = &self.inv_affine;
        let fx = m[0] * wx + m[1] * wy + m[2] * wz + m[3];
        let fy = m[4] * wx + m[5] * wy + m[6] * wz + m[7];
        let fz = m[8] * wx + m[9] * wy + m[10] * wz + m[11];

        let [nx, ny, nz] = self.shape;
        if fx < 0.0 || fy < 0.0 || fz < 0.0 {
            return 0.0;
        }
        let x0 = fx as usize;
        let y0 = fy as usize;
        let z0 = fz as usize;
        if x0 + 1 >= nx || y0 + 1 >= ny || z0 + 1 >= nz {
            return 0.0;
        }
        let tx = (fx - x0 as f64) as f32;
        let ty = (fy - y0 as f64) as f32;
        let tz = (fz - z0 as f64) as f32;
        let d = &self.data;

        match self.order {
            MemoryOrder::F => {
                let nxy = nx * ny;
                let i000 = x0 + nx * y0 + nxy * z0;
                let c00 = d[i000] * (1.0 - tx) + d[i000 + 1] * tx;
                let c10 = d[i000 + nx] * (1.0 - tx) + d[i000 + nx + 1] * tx;
                let c01 = d[i000 + nxy] * (1.0 - tx) + d[i000 + nxy + 1] * tx;
                let c11 = d[i000 + nx + nxy] * (1.0 - tx) + d[i000 + nx + nxy + 1] * tx;
                let c0 = c00 * (1.0 - ty) + c10 * ty;
                let c1 = c01 * (1.0 - ty) + c11 * ty;
                c0 * (1.0 - tz) + c1 * tz
            }
            MemoryOrder::C => {
                let nyz = ny * nz;
                let i000 = x0 * nyz + y0 * nz + z0;
                let c00 = d[i000] * (1.0 - tz) + d[i000 + 1] * tz;
                let c10 = d[i000 + nz] * (1.0 - tz) + d[i000 + nz + 1] * tz;
                let c01 = d[i000 + nyz] * (1.0 - tz) + d[i000 + nyz + 1] * tz;
                let c11 = d[i000 + nyz + nz] * (1.0 - tz) + d[i000 + nyz + nz + 1] * tz;
                let c0 = c00 * (1.0 - ty) + c10 * ty;
                let c1 = c01 * (1.0 - ty) + c11 * ty;
                c0 * (1.0 - tx) + c1 * tx
            }
        }
    }

    pub fn estimate_centroid(&self) -> [f64; 3] {
        self.estimate_centroid_impl(false)
    }

    /// Estimate intracranial head center-of-mass with automatic 175 mm superior-apex
    /// (`robustfov`-style) neck cropping so full-neck clinical T1/CT scans align cleanly
    /// onto cropped MNI152 brain templates without inferior neck-pull bias.
    pub fn estimate_head_centroid(&self) -> [f64; 3] {
        self.estimate_centroid_impl(true)
    }

    fn estimate_centroid_impl(&self, neck_crop: bool) -> [f64; 3] {
        let [nx, ny, nz] = self.shape;
        let step = (nx.max(ny).max(nz) / 40).max(1);
        let thr = self.p2 + (self.p98 - self.p2) * 0.18;
        let a = &self.affine;
        let mut pts: Vec<[f64; 3]> = Vec::with_capacity(4096);
        let mut x = 0;
        while x < nx {
            let mut y = 0;
            while y < ny {
                let mut z = 0;
                while z < nz {
                    let idx = match self.order {
                        MemoryOrder::F => x + nx * (y + ny * z),
                        MemoryOrder::C => x * ny * nz + y * nz + z,
                    };
                    let v = self.data[idx];
                    if v > thr && v < 1800.0 {
                        let xf = x as f64;
                        let yf = y as f64;
                        let zf = z as f64;
                        let wx = a[0] * xf + a[1] * yf + a[2] * zf + a[3];
                        let wy = a[4] * xf + a[5] * yf + a[6] * zf + a[7];
                        let wz = a[8] * xf + a[9] * yf + a[10] * zf + a[11];
                        pts.push([wx, wy, wz]);
                    }
                    z += step;
                }
                y += step;
            }
            x += step;
        }
        if pts.is_empty() {
            return [0.0, 0.0, 0.0];
        }
        let z_cut = if neck_crop {
            let mut zs: Vec<f64> = pts.iter().map(|p| p[2]).collect();
            zs.sort_by(|u, v| u.partial_cmp(v).unwrap_or(std::cmp::Ordering::Equal));
            let z_top = zs[((zs.len() - 1) as f64 * 0.995) as usize];
            let z_min = zs[0];
            if z_top - z_min > 180.0 {
                z_top - 175.0
            } else {
                f64::NEG_INFINITY
            }
        } else {
            f64::NEG_INFINITY
        };

        let mut sx = 0.0;
        let mut sy = 0.0;
        let mut sz = 0.0;
        let mut w_sum = 0.0;
        for p in &pts {
            if p[2] >= z_cut {
                sx += p[0];
                sy += p[1];
                sz += p[2];
                w_sum += 1.0;
            }
        }
        if w_sum > 0.0 {
            [sx / w_sum, sy / w_sum, sz / w_sum]
        } else {
            [0.0, 0.0, 0.0]
        }
    }
}

impl WarpField {
    pub fn zeros(n: usize, center: [f64; 3], spacing: f64) -> Self {
        let n_vox = n * n * n;
        Self {
            dx: vec![0.0; n_vox],
            dy: vec![0.0; n_vox],
            dz: vec![0.0; n_vox],
            n,
            center,
            spacing,
        }
    }

    #[inline(always)]
    pub fn sample_world(&self, wx: f64, wy: f64, wz: f64) -> [f64; 3] {
        let n = self.n;
        let half = (n as f64 - 1.0) * 0.5;
        let fx = (wx - self.center[0]) / self.spacing + half;
        let fy = (wy - self.center[1]) / self.spacing + half;
        let fz = (wz - self.center[2]) / self.spacing + half;
        if fx <= 0.0 || fy <= 0.0 || fz <= 0.0 || fx >= (n - 1) as f64 || fy >= (n - 1) as f64 || fz >= (n - 1) as f64 {
            return [0.0, 0.0, 0.0];
        }
        [
            trilinear_grid_3d(&self.dx, n, fx as f32, fy as f32, fz as f32) as f64,
            trilinear_grid_3d(&self.dy, n, fx as f32, fy as f32, fz as f32) as f64,
            trilinear_grid_3d(&self.dz, n, fx as f32, fy as f32, fz as f32) as f64,
        ]
    }

    pub fn compute_stats(&self) -> (f64, f64) {
        let n = self.n;
        let half = (n as f64 - 1.0) * 0.5;
        let nn = n * n;
        let mut max_disp = 0.0f64;
        let mut sub_sum = 0.0f64;
        let mut sub_cnt = 0usize;
        for ix in 0..n {
            for iy in 0..n {
                let base = ix * nn + iy * n;
                for iz in 0..n {
                    let idx = base + iz;
                    let mag = ((self.dx[idx] as f64).powi(2)
                        + (self.dy[idx] as f64).powi(2)
                        + (self.dz[idx] as f64).powi(2))
                    .sqrt();
                    if mag > max_disp {
                        max_disp = mag;
                    }
                    if (ix as f64 - half).abs() <= 12.0
                        && (iy as f64 - half).abs() <= 12.0
                        && (iz as f64 - half).abs() <= 12.0
                    {
                        sub_sum += mag;
                        sub_cnt += 1;
                    }
                }
            }
        }
        let mean_sub = sub_sum / sub_cnt.max(1) as f64;
        (
            (max_disp * 10.0).round() / 10.0,
            (mean_sub * 100.0).round() / 100.0,
        )
    }
}

#[inline(always)]
pub fn trilinear_grid_3d(arr: &[f32], n: usize, x: f32, y: f32, z: f32) -> f32 {
    let max_c = (n as f32) - 1.0001;
    let cx = x.clamp(0.0, max_c);
    let cy = y.clamp(0.0, max_c);
    let cz = z.clamp(0.0, max_c);
    let x0 = cx as usize;
    let y0 = cy as usize;
    let z0 = cz as usize;
    let tx = cx - x0 as f32;
    let ty = cy - y0 as f32;
    let tz = cz - z0 as f32;
    let nn = n * n;
    let i000 = x0 * nn + y0 * n + z0;
    let c00 = arr[i000] * (1.0 - tz) + arr[i000 + 1] * tz;
    let c10 = arr[i000 + n] * (1.0 - tz) + arr[i000 + n + 1] * tz;
    let c01 = arr[i000 + nn] * (1.0 - tz) + arr[i000 + nn + 1] * tz;
    let c11 = arr[i000 + nn + n] * (1.0 - tz) + arr[i000 + nn + n + 1] * tz;
    let c0 = c00 * (1.0 - ty) + c10 * ty;
    let c1 = c01 * (1.0 - ty) + c11 * ty;
    c0 * (1.0 - tx) + c1 * tx
}

/// Fast separable 3D Gaussian filter on an N^3 C-ordered volume.
pub fn gaussian_smooth_3d(data: &mut [f32], n: usize, sigma: f32) {
    if sigma <= 0.15 {
        return;
    }
    let radius = (sigma * 2.5).ceil().max(1.0) as usize;
    let klen = 2 * radius + 1;
    let mut kernel = vec![0.0f32; klen];
    let inv2s2 = 1.0 / (2.0 * sigma * sigma);
    let mut ksum = 0.0f32;
    for k in 0..klen {
        let d = (k as isize - radius as isize) as f32;
        let w = (-d * d * inv2s2).exp();
        kernel[k] = w;
        ksum += w;
    }
    for w in &mut kernel {
        *w /= ksum;
    }

    let nn = n * n;
    let mut tmp = vec![0.0f32; n * nn];

    // Pass Z
    for x in 0..n {
        for y in 0..n {
            let base = x * nn + y * n;
            for z in 0..n {
                let mut acc = 0.0f32;
                for k in 0..klen {
                    let zz = (z as isize + k as isize - radius as isize).clamp(0, (n - 1) as isize) as usize;
                    acc += data[base + zz] * kernel[k];
                }
                tmp[base + z] = acc;
            }
        }
    }
    // Pass Y
    for x in 0..n {
        let xbase = x * nn;
        for y in 0..n {
            for z in 0..n {
                let mut acc = 0.0f32;
                for k in 0..klen {
                    let yy = (y as isize + k as isize - radius as isize).clamp(0, (n - 1) as isize) as usize;
                    acc += tmp[xbase + yy * n + z] * kernel[k];
                }
                data[xbase + y * n + z] = acc;
            }
        }
    }
    // Pass X
    for x in 0..n {
        for y in 0..n {
            let yz = y * n;
            for z in 0..n {
                let mut acc = 0.0f32;
                for k in 0..klen {
                    let xx = (x as isize + k as isize - radius as isize).clamp(0, (n - 1) as isize) as usize;
                    acc += data[xx * nn + yz + z] * kernel[k];
                }
                tmp[x * nn + yz + z] = acc;
            }
        }
    }
    data.copy_from_slice(&tmp);
}

/// Downsample an N^3 grid to (N/2)^3 via 2x2x2 box averaging.
pub fn downsample_3d_half(src: &[f32], n: usize) -> (Vec<f32>, usize) {
    let m = (n / 2).max(4);
    let mut dst = vec![0.0f32; m * m * m];
    let nn = n * n;
    let mm = m * m;
    for x in 0..m {
        let x0 = (2 * x).min(n - 1);
        let x1 = (2 * x + 1).min(n - 1);
        for y in 0..m {
            let y0 = (2 * y).min(n - 1);
            let y1 = (2 * y + 1).min(n - 1);
            for z in 0..m {
                let z0 = (2 * z).min(n - 1);
                let z1 = (2 * z + 1).min(n - 1);
                let s = src[x0 * nn + y0 * n + z0]
                    + src[x0 * nn + y0 * n + z1]
                    + src[x0 * nn + y1 * n + z0]
                    + src[x0 * nn + y1 * n + z1]
                    + src[x1 * nn + y0 * n + z0]
                    + src[x1 * nn + y0 * n + z1]
                    + src[x1 * nn + y1 * n + z0]
                    + src[x1 * nn + y1 * n + z1];
                dst[x * mm + y * m + z] = s * 0.125;
            }
        }
    }
    (dst, m)
}

/// Upsample a displacement field from M^3 -> N^3 (scaling displacements by scale_factor).
pub fn upsample_field_3d(src: &[f32], m: usize, n: usize, scale_factor: f32) -> Vec<f32> {
    let mut dst = vec![0.0f32; n * n * n];
    let nn = n * n;
    let ratio = (m as f32 - 1.0) / (n as f32 - 1.0).max(1.0);
    for x in 0..n {
        let fx = x as f32 * ratio;
        for y in 0..n {
            let fy = y as f32 * ratio;
            let base = x * nn + y * n;
            for z in 0..n {
                let fz = z as f32 * ratio;
                dst[base + z] = trilinear_grid_3d(src, m, fx, fy, fz) * scale_factor;
            }
        }
    }
    dst
}

/// Warp an N^3 scalar image by a voxel-unit displacement field (ux, uy, uz).
pub fn warp_image_3d(img: &[f32], ux: &[f32], uy: &[f32], uz: &[f32], n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n * n * n];
    let nn = n * n;
    for x in 0..n {
        for y in 0..n {
            let base = x * nn + y * n;
            for z in 0..n {
                let idx = base + z;
                out[idx] = trilinear_grid_3d(
                    img,
                    n,
                    x as f32 + ux[idx],
                    y as f32 + uy[idx],
                    z as f32 + uz[idx],
                );
            }
        }
    }
    out
}

/// Compose two displacement fields: out(x) = u(x) + v(x + u(x)).
pub fn compose_fields_3d(
    ux: &[f32], uy: &[f32], uz: &[f32],
    vx: &[f32], vy: &[f32], vz: &[f32],
    n: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let nv = n * n * n;
    let mut ox = vec![0.0f32; nv];
    let mut oy = vec![0.0f32; nv];
    let mut oz = vec![0.0f32; nv];
    let nn = n * n;
    for x in 0..n {
        for y in 0..n {
            let base = x * nn + y * n;
            for z in 0..n {
                let idx = base + z;
                let px = x as f32 + ux[idx];
                let py = y as f32 + uy[idx];
                let pz = z as f32 + uz[idx];
                ox[idx] = ux[idx] + trilinear_grid_3d(vx, n, px, py, pz);
                oy[idx] = uy[idx] + trilinear_grid_3d(vy, n, px, py, pz);
                oz[idx] = uz[idx] + trilinear_grid_3d(vz, n, px, py, pz);
            }
        }
    }
    (ox, oy, oz)
}

/// Fixed-point inversion of a smooth diffeomorphic displacement field: inv(x) = -u(x + inv(x)).
pub fn invert_field_3d(
    ux: &[f32], uy: &[f32], uz: &[f32],
    n: usize,
    iters: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let nv = n * n * n;
    let mut ix = vec![0.0f32; nv];
    let mut iy = vec![0.0f32; nv];
    let mut iz = vec![0.0f32; nv];
    let nn = n * n;
    for _ in 0..iters {
        let mut nx = vec![0.0f32; nv];
        let mut ny = vec![0.0f32; nv];
        let mut nz = vec![0.0f32; nv];
        for x in 0..n {
            for y in 0..n {
                let base = x * nn + y * n;
                for z in 0..n {
                    let idx = base + z;
                    let px = x as f32 + ix[idx];
                    let py = y as f32 + iy[idx];
                    let pz = z as f32 + iz[idx];
                    nx[idx] = -trilinear_grid_3d(ux, n, px, py, pz);
                    ny[idx] = -trilinear_grid_3d(uy, n, px, py, pz);
                    nz[idx] = -trilinear_grid_3d(uz, n, px, py, pz);
                }
            }
        }
        ix = nx;
        iy = ny;
        iz = nz;
    }
    (ix, iy, iz)
}

/// Scaling-and-squaring integration of stationary velocity field (SVF) -> diffeomorphism.
pub fn integrate_svf_3d(
    v0: &[f32], v1: &[f32], v2: &[f32],
    n: usize,
    steps: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let scale = 1.0f32 / (1u32 << steps) as f32;
    let mut u0: Vec<f32> = v0.iter().map(|&v| v * scale).collect();
    let mut u1: Vec<f32> = v1.iter().map(|&v| v * scale).collect();
    let mut u2: Vec<f32> = v2.iter().map(|&v| v * scale).collect();
    for _ in 0..steps {
        let (n0, n1, n2) = compose_fields_3d(&u0, &u1, &u2, &u0, &u1, &u2, n);
        u0 = n0;
        u1 = n1;
        u2 = n2;
    }
    (u0, u1, u2)
}

/// Sample fixed (MNI or Pre-op) and affine-aligned moving volume onto an N^3 RAS grid
/// centered at `center` with isotropic spacing `sp` mm, normalized to [0, 1].
pub fn sample_roi_pair(
    fixed: &Volume,
    moving: &Volume,
    fixed_to_moving: &[f64; 16],
    n: usize,
    center: [f64; 3],
    sp: f64,
    is_ct_moving: bool,
) -> (Vec<f32>, Vec<f32>) {
    let nv = n * n * n;
    let nn = n * n;
    let half = (n as f64 - 1.0) * 0.5;
    let mut fix_arr = vec![0.0f32; nv];
    let mut mov_arr = vec![0.0f32; nv];

    let f_lo = fixed.p2;
    let f_inv = 1.0 / (fixed.p98 - f_lo).max(1e-5);
    let m_lo = if is_ct_moving { -150.0 } else { moving.p2 };
    let m_inv = if is_ct_moving {
        1.0 / 350.0
    } else {
        1.0 / (moving.p98 - m_lo).max(1e-5)
    };

    for ix in 0..n {
        let wx = center[0] + (ix as f64 - half) * sp;
        for iy in 0..n {
            let wy = center[1] + (iy as f64 - half) * sp;
            let base = ix * nn + iy * n;
            for iz in 0..n {
                let wz = center[2] + (iz as f64 - half) * sp;
                let fv = fixed.sample_world(wx, wy, wz);
                let mp = transform_pt(fixed_to_moving, wx, wy, wz);
                let mv = moving.sample_world(mp[0], mp[1], mp[2]);

                let fn_val = ((fv - f_lo) * f_inv).clamp(0.0, 1.0);
                let mn_val = if is_ct_moving {
                    if mv > 1600.0 {
                        // Suppress metal artifact streaks during deformable registration
                        0.5
                    } else {
                        ((mv - m_lo) * m_inv).clamp(0.0, 1.0)
                    }
                } else {
                    ((mv - m_lo) * m_inv).clamp(0.0, 1.0)
                };

                fix_arr[base + iz] = fn_val;
                mov_arr[base + iz] = mn_val;
            }
        }
    }
    (fix_arr, mov_arr)
}

/// Compute Local Normalized Cross-Correlation (LNCC) gradient on an N^3 grid.
/// Returns (mean_lncc, gx, gy, gz) where gradient points to increase LNCC(fixed, moving).
pub fn compute_lncc_gradient_3d(
    fixed: &[f32],
    moving: &[f32],
    n: usize,
    mask: Option<&[f32]>,
) -> (f32, Vec<f32>, Vec<f32>, Vec<f32>) {
    let nv = n * n * n;
    let nn = n * n;

    // Fast separable box-filtered local moments (radius = 2 -> 5x5x5 window)
    let mut f_mean = fixed.to_vec();
    let mut m_mean = moving.to_vec();
    let mut ff_mean: Vec<f32> = fixed.iter().map(|&v| v * v).collect();
    let mut mm_mean: Vec<f32> = moving.iter().map(|&v| v * v).collect();
    let mut fm_mean: Vec<f32> = fixed.iter().zip(moving.iter()).map(|(&a, &b)| a * b).collect();

    box_blur_3d(&mut f_mean, n, 2);
    box_blur_3d(&mut m_mean, n, 2);
    box_blur_3d(&mut ff_mean, n, 2);
    box_blur_3d(&mut mm_mean, n, 2);
    box_blur_3d(&mut fm_mean, n, 2);

    let mut gx = vec![0.0f32; nv];
    let mut gy = vec![0.0f32; nv];
    let mut gz = vec![0.0f32; nv];
    let mut lncc_sum = 0.0f64;
    let mut lncc_cnt = 0usize;
    let eps = 1e-4f32;

    for x in 1..(n - 1) {
        for y in 1..(n - 1) {
            let base = x * nn + y * n;
            for z in 1..(n - 1) {
                let idx = base + z;
                let w_mask = mask.map_or(1.0, |mk| mk[idx]);
                if w_mask < 1e-3 {
                    continue;
                }
                let fm = f_mean[idx];
                let mm = m_mean[idx];
                let vf = (ff_mean[idx] - fm * fm).max(eps);
                let vm = (mm_mean[idx] - mm * mm).max(eps);
                let cov = fm_mean[idx] - fm * mm;
                let denom = (vf * vm).sqrt();
                let cc = (cov / denom).clamp(-1.0, 1.0);
                lncc_sum += (cc * cc) as f64 * w_mask as f64;
                lncc_cnt += 1;

                // Derivative of LNCC^2 w.r.t. moving intensity J(x):
                // d(cc^2)/dJ ~ (2 * cov / (vf * vm)) * ((I - fm) - (cov / vm) * (J - mm))
                let df = fixed[idx] - fm;
                let dm = moving[idx] - mm;
                let d_l_dj = (2.0 * cov / (vf * vm)) * (df - (cov / vm) * dm) * w_mask;

                // Spatial gradient of moving image (central difference)
                let dmx = 0.5 * (moving[idx + nn] - moving[idx - nn]);
                let dmy = 0.5 * (moving[idx + n] - moving[idx - n]);
                let dmz = 0.5 * (moving[idx + 1] - moving[idx - 1]);

                gx[idx] = (d_l_dj * dmx).clamp(-2.5, 2.5);
                gy[idx] = (d_l_dj * dmy).clamp(-2.5, 2.5);
                gz[idx] = (d_l_dj * dmz).clamp(-2.5, 2.5);
            }
        }
    }

    let mean_lncc = if lncc_cnt > 0 {
        (lncc_sum / lncc_cnt as f64) as f32
    } else {
        0.0
    };
    (mean_lncc, gx, gy, gz)
}

/// Fast separable 3D box blur of radius `r` (O(N^3) independent of r).
pub fn box_blur_3d(data: &mut [f32], n: usize, r: usize) {
    let nn = n * n;
    let mut tmp = vec![0.0f32; n * nn];
    let inv_k = 1.0f32 / (2 * r + 1) as f32;

    // Z pass
    for x in 0..n {
        for y in 0..n {
            let base = x * nn + y * n;
            for z in 0..n {
                let mut s = 0.0f32;
                for d in -(r as isize)..=(r as isize) {
                    let zz = (z as isize + d).clamp(0, (n - 1) as isize) as usize;
                    s += data[base + zz];
                }
                tmp[base + z] = s * inv_k;
            }
        }
    }
    // Y pass
    for x in 0..n {
        let xbase = x * nn;
        for y in 0..n {
            for z in 0..n {
                let mut s = 0.0f32;
                for d in -(r as isize)..=(r as isize) {
                    let yy = (y as isize + d).clamp(0, (n - 1) as isize) as usize;
                    s += tmp[xbase + yy * n + z];
                }
                data[xbase + y * n + z] = s * inv_k;
            }
        }
    }
    // X pass
    for x in 0..n {
        for y in 0..n {
            let yz = y * n;
            for z in 0..n {
                let mut s = 0.0f32;
                for d in -(r as isize)..=(r as isize) {
                    let xx = (x as isize + d).clamp(0, (n - 1) as isize) as usize;
                    s += data[xx * nn + yz + z];
                }
                tmp[x * nn + yz + z] = s * inv_k;
            }
        }
    }
    data.copy_from_slice(&tmp);
}

/// Convert voxel-unit displacement field on an N^3 RAS grid to mm with smooth 3-voxel edge taper.
pub fn finalize_warp_field(
    ux: &[f32],
    uy: &[f32],
    uz: &[f32],
    n: usize,
    center: [f64; 3],
    sp: f64,
    clamp_mm: f32,
) -> WarpField {
    let nv = n * n * n;
    let nn = n * n;
    let sp_f = sp as f32;
    let mut dx = vec![0.0f32; nv];
    let mut dy = vec![0.0f32; nv];
    let mut dz = vec![0.0f32; nv];

    for ix in 0..n {
        let tx = (ix.min(n - 1 - ix) as f32 / 3.0).min(1.0);
        for iy in 0..n {
            let ty = (iy.min(n - 1 - iy) as f32 / 3.0).min(1.0);
            let base = ix * nn + iy * n;
            for iz in 0..n {
                let tz = (iz.min(n - 1 - iz) as f32 / 3.0).min(1.0);
                let taper = tx * ty * tz;
                let idx = base + iz;
                dx[idx] = (ux[idx] * sp_f).clamp(-clamp_mm, clamp_mm) * taper;
                dy[idx] = (uy[idx] * sp_f).clamp(-clamp_mm, clamp_mm) * taper;
                dz[idx] = (uz[idx] * sp_f).clamp(-clamp_mm, clamp_mm) * taper;
            }
        }
    }
    WarpField {
        dx,
        dy,
        dz,
        n,
        center,
        spacing: sp,
    }
}

/// Sample a fixed grid of world coordinates and quantized intensity bins for NMI.
pub struct FixedSampleGrid {
    pub pts: Vec<f32>,
    pub bins: Vec<u8>,
}

pub fn sample_fixed_grid(vol: &Volume, step_mm: f64, roi: Roi3D, n_bins: usize) -> FixedSampleGrid {
    let mut pts = Vec::new();
    let mut bins = Vec::new();
    let p2 = vol.p2.max(vol.min + (vol.max - vol.min) * 0.05);
    let inv_range = 1.0f32 / (vol.p98 - p2).max(1e-5);
    let n_bins_m2 = (n_bins - 2) as f32;

    let mut x = roi.xmin;
    while x <= roi.xmax + 1e-6 {
        let mut y = roi.ymin;
        while y <= roi.ymax + 1e-6 {
            let mut z = roi.zmin;
            while z <= roi.zmax + 1e-6 {
                let v = vol.sample_world(x, y, z);
                let b = if v <= p2 {
                    0u8
                } else {
                    (1 + ((v - p2) * inv_range * n_bins_m2) as usize).min(n_bins - 1) as u8
                };
                pts.push(x as f32);
                pts.push(y as f32);
                pts.push(z as f32);
                bins.push(b);
                z += step_mm;
            }
            y += step_mm;
        }
        x += step_mm;
    }
    FixedSampleGrid { pts, bins }
}

/// Fast Normalized Mutual Information (NMI) with CT piecewise windowing and optional warp field.
pub fn compute_nmi(
    grid: &FixedSampleGrid,
    moving: &Volume,
    fixed_to_moving: &[f64; 16],
    warp: Option<&WarpField>,
    n_bins: usize,
    mask_max_moving: f32,
    is_ct_moving: bool,
) -> f64 {
    // Partial-volume (linear) binning of the moving intensity keeps the cost smooth in the
    // transform parameters, so the coordinate search does not stall on histogram steps.
    let mut hist = vec![0f64; n_bins * n_bins];
    let mut h_f = vec![0f64; n_bins];
    let mut h_m = vec![0f64; n_bins];
    let m = fixed_to_moving;
    let p2 = moving.p2;
    let inv_range = 1.0f32 / (moving.p98 - p2).max(1e-5);
    let n_bins_f = n_bins as f32;
    let top = (n_bins - 1) as f32;
    let mut count = 0u32;
    let n_pts = grid.bins.len();

    for i in 0..n_pts {
        let mut fx = grid.pts[i * 3] as f64;
        let mut fy = grid.pts[i * 3 + 1] as f64;
        let mut fz = grid.pts[i * 3 + 2] as f64;
        if let Some(wf) = warp {
            let d = wf.sample_world(fx, fy, fz);
            fx += d[0];
            fy += d[1];
            fz += d[2];
        }
        let mx = m[0] * fx + m[1] * fy + m[2] * fz + m[3];
        let my = m[4] * fx + m[5] * fy + m[6] * fz + m[7];
        let mz = m[8] * fx + m[9] * fy + m[10] * fz + m[11];
        let mv = moving.sample_world(mx, my, mz);
        if mv > mask_max_moving {
            continue;
        }
        // Continuous bin coordinate (same piecewise CT window / percentile window as before).
        let mbf: f32 = if is_ct_moving {
            if mv < -150.0 {
                0.0
            } else if mv <= 120.0 {
                (0.5 + ((mv + 150.0) / 270.0) * (n_bins_f * 0.60)).min(top)
            } else {
                (n_bins_f * 0.65 - 0.5 + ((mv - 120.0).min(1600.0) / 1480.0) * (n_bins_f * 0.34)).min(top)
            }
        } else if mv <= p2 {
            0.0
        } else {
            (0.5 + (mv - p2) * inv_range * (n_bins_f - 2.0)).min(top)
        };
        let b0 = mbf.floor() as usize;
        let w1 = (mbf - b0 as f32) as f64;
        let b1 = (b0 + 1).min(n_bins - 1);
        let fb = grid.bins[i] as usize;
        hist[fb * n_bins + b0] += 1.0 - w1;
        hist[fb * n_bins + b1] += w1;
        h_m[b0] += 1.0 - w1;
        h_m[b1] += w1;
        h_f[fb] += 1.0;
        count += 1;
    }

    let min_cnt = 80u32.max((n_pts as f64 * 0.45) as u32);
    if count < min_cnt {
        return 0.0;
    }

    let inv_cnt = 1.0 / count as f64;
    let mut ent_f = 0.0;
    let mut ent_m = 0.0;
    let mut ent_fm = 0.0;
    for i in 0..n_bins {
        if h_f[i] > 0.0 {
            let p = h_f[i] * inv_cnt;
            ent_f -= p * p.ln();
        }
        if h_m[i] > 0.0 {
            let p = h_m[i] * inv_cnt;
            ent_m -= p * p.ln();
        }
    }
    for &c in &hist {
        if c > 0.0 {
            let p = c * inv_cnt;
            ent_fm -= p * p.ln();
        }
    }
    if ent_fm > 1e-8 {
        (ent_f + ent_m) / ent_fm
    } else {
        0.0
    }
}
