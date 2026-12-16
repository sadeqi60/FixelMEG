//! NIfTI-1 (.nii / .nii.gz) and FreeSurfer MGH/MGZ volume reader.

use flate2::read::GzDecoder;
use std::io::Read;

#[derive(Clone, Debug)]
pub struct Volume {
    pub dims: [usize; 3],
    pub pixdim: [f64; 3],
    /// voxel (i,j,k) -> RAS mm (scanner/world)
    pub affine: [[f64; 4]; 4],
    /// x fastest: data[i + nx*(j + ny*k)]
    pub data: Vec<f32>,
}

fn maybe_gunzip(buf: &[u8]) -> Result<Vec<u8>, String> {
    if buf.len() > 2 && buf[0] == 0x1f && buf[1] == 0x8b {
        let mut d = GzDecoder::new(buf);
        let mut out = Vec::with_capacity(buf.len() * 3);
        d.read_to_end(&mut out).map_err(|e| format!("gzip: {}", e))?;
        Ok(out)
    } else {
        Ok(buf.to_vec())
    }
}

pub fn read_volume(buf: &[u8]) -> Result<Volume, String> {
    let raw = maybe_gunzip(buf)?;
    if raw.len() >= 348 {
        let le = i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
        let be = i32::from_be_bytes([raw[0], raw[1], raw[2], raw[3]]);
        if le == 348 || be == 348 {
            return read_nifti1(&raw, le == 348, false).map(|v| v.0);
        }
        if le == 540 || be == 540 {
            return Err("NIfTI-2 files are not supported yet; please convert to NIfTI-1".into());
        }
    }
    // MGH: version 1 big-endian int
    if raw.len() > 284 && i32::from_be_bytes([raw[0], raw[1], raw[2], raw[3]]) == 1 {
        return read_mgh(&raw);
    }
    Err("unrecognized volume format (expected NIfTI-1 .nii/.nii.gz or FreeSurfer .mgz)".into())
}

/// 4D NIfTI-1 (fMRI): the volume holds all frames (frame-major: data[v + n_vox * t]);
/// returns (volume, n_frames, TR in seconds).
pub fn read_nifti_4d(buf: &[u8]) -> Result<(Volume, usize, f64), String> {
    let raw = maybe_gunzip(buf)?;
    if raw.len() >= 348 {
        let le = i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
        let be = i32::from_be_bytes([raw[0], raw[1], raw[2], raw[3]]);
        if le == 348 || be == 348 {
            return read_nifti1(&raw, le == 348, true);
        }
    }
    Err("expected a 4D NIfTI-1 file (.nii / .nii.gz)".into())
}

fn read_nifti1(b: &[u8], le: bool, frames: bool) -> Result<(Volume, usize, f64), String> {
    let i16_ = |p: usize| if le { i16::from_le_bytes([b[p], b[p + 1]]) } else { i16::from_be_bytes([b[p], b[p + 1]]) };
    let f32_ = |p: usize| {
        let a = [b[p], b[p + 1], b[p + 2], b[p + 3]];
        if le { f32::from_le_bytes(a) } else { f32::from_be_bytes(a) }
    };
    let ndim = i16_(40) as usize;
    let nx = i16_(42).max(1) as usize;
    let ny = if ndim >= 2 { i16_(44).max(1) as usize } else { 1 };
    let nz = if ndim >= 3 { i16_(46).max(1) as usize } else { 1 };
    let datatype = i16_(70);
    let pixdim = [f32_(76) as f64, f32_(80) as f64, f32_(84) as f64, f32_(88) as f64];
    let vox_offset = (f32_(108) as usize).max(348);
    let mut slope = f32_(112) as f64;
    let inter = f32_(116) as f64;
    if slope == 0.0 || !slope.is_finite() {
        slope = 1.0;
    }
    let nt = if frames && ndim >= 4 { i16_(48).max(1) as usize } else { 1 };
    let tr = {
        let v = f32_(92) as f64;
        match b[123] & 0x38 {
            16 => v / 1e3,
            24 => v / 1e6,
            _ => v,
        }
    };
    let qform_code = i16_(252);
    let sform_code = i16_(254);
    let n = nx * ny * nz * nt;
    let mut affine = [[0.0f64; 4]; 4];
    affine[3][3] = 1.0;
    if sform_code > 0 && sform_code >= qform_code {
        for r in 0..3 {
            for c in 0..4 {
                affine[r][c] = f32_(280 + 16 * r + 4 * c) as f64;
            }
        }
    } else if qform_code > 0 {
        let qb = f32_(256) as f64;
        let qc = f32_(260) as f64;
        let qd = f32_(264) as f64;
        let qx = f32_(268) as f64;
        let qy = f32_(272) as f64;
        let qz = f32_(276) as f64;
        let mut a = 1.0 - (qb * qb + qc * qc + qd * qd);
        let (b_, c_, d_) = if a < 1e-7 {
            let s = 1.0 / (qb * qb + qc * qc + qd * qd).sqrt();
            a = 0.0;
            (qb * s, qc * s, qd * s)
        } else {
            a = a.sqrt();
            (qb, qc, qd)
        };
        let qfac = if pixdim[0] < 0.0 { -1.0 } else { 1.0 };
        let (dx, dy, dz) = (pixdim[1].abs().max(1e-6), pixdim[2].abs().max(1e-6), pixdim[3].abs().max(1e-6) * qfac);
        let r = [
            [a * a + b_ * b_ - c_ * c_ - d_ * d_, 2.0 * (b_ * c_ - a * d_), 2.0 * (b_ * d_ + a * c_)],
            [2.0 * (b_ * c_ + a * d_), a * a + c_ * c_ - b_ * b_ - d_ * d_, 2.0 * (c_ * d_ - a * b_)],
            [2.0 * (b_ * d_ - a * c_), 2.0 * (c_ * d_ + a * b_), a * a + d_ * d_ - c_ * c_ - b_ * b_],
        ];
        for i in 0..3 {
            affine[i][0] = r[i][0] * dx;
            affine[i][1] = r[i][1] * dy;
            affine[i][2] = r[i][2] * dz;
        }
        affine[0][3] = qx;
        affine[1][3] = qy;
        affine[2][3] = qz;
    } else {
        affine[0][0] = pixdim[1];
        affine[1][1] = pixdim[2];
        affine[2][2] = pixdim[3];
    }
    let bpv = match datatype {
        2 | 256 => 1,
        4 | 512 => 2,
        8 | 16 | 768 => 4,
        64 | 1024 | 1280 => 8,
        128 => 3,
        _ => return Err(format!("unsupported NIfTI datatype {}", datatype)),
    };
    if b.len() < vox_offset + n * bpv {
        return Err("NIfTI file truncated".into());
    }
    let d = &b[vox_offset..];
    let mut data = vec![0f32; n];
    for i in 0..n {
        let p = i * bpv;
        let v: f64 = match datatype {
            2 => d[p] as f64,
            256 => d[p] as i8 as f64,
            4 => i16_(vox_offset + p) as f64,
            512 => {
                let a = [d[p], d[p + 1]];
                (if le { u16::from_le_bytes(a) } else { u16::from_be_bytes(a) }) as f64
            }
            8 => {
                let a = [d[p], d[p + 1], d[p + 2], d[p + 3]];
                (if le { i32::from_le_bytes(a) } else { i32::from_be_bytes(a) }) as f64
            }
            768 => {
                let a = [d[p], d[p + 1], d[p + 2], d[p + 3]];
                (if le { u32::from_le_bytes(a) } else { u32::from_be_bytes(a) }) as f64
            }
            16 => f32_(vox_offset + p) as f64,
            64 => {
                let mut a = [0u8; 8];
                a.copy_from_slice(&d[p..p + 8]);
                if le { f64::from_le_bytes(a) } else { f64::from_be_bytes(a) }
            }
            1024 | 1280 => {
                let mut a = [0u8; 8];
                a.copy_from_slice(&d[p..p + 8]);
                (if le { i64::from_le_bytes(a) } else { i64::from_be_bytes(a) }) as f64
            }
            128 => d[p] as f64 * 0.299 + d[p + 1] as f64 * 0.587 + d[p + 2] as f64 * 0.114,
            _ => 0.0,
        };
        data[i] = (v * slope + inter) as f32;
    }
    Ok((Volume { dims: [nx, ny, nz], pixdim: [pixdim[1].abs(), pixdim[2].abs(), pixdim[3].abs()], affine, data }, nt, tr))
}

fn read_mgh(b: &[u8]) -> Result<Volume, String> {
    let i32_ = |p: usize| i32::from_be_bytes([b[p], b[p + 1], b[p + 2], b[p + 3]]);
    let f32_ = |p: usize| f32::from_be_bytes([b[p], b[p + 1], b[p + 2], b[p + 3]]);
    let nx = i32_(4) as usize;
    let ny = i32_(8) as usize;
    let nz = i32_(12) as usize;
    let ty = i32_(20);
    let good = i16::from_be_bytes([b[28], b[29]]);
    let mut delta = [1.0f64; 3];
    let mut mdc = [[-1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]; // columns x_ras,y_ras,z_ras
    let mut c_ras = [0.0f64; 3];
    if good > 0 {
        for i in 0..3 {
            delta[i] = f32_(30 + 4 * i) as f64;
        }
        for c in 0..3 {
            for r in 0..3 {
                mdc[c][r] = f32_(42 + 4 * (3 * c + r)) as f64;
            }
        }
        for i in 0..3 {
            c_ras[i] = f32_(78 + 4 * i) as f64;
        }
    }
    let mut affine = [[0.0f64; 4]; 4];
    for r in 0..3 {
        for c in 0..3 {
            affine[r][c] = mdc[c][r] * delta[c];
        }
    }
    let center = [nx as f64 / 2.0, ny as f64 / 2.0, nz as f64 / 2.0];
    for r in 0..3 {
        let mut s = 0.0;
        for c in 0..3 {
            s += affine[r][c] * center[c];
        }
        affine[r][3] = c_ras[r] - s;
    }
    affine[3][3] = 1.0;
    let n = nx * ny * nz;
    let d = &b[284..];
    let bpv = match ty {
        0 => 1,
        1 | 3 => 4,
        4 => 2,
        _ => return Err(format!("unsupported MGH type {}", ty)),
    };
    if d.len() < n * bpv {
        return Err("MGH file truncated".into());
    }
    let mut data = vec![0f32; n];
    for i in 0..n {
        let p = i * bpv;
        data[i] = match ty {
            0 => d[p] as f32,
            1 => i32::from_be_bytes([d[p], d[p + 1], d[p + 2], d[p + 3]]) as f32,
            3 => f32::from_be_bytes([d[p], d[p + 1], d[p + 2], d[p + 3]]),
            4 => i16::from_be_bytes([d[p], d[p + 1]]) as f32,
            _ => 0.0,
        };
    }
    Ok(Volume { dims: [nx, ny, nz], pixdim: delta, affine, data })
}

/// Write a uint8 NIfTI-1 (uncompressed) with the given affine (used for label export).
pub fn write_nifti_u8(dims: [usize; 3], affine: &[[f64; 4]; 4], data: &[u8]) -> Vec<u8> {
    let mut h = vec![0u8; 352];
    h[0..4].copy_from_slice(&348i32.to_le_bytes());
    let dim: [i16; 8] = [3, dims[0] as i16, dims[1] as i16, dims[2] as i16, 1, 1, 1, 1];
    for (i, d) in dim.iter().enumerate() {
        h[40 + 2 * i..42 + 2 * i].copy_from_slice(&d.to_le_bytes());
    }
    h[70..72].copy_from_slice(&2i16.to_le_bytes());
    h[72..74].copy_from_slice(&8i16.to_le_bytes());
    let px = [1.0f32, norm3(affine, 0) as f32, norm3(affine, 1) as f32, norm3(affine, 2) as f32];
    for (i, p) in px.iter().enumerate() {
        h[76 + 4 * i..80 + 4 * i].copy_from_slice(&p.to_le_bytes());
    }
    h[108..112].copy_from_slice(&352f32.to_le_bytes());
    h[112..116].copy_from_slice(&1f32.to_le_bytes());
    h[254..256].copy_from_slice(&2i16.to_le_bytes()); // sform aligned
    for r in 0..3 {
        for c in 0..4 {
            let p = 280 + 16 * r + 4 * c;
            h[p..p + 4].copy_from_slice(&(affine[r][c] as f32).to_le_bytes());
        }
    }
    h[344..348].copy_from_slice(b"n+1\0");
    let mut out = h;
    out.extend_from_slice(data);
    out
}

fn norm3(a: &[[f64; 4]; 4], c: usize) -> f64 {
    (a[0][c] * a[0][c] + a[1][c] * a[1][c] + a[2][c] * a[2][c]).sqrt()
}
