//! The grayordinate space of Meta's UBM fMRI encoder: HCP's CIFTI 91k
//! layout (59,412 fs_LR 32k cortical vertices, then 31,870 subcortical
//! voxels) cut into 407 patches, exactly as `neuraltrain`'s `FsLRPatches`
//! (grid "glasser", subcortex on):
//!
//! * 360 cortical patches, one per HCP-MMP1.0 area (Glasser et al., 2016),
//!   left hemisphere first, each area's grayordinates sorted by their
//!   distance to the area centroid on the fs_LR 32k mid-thickness surface;
//! * 47 subcortical patches: each of the 19 subcortical structures cut into
//!   the fewest parts of at most 839 voxels (the widest area) by recursive
//!   halving along the longest extent.
//!
//! Short patches are padded with the index 91,282, which reads zero.
//! Patch centroids (mid-thickness or voxel positions, MNI metres) feed the
//! Fourier position embedding.
//!
//! Nothing here is bundled: the browser fetches the public source files
//! (HCP Pipelines' 91282_Greyordinates template, hcp-utils' mmp_1.0.npz and
//! TemplateFlow's fs_LR 32k mid-thickness surfaces and medial-wall labels)
//! and this module parses them (CIFTI-2 / NIfTI-2, GIFTI, NumPy .npz).

use std::io::Read;

pub const N_GRAY: usize = 91282;
pub const N_CORTEX: usize = 59412;
pub const N_LEFT: usize = 29696;
pub const N_AREAS: usize = 360;

// ------------------------------------------------------------- tiny XML helpers

fn attr<'a>(tag: &'a str, name: &str) -> Option<&'a str> {
    let key = format!(" {name}=\"");
    let i = tag.find(&key)? + key.len();
    let j = tag[i..].find('"')? + i;
    Some(&tag[i..j])
}

/// Text between `<name ...>` and `</name>` inside `s`, with the opening tag.
fn element<'a>(s: &'a str, name: &str) -> Option<(&'a str, &'a str)> {
    let open = format!("<{name}");
    let mut from = 0;
    let i = loop {
        let i = s[from..].find(&open)? + from;
        match s.as_bytes().get(i + open.len()) {
            Some(b'>') | Some(b' ') | Some(b'/') | Some(b'\n') | Some(b'\r') | Some(b'\t') => break i,
            _ => from = i + 1,
        }
    };
    let gt = s[i..].find('>')? + i;
    let tag = &s[i..=gt];
    if tag.ends_with("/>") {
        return Some((tag, ""));
    }
    let close = format!("</{name}>");
    let j = s[gt..].find(&close)? + gt;
    Some((tag, &s[gt + 1..j]))
}

fn numbers<T: std::str::FromStr>(s: &str) -> Result<Vec<T>, String> {
    s.split_ascii_whitespace().map(|w| w.parse::<T>().map_err(|_| format!("bad number {w}"))).collect()
}

// ----------------------------------------------------------------- CIFTI-2

#[derive(Clone, Debug)]
pub struct BrainModel {
    pub structure: String,
    pub offset: usize,
    pub count: usize,
    pub surface: bool,
    pub n_vertices: usize,
    /// surface vertex of each row (surface models)
    pub vertices: Vec<u32>,
    /// voxel of each row (volume models)
    pub ijk: Vec<[i32; 3]>,
}

pub struct Cifti {
    pub models: Vec<BrainModel>,
    /// voxel ijk -> MNI mm
    pub vol_affine: [[f64; 4]; 4],
    pub vol_dims: [usize; 3],
    /// rows of the matrix (time points of a dtseries, 1 for a dscalar)
    pub n_rows: usize,
    /// columns (grayordinates)
    pub n_cols: usize,
    /// sampling step of a series (s), 0 when the rows are not a series
    pub step: f64,
    /// row-major matrix (n_rows x n_cols), when read with data
    pub data: Vec<f32>,
}

fn gunzip_if(buf: &[u8]) -> Result<std::borrow::Cow<'_, [u8]>, String> {
    if buf.len() > 2 && buf[0] == 0x1f && buf[1] == 0x8b {
        let mut out = vec![];
        flate2::read::GzDecoder::new(buf).read_to_end(&mut out).map_err(|e| format!("gzip: {e}"))?;
        Ok(std::borrow::Cow::Owned(out))
    } else {
        Ok(std::borrow::Cow::Borrowed(buf))
    }
}

/// Read a CIFTI-2 file (NIfTI-2 header + CIFTI XML extension); the matrix is
/// read only with `with_data`.
pub fn read_cifti(buf: &[u8], with_data: bool) -> Result<Cifti, String> {
    let buf = gunzip_if(buf)?;
    let b: &[u8] = &buf;
    if b.len() < 548 || i32::from_le_bytes(b[0..4].try_into().unwrap()) != 540 || &b[4..7] != b"n+2" {
        return Err("not a CIFTI-2 file (little-endian NIfTI-2 header expected)".into());
    }
    let i64at = |o: usize| i64::from_le_bytes(b[o..o + 8].try_into().unwrap());
    let f64at = |o: usize| f64::from_le_bytes(b[o..o + 8].try_into().unwrap());
    let datatype = i16::from_le_bytes([b[12], b[13]]);
    let dim: Vec<i64> = (0..8).map(|k| i64at(16 + 8 * k)).collect();
    let vox_offset = i64at(168) as usize;
    let (slope, inter) = (f64at(176), f64at(184));
    // extensions
    let mut xml = None;
    if b[540] != 0 {
        let mut p = 544;
        while p + 8 <= vox_offset.min(b.len()) {
            let esize = i32::from_le_bytes(b[p..p + 4].try_into().unwrap()) as usize;
            let ecode = i32::from_le_bytes(b[p + 4..p + 8].try_into().unwrap());
            if esize < 8 || p + esize > b.len() {
                break;
            }
            if ecode == 32 {
                xml = Some(String::from_utf8_lossy(&b[p + 8..p + esize]).trim_end_matches('\0').to_string());
            }
            p += esize;
        }
    }
    let xml = xml.ok_or("CIFTI: no CIFTI XML extension")?;
    let mut models = vec![];
    let mut vol_affine = [[0.0; 4]; 4];
    let mut vol_dims = [0usize; 3];
    let mut step = 0.0;
    // matrix index maps
    let mut rest = xml.as_str();
    while let Some(i) = rest.find("<MatrixIndicesMap") {
        let gt = rest[i..].find('>').map(|j| i + j).unwrap_or(rest.len() - 1);
        let end = if rest[..=gt].ends_with("/>") { gt + 1 } else { rest[i..].find("</MatrixIndicesMap>").map(|j| i + j).unwrap_or(rest.len()) };
        let block = &rest[i..end];
        let tag = &rest[i..=gt];
        match attr(tag, "IndicesMapToDataType") {
            Some("CIFTI_INDEX_TYPE_SERIES") => {
                step = attr(tag, "SeriesStep").and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0);
                let ex = attr(tag, "SeriesExponent").and_then(|v| v.parse::<i32>().ok()).unwrap_or(0);
                step *= 10f64.powi(ex);
            }
            Some("CIFTI_INDEX_TYPE_BRAIN_MODELS") => {
                if let Some((vt, vbody)) = element(block, "Volume") {
                    let d: Vec<usize> = attr(vt, "VolumeDimensions").unwrap_or("0,0,0").split(',').map(|x| x.trim().parse().unwrap_or(0)).collect();
                    if d.len() == 3 {
                        vol_dims = [d[0], d[1], d[2]];
                    }
                    if let Some((mt, mbody)) = element(vbody, "TransformationMatrixVoxelIndicesIJKtoXYZ") {
                        let ex = attr(mt, "MeterExponent").and_then(|v| v.parse::<i32>().ok()).unwrap_or(-3);
                        let s = 10f64.powi(ex + 3);
                        let m: Vec<f64> = numbers(mbody)?;
                        if m.len() == 16 {
                            for r in 0..4 {
                                for c in 0..4 {
                                    vol_affine[r][c] = m[r * 4 + c] * if r < 3 { s } else { 1.0 };
                                }
                            }
                        }
                    }
                }
                let mut q = block;
                while let Some(k) = q.find("<BrainModel ") {
                    let e = q[k..].find("</BrainModel>").map(|j| k + j + 13).unwrap_or(q.len());
                    let bm = &q[k..e];
                    let tag = &bm[..bm.find('>').unwrap_or(bm.len())];
                    let num = |n: &str| attr(tag, n).and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
                    let surface = attr(tag, "ModelType") == Some("CIFTI_MODEL_TYPE_SURFACE");
                    let mut m = BrainModel {
                        structure: attr(tag, "BrainStructure").unwrap_or("").to_string(),
                        offset: num("IndexOffset"),
                        count: num("IndexCount"),
                        surface,
                        n_vertices: num("SurfaceNumberOfVertices"),
                        vertices: vec![],
                        ijk: vec![],
                    };
                    if surface {
                        if let Some((_, body)) = element(bm, "VertexIndices") {
                            m.vertices = numbers(body)?;
                        }
                    } else if let Some((_, body)) = element(bm, "VoxelIndicesIJK") {
                        let v: Vec<i32> = numbers(body)?;
                        m.ijk = v.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
                    }
                    if (surface && m.vertices.len() != m.count) || (!surface && m.ijk.len() != m.count) {
                        return Err(format!("CIFTI: brain model {} lists {} of {} rows", m.structure, if surface { m.vertices.len() } else { m.ijk.len() }, m.count));
                    }
                    models.push(m);
                    q = &q[e..];
                }
            }
            _ => {}
        }
        rest = &rest[end..];
    }
    if models.is_empty() {
        return Err("CIFTI: no brain models (a dense file is needed: .dtseries.nii or .dscalar.nii)".into());
    }
    let (n_rows, n_cols) = (dim[5].max(1) as usize, dim[6].max(1) as usize);
    let mut data = vec![];
    if with_data {
        let n = n_rows * n_cols;
        let (bpe, rd): (usize, fn(&[u8]) -> f32) = match datatype {
            16 => (4, |c| f32::from_le_bytes(c.try_into().unwrap())),
            64 => (8, |c| f64::from_le_bytes(c.try_into().unwrap()) as f32),
            4 => (2, |c| i16::from_le_bytes(c.try_into().unwrap()) as f32),
            8 => (4, |c| i32::from_le_bytes(c.try_into().unwrap()) as f32),
            2 => (1, |c| c[0] as f32),
            t => return Err(format!("CIFTI: unsupported data type {t}")),
        };
        if vox_offset + n * bpe > b.len() {
            return Err("CIFTI: file shorter than its matrix".into());
        }
        let (sl, it) = if slope != 0.0 && slope.is_finite() { (slope as f32, inter as f32) } else { (1.0, 0.0) };
        // NIfTI order: dim[5] (rows) varies fastest
        data = vec![0f32; n];
        for (k, c) in b[vox_offset..vox_offset + n * bpe].chunks_exact(bpe).enumerate() {
            let (col, row) = (k / n_rows, k % n_rows);
            data[row * n_cols + col] = rd(c) * sl + it;
        }
    }
    Ok(Cifti { models, vol_affine, vol_dims, n_rows, n_cols, step, data })
}

// ------------------------------------------------------------------- GIFTI

pub struct GiftiArray {
    pub intent: String,
    pub dims: Vec<usize>,
    pub f: Vec<f64>,
}

fn base64(s: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    let (mut acc, mut bits) = (0u32, 0u32);
    for c in s.bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => break,
            b' ' | b'\n' | b'\r' | b'\t' => continue,
            _ => return Err("GIFTI: bad base64".into()),
        } as u32;
        acc = (acc << 6) | v;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    Ok(out)
}

/// Data arrays of a GIFTI file (ASCII, Base64Binary or GZipBase64Binary).
pub fn read_gifti(buf: &[u8]) -> Result<Vec<GiftiArray>, String> {
    let buf = gunzip_if(buf)?;
    let s = std::str::from_utf8(&buf).map_err(|_| "GIFTI: not UTF-8 XML")?;
    let mut out = vec![];
    let mut rest = s;
    while let Some(i) = rest.find("<DataArray") {
        let end = rest[i..].find("</DataArray>").map(|j| i + j).ok_or("GIFTI: unterminated DataArray")?;
        let block = &rest[i..end];
        let tag = &block[..block.find('>').unwrap_or(block.len())];
        let tag = tag.replace(['\n', '\r', '\t'], " ");
        let nd = attr(&tag, "Dimensionality").and_then(|v| v.parse::<usize>().ok()).unwrap_or(1);
        let dims: Vec<usize> = (0..nd).map(|k| attr(&tag, &format!("Dim{k}")).and_then(|v| v.parse().ok()).unwrap_or(0)).collect();
        let n: usize = dims.iter().product();
        let dt = attr(&tag, "DataType").unwrap_or("NIFTI_TYPE_FLOAT32").to_string();
        let enc = attr(&tag, "Encoding").unwrap_or("ASCII").to_string();
        let big = attr(&tag, "Endian") == Some("BigEndian");
        if attr(&tag, "ArrayIndexingOrder") == Some("ColumnMajorOrder") && nd > 1 {
            return Err("GIFTI: column-major arrays are not supported".into());
        }
        let (_, body) = element(block, "Data").ok_or("GIFTI: DataArray without Data")?;
        let f: Vec<f64> = if enc == "ASCII" {
            numbers(body)?
        } else {
            let raw = base64(body.trim())?;
            let raw = if enc == "GZipBase64Binary" {
                let mut o = vec![];
                flate2::read::ZlibDecoder::new(&raw[..]).read_to_end(&mut o).map_err(|e| format!("GIFTI: zlib: {e}"))?;
                o
            } else {
                raw
            };
            let bpe = match dt.as_str() {
                "NIFTI_TYPE_UINT8" => 1,
                "NIFTI_TYPE_FLOAT64" => 8,
                _ => 4,
            };
            if raw.len() < n * bpe {
                return Err("GIFTI: data shorter than its dimensions".into());
            }
            raw[..n * bpe]
                .chunks_exact(bpe)
                .map(|c| {
                    let mut a = [0u8; 8];
                    a[..bpe].copy_from_slice(c);
                    if big {
                        a[..bpe].reverse();
                    }
                    match dt.as_str() {
                        "NIFTI_TYPE_UINT8" => a[0] as f64,
                        "NIFTI_TYPE_INT32" => i32::from_le_bytes(a[..4].try_into().unwrap()) as f64,
                        "NIFTI_TYPE_FLOAT64" => f64::from_le_bytes(a),
                        _ => f32::from_le_bytes(a[..4].try_into().unwrap()) as f64,
                    }
                })
                .collect()
        };
        if f.len() != n {
            return Err(format!("GIFTI: {} values for {} elements", f.len(), n));
        }
        out.push(GiftiArray { intent: attr(&tag, "Intent").unwrap_or("").to_string(), dims, f });
        rest = &rest[end..];
    }
    Ok(out)
}

// --------------------------------------------------------------------- npy

pub enum Npy {
    I64(Vec<i64>),
    F64(Vec<f64>),
    Str(Vec<String>),
}

pub fn read_npy(b: &[u8]) -> Result<(Npy, Vec<usize>), String> {
    if b.len() < 10 || &b[..6] != b"\x93NUMPY" {
        return Err("npy: bad magic".into());
    }
    let (hl, hs) = if b[6] == 1 { (u16::from_le_bytes([b[8], b[9]]) as usize, 10) } else { (u32::from_le_bytes(b[8..12].try_into().unwrap()) as usize, 12) };
    let h = String::from_utf8_lossy(&b[hs..hs + hl]).to_string();
    let data = &b[hs + hl..];
    let descr = h.split("'descr':").nth(1).and_then(|s| s.split('\'').nth(1)).ok_or("npy: no descr")?.to_string();
    if h.contains("'fortran_order': True") {
        return Err("npy: Fortran order not supported".into());
    }
    let sh = h.split("'shape':").nth(1).and_then(|s| s.split('(').nth(1)).and_then(|s| s.split(')').next()).ok_or("npy: no shape")?;
    let shape: Vec<usize> = sh.split(',').filter_map(|x| x.trim().parse().ok()).collect();
    let n: usize = shape.iter().product();
    let arr = match descr.as_str() {
        "<i8" => Npy::I64(data[..n * 8].chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect()),
        "<i4" => Npy::I64(data[..n * 4].chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap()) as i64).collect()),
        "<f8" => Npy::F64(data[..n * 8].chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect()),
        d if d.starts_with("<U") => {
            let w: usize = d[2..].parse().map_err(|_| "npy: bad string width")?;
            Npy::Str(
                data[..n * w * 4]
                    .chunks_exact(w * 4)
                    .map(|c| c.chunks_exact(4).map(|u| u32::from_le_bytes(u.try_into().unwrap())).take_while(|&u| u != 0).filter_map(char::from_u32).collect())
                    .collect(),
            )
        }
        d => return Err(format!("npy: unsupported dtype {d}")),
    };
    Ok((arr, shape))
}

// ------------------------------------------------------------------ layout

pub struct Layout {
    /// patch width (839) and count (407: 360 areas + 47 subcortical parts)
    pub width: usize,
    pub n_patches: usize,
    pub n_cortex: usize,
    /// (n_patches x width) grayordinate indices, padded with N_GRAY
    pub idx: Vec<u32>,
    /// patch centroids, MNI metres
    pub centroids: Vec<[f32; 3]>,
    pub names: Vec<String>,
    /// MNI mm of every grayordinate (mid-thickness vertex or voxel centre)
    pub gray_mni: Vec<[f64; 3]>,
    /// patch of every grayordinate
    pub patch_of: Vec<u16>,
    /// fs_LR 32k mid-thickness meshes (vertices mm, triangles) and the
    /// grayordinate of each vertex (-1 on the medial wall), left then right
    pub mesh: [(Vec<[f32; 3]>, Vec<[u32; 3]>, Vec<i32>); 2],
}

/// `neuraltrain.pretrain.device_patching._bisect`: rows of `part` cut along
/// their longest extent until no part exceeds `n`.
fn bisect(part: Vec<usize>, vox: &[[i32; 3]], n: usize) -> Vec<Vec<usize>> {
    if part.len() <= n {
        return vec![part];
    }
    let mut lo = [i32::MAX; 3];
    let mut hi = [i32::MIN; 3];
    for &r in &part {
        for a in 0..3 {
            lo[a] = lo[a].min(vox[r][a]);
            hi[a] = hi[a].max(vox[r][a]);
        }
    }
    let mut axis = 0;
    for a in 1..3 {
        if hi[a] - lo[a] > hi[axis] - lo[axis] {
            axis = a;
        }
    }
    let others: Vec<usize> = (0..3).filter(|&a| a != axis).collect();
    let mut order = part.clone();
    // np.lexsort((o1, o0, axis)): primary key axis, stable
    order.sort_by_key(|&r| (vox[r][axis], vox[r][others[0]], vox[r][others[1]]));
    let n_parts = part.len().div_ceil(n);
    let cut = part.len() * (n_parts / 2) / n_parts;
    let b = order.split_off(cut);
    let mut out = bisect(order, vox, n);
    out.extend(bisect(b, vox, n));
    out
}

fn short_structure(s: &str) -> String {
    let s = s.trim_start_matches("CIFTI_STRUCTURE_");
    let (base, side) = if let Some(b) = s.strip_suffix("_LEFT") { (b, " L") } else if let Some(b) = s.strip_suffix("_RIGHT") { (b, " R") } else { (s, "") };
    let mut t: String = base.replace('_', " ").to_lowercase();
    if let Some(f) = t.get(0..1) {
        t = f.to_uppercase() + &t[1..];
    }
    t + side
}

/// Build the UBM fMRI patch layout from the source files.
pub fn build_layout(template: &[u8], glasser_npz: &[u8], label: [&[u8]; 2], midthickness: [&[u8]; 2]) -> Result<Layout, String> {
    let cif = read_cifti(template, false)?;
    let total: usize = cif.models.iter().map(|m| m.count).sum();
    if total != N_GRAY || cif.models[0].offset != 0 || cif.models[0].count != N_LEFT {
        return Err(format!("the grayordinate template has {total} rows, not the CIFTI 91k layout"));
    }
    // Glasser areas of the cortical grayordinates, and their names
    let map = match read_npy(&super::pt::zip_read(glasser_npz, "map_all.npy")?)?.0 {
        Npy::I64(v) => v,
        _ => return Err("mmp_1.0.npz: map_all is not integer".into()),
    };
    let labels = match read_npy(&super::pt::zip_read(glasser_npz, "labels.npy")?) {
        Ok((Npy::Str(v), _)) => v,
        _ => vec![],
    };
    if map.len() < N_CORTEX {
        return Err("mmp_1.0.npz: map_all is too short".into());
    }
    // cortical positions on the mid-thickness surface (medial wall removed)
    let mut positions: Vec<[f64; 3]> = Vec::with_capacity(N_CORTEX);
    let mut mesh: [(Vec<[f32; 3]>, Vec<[u32; 3]>, Vec<i32>); 2] = Default::default();
    for h in 0..2 {
        let lab = read_gifti(label[h])?;
        let lab = lab.iter().find(|a| a.intent == "NIFTI_INTENT_LABEL").or(lab.first()).ok_or("medial-wall label: no data")?;
        let surf = read_gifti(midthickness[h])?;
        let pts = surf.iter().find(|a| a.intent == "NIFTI_INTENT_POINTSET").ok_or("mid-thickness surface: no points")?;
        let tri = surf.iter().find(|a| a.intent == "NIFTI_INTENT_TRIANGLE").ok_or("mid-thickness surface: no triangles")?;
        let nv = pts.dims[0];
        if lab.f.len() != nv {
            return Err("medial-wall label and surface differ in vertex count".into());
        }
        let mut gi = vec![-1i32; nv];
        for v in 0..nv {
            if lab.f[v] > 0.0 {
                gi[v] = positions.len() as i32;
                // f32 file values, as nibabel reads them, promoted to f64
                positions.push([pts.f[3 * v], pts.f[3 * v + 1], pts.f[3 * v + 2]]);
            }
        }
        mesh[h] = (
            (0..nv).map(|v| [pts.f[3 * v] as f32, pts.f[3 * v + 1] as f32, pts.f[3 * v + 2] as f32]).collect(),
            tri.f.chunks_exact(3).map(|c| [c[0] as u32, c[1] as u32, c[2] as u32]).collect(),
            gi,
        );
    }
    if positions.len() != N_CORTEX {
        return Err(format!("the medial-wall labels keep {} vertices, not {N_CORTEX}", positions.len()));
    }
    let mut groups: Vec<Vec<usize>> = vec![];
    let mut centroids: Vec<[f32; 3]> = vec![];
    let mut names = vec![];
    let mut by_area: Vec<Vec<usize>> = vec![vec![]; N_AREAS + 1];
    for (g, &a) in map[..N_CORTEX].iter().enumerate() {
        if a < 1 || a as usize > N_AREAS {
            return Err(format!("mmp_1.0.npz: grayordinate {g} has no area"));
        }
        by_area[a as usize].push(g);
    }
    let mean = |rows: &[usize], p: &dyn Fn(usize) -> [f64; 3]| -> [f64; 3] {
        let mut s = [0.0; 3];
        for &r in rows {
            let q = p(r);
            for k in 0..3 {
                s[k] += q[k];
            }
        }
        [s[0] / rows.len() as f64, s[1] / rows.len() as f64, s[2] / rows.len() as f64]
    };
    for area in 1..=N_AREAS {
        let rows = &by_area[area];
        if rows.is_empty() {
            return Err(format!("HCP-MMP1.0 area {area} has no grayordinate"));
        }
        let c = mean(rows, &|r| positions[r]);
        let dist: Vec<f64> = rows
            .iter()
            .map(|&r| {
                let o = [positions[r][0] - c[0], positions[r][1] - c[1], positions[r][2] - c[2]];
                (o[0] * o[0] + o[1] * o[1] + o[2] * o[2]).sqrt()
            })
            .collect();
        let mut ord: Vec<usize> = (0..rows.len()).collect();
        ord.sort_by(|&a, &b| dist[a].partial_cmp(&dist[b]).unwrap_or(std::cmp::Ordering::Equal));
        let members: Vec<usize> = ord.iter().map(|&k| rows[k]).collect();
        let cm = mean(&members, &|r| positions[r]);
        centroids.push([(cm[0] / 1000.0) as f32, (cm[1] / 1000.0) as f32, (cm[2] / 1000.0) as f32]);
        names.push(labels.get(area).filter(|s| !s.is_empty()).cloned().unwrap_or(format!("area {area}")));
        groups.push(members);
    }
    let width = groups.iter().map(|g| g.len()).max().unwrap();
    // subcortex
    let a = &cif.vol_affine;
    let to_mm = |v: [i32; 3]| -> [f64; 3] {
        let p = [v[0] as f64, v[1] as f64, v[2] as f64];
        [0, 1, 2].map(|r| a[r][0] * p[0] + a[r][1] * p[1] + a[r][2] * p[2] + a[r][3])
    };
    let mut gray_mni = positions.clone();
    gray_mni.resize(N_GRAY, [0.0; 3]);
    for m in cif.models.iter().filter(|m| m.offset >= N_CORTEX) {
        if m.surface {
            return Err("unexpected surface model after the cortex".into());
        }
        let mm: Vec<[f64; 3]> = m.ijk.iter().map(|&v| to_mm(v)).collect();
        for (k, p) in mm.iter().enumerate() {
            gray_mni[m.offset + k] = *p;
        }
        let parts = bisect((0..m.count).collect(), &m.ijk, width);
        let np = parts.len();
        for (pi, part) in parts.into_iter().enumerate() {
            let c = mean(&part, &|r| mm[r]);
            centroids.push([(c[0] / 1000.0) as f32, (c[1] / 1000.0) as f32, (c[2] / 1000.0) as f32]);
            let nm = short_structure(&m.structure);
            names.push(if np > 1 { format!("{nm} {}/{np}", pi + 1) } else { nm });
            groups.push(part.into_iter().map(|r| m.offset + r).collect());
        }
    }
    let n_patches = groups.len();
    let mut idx = vec![N_GRAY as u32; n_patches * width];
    let mut patch_of = vec![u16::MAX; N_GRAY];
    for (p, g) in groups.iter().enumerate() {
        for (k, &r) in g.iter().enumerate() {
            idx[p * width + k] = r as u32;
            patch_of[r] = p as u16;
        }
    }
    if patch_of.iter().any(|&p| p == u16::MAX) {
        return Err("some grayordinates fall in no patch".into());
    }
    Ok(Layout { width, n_patches, n_cortex: N_AREAS, idx, centroids, names, gray_mni, patch_of, mesh })
}

/// Reorder a CIFTI dense matrix's columns into the standard 91k order of
/// `template` (matching structure and vertex / voxel), as neuralset's
/// `CiftiProjector(standard_order=True)`. Returns (time x 91282).
pub fn to_standard_order(c: &Cifti, template: &Cifti) -> Result<Vec<f32>, String> {
    use std::collections::HashMap;
    let mut col: Vec<i64> = vec![-1; N_GRAY];
    for tm in &template.models {
        let src = c.models.iter().find(|m| m.structure == tm.structure);
        let Some(src) = src else { continue };
        if tm.surface {
            let pos: HashMap<u32, usize> = src.vertices.iter().enumerate().map(|(k, &v)| (v, src.offset + k)).collect();
            for (k, v) in tm.vertices.iter().enumerate() {
                if let Some(&j) = pos.get(v) {
                    col[tm.offset + k] = j as i64;
                }
            }
        } else {
            // voxels by MNI position (the file's volume grid may differ in origin)
            let ta = &template.vol_affine;
            let sa = &c.vol_affine;
            let key = |a: &[[f64; 4]; 4], v: [i32; 3]| -> [i64; 3] {
                let p = [v[0] as f64, v[1] as f64, v[2] as f64];
                [0, 1, 2].map(|r| ((a[r][0] * p[0] + a[r][1] * p[1] + a[r][2] * p[2] + a[r][3]) * 2.0).round() as i64)
            };
            let pos: HashMap<[i64; 3], usize> = src.ijk.iter().enumerate().map(|(k, &v)| (key(sa, v), src.offset + k)).collect();
            for (k, &v) in tm.ijk.iter().enumerate() {
                if let Some(&j) = pos.get(&key(ta, v)) {
                    col[tm.offset + k] = j as i64;
                }
            }
        }
    }
    let found = col.iter().filter(|&&c| c >= 0).count();
    if found < N_GRAY / 2 {
        return Err(format!("only {found} of the {N_GRAY} standard grayordinates are in this file: a CIFTI 91k (fs_LR 32k, 2 mm) dense series is needed"));
    }
    let (t, n) = (c.n_rows, c.n_cols);
    let mut out = vec![0f32; t * N_GRAY];
    for r in 0..t {
        for g in 0..N_GRAY {
            if col[g] >= 0 {
                out[r * N_GRAY + g] = c.data[r * n + col[g] as usize];
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn base64_roundtrip() {
        assert_eq!(base64("aGVsbG8=").unwrap(), b"hello");
        assert_eq!(base64("aGVs\nbG8h").unwrap(), b"hello!");
    }
    #[test]
    fn bisect_halves() {
        let vox: Vec<[i32; 3]> = (0..10).map(|i| [i, 0, 0]).collect();
        let p = bisect((0..10).collect(), &vox, 4);
        assert_eq!(p.iter().map(|x| x.len()).collect::<Vec<_>>(), vec![3, 3, 4]);
    }
}
