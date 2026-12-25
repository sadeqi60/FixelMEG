//! MATLAB MAT-file (Level 5, i.e. `save -v6` / `-v7`, including zlib
//! compressed variables) reader, plus importers that turn common MEG/EEG
//! MATLAB layouts into a FixelFellow recording:
//!
//! * FieldTrip raw data (`ft_preprocessing` output: `trial`, `time`, `label`,
//!   `fsample`, optional `grad` / `elec` / `trialinfo` / `sampleinfo`)
//! * EEGLAB datasets saved as .mat or .set (`EEG.data`, `srate`, `chanlocs`, `event`)
//! * Brainstorm data files (`F`, `Time`, optional `ChannelFlag`)
//! * a plain numeric matrix plus a sampling rate (`data`/`X`/`signal` and `fs`/`sfreq`/`srate`)
//!
//! MAT v7.3 files are HDF5 containers and are rejected with a clear message.

use crate::fif::{self, ChannelInfo, DigPoint, MeasInfo};
use flate2::read::ZlibDecoder;
use std::collections::BTreeMap;
use std::io::Read;

#[derive(Clone, Debug)]
pub enum NumData {
    F64(Vec<f64>),
    F32(Vec<f32>),
}

#[derive(Clone, Debug)]
pub enum MatValue {
    Num { dims: Vec<usize>, data: NumData },
    Char(String),
    Cell { dims: Vec<usize>, items: Vec<MatValue> },
    Struct { dims: Vec<usize>, fields: Vec<String>, items: Vec<BTreeMap<String, MatValue>> },
    Empty,
    Unsupported(&'static str),
}

impl MatValue {
    pub fn numel(&self) -> usize {
        match self {
            MatValue::Num { data: NumData::F64(v), .. } => v.len(),
            MatValue::Num { data: NumData::F32(v), .. } => v.len(),
            MatValue::Cell { items, .. } => items.len(),
            MatValue::Struct { items, .. } => items.len(),
            MatValue::Char(s) => s.len(),
            _ => 0,
        }
    }
    pub fn dims(&self) -> Vec<usize> {
        match self {
            MatValue::Num { dims, .. } | MatValue::Cell { dims, .. } | MatValue::Struct { dims, .. } => dims.clone(),
            MatValue::Char(s) => vec![1, s.chars().count()],
            _ => vec![0, 0],
        }
    }
    pub fn at(&self, i: usize) -> Option<f64> {
        match self {
            MatValue::Num { data: NumData::F64(v), .. } => v.get(i).copied(),
            MatValue::Num { data: NumData::F32(v), .. } => v.get(i).map(|x| *x as f64),
            _ => None,
        }
    }
    pub fn scalar(&self) -> Option<f64> {
        self.at(0)
    }
    pub fn f64s(&self) -> Option<Vec<f64>> {
        match self {
            MatValue::Num { data: NumData::F64(v), .. } => Some(v.clone()),
            MatValue::Num { data: NumData::F32(v), .. } => Some(v.iter().map(|x| *x as f64).collect()),
            _ => None,
        }
    }
    pub fn f32s(&self) -> Option<Vec<f32>> {
        match self {
            MatValue::Num { data: NumData::F64(v), .. } => Some(v.iter().map(|x| *x as f32).collect()),
            MatValue::Num { data: NumData::F32(v), .. } => Some(v.clone()),
            _ => None,
        }
    }
    pub fn str(&self) -> Option<String> {
        match self {
            MatValue::Char(s) => Some(s.trim_end_matches('\0').trim().to_string()),
            MatValue::Cell { items, .. } if items.len() == 1 => items[0].str(),
            _ => None,
        }
    }
    /// A list of strings from a cell array of strings or a char matrix (rows).
    pub fn strings(&self) -> Option<Vec<String>> {
        match self {
            MatValue::Cell { items, .. } => items.iter().map(|v| v.str().or_else(|| v.scalar().map(|x| format!("{x}")))).collect(),
            MatValue::Char(s) => Some(s.split('\n').map(|x| x.trim().to_string()).collect()),
            _ => None,
        }
    }
    pub fn field(&self, name: &str) -> Option<&MatValue> {
        match self {
            MatValue::Struct { items, .. } => items.first()?.get(name),
            _ => None,
        }
    }
    pub fn field_ci(&self, names: &[&str]) -> Option<&MatValue> {
        match self {
            MatValue::Struct { items, .. } => {
                let m = items.first()?;
                names.iter().find_map(|n| m.iter().find(|(k, _)| k.eq_ignore_ascii_case(n)).map(|(_, v)| v))
            }
            _ => None,
        }
    }
    pub fn is_struct(&self) -> bool {
        matches!(self, MatValue::Struct { .. })
    }
    pub fn kind(&self) -> String {
        let d = self.dims().iter().map(|x| x.to_string()).collect::<Vec<_>>().join("x");
        match self {
            MatValue::Num { data: NumData::F64(_), .. } => format!("double {d}"),
            MatValue::Num { data: NumData::F32(_), .. } => format!("numeric {d}"),
            MatValue::Char(_) => "char".into(),
            MatValue::Cell { .. } => format!("cell {d}"),
            MatValue::Struct { fields, .. } => format!("struct {d} {{{}}}", fields.join(", ")),
            MatValue::Empty => "[]".into(),
            MatValue::Unsupported(s) => s.to_string(),
        }
    }
}

// --------------------------------------------------------------- reader
const MI_INT8: u32 = 1;
const MI_UINT8: u32 = 2;
const MI_INT16: u32 = 3;
const MI_UINT16: u32 = 4;
const MI_INT32: u32 = 5;
const MI_UINT32: u32 = 6;
const MI_SINGLE: u32 = 7;
const MI_DOUBLE: u32 = 9;
const MI_INT64: u32 = 12;
const MI_UINT64: u32 = 13;
const MI_MATRIX: u32 = 14;
const MI_COMPRESSED: u32 = 15;
const MI_UTF8: u32 = 16;
const MI_UTF16: u32 = 17;
const MI_UTF32: u32 = 18;

const MX_CELL: u8 = 1;
const MX_STRUCT: u8 = 2;
const MX_OBJECT: u8 = 3;
const MX_CHAR: u8 = 4;
const MX_SPARSE: u8 = 5;

/// Arrays with more elements than this are kept in single precision.
const BIG: usize = 1 << 21;

struct Rd<'a> {
    b: &'a [u8],
    p: usize,
    le: bool,
}

impl<'a> Rd<'a> {
    fn u32(&self, p: usize) -> u32 {
        let a = [self.b[p], self.b[p + 1], self.b[p + 2], self.b[p + 3]];
        if self.le { u32::from_le_bytes(a) } else { u32::from_be_bytes(a) }
    }
    /// Read a data element tag at the cursor: (type, nbytes, data slice). Advances past padding.
    fn element(&mut self) -> Result<(u32, &'a [u8]), String> {
        if self.p + 8 > self.b.len() {
            return Err("truncated MAT file".into());
        }
        let w = self.u32(self.p);
        let (ty, n, start, adv);
        if w >> 16 != 0 {
            // small data element: 2 bytes size, 2 bytes type, data in next 4 bytes
            ty = w & 0xffff;
            n = (w >> 16) as usize;
            start = self.p + 4;
            adv = 8;
        } else {
            ty = w;
            n = self.u32(self.p + 4) as usize;
            start = self.p + 8;
            adv = if ty == MI_COMPRESSED { 8 + n } else { 8 + ((n + 7) & !7) };
        }
        if start + n > self.b.len() {
            return Err("truncated MAT element".into());
        }
        self.p += adv;
        Ok((ty, &self.b[start..start + n]))
    }
}

fn nums(ty: u32, d: &[u8], le: bool) -> Result<NumData, String> {
    macro_rules! conv {
        ($t:ty, $n:expr) => {{
            let cnt = d.len() / $n;
            let mut v = Vec::with_capacity(cnt);
            for i in 0..cnt {
                let mut a = [0u8; $n];
                a.copy_from_slice(&d[i * $n..(i + 1) * $n]);
                v.push(if le { <$t>::from_le_bytes(a) } else { <$t>::from_be_bytes(a) } as f64);
            }
            v
        }};
    }
    let n_el = match ty {
        MI_INT8 | MI_UINT8 | MI_UTF8 => d.len(),
        MI_INT16 | MI_UINT16 | MI_UTF16 => d.len() / 2,
        MI_INT32 | MI_UINT32 | MI_SINGLE | MI_UTF32 => d.len() / 4,
        MI_DOUBLE | MI_INT64 | MI_UINT64 => d.len() / 8,
        _ => return Err(format!("unsupported MAT numeric type {ty}")),
    };
    if n_el > BIG && (ty == MI_SINGLE || ty == MI_DOUBLE || ty == MI_INT16 || ty == MI_INT32) {
        // big signal arrays: convert straight to f32 to halve memory
        let mut v = Vec::with_capacity(n_el);
        match ty {
            MI_SINGLE => {
                for c in d.chunks_exact(4) {
                    let a = [c[0], c[1], c[2], c[3]];
                    v.push(if le { f32::from_le_bytes(a) } else { f32::from_be_bytes(a) });
                }
            }
            MI_DOUBLE => {
                for c in d.chunks_exact(8) {
                    let mut a = [0u8; 8];
                    a.copy_from_slice(c);
                    v.push((if le { f64::from_le_bytes(a) } else { f64::from_be_bytes(a) }) as f32);
                }
            }
            MI_INT16 => {
                for c in d.chunks_exact(2) {
                    v.push((if le { i16::from_le_bytes([c[0], c[1]]) } else { i16::from_be_bytes([c[0], c[1]]) }) as f32);
                }
            }
            _ => {
                for c in d.chunks_exact(4) {
                    let a = [c[0], c[1], c[2], c[3]];
                    v.push((if le { i32::from_le_bytes(a) } else { i32::from_be_bytes(a) }) as f32);
                }
            }
        }
        return Ok(NumData::F32(v));
    }
    Ok(NumData::F64(match ty {
        MI_INT8 => d.iter().map(|&x| x as i8 as f64).collect(),
        MI_UINT8 | MI_UTF8 => d.iter().map(|&x| x as f64).collect(),
        MI_INT16 => conv!(i16, 2),
        MI_UINT16 | MI_UTF16 => conv!(u16, 2),
        MI_INT32 => conv!(i32, 4),
        MI_UINT32 | MI_UTF32 => conv!(u32, 4),
        MI_SINGLE => conv!(f32, 4),
        MI_DOUBLE => conv!(f64, 8),
        MI_INT64 => conv!(i64, 8),
        MI_UINT64 => conv!(u64, 8),
        _ => unreachable!(),
    }))
}

fn chars(ty: u32, d: &[u8], le: bool, dims: &[usize]) -> String {
    let codes: Vec<u32> = match ty {
        MI_UTF8 => return String::from_utf8_lossy(d).into_owned(),
        MI_UINT8 | MI_INT8 => d.iter().map(|&x| x as u32).collect(),
        MI_UINT16 | MI_UTF16 | MI_INT16 => d.chunks_exact(2).map(|c| if le { u16::from_le_bytes([c[0], c[1]]) } else { u16::from_be_bytes([c[0], c[1]]) } as u32).collect(),
        _ => d.chunks_exact(4).map(|c| if le { u32::from_le_bytes([c[0], c[1], c[2], c[3]]) } else { u32::from_be_bytes([c[0], c[1], c[2], c[3]]) }).collect(),
    };
    // char matrices are column-major: rows are separate strings
    let (r, c) = (dims.first().copied().unwrap_or(1).max(1), dims.get(1).copied().unwrap_or(codes.len()));
    if r <= 1 {
        return codes.iter().filter_map(|&u| char::from_u32(u)).collect();
    }
    (0..r)
        .map(|i| (0..c).filter_map(|j| codes.get(i + j * r).and_then(|&u| char::from_u32(u))).collect::<String>().trim_end().to_string())
        .collect::<Vec<_>>()
        .join("\n")
}

fn parse_matrix(d: &[u8], le: bool, depth: usize) -> Result<(String, MatValue), String> {
    if depth > 24 {
        return Err("MAT nesting too deep".into());
    }
    if d.is_empty() {
        return Ok((String::new(), MatValue::Empty));
    }
    let mut r = Rd { b: d, p: 0, le };
    let (_, flags) = r.element()?;
    let f0 = if le { u32::from_le_bytes([flags[0], flags[1], flags[2], flags[3]]) } else { u32::from_be_bytes([flags[0], flags[1], flags[2], flags[3]]) };
    let class = (f0 & 0xff) as u8;
    let complex = (f0 >> 8) & 0x08 != 0;
    let (dty, dd) = r.element()?;
    let dims: Vec<usize> = match nums(dty, dd, le)? {
        NumData::F64(v) => v.iter().map(|x| *x as usize).collect(),
        NumData::F32(v) => v.iter().map(|x| *x as usize).collect(),
    };
    let (_, nm) = r.element()?;
    let name = String::from_utf8_lossy(nm).into_owned();
    let numel: usize = dims.iter().product();
    let v = match class {
        MX_CELL => {
            let mut items = Vec::with_capacity(numel);
            for _ in 0..numel {
                let (ty, sub) = r.element()?;
                if ty != MI_MATRIX {
                    return Err("bad cell element".into());
                }
                items.push(parse_matrix(sub, le, depth + 1)?.1);
            }
            MatValue::Cell { dims, items }
        }
        MX_STRUCT | MX_OBJECT => {
            if class == MX_OBJECT {
                r.element()?; // class name
            }
            let (_, fl) = r.element()?;
            let flen = if le { i32::from_le_bytes([fl[0], fl[1], fl[2], fl[3]]) } else { i32::from_be_bytes([fl[0], fl[1], fl[2], fl[3]]) } as usize;
            let (_, fnames) = r.element()?;
            let fields: Vec<String> = if flen == 0 {
                vec![]
            } else {
                fnames.chunks(flen).map(|c| String::from_utf8_lossy(c).trim_end_matches('\0').to_string()).collect()
            };
            let mut items = Vec::with_capacity(numel);
            for _ in 0..numel {
                let mut m = BTreeMap::new();
                for f in &fields {
                    let (ty, sub) = r.element()?;
                    if ty != MI_MATRIX {
                        return Err("bad struct field".into());
                    }
                    m.insert(f.clone(), parse_matrix(sub, le, depth + 1)?.1);
                }
                items.push(m);
            }
            MatValue::Struct { dims, fields, items }
        }
        MX_CHAR => {
            if numel == 0 {
                MatValue::Char(String::new())
            } else {
                let (ty, cd) = r.element()?;
                MatValue::Char(chars(ty, cd, le, &dims))
            }
        }
        MX_SPARSE => MatValue::Unsupported("sparse matrix"),
        6..=15 => {
            if numel == 0 {
                MatValue::Empty
            } else {
                let (ty, rd) = r.element()?;
                let data = nums(ty, rd, le)?;
                // complex arrays: keep the real part
                let _ = complex;
                MatValue::Num { dims, data }
            }
        }
        _ => MatValue::Unsupported("function handle / opaque object"),
    };
    Ok((name, v))
}

/// Parse a Level-5 MAT file into its top-level variables.
pub fn read_mat(buf: &[u8]) -> Result<Vec<(String, MatValue)>, String> {
    if buf.len() < 128 {
        return Err("file too small to be a MAT file".into());
    }
    let head = String::from_utf8_lossy(&buf[..116]).to_string();
    if head.contains("MATLAB 7.3") || (buf.len() > 520 && &buf[512..520] == b"\x89HDF\r\n\x1a\n") {
        return Err("MAT v7.3 (HDF5) files are not supported. In MATLAB, re-save with: save(filename, '-struct', 'data', '-v7') or save(filename, 'data', '-v7')".into());
    }
    if !head.starts_with("MATLAB") {
        return Err("not a MATLAB Level-5 MAT file (MAT v4 and text files are not supported)".into());
    }
    let le = &buf[126..128] == b"IM";
    let mut r = Rd { b: buf, p: 128, le };
    let mut out = vec![];
    while r.p + 8 <= buf.len() {
        let (ty, d) = r.element()?;
        match ty {
            MI_COMPRESSED => {
                let mut z = ZlibDecoder::new(d);
                let mut raw = Vec::new();
                z.read_to_end(&mut raw).map_err(|e| format!("zlib: {e}"))?;
                let mut rr = Rd { b: &raw, p: 0, le };
                let (ty2, d2) = rr.element()?;
                if ty2 == MI_MATRIX {
                    out.push(parse_matrix(d2, le, 0)?);
                }
            }
            MI_MATRIX => out.push(parse_matrix(d, le, 0)?),
            _ => {}
        }
    }
    Ok(out)
}

// ------------------------------------------------------------- importer
/// A recording assembled from a MAT file.
pub struct MatRecording {
    pub info: MeasInfo,
    pub data: Vec<f32>, // n_ch x n_times
    pub n_times: usize,
    pub events: Vec<[i64; 3]>,
    pub format: String,
    pub notes: Vec<String>,
}

pub(crate) fn guess_kind(name: &str, ft_type: Option<&str>) -> (i32, i32, i32) {
    // (kind, unit, coil_type)
    use fif::*;
    let n = name.to_ascii_uppercase();
    if let Some(t) = ft_type {
        let t = t.to_ascii_lowercase();
        match t.as_str() {
            "megmag" => return (FIFFV_MEG_CH, FIFF_UNIT_T, 3024),
            "megplanar" => return (FIFFV_MEG_CH, FIFF_UNIT_T_M, 3012),
            "meggrad" | "megaxial" => return (FIFFV_MEG_CH, FIFF_UNIT_T, 5001),
            "refmag" | "refgrad" | "refplanar" => return (FIFFV_REF_MEG_CH, FIFF_UNIT_T, 0),
            "eeg" => return (FIFFV_EEG_CH, FIFF_UNIT_V, 1),
            "eog" | "veog" | "heog" => return (FIFFV_EOG_CH, FIFF_UNIT_V, 0),
            "ecg" => return (FIFFV_ECG_CH, FIFF_UNIT_V, 0),
            "emg" => return (FIFFV_EMG_CH, FIFF_UNIT_V, 0),
            "trigger" | "digital trigger" | "analog trigger" => return (FIFFV_STIM_CH, 0, 0),
            _ => {}
        }
    }
    if n.starts_with("MEG") {
        let last = n.chars().last().unwrap_or('1');
        return if last == '1' { (FIFFV_MEG_CH, FIFF_UNIT_T, 3024) } else { (FIFFV_MEG_CH, FIFF_UNIT_T_M, 3012) };
    }
    if n.starts_with("STI") || n.starts_with("TRIG") || n == "STATUS" || n.starts_with("UPPT") {
        return (FIFFV_STIM_CH, 0, 0);
    }
    if n.contains("EOG") {
        return (FIFFV_EOG_CH, FIFF_UNIT_V, 0);
    }
    if n.contains("ECG") || n.contains("EKG") {
        return (FIFFV_ECG_CH, FIFF_UNIT_V, 0);
    }
    if n.contains("EMG") {
        return (FIFFV_EMG_CH, FIFF_UNIT_V, 0);
    }
    if n.starts_with("EEG") || is_1020(&n) {
        return (FIFFV_EEG_CH, FIFF_UNIT_V, 1);
    }
    (fif::FIFFV_MISC_CH, 0, 0)
}

fn is_1020(n: &str) -> bool {
    let n = n.trim();
    let pre = ["FP", "AF", "F", "FT", "FC", "T", "C", "TP", "CP", "P", "PO", "O", "I", "A", "M"];
    let core = n.trim_end_matches(|c: char| c.is_ascii_digit() || c == 'Z');
    n.len() <= 5 && core.len() < n.len() && pre.contains(&core)
}

fn unit_scale(u: Option<String>) -> f64 {
    match u.as_deref().map(|s| s.to_ascii_lowercase()) {
        Some(s) if s == "mm" => 1e-3,
        Some(s) if s == "cm" => 1e-2,
        Some(s) if s == "dm" => 1e-1,
        _ => 1.0,
    }
}

pub(crate) fn mk_chan(name: &str, i: usize, kind: (i32, i32, i32)) -> ChannelInfo {
    ChannelInfo { name: name.to_string(), scan_no: i as i32 + 1, log_no: i as i32 + 1, kind: kind.0, range: 1.0, cal: 1.0, coil_type: kind.2, loc: [0.0; 12], unit: kind.1, unit_mul: 0 }
}

fn ortho(ez: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let a = if ez[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let ex = crate::geom::normalize(crate::geom::cross(a, ez));
    let ey = crate::geom::cross(ez, ex);
    (ex, ey)
}

/// Fill channel geometry from a FieldTrip `grad` (or `elec`) structure.
fn apply_ft_sens(chs: &mut [ChannelInfo], sens: &MatValue, notes: &mut Vec<String>, data_scale: &mut [f64]) -> usize {
    let labels = match sens.field("label").and_then(|l| l.strings()) {
        Some(l) => l,
        None => return 0,
    };
    let us = unit_scale(sens.field("unit").and_then(|u| u.str()));
    let types = sens.field("chantype").and_then(|t| t.strings());
    let units = sens.field("chanunit").and_then(|t| t.strings());
    let get3 = |v: Option<&MatValue>| -> Option<(usize, Vec<f64>)> {
        let v = v?;
        let d = v.dims();
        let x = v.f64s()?;
        if d.len() == 2 && d[1] == 3 {
            Some((d[0], x))
        } else {
            None
        }
    };
    let coilpos = get3(sens.field("coilpos")).or_else(|| get3(sens.field("elecpos"))).or_else(|| get3(sens.field("pnt")));
    let coilori = get3(sens.field("coilori")).or_else(|| get3(sens.field("ori")));
    let chanpos = get3(sens.field("chanpos"));
    let chanori = get3(sens.field("chanori"));
    let tra = sens.field("tra").and_then(|t| Some((t.dims(), t.f64s()?)));
    let row3 = |m: &(usize, Vec<f64>), i: usize| [m.1[i], m.1[i + m.0], m.1[i + 2 * m.0]];
    let mut n_geo = 0;
    for (ci, ch) in chs.iter_mut().enumerate() {
        let li = match labels.iter().position(|l| l == &ch.name) {
            Some(i) => i,
            None => continue,
        };
        let t = types.as_ref().and_then(|t| t.get(li)).map(|s| s.as_str());
        if t.is_some() {
            let k = guess_kind(&ch.name, t);
            if k.0 != fif::FIFFV_MISC_CH {
                ch.kind = k.0;
                ch.unit = k.1;
                ch.coil_type = k.2;
            }
        }
        if let Some(u) = units.as_ref().and_then(|u| u.get(li)) {
            match u.to_ascii_lowercase().as_str() {
                "t/cm" => data_scale[ci] = 100.0,
                "t/mm" => data_scale[ci] = 1000.0,
                "ft" => data_scale[ci] = 1e-15,
                "ft/cm" => data_scale[ci] = 1e-13,
                "uv" | "µv" => data_scale[ci] = 1e-6,
                "mv" => data_scale[ci] = 1e-3,
                _ => {}
            }
        }
        // channel position: from coils through the tra matrix when present
        let mut r0 = chanpos.as_ref().filter(|m| li < m.0).map(|m| row3(m, li));
        let mut ez = chanori.as_ref().filter(|m| li < m.0).map(|m| row3(m, li));
        let mut ex: Option<[f64; 3]> = None;
        if let (Some(cp), Some((td, tv))) = (&coilpos, &tra) {
            if td.len() == 2 && td[0] == labels.len() && td[1] == cp.0 {
                let nl = td[0];
                let coils: Vec<(usize, f64)> = (0..cp.0).map(|k| (k, tv[li + k * nl])).filter(|(_, w)| w.abs() > 1e-12).collect();
                if !coils.is_empty() {
                    let mut c = [0.0; 3];
                    for (k, _) in &coils {
                        let p = row3(cp, *k);
                        for a in 0..3 {
                            c[a] += p[a] / coils.len() as f64;
                        }
                    }
                    r0 = Some(c);
                    if let Some(co) = &coilori {
                        let o = row3(co, coils[0].0);
                        ez = Some(o);
                    }
                    if coils.len() == 2 && ch.unit == fif::FIFF_UNIT_T_M {
                        // planar gradiometer: x axis points from the negative to the positive coil
                        let (pk, nk) = if coils[0].1 > 0.0 { (coils[0].0, coils[1].0) } else { (coils[1].0, coils[0].0) };
                        let d = crate::geom::sub(row3(cp, pk), row3(cp, nk));
                        if crate::geom::norm(d) > 0.0 {
                            ex = Some(crate::geom::normalize(d));
                        }
                    }
                }
            }
        } else if r0.is_none() {
            if let Some(cp) = &coilpos {
                if cp.0 == labels.len() {
                    r0 = Some(row3(cp, li));
                }
            }
        }
        if let Some(p) = r0 {
            let p = [p[0] * us, p[1] * us, p[2] * us];
            if crate::geom::norm(p) == 0.0 {
                continue;
            }
            let z = crate::geom::normalize(ez.unwrap_or_else(|| crate::geom::normalize(p)));
            let (mut x, _) = ortho(z);
            if let Some(e) = ex {
                // make ex orthogonal to ez
                let d = crate::geom::dot(e, z);
                x = crate::geom::normalize(crate::geom::sub(e, crate::geom::scale(z, d)));
            }
            let y = crate::geom::cross(z, x);
            let l = [p[0], p[1], p[2], x[0], x[1], x[2], y[0], y[1], y[2], z[0], z[1], z[2]];
            for k in 0..12 {
                ch.loc[k] = l[k] as f32;
            }
            n_geo += 1;
        }
    }
    if n_geo > 0 {
        notes.push(format!("sensor geometry for {n_geo} channels from FieldTrip sensor structure"));
    }
    n_geo
}

fn head_shape(v: &MatValue, dig: &mut Vec<DigPoint>) {
    // FieldTrip headshape: pos (n x 3), unit, fid.pos / fid.label
    let us = unit_scale(v.field("unit").and_then(|u| u.str()));
    if let Some(fid) = v.field("fid") {
        if let (Some(p), Some(l)) = (fid.field("pos").or_else(|| fid.field("pnt")), fid.field("label").and_then(|l| l.strings())) {
            let n = p.dims()[0];
            let x = p.f64s().unwrap_or_default();
            for (i, name) in l.iter().enumerate().take(n) {
                let low = name.to_ascii_lowercase();
                let ident = if low.contains("lpa") || low.starts_with("l") { 1 } else if low.contains("nas") || low.starts_with("n") { 2 } else if low.contains("rpa") || low.starts_with("r") { 3 } else { continue };
                dig.push(DigPoint { kind: fif::FIFFV_POINT_CARDINAL, ident, r: [x[i] * us, x[i + n] * us, x[i + 2 * n] * us], coord_frame: 4 });
            }
        }
    }
    if let Some(p) = v.field("pos").or_else(|| v.field("pnt")) {
        let d = p.dims();
        if d.len() == 2 && d[1] == 3 {
            let n = d[0];
            let x = p.f64s().unwrap_or_default();
            for i in 0..n {
                dig.push(DigPoint { kind: fif::FIFFV_POINT_EXTRA, ident: i as i32 + 1, r: [x[i] * us, x[i + n] * us, x[i + 2 * n] * us], coord_frame: 4 });
            }
        }
    }
}

fn empty_info(sfreq: f64, chs: Vec<ChannelInfo>) -> MeasInfo {
    MeasInfo {
        sfreq,
        lowpass: sfreq / 2.0,
        highpass: 0.0,
        line_freq: 0.0,
        chs,
        bads: vec![],
        dig: vec![],
        dev_head_t: None,
        projs: vec![],
        description: String::new(),
        meas_date: 0,
    }
}

fn find<'a>(vars: &'a [(String, MatValue)], names: &[&str]) -> Option<&'a MatValue> {
    names.iter().find_map(|n| vars.iter().find(|(k, _)| k.eq_ignore_ascii_case(n)).map(|(_, v)| v))
}

/// Interpret the variables of a MAT file as a continuous recording.
pub fn import(buf: &[u8]) -> Result<MatRecording, String> {
    import_with(buf, None)
}

/// As [`import`], with the companion .fdt data file of an EEGLAB .set.
pub fn import_with(buf: &[u8], fdt: Option<&[u8]>) -> Result<MatRecording, String> {
    let vars = read_mat(buf)?;
    if vars.is_empty() {
        return Err("the MAT file contains no variables".into());
    }
    // FieldTrip raw structure (any struct variable with trial + label)
    for (name, v) in &vars {
        if v.is_struct() && v.field("trial").is_some() && v.field("label").is_some() {
            return import_fieldtrip(name, v, &vars);
        }
        if v.is_struct() && v.field("data").is_some() && v.field("srate").is_some() {
            return import_eeglab(name, v, fdt);
        }
    }
    // EEGLAB .set saved with fields at top level
    if find(&vars, &["data"]).is_some() && find(&vars, &["srate"]).is_some() && find(&vars, &["chanlocs"]).is_some() {
        let mut items = BTreeMap::new();
        for (k, v) in &vars {
            items.insert(k.clone(), v.clone());
        }
        let s = MatValue::Struct { dims: vec![1, 1], fields: items.keys().cloned().collect(), items: vec![items] };
        return import_eeglab("EEG", &s, fdt);
    }
    // Brainstorm: F + Time
    if let (Some(f), Some(t)) = (find(&vars, &["F"]), find(&vars, &["Time"])) {
        let tt = t.f64s().unwrap_or_default();
        if tt.len() >= 2 {
            let sf = (tt.len() - 1) as f64 / (tt[tt.len() - 1] - tt[0]);
            return import_matrix("F", f, sf, None, "Brainstorm data file", tt[0]);
        }
    }
    // plain matrix + sampling rate
    let sf = find(&vars, &["sfreq", "fs", "srate", "Fs", "fsample", "sampling_rate", "samplerate", "sample_rate"]).and_then(|v| v.scalar());
    let labels = find(&vars, &["ch_names", "labels", "label", "channels", "chan_names", "channel_names"]).and_then(|v| v.strings());
    let mat = find(&vars, &["data", "X", "raw", "signal", "signals", "eeg", "meg", "dat", "y"])
        .or_else(|| vars.iter().filter(|(_, v)| matches!(v, MatValue::Num { .. }) && v.dims().len() == 2).max_by_key(|(_, v)| v.numel()).map(|(_, v)| v));
    match (mat, sf) {
        (Some(m), Some(sf)) if m.numel() > 16 => import_matrix("data", m, sf, labels, "numeric matrix", 0.0),
        (Some(_), None) => Err(format!(
            "found a data matrix but no sampling rate. Add a scalar variable named sfreq (or fs/srate) to the MAT file. Variables: {}",
            vars.iter().map(|(k, v)| format!("{k} ({})", v.kind())).collect::<Vec<_>>().join(", ")
        )),
        _ => Err(format!(
            "unrecognized MAT layout. Supported: FieldTrip raw data, EEGLAB EEG, Brainstorm F/Time, or a numeric matrix plus sfreq. Variables: {}",
            vars.iter().map(|(k, v)| format!("{k} ({})", v.kind())).collect::<Vec<_>>().join(", ")
        )),
    }
}

fn import_matrix(name: &str, m: &MatValue, sfreq: f64, labels: Option<Vec<String>>, format: &str, t0: f64) -> Result<MatRecording, String> {
    let d = m.dims();
    if d.len() != 2 {
        return Err(format!("{name}: expected a 2-D matrix, got {:?}", d));
    }
    let x = m.f32s().ok_or("data matrix is not numeric")?;
    // channels along the shorter dimension (or matching the label count)
    let ch_first = match &labels {
        Some(l) if l.len() == d[0] => true,
        Some(l) if l.len() == d[1] => false,
        _ => d[0] <= d[1],
    };
    let (nch, nt) = if ch_first { (d[0], d[1]) } else { (d[1], d[0]) };
    let mut data = vec![0f32; nch * nt];
    for c in 0..nch {
        for t in 0..nt {
            // column-major source
            data[c * nt + t] = if ch_first { x[c + t * d[0]] } else { x[t + c * d[0]] };
        }
    }
    let names: Vec<String> = labels.filter(|l| l.len() == nch).unwrap_or_else(|| (0..nch).map(|i| format!("CH{:03}", i + 1)).collect());
    let chs: Vec<ChannelInfo> = names.iter().enumerate().map(|(i, n)| mk_chan(n, i, guess_kind(n, None))).collect();
    let mut notes = vec![format!("{nch} channels x {nt} samples at {sfreq} Hz")];
    if t0 != 0.0 {
        notes.push(format!("time axis starts at {t0:.3} s"));
    }
    let mut rec = MatRecording { info: empty_info(sfreq, chs), data, n_times: nt, events: vec![], format: format.into(), notes };
    events_from_stim(&mut rec);
    Ok(rec)
}

fn events_from_stim(rec: &mut MatRecording) {
    if let Some(c) = rec.info.chs.iter().position(|c| c.kind == fif::FIFFV_STIM_CH) {
        let row = &rec.data[c * rec.n_times..(c + 1) * rec.n_times];
        rec.events = crate::signal::find_events(row, 0, 1);
    }
}

fn import_fieldtrip(var: &str, v: &MatValue, all: &[(String, MatValue)]) -> Result<MatRecording, String> {
    let labels = v.field("label").and_then(|l| l.strings()).ok_or("FieldTrip: label is not a cell array of strings")?;
    let trials = match v.field("trial") {
        Some(MatValue::Cell { items, .. }) => items.clone(),
        Some(m @ MatValue::Num { .. }) => vec![m.clone()],
        _ => return Err("FieldTrip: trial must be a cell array".into()),
    };
    let times: Vec<Vec<f64>> = match v.field("time") {
        Some(MatValue::Cell { items, .. }) => items.iter().map(|t| t.f64s().unwrap_or_default()).collect(),
        Some(t @ MatValue::Num { .. }) => vec![t.f64s().unwrap_or_default()],
        _ => vec![],
    };
    let sfreq = v
        .field("fsample")
        .and_then(|f| f.scalar())
        .or_else(|| v.field("hdr").and_then(|h| h.field("Fs")).and_then(|f| f.scalar()))
        .or_else(|| times.first().filter(|t| t.len() > 1).map(|t| (t.len() - 1) as f64 / (t[t.len() - 1] - t[0])))
        .ok_or("FieldTrip: cannot determine the sampling rate (fsample)")?;
    let nch = labels.len();
    let lens: Vec<usize> = trials.iter().map(|t| t.dims().get(1).copied().unwrap_or(0)).collect();
    if trials.iter().any(|t| t.dims().first().copied().unwrap_or(0) != nch) {
        return Err("FieldTrip: trial matrices must be n_channels x n_samples".into());
    }
    let total: usize = lens.iter().sum();
    let mut data = vec![0f32; nch * total];
    let mut events = vec![];
    let trialinfo = v.field("trialinfo").and_then(|t| Some((t.dims(), t.f64s()?)));
    let mut off = 0;
    for (k, tr) in trials.iter().enumerate() {
        let x = tr.f32s().ok_or("FieldTrip: non-numeric trial")?;
        let n = lens[k];
        for c in 0..nch {
            for t in 0..n {
                data[c * total + off + t] = x[c + t * nch];
            }
        }
        if trials.len() > 1 {
            // event at time zero of each trial (or the trial start)
            let t0 = times.get(k).and_then(|t| t.first()).copied().unwrap_or(0.0);
            let z = ((-t0) * sfreq).round().max(0.0) as usize;
            let id = trialinfo.as_ref().and_then(|(d, x)| if d.first() == Some(&trials.len()) { x.get(k).copied() } else { None }).unwrap_or(1.0) as i64;
            events.push([(off + z.min(n.saturating_sub(1))) as i64, 0, id.max(1)]);
        }
        off += n;
    }
    let mut chs: Vec<ChannelInfo> = labels.iter().enumerate().map(|(i, n)| mk_chan(n, i, guess_kind(n, None))).collect();
    let mut notes = vec![format!("FieldTrip variable '{var}': {nch} channels, {} trial(s), {total} samples at {sfreq} Hz", trials.len())];
    let mut scale = vec![1.0f64; nch];
    let mut info_has_geo = 0;
    for sname in ["grad", "elec"] {
        if let Some(s) = v.field(sname).or_else(|| find(all, &[sname])) {
            info_has_geo += apply_ft_sens(&mut chs, s, &mut notes, &mut scale);
        }
    }
    for c in 0..nch {
        if scale[c] != 1.0 {
            let s = scale[c] as f32;
            data[c * total..(c + 1) * total].iter_mut().for_each(|x| *x *= s);
        }
    }
    let mut info = empty_info(sfreq, chs);
    if info_has_geo > 0 {
        // FieldTrip stores sensors in head coordinates: device == head
        info.dev_head_t = Some(crate::geom::Transform { from: 1, to: 4, m: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]] });
    }
    if let Some(hs) = find(all, &["headshape", "hs", "shape"]).or_else(|| v.field("headshape")) {
        head_shape(hs, &mut info.dig);
        if !info.dig.is_empty() {
            notes.push(format!("{} head-shape points", info.dig.len()));
        }
    }
    if trials.len() > 1 {
        notes.push(format!("{} trials concatenated; an event marks time zero of each trial (id from trialinfo)", trials.len()));
    }
    let mut rec = MatRecording { info, data, n_times: total, events, format: "FieldTrip raw".into(), notes };
    if rec.events.is_empty() {
        events_from_stim(&mut rec);
    }
    Ok(rec)
}

fn import_eeglab(var: &str, v: &MatValue, fdt: Option<&[u8]>) -> Result<MatRecording, String> {
    let sfreq = v.field("srate").and_then(|s| s.scalar()).ok_or("EEGLAB: srate missing")?;
    let d = v.field("data").ok_or("EEGLAB: data missing")?;
    let (data, nch, nt) = if let MatValue::Char(f) = d {
        let Some(fb) = fdt else {
            return Err(format!("EEGLAB: the signal data are in a separate file ({f}); select the .set and the .fdt file together"));
        };
        let nch = v.field("nbchan").and_then(|x| x.scalar()).ok_or("EEGLAB: nbchan missing")? as usize;
        let (d, nt) = crate::eegio::fdt_data(fb, nch);
        (d, nch, nt)
    } else {
        let dims = d.dims();
        let x = d.f32s().ok_or("EEGLAB: data is not numeric")?;
        let nch = dims[0];
        let nt = dims.get(1).copied().unwrap_or(1) * dims.get(2).copied().unwrap_or(1);
        let mut data = vec![0f32; nch * nt];
        for c in 0..nch {
            for t in 0..nt {
                data[c * nt + t] = x[c + t * nch] * 1e-6; // EEGLAB stores microvolts
            }
        }
        (data, nch, nt)
    };
    let mut names: Vec<String> = (0..nch).map(|i| format!("EEG{:03}", i + 1)).collect();
    let mut chs: Vec<ChannelInfo>;
    let mut n_pos = 0;
    if let Some(MatValue::Struct { items, .. }) = v.field("chanlocs") {
        for (i, it) in items.iter().enumerate().take(nch) {
            if let Some(l) = it.get("labels").and_then(|l| l.str()) {
                names[i] = l;
            }
        }
        chs = names.iter().enumerate().map(|(i, n)| { let mut c = mk_chan(n, i, guess_kind(n, None)); if c.kind == fif::FIFFV_MISC_CH { c.kind = fif::FIFFV_EEG_CH; c.unit = fif::FIFF_UNIT_V; c.coil_type = 1; } c }).collect();
        for (i, it) in items.iter().enumerate().take(nch) {
            let g = |k: &str| it.get(k).and_then(|x| x.scalar());
            if let (Some(xx), Some(yy), Some(zz)) = (g("X"), g("Y"), g("Z")) {
                // EEGLAB: +X nose, +Y left ear, +Z up -> head: +x right, +y nose, +z up
                let mut p = [-yy, xx, zz];
                let n = crate::geom::norm(p);
                // millimetres (typical head radius ~85) or a unit sphere
                p = crate::geom::scale(p, if n > 2.0 { 1e-3 } else { 0.085 });
                if n > 0.0 {
                    chs[i].loc[0] = p[0] as f32;
                    chs[i].loc[1] = p[1] as f32;
                    chs[i].loc[2] = p[2] as f32;
                    n_pos += 1;
                }
            }
        }
    } else {
        chs = names.iter().enumerate().map(|(i, n)| mk_chan(n, i, (fif::FIFFV_EEG_CH, fif::FIFF_UNIT_V, 1))).collect();
    }
    let mut events = vec![];
    let mut type_ids: BTreeMap<String, i64> = BTreeMap::new();
    if let Some(MatValue::Struct { items, .. }) = v.field("event") {
        for it in items {
            let lat = it.get("latency").and_then(|l| l.scalar());
            let ty = it.get("type").and_then(|t| t.str().or_else(|| t.scalar().map(|x| format!("{}", x as i64))));
            if let (Some(lat), Some(ty)) = (lat, ty) {
                let id = match ty.parse::<i64>() {
                    Ok(n) if n > 0 => n,
                    _ => {
                        let next = 1000 + type_ids.len() as i64;
                        *type_ids.entry(ty.clone()).or_insert(next)
                    }
                };
                events.push([(lat - 1.0).round() as i64, 0, id]);
            }
        }
    }
    let mut notes = vec![format!("EEGLAB '{var}': {nch} channels, {nt} samples at {sfreq} Hz, {} events", events.len())];
    if n_pos > 0 {
        notes.push(format!("{n_pos} electrode positions from chanlocs"));
    }
    if !type_ids.is_empty() {
        notes.push(format!("string event types mapped to ids: {}", type_ids.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join(", ")));
    }
    Ok(MatRecording { info: empty_info(sfreq, chs), data, n_times: nt, events, format: "EEGLAB".into(), notes })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a tiny MAT v5 file by hand: x = [1 2; 3 4] (double), fs = 250.
    fn el(ty: u32, data: &[u8]) -> Vec<u8> {
        let mut v = vec![];
        v.extend_from_slice(&ty.to_le_bytes());
        v.extend_from_slice(&(data.len() as u32).to_le_bytes());
        v.extend_from_slice(data);
        while v.len() % 8 != 0 {
            v.push(0);
        }
        v
    }
    fn matrix(name: &str, rows: usize, cols: usize, vals: &[f64]) -> Vec<u8> {
        let mut body = vec![];
        body.extend(el(MI_UINT32, &[6u32.to_le_bytes(), 0u32.to_le_bytes()].concat()));
        body.extend(el(MI_INT32, &[(rows as i32).to_le_bytes(), (cols as i32).to_le_bytes()].concat()));
        body.extend(el(MI_INT8, name.as_bytes()));
        body.extend(el(MI_DOUBLE, &vals.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()));
        el(MI_MATRIX, &body)
    }
    #[test]
    fn reads_plain_matrix() {
        let mut f = vec![b' '; 128];
        f[..20].copy_from_slice(b"MATLAB 5.0 MAT-file,");
        f[124] = 0;
        f[125] = 1;
        f[126] = b'I';
        f[127] = b'M';
        // 3 channels x 40 samples, column-major
        let vals: Vec<f64> = (0..120).map(|i| (i % 3) as f64 * 10.0 + (i / 3) as f64).collect();
        f.extend(matrix("data", 3, 40, &vals));
        f.extend(matrix("fs", 1, 1, &[250.0]));
        let rec = import(&f).unwrap();
        assert_eq!(rec.info.chs.len(), 3);
        assert_eq!(rec.n_times, 40);
        assert_eq!(rec.info.sfreq, 250.0);
        assert_eq!(rec.data[40 + 5], 15.0); // channel 1, sample 5
    }
}
