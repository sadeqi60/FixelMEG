//! Reader for PyTorch `torch.save` checkpoints (a zip archive holding a
//! pickled state dict and one raw file per storage).
//!
//! Only what a state dict needs is implemented: a small pickle machine that
//! understands dicts, tuples, lists, globals and `_rebuild_tensor_v2`, and a
//! zip reader for stored (uncompressed) entries, which is how torch writes
//! them. No code from the file is ever executed.

use super::st::{Tensor, Weights};
use std::collections::HashMap;

fn u16le(b: &[u8], o: usize) -> usize {
    u16::from_le_bytes([b[o], b[o + 1]]) as usize
}
fn u32le(b: &[u8], o: usize) -> usize {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize
}
fn u64le(b: &[u8], o: usize) -> usize {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap()) as usize
}

/// Entries of a zip archive: name -> byte range of the (stored) data.
pub fn zip_entries(buf: &[u8]) -> Result<HashMap<String, (usize, usize)>, String> {
    let mut out = HashMap::new();
    for (name, (method, a, b)) in zip_entries_any(buf)? {
        if method != 0 {
            return Err(format!("zip: entry {name} is compressed (method {method})"));
        }
        out.insert(name, (a, b));
    }
    Ok(out)
}

/// One entry of a zip archive, inflated if it is deflated (method 8).
pub fn zip_read(buf: &[u8], name: &str) -> Result<Vec<u8>, String> {
    let ents = zip_entries_any(buf)?;
    let (method, a, b) = *ents.get(name).ok_or_else(|| format!("zip: no entry {name}"))?;
    match method {
        0 => Ok(buf[a..b].to_vec()),
        8 => {
            use std::io::Read;
            let mut out = vec![];
            flate2::read::DeflateDecoder::new(&buf[a..b]).read_to_end(&mut out).map_err(|e| format!("zip: inflate {name}: {e}"))?;
            Ok(out)
        }
        m => Err(format!("zip: entry {name} uses unsupported compression {m}")),
    }
}

/// Entries of a zip archive: name -> (compression method, byte range of the data).
pub fn zip_entries_any(buf: &[u8]) -> Result<HashMap<String, (usize, usize, usize)>, String> {
    let n = buf.len();
    if n < 22 {
        return Err("zip: file too short".into());
    }
    let lo = n.saturating_sub(22 + 65535);
    let eocd = (lo..=n - 22).rev().find(|&i| buf[i..i + 4] == [0x50, 0x4b, 0x05, 0x06]).ok_or("zip: end of central directory not found (not a torch checkpoint?)")?;
    let mut count = u16le(buf, eocd + 10);
    let mut cd = u32le(buf, eocd + 16);
    // zip64
    if (cd == 0xffff_ffff || count == 0xffff) && eocd >= 20 && buf[eocd - 20..eocd - 16] == [0x50, 0x4b, 0x06, 0x07] {
        let z = u64le(buf, eocd - 12);
        if z + 56 <= n && buf[z..z + 4] == [0x50, 0x4b, 0x06, 0x06] {
            count = u64le(buf, z + 32);
            cd = u64le(buf, z + 48);
        }
    }
    let mut out = HashMap::new();
    let mut p = cd;
    for _ in 0..count {
        if p + 46 > n || buf[p..p + 4] != [0x50, 0x4b, 0x01, 0x02] {
            return Err("zip: bad central directory".into());
        }
        let method = u16le(buf, p + 10);
        let mut csize = u32le(buf, p + 20);
        let mut usize_ = u32le(buf, p + 24);
        let (nl, el, cl) = (u16le(buf, p + 28), u16le(buf, p + 30), u16le(buf, p + 32));
        let mut loff = u32le(buf, p + 42);
        let name = String::from_utf8_lossy(&buf[p + 46..p + 46 + nl]).to_string();
        // zip64 extra field
        let mut e = p + 46 + nl;
        let ee = e + el;
        while e + 4 <= ee {
            let (id, sz) = (u16le(buf, e), u16le(buf, e + 2));
            if id == 1 {
                let mut q = e + 4;
                if usize_ == 0xffff_ffff {
                    usize_ = u64le(buf, q);
                    q += 8;
                }
                if csize == 0xffff_ffff {
                    csize = u64le(buf, q);
                    q += 8;
                }
                if loff == 0xffff_ffff {
                    loff = u64le(buf, q);
                }
            }
            e += 4 + sz;
        }
        if loff + 30 > n {
            return Err("zip: local header past the end".into());
        }
        let data = loff + 30 + u16le(buf, loff + 26) + u16le(buf, loff + 28);
        let _ = usize_;
        if data + csize > n {
            return Err(format!("zip: entry {name} runs past the end"));
        }
        out.insert(name, (method, data, data + csize));
        p += 46 + nl + el + cl;
    }
    Ok(out)
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
enum V {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Tuple(Vec<V>),
    List(Vec<V>),
    Dict(Vec<(V, V)>),
    Global(String, String),
    Storage { dtype: String, key: String },
    Tensor { dtype: String, key: String, offset: usize, shape: Vec<usize>, stride: Vec<usize> },
    Mark,
    Obj,
}

fn as_usize_vec(v: &V) -> Vec<usize> {
    match v {
        V::Tuple(x) | V::List(x) => x.iter().map(|e| if let V::Int(i) = e { *i as usize } else { 0 }).collect(),
        _ => vec![],
    }
}

/// Run the pickle and return the top-level dict's tensor entries.
fn unpickle(p: &[u8]) -> Result<Vec<(String, V)>, String> {
    let mut st: Vec<V> = Vec::new();
    let mut memo: HashMap<usize, V> = HashMap::new();
    let mut i = 0usize;
    let pop_mark = |st: &mut Vec<V>| -> Vec<V> {
        let m = st.iter().rposition(|v| matches!(v, V::Mark)).unwrap_or(0);
        let items = st.split_off(m + 1);
        st.pop();
        items
    };
    let rd_line = |p: &[u8], i: &mut usize| -> String {
        let s = *i;
        while *i < p.len() && p[*i] != b'\n' {
            *i += 1;
        }
        let r = String::from_utf8_lossy(&p[s..*i]).to_string();
        *i += 1;
        r
    };
    while i < p.len() {
        let op = p[i];
        i += 1;
        match op {
            0x80 => i += 1,     // PROTO
            0x95 => i += 8,     // FRAME
            b'.' => break,      // STOP
            b'}' => st.push(V::Dict(vec![])),
            b']' => st.push(V::List(vec![])),
            b')' => st.push(V::Tuple(vec![])),
            b'(' => st.push(V::Mark),
            b'N' => st.push(V::None),
            0x88 => st.push(V::Bool(true)),
            0x89 => st.push(V::Bool(false)),
            b'J' => {
                st.push(V::Int(i32::from_le_bytes(p[i..i + 4].try_into().unwrap()) as i64));
                i += 4
            }
            b'K' => {
                st.push(V::Int(p[i] as i64));
                i += 1
            }
            b'M' => {
                st.push(V::Int(u16le(p, i) as i64));
                i += 2
            }
            0x8a => {
                // LONG1
                let n = p[i] as usize;
                i += 1;
                let mut v: i64 = 0;
                for k in 0..n.min(8) {
                    v |= (p[i + k] as i64) << (8 * k);
                }
                if n > 0 && n < 8 && p[i + n - 1] & 0x80 != 0 {
                    v -= 1i64 << (8 * n);
                }
                i += n;
                st.push(V::Int(v));
            }
            b'G' => {
                st.push(V::Float(f64::from_be_bytes(p[i..i + 8].try_into().unwrap())));
                i += 8
            }
            b'X' => {
                let n = u32le(p, i);
                i += 4;
                st.push(V::Str(String::from_utf8_lossy(&p[i..i + n]).to_string()));
                i += n
            }
            0x8c => {
                let n = p[i] as usize;
                i += 1;
                st.push(V::Str(String::from_utf8_lossy(&p[i..i + n]).to_string()));
                i += n
            }
            b'c' => {
                let m = rd_line(p, &mut i);
                let n = rd_line(p, &mut i);
                st.push(V::Global(m, n));
            }
            0x93 => {
                // STACK_GLOBAL
                let n = st.pop();
                let m = st.pop();
                if let (Some(V::Str(m)), Some(V::Str(n))) = (m, n) {
                    st.push(V::Global(m, n));
                } else {
                    return Err("pickle: bad STACK_GLOBAL".into());
                }
            }
            b'q' => {
                memo.insert(p[i] as usize, st.last().cloned().unwrap_or(V::None));
                i += 1
            }
            b'r' => {
                memo.insert(u32le(p, i), st.last().cloned().unwrap_or(V::None));
                i += 4
            }
            0x94 => {
                let k = memo.len();
                memo.insert(k, st.last().cloned().unwrap_or(V::None));
            }
            b'h' => {
                st.push(memo.get(&(p[i] as usize)).cloned().unwrap_or(V::None));
                i += 1
            }
            b'j' => {
                st.push(memo.get(&u32le(p, i)).cloned().unwrap_or(V::None));
                i += 4
            }
            b't' => {
                let items = pop_mark(&mut st);
                st.push(V::Tuple(items))
            }
            0x85 => {
                let a = st.pop().unwrap_or(V::None);
                st.push(V::Tuple(vec![a]))
            }
            0x86 => {
                let b = st.pop().unwrap_or(V::None);
                let a = st.pop().unwrap_or(V::None);
                st.push(V::Tuple(vec![a, b]))
            }
            0x87 => {
                let c = st.pop().unwrap_or(V::None);
                let b = st.pop().unwrap_or(V::None);
                let a = st.pop().unwrap_or(V::None);
                st.push(V::Tuple(vec![a, b, c]))
            }
            b'a' => {
                let v = st.pop().unwrap_or(V::None);
                if let Some(V::List(l)) = st.last_mut() {
                    l.push(v)
                }
            }
            b'e' => {
                let items = pop_mark(&mut st);
                if let Some(V::List(l)) = st.last_mut() {
                    l.extend(items)
                }
            }
            b's' => {
                let v = st.pop().unwrap_or(V::None);
                let k = st.pop().unwrap_or(V::None);
                if let Some(V::Dict(d)) = st.last_mut() {
                    d.push((k, v))
                }
            }
            b'u' => {
                let items = pop_mark(&mut st);
                if let Some(V::Dict(d)) = st.last_mut() {
                    let mut it = items.into_iter();
                    while let (Some(k), Some(v)) = (it.next(), it.next()) {
                        d.push((k, v));
                    }
                }
            }
            b'Q' => {
                // BINPERSID: ('storage', StorageType, key, location, numel)
                let pid = st.pop().unwrap_or(V::None);
                if let V::Tuple(t) = pid {
                    let dtype = match t.get(1) {
                        Some(V::Global(_, n)) => n.clone(),
                        _ => String::new(),
                    };
                    let key = match t.get(2) {
                        Some(V::Str(s)) => s.clone(),
                        _ => String::new(),
                    };
                    st.push(V::Storage { dtype, key });
                } else {
                    return Err("pickle: bad persistent id".into());
                }
            }
            b'R' => {
                let args = st.pop().unwrap_or(V::None);
                let f = st.pop().unwrap_or(V::None);
                let out = match (&f, &args) {
                    (V::Global(m, n), V::Tuple(a)) if m == "torch._utils" && n.starts_with("_rebuild_tensor") => {
                        if let Some(V::Storage { dtype, key }) = a.first() {
                            let offset = if let Some(V::Int(o)) = a.get(1) { *o as usize } else { 0 };
                            V::Tensor { dtype: dtype.clone(), key: key.clone(), offset, shape: as_usize_vec(a.get(2).unwrap_or(&V::None)), stride: as_usize_vec(a.get(3).unwrap_or(&V::None)) }
                        } else {
                            V::Obj
                        }
                    }
                    (V::Global(m, n), _) if m == "collections" && n == "OrderedDict" => V::Dict(vec![]),
                    _ => V::Obj,
                };
                st.push(out);
            }
            b'b' => {
                st.pop(); // BUILD: state is ignored (state dict _metadata)
            }
            0x81 => {
                // NEWOBJ
                st.pop();
                st.pop();
                st.push(V::Obj)
            }
            b'0' => {
                st.pop();
            }
            b'2' => {
                let v = st.last().cloned().unwrap_or(V::None);
                st.push(v)
            }
            op => return Err(format!("pickle: unsupported opcode 0x{op:02x} at {}", i - 1)),
        }
    }
    let top = st.pop().ok_or("pickle: empty")?;
    let d = match top {
        V::Dict(d) => d,
        _ => return Err("pickle: checkpoint is not a state dict".into()),
    };
    Ok(d.into_iter().filter_map(|(k, v)| if let V::Str(k) = k { Some((k, v)) } else { None }).collect())
}

fn elem(dtype: &str) -> Result<(usize, &'static str), String> {
    Ok(match dtype {
        "FloatStorage" => (4, "F32"),
        "BFloat16Storage" => (2, "BF16"),
        "HalfStorage" => (2, "F16"),
        "DoubleStorage" => (8, "F64"),
        "LongStorage" => (8, "I64"),
        "IntStorage" => (4, "I32"),
        "BoolStorage" | "ByteStorage" => (1, "U8"),
        "ComplexFloatStorage" => (8, "C64"),
        d => return Err(format!("torch: unsupported storage {d}")),
    })
}

fn decode_one(kind: &str, b: &[u8]) -> f32 {
    match kind {
        "F32" => f32::from_le_bytes(b.try_into().unwrap()),
        "BF16" => half::bf16::from_le_bytes([b[0], b[1]]).to_f32(),
        "F16" => half::f16::from_le_bytes([b[0], b[1]]).to_f32(),
        "F64" => f64::from_le_bytes(b.try_into().unwrap()) as f32,
        "I64" => i64::from_le_bytes(b.try_into().unwrap()) as f32,
        "I32" => i32::from_le_bytes(b.try_into().unwrap()) as f32,
        _ => b[0] as f32,
    }
}

impl Weights {
    /// Read a `torch.save` state dict (all tensors, converted to f32).
    /// Non-contiguous tensors are gathered through their strides.
    pub fn from_torch(buf: &[u8]) -> Result<Weights, String> {
        let ents = zip_entries(buf)?;
        let (pk, _) = ents.iter().find(|(k, _)| k.ends_with("/data.pkl") || k.as_str() == "data.pkl").ok_or("torch: data.pkl not found")?;
        let root = pk.strip_suffix("data.pkl").unwrap().to_string();
        let (a, b) = ents[pk];
        let items = unpickle(&buf[a..b])?;
        let mut t = HashMap::new();
        for (name, v) in items {
            if let V::Tensor { dtype, key, offset, shape, stride } = v {
                let Ok((es, kind)) = elem(&dtype) else { continue };
                let (s0, s1) = *ents.get(&format!("{root}data/{key}")).ok_or_else(|| format!("torch: storage {key} missing"))?;
                let raw = &buf[s0..s1];
                let n: usize = shape.iter().product();
                let cplx = kind == "C64";
                let mut data = vec![0f32; if cplx { 2 * n } else { n }];
                let contiguous = {
                    let mut ok = true;
                    let mut acc = 1;
                    for d in (0..shape.len()).rev() {
                        if shape[d] > 1 && stride[d] != acc {
                            ok = false;
                        }
                        acc *= shape[d];
                    }
                    ok
                };
                for j in 0..n {
                    let idx = if contiguous {
                        offset + j
                    } else {
                        let mut r = j;
                        let mut o = offset;
                        for d in (0..shape.len()).rev() {
                            o += (r % shape[d]) * stride[d];
                            r /= shape[d];
                        }
                        o
                    };
                    let p = idx * es;
                    if p + es > raw.len() {
                        return Err(format!("torch: tensor {name} past its storage"));
                    }
                    if cplx {
                        data[2 * j] = decode_one("F32", &raw[p..p + 4]);
                        data[2 * j + 1] = decode_one("F32", &raw[p + 4..p + 8]);
                    } else {
                        data[j] = decode_one(kind, &raw[p..p + es]);
                    }
                }
                let mut shape = shape;
                if cplx {
                    shape.push(2); // complex as (re, im) pairs
                }
                t.insert(name, Tensor { shape, data });
            }
        }
        Ok(Weights { t })
    }
}
