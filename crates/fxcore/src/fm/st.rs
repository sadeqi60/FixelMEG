//! Safetensors reader: the weight format of Hugging Face checkpoints.
//!
//! The browser fetches only the tensors a model needs (HTTP Range requests on
//! the Hub's file) and repacks them as a smaller safetensors buffer, so the
//! same reader serves whole files (native tests) and those subsets.

use std::collections::HashMap;

/// A dense tensor in f32, row-major.
#[derive(Clone, Debug)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

impl Tensor {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

/// Header entry of one tensor: dtype, shape and byte range in the data block.
#[derive(Clone, Debug)]
pub struct Entry {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub start: usize,
    pub end: usize,
}

/// Parse a safetensors header (the JSON after the 8-byte length).
/// Returns the entries and the size of the header block (8 + n).
pub fn parse_header(buf: &[u8]) -> Result<(HashMap<String, Entry>, usize), String> {
    if buf.len() < 8 {
        return Err("safetensors: file too short".into());
    }
    let n = u64::from_le_bytes(buf[..8].try_into().unwrap()) as usize;
    if buf.len() < 8 + n {
        return Err(format!("safetensors: header of {n} bytes is truncated"));
    }
    let v: serde_json::Value = serde_json::from_slice(&buf[8..8 + n]).map_err(|e| format!("safetensors header: {e}"))?;
    let obj = v.as_object().ok_or("safetensors header is not an object")?;
    let mut out = HashMap::new();
    for (k, e) in obj {
        if k == "__metadata__" {
            continue;
        }
        let dtype = e["dtype"].as_str().ok_or("safetensors: missing dtype")?.to_string();
        let shape = e["shape"].as_array().ok_or("safetensors: missing shape")?.iter().map(|x| x.as_u64().unwrap_or(0) as usize).collect();
        let off = e["data_offsets"].as_array().ok_or("safetensors: missing data_offsets")?;
        let (start, end) = (off[0].as_u64().unwrap_or(0) as usize, off[1].as_u64().unwrap_or(0) as usize);
        out.insert(k.clone(), Entry { dtype, shape, start, end });
    }
    Ok((out, 8 + n))
}

fn decode(dtype: &str, b: &[u8]) -> Result<Vec<f32>, String> {
    Ok(match dtype {
        "F32" => b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
        "F16" => b.chunks_exact(2).map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
        "BF16" => b.chunks_exact(2).map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
        "F64" => b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap()) as f32).collect(),
        "I64" => b.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap()) as f32).collect(),
        "I32" => b.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap()) as f32).collect(),
        "BOOL" | "U8" => b.iter().map(|&x| x as f32).collect(),
        d => return Err(format!("safetensors: unsupported dtype {d}")),
    })
}

/// Named tensors of a checkpoint.
#[derive(Default, Clone)]
pub struct Weights {
    pub t: HashMap<String, Tensor>,
}

impl Weights {
    /// Read every tensor of a safetensors buffer, or only those whose name
    /// starts with one of `prefixes` (all when empty).
    pub fn from_safetensors(buf: &[u8], prefixes: &[&str]) -> Result<Weights, String> {
        let (hdr, base) = parse_header(buf)?;
        let mut t = HashMap::new();
        for (k, e) in hdr {
            if !prefixes.is_empty() && !prefixes.iter().any(|p| k.starts_with(p)) {
                continue;
            }
            if base + e.end > buf.len() {
                return Err(format!("safetensors: tensor {k} past the end of the buffer"));
            }
            let data = decode(&e.dtype, &buf[base + e.start..base + e.end])?;
            t.insert(k, Tensor { shape: e.shape, data });
        }
        Ok(Weights { t })
    }

    pub fn get(&self, k: &str) -> Result<&Tensor, String> {
        self.t.get(k).ok_or_else(|| format!("weights: missing tensor {k}"))
    }

    pub fn vec(&self, k: &str) -> Result<Vec<f32>, String> {
        Ok(self.get(k)?.data.clone())
    }

    pub fn has(&self, k: &str) -> bool {
        self.t.contains_key(k)
    }

    /// Weights under `prefix.` with the prefix removed (a sub-module).
    pub fn sub(&self, prefix: &str) -> Weights {
        let p = format!("{prefix}.");
        Weights { t: self.t.iter().filter_map(|(k, v)| k.strip_prefix(&p).map(|s| (s.to_string(), v.clone()))).collect() }
    }

    pub fn n_params(&self) -> usize {
        self.t.values().map(|x| x.numel()).sum()
    }
}
