//! A small ONNX runtime: a protobuf reader for `ModelProto` and an interpreter
//! for the operators that the ICA classifiers of mne-icalabel use (ICLabel,
//! exported from PyTorch at opset 14, and MEGnet, converted from Keras by
//! tf2onnx at opset 11). Tensors are float32 (int64 initialisers such as
//! Reshape targets are kept as integers). Layouts follow ONNX: NCHW for Conv
//! and pooling, numpy broadcasting for element-wise ops.
//!
//! The graph is evaluated lazily: [`Model::run`] computes only the nodes
//! needed for the requested outputs, and any intermediate value may be fed in
//! (so a branch computed once can be reused across calls).

use std::collections::HashMap;

#[derive(Clone, Debug)]
pub struct T {
    pub shape: Vec<usize>,
    pub f: Vec<f32>,
    /// integer payload (int64/int32 tensors); `f` holds the same values as f32
    pub i: Option<Vec<i64>>,
}

impl T {
    pub fn new(shape: Vec<usize>, f: Vec<f32>) -> T {
        debug_assert_eq!(shape.iter().product::<usize>(), f.len());
        T { shape, f, i: None }
    }
    fn ints(&self) -> Vec<i64> {
        self.i.clone().unwrap_or_else(|| self.f.iter().map(|&v| v as i64).collect())
    }
    pub fn numel(&self) -> usize {
        self.f.len()
    }
}

#[derive(Clone, Debug)]
enum Attr {
    F(f32),
    I(i64),
    S(String),
    T(T),
    Fs(Vec<f32>),
    Is(Vec<i64>),
}

#[derive(Clone, Debug)]
struct Node {
    op: String,
    inputs: Vec<String>,
    outputs: Vec<String>,
    attrs: HashMap<String, Attr>,
}

pub struct Model {
    nodes: Vec<Node>,
    inits: HashMap<String, T>,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    opset: i64,
    /// value name -> index of the node producing it
    producer: HashMap<String, usize>,
}

// ------------------------------------------------------------------ protobuf
struct Pb<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Pb<'a> {
    fn new(b: &'a [u8]) -> Self {
        Pb { b, p: 0 }
    }
    fn more(&self) -> bool {
        self.p < self.b.len()
    }
    fn varint(&mut self) -> Result<u64, String> {
        let mut v = 0u64;
        let mut s = 0;
        loop {
            let c = *self.b.get(self.p).ok_or("onnx: truncated varint")?;
            self.p += 1;
            v |= ((c & 0x7f) as u64) << s;
            if c & 0x80 == 0 {
                return Ok(v);
            }
            s += 7;
            if s > 63 {
                return Err("onnx: bad varint".into());
            }
        }
    }
    /// (field number, wire type)
    fn key(&mut self) -> Result<(u32, u8), String> {
        let k = self.varint()?;
        Ok(((k >> 3) as u32, (k & 7) as u8))
    }
    fn bytes(&mut self) -> Result<&'a [u8], String> {
        let n = self.varint()? as usize;
        let s = self.b.get(self.p..self.p + n).ok_or("onnx: truncated field")?;
        self.p += n;
        Ok(s)
    }
    fn fixed32(&mut self) -> Result<u32, String> {
        let s = self.b.get(self.p..self.p + 4).ok_or("onnx: truncated fixed32")?;
        self.p += 4;
        Ok(u32::from_le_bytes(s.try_into().unwrap()))
    }
    fn skip(&mut self, wt: u8) -> Result<(), String> {
        match wt {
            0 => {
                self.varint()?;
            }
            1 => self.p += 8,
            2 => {
                self.bytes()?;
            }
            5 => self.p += 4,
            _ => return Err(format!("onnx: wire type {wt}")),
        }
        Ok(())
    }
}

fn s(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}

/// repeated int64 (packed or not)
fn push_i64s(pb: &mut Pb, wt: u8, out: &mut Vec<i64>) -> Result<(), String> {
    if wt == 2 {
        let mut q = Pb::new(pb.bytes()?);
        while q.more() {
            out.push(q.varint()? as i64);
        }
    } else {
        out.push(pb.varint()? as i64);
    }
    Ok(())
}
fn push_f32s(pb: &mut Pb, wt: u8, out: &mut Vec<f32>) -> Result<(), String> {
    if wt == 2 {
        let b = pb.bytes()?;
        out.extend(b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())));
    } else {
        out.push(f32::from_bits(pb.fixed32()?));
    }
    Ok(())
}

fn parse_tensor(b: &[u8]) -> Result<(String, T), String> {
    let mut pb = Pb::new(b);
    let (mut dims, mut dtype, mut name) = (vec![], 1i64, String::new());
    let (mut fdata, mut idata, mut raw): (Vec<f32>, Vec<i64>, Option<&[u8]>) = (vec![], vec![], None);
    while pb.more() {
        let (f, wt) = pb.key()?;
        match f {
            1 => push_i64s(&mut pb, wt, &mut dims)?,
            2 => dtype = pb.varint()? as i64,
            4 => push_f32s(&mut pb, wt, &mut fdata)?,
            5 | 7 => push_i64s(&mut pb, wt, &mut idata)?,
            8 => name = s(pb.bytes()?),
            9 => raw = Some(pb.bytes()?),
            _ => pb.skip(wt)?,
        }
    }
    let shape: Vec<usize> = dims.iter().map(|&d| d as usize).collect();
    let n: usize = shape.iter().product();
    let t = match dtype {
        1 => {
            let f = match raw {
                Some(r) => r.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
                None => fdata,
            };
            T { shape, f, i: None }
        }
        6 | 7 => {
            let iv: Vec<i64> = match raw {
                Some(r) if dtype == 7 => r.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect(),
                Some(r) => r.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap()) as i64).collect(),
                None => idata,
            };
            T { shape, f: iv.iter().map(|&v| v as f32).collect(), i: Some(iv) }
        }
        10 => {
            let r = raw.ok_or_else(|| format!("onnx: float16 tensor {name} without raw data"))?;
            T { shape, f: r.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(), i: None }
        }
        d => return Err(format!("onnx: tensor {name} has unsupported data type {d}")),
    };
    if t.f.len() != n {
        return Err(format!("onnx: tensor {name}: {} values for shape {:?}", t.f.len(), t.shape));
    }
    Ok((name, t))
}

/// IEEE 754 half -> single precision.
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if man == 0 {
            sign
        } else {
            // subnormal: renormalise
            let mut e = 113u32;
            let mut m = man;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (man << 13)
    } else {
        sign | ((exp + 112) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

fn parse_attr(b: &[u8]) -> Result<(String, Attr), String> {
    let mut pb = Pb::new(b);
    let mut name = String::new();
    let (mut f, mut i, mut st, mut t, mut fs, mut is) = (None, None, None, None, vec![], vec![]);
    let mut ty = 0;
    while pb.more() {
        let (fl, wt) = pb.key()?;
        match fl {
            1 => name = s(pb.bytes()?),
            2 => f = Some(f32::from_bits(pb.fixed32()?)),
            3 => i = Some(pb.varint()? as i64),
            4 => st = Some(s(pb.bytes()?)),
            5 => t = Some(parse_tensor(pb.bytes()?)?.1),
            7 => push_f32s(&mut pb, wt, &mut fs)?,
            8 => push_i64s(&mut pb, wt, &mut is)?,
            20 => ty = pb.varint()?,
            _ => pb.skip(wt)?,
        }
    }
    // AttributeType: 1 FLOAT, 2 INT, 3 STRING, 4 TENSOR, 6 FLOATS, 7 INTS
    let a = match ty {
        1 => Attr::F(f.unwrap_or(0.0)),
        2 => Attr::I(i.unwrap_or(0)),
        3 => Attr::S(st.unwrap_or_default()),
        4 => Attr::T(t.ok_or("onnx: tensor attribute without tensor")?),
        6 => Attr::Fs(fs),
        7 => Attr::Is(is),
        _ => {
            if let Some(t) = t {
                Attr::T(t)
            } else if !is.is_empty() {
                Attr::Is(is)
            } else if let Some(i) = i {
                Attr::I(i)
            } else if let Some(f) = f {
                Attr::F(f)
            } else {
                Attr::Fs(fs)
            }
        }
    };
    Ok((name, a))
}

fn parse_node(b: &[u8]) -> Result<Node, String> {
    let mut pb = Pb::new(b);
    let mut n = Node { op: String::new(), inputs: vec![], outputs: vec![], attrs: HashMap::new() };
    while pb.more() {
        let (f, wt) = pb.key()?;
        match f {
            1 => n.inputs.push(s(pb.bytes()?)),
            2 => n.outputs.push(s(pb.bytes()?)),
            4 => n.op = s(pb.bytes()?),
            5 => {
                let (k, a) = parse_attr(pb.bytes()?)?;
                n.attrs.insert(k, a);
            }
            7 => {
                // domain: only the default domain is supported
                let d = s(pb.bytes()?);
                if !d.is_empty() && d != "ai.onnx" {
                    return Err(format!("onnx: operator domain {d} is not supported"));
                }
            }
            _ => pb.skip(wt)?,
        }
    }
    Ok(n)
}

fn value_info_name(b: &[u8]) -> Result<String, String> {
    let mut pb = Pb::new(b);
    while pb.more() {
        let (f, wt) = pb.key()?;
        if f == 1 {
            return Ok(s(pb.bytes()?));
        }
        pb.skip(wt)?;
    }
    Ok(String::new())
}

impl Model {
    pub fn parse(buf: &[u8]) -> Result<Model, String> {
        let mut pb = Pb::new(buf);
        let mut graph = None;
        let mut opset = 0i64;
        while pb.more() {
            let (f, wt) = pb.key()?;
            match f {
                7 => graph = Some(pb.bytes()?),
                8 => {
                    // OperatorSetIdProto {domain=1, version=2}
                    let mut q = Pb::new(pb.bytes()?);
                    let (mut dom, mut ver) = (String::new(), 0);
                    while q.more() {
                        let (g, w) = q.key()?;
                        match g {
                            1 => dom = s(q.bytes()?),
                            2 => ver = q.varint()? as i64,
                            _ => q.skip(w)?,
                        }
                    }
                    if dom.is_empty() || dom == "ai.onnx" {
                        opset = ver;
                    }
                }
                _ => pb.skip(wt)?,
            }
        }
        let g = graph.ok_or("onnx: no graph (not an ONNX model?)")?;
        let mut pb = Pb::new(g);
        let mut m = Model { nodes: vec![], inits: HashMap::new(), inputs: vec![], outputs: vec![], opset, producer: HashMap::new() };
        while pb.more() {
            let (f, wt) = pb.key()?;
            match f {
                1 => m.nodes.push(parse_node(pb.bytes()?)?),
                5 => {
                    let (k, t) = parse_tensor(pb.bytes()?)?;
                    m.inits.insert(k, t);
                }
                11 => m.inputs.push(value_info_name(pb.bytes()?)?),
                12 => m.outputs.push(value_info_name(pb.bytes()?)?),
                _ => pb.skip(wt)?,
            }
        }
        m.inputs.retain(|n| !m.inits.contains_key(n));
        for (i, n) in m.nodes.iter().enumerate() {
            for o in &n.outputs {
                m.producer.insert(o.clone(), i);
            }
        }
        Ok(m)
    }

    /// Whether some node of the graph produces `name`.
    pub fn produces(&self, name: &str) -> bool {
        self.producer.contains_key(name)
    }

    /// An initialiser (weight) by name.
    pub fn initializer(&self, name: &str) -> Option<&T> {
        self.inits.get(name)
    }

    pub fn n_params(&self) -> usize {
        self.inits.values().map(|t| t.numel()).sum()
    }

    /// Evaluate the graph. `feeds` may hold graph inputs or any intermediate
    /// value; only the nodes needed for `wanted` are run. Returns the wanted
    /// values (in order).
    pub fn run(&self, feeds: HashMap<String, T>, wanted: &[&str]) -> Result<Vec<T>, String> {
        let mut vals = feeds;
        // nodes needed: walk back from wanted
        let mut need = vec![false; self.nodes.len()];
        let mut stack: Vec<String> = wanted.iter().map(|s| s.to_string()).collect();
        while let Some(v) = stack.pop() {
            if vals.contains_key(&v) || self.inits.contains_key(&v) || v.is_empty() {
                continue;
            }
            let &ni = self.producer.get(&v).ok_or_else(|| format!("onnx: value {v} is neither fed nor produced"))?;
            if !need[ni] {
                need[ni] = true;
                stack.extend(self.nodes[ni].inputs.iter().cloned());
            }
        }
        // nodes are stored in topological order (required by the ONNX spec)
        for (ni, n) in self.nodes.iter().enumerate() {
            if !need[ni] || n.outputs.iter().all(|o| vals.contains_key(o)) {
                continue;
            }
            let ins: Vec<Option<&T>> = n.inputs.iter().map(|k| if k.is_empty() { None } else { vals.get(k).or_else(|| self.inits.get(k)) }).collect();
            if ins.iter().zip(&n.inputs).any(|(t, k)| t.is_none() && !k.is_empty()) {
                return Err(format!("onnx: {} node is missing an input", n.op));
            }
            let out = self.exec(n, &ins).map_err(|e| format!("onnx {} ({}): {e}", n.op, n.outputs.first().cloned().unwrap_or_default()))?;
            vals.insert(n.outputs[0].clone(), out);
        }
        wanted.iter().map(|w| vals.get(*w).or_else(|| self.inits.get(*w)).cloned().ok_or_else(|| format!("onnx: {w} not computed"))).collect()
    }

    fn exec(&self, n: &Node, x: &[Option<&T>]) -> Result<T, String> {
        let a = |k: &str| n.attrs.get(k);
        let ai = |k: &str, d: i64| match a(k) {
            Some(Attr::I(v)) => *v,
            _ => d,
        };
        let af = |k: &str, d: f32| match a(k) {
            Some(Attr::F(v)) => *v,
            _ => d,
        };
        let ais = |k: &str| match a(k) {
            Some(Attr::Is(v)) => Some(v.clone()),
            _ => None,
        };
        let x0 = || x[0].ok_or("missing input");
        Ok(match n.op.as_str() {
            "Constant" => match a("value") {
                Some(Attr::T(t)) => t.clone(),
                Some(Attr::F(f)) => T::new(vec![], vec![*f]),
                Some(Attr::Fs(f)) => T::new(vec![f.len()], f.clone()),
                Some(Attr::I(i)) => T { shape: vec![], f: vec![*i as f32], i: Some(vec![*i]) },
                Some(Attr::Is(i)) => T { shape: vec![i.len()], f: i.iter().map(|&v| v as f32).collect(), i: Some(i.clone()) },
                _ => return Err("Constant without value".into()),
            },
            "Relu" => map(x0()?, |v| v.max(0.0)),
            "Neg" => map(x0()?, |v| -v),
            "LeakyRelu" => {
                let al = af("alpha", 0.01);
                map(x0()?, move |v| if v < 0.0 { v * al } else { v })
            }
            "Add" => binary(x0()?, x[1].ok_or("missing B")?, |p, q| p + q)?,
            "Mul" => binary(x0()?, x[1].ok_or("missing B")?, |p, q| p * q)?,
            "Sub" => binary(x0()?, x[1].ok_or("missing B")?, |p, q| p - q)?,
            "Div" => binary(x0()?, x[1].ok_or("missing B")?, |p, q| p / q)?,
            "Transpose" => {
                let t = x0()?;
                let perm: Vec<usize> = ais("perm").map(|p| p.iter().map(|&v| v as usize).collect()).unwrap_or_else(|| (0..t.shape.len()).rev().collect());
                transpose(t, &perm)
            }
            "Reshape" => {
                let t = x0()?;
                let tgt = x[1].ok_or("missing shape")?.ints();
                let allowzero = ai("allowzero", 0) != 0;
                let mut shape: Vec<i64> = tgt.iter().enumerate().map(|(i, &d)| if d == 0 && !allowzero { t.shape[i] as i64 } else { d }).collect();
                let known: i64 = shape.iter().filter(|&&d| d >= 0).product();
                if let Some(p) = shape.iter().position(|&d| d == -1) {
                    shape[p] = t.numel() as i64 / known.max(1);
                }
                let shape: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
                if shape.iter().product::<usize>() != t.numel() {
                    return Err(format!("cannot reshape {:?} to {:?}", t.shape, shape));
                }
                T { shape, f: t.f.clone(), i: t.i.clone() }
            }
            "Flatten" => {
                let t = x0()?;
                let ax = norm_axis(ai("axis", 1), t.shape.len() + 1);
                let r: usize = t.shape[..ax].iter().product();
                T { shape: vec![r, t.numel() / r.max(1)], f: t.f.clone(), i: t.i.clone() }
            }
            "Unsqueeze" => {
                let t = x0()?;
                let axes = if self.opset >= 13 { x.get(1).and_then(|v| *v).map(|v| v.ints()).ok_or("Unsqueeze: no axes")? } else { ais("axes").ok_or("Unsqueeze: no axes")? };
                let r = t.shape.len() + axes.len();
                let mut ax: Vec<usize> = axes.iter().map(|&v| norm_axis(v, r)).collect();
                ax.sort();
                let mut shape = t.shape.clone();
                for a in ax {
                    shape.insert(a, 1);
                }
                T { shape, f: t.f.clone(), i: t.i.clone() }
            }
            "Squeeze" => {
                let t = x0()?;
                let axes = if self.opset >= 13 { x.get(1).and_then(|v| *v).map(|v| v.ints()) } else { ais("axes") };
                let r = t.shape.len();
                let shape: Vec<usize> = match axes {
                    Some(ax) => {
                        let ax: Vec<usize> = ax.iter().map(|&v| norm_axis(v, r)).collect();
                        t.shape.iter().enumerate().filter(|(i, _)| !ax.contains(i)).map(|(_, &d)| d).collect()
                    }
                    None => t.shape.iter().cloned().filter(|&d| d != 1).collect(),
                };
                T { shape, f: t.f.clone(), i: t.i.clone() }
            }
            "Concat" => {
                let ts: Vec<&T> = x.iter().map(|v| v.ok_or("missing input")).collect::<Result<_, _>>()?;
                concat(&ts, norm_axis(ai("axis", 0), ts[0].shape.len()))?
            }
            "Conv" => {
                let t = x0()?;
                let w = x[1].ok_or("missing W")?;
                let b = x.get(2).and_then(|v| *v);
                if ai("group", 1) != 1 {
                    return Err("grouped Conv is not supported".into());
                }
                if let Some(d) = ais("dilations") {
                    if d.iter().any(|&v| v != 1) {
                        return Err("dilated Conv is not supported".into());
                    }
                }
                if let Some(Attr::S(p)) = a("auto_pad") {
                    if p != "NOTSET" {
                        return Err(format!("Conv auto_pad {p} is not supported"));
                    }
                }
                let st = ais("strides").unwrap_or(vec![1, 1]);
                let pd = ais("pads").unwrap_or(vec![0, 0, 0, 0]);
                conv2d(t, w, b, [st[0] as usize, st[1] as usize], [pd[0] as usize, pd[1] as usize, pd[2] as usize, pd[3] as usize])?
            }
            "MaxPool" => {
                let t = x0()?;
                let k = ais("kernel_shape").ok_or("MaxPool: kernel_shape")?;
                let st = ais("strides").unwrap_or(vec![1, 1]);
                let pd = ais("pads").unwrap_or(vec![0, 0, 0, 0]);
                if pd.iter().any(|&p| p != 0) || ai("ceil_mode", 0) != 0 {
                    return Err("padded MaxPool is not supported".into());
                }
                maxpool(t, [k[0] as usize, k[1] as usize], [st[0] as usize, st[1] as usize])?
            }
            "BatchNormalization" => {
                let t = x0()?;
                let g = |i: usize| x.get(i).and_then(|v| *v).ok_or("BatchNormalization input");
                let (sc, bi, mu, var) = (g(1)?, g(2)?, g(3)?, g(4)?);
                let eps = af("epsilon", 1e-5);
                let c = t.shape[1];
                let inner: usize = t.shape[2..].iter().product();
                let mut f = t.f.clone();
                for (k, v) in f.iter_mut().enumerate() {
                    let ch = (k / inner) % c;
                    *v = (*v - mu.f[ch]) / (var.f[ch] + eps).sqrt() * sc.f[ch] + bi.f[ch];
                }
                T::new(t.shape.clone(), f)
            }
            "MatMul" => {
                let (p, q) = (x0()?, x[1].ok_or("missing B")?);
                if p.shape.len() != 2 || q.shape.len() != 2 || p.shape[1] != q.shape[0] {
                    return Err(format!("MatMul {:?} x {:?} is not supported", p.shape, q.shape));
                }
                let (m, k, nn) = (p.shape[0], p.shape[1], q.shape[1]);
                let mut c = vec![0f32; m * nn];
                super::ops::gemm(&p.f, &q.f, &mut c, m, k, nn, false);
                T::new(vec![m, nn], c)
            }
            "Softmax" => {
                let t = x0()?;
                let r = t.shape.len();
                let ax = norm_axis(ai("axis", if self.opset >= 13 { -1 } else { 1 }), r);
                let mut f = t.f.clone();
                if self.opset >= 13 {
                    let inner: usize = t.shape[ax + 1..].iter().product();
                    let d = t.shape[ax];
                    let outer = t.numel() / (d * inner).max(1);
                    for o in 0..outer {
                        for i in 0..inner {
                            let idx = |j: usize| (o * d + j) * inner + i;
                            let mx = (0..d).map(|j| f[idx(j)]).fold(f32::NEG_INFINITY, f32::max);
                            let mut s = 0.0;
                            for j in 0..d {
                                f[idx(j)] = (f[idx(j)] - mx).exp();
                                s += f[idx(j)];
                            }
                            for j in 0..d {
                                f[idx(j)] /= s;
                            }
                        }
                    }
                } else {
                    // opset < 13: coerce to 2D at `axis`
                    let d: usize = t.shape[ax..].iter().product();
                    super::ops::softmax_rows(&mut f, d);
                }
                T::new(t.shape.clone(), f)
            }
            "ReduceMean" => {
                let t = x0()?;
                let r = t.shape.len();
                let axes = ais("axes").map(|v| v.iter().map(|&a| norm_axis(a, r)).collect::<Vec<_>>()).unwrap_or_else(|| (0..r).collect());
                let keep = ai("keepdims", 1) != 0;
                let oshape_k: Vec<usize> = t.shape.iter().enumerate().map(|(i, &d)| if axes.contains(&i) { 1 } else { d }).collect();
                let on: usize = oshape_k.iter().product();
                let cnt = (t.numel() / on.max(1)) as f32;
                let mut out = vec![0f32; on];
                let ost = strides(&oshape_k);
                let mut idx = vec![0usize; r];
                for v in &t.f {
                    let mut o = 0;
                    for i in 0..r {
                        if !axes.contains(&i) {
                            o += idx[i] * ost[i];
                        }
                    }
                    out[o] += *v;
                    inc(&mut idx, &t.shape);
                }
                out.iter_mut().for_each(|v| *v /= cnt);
                let shape = if keep { oshape_k } else { t.shape.iter().enumerate().filter(|(i, _)| !axes.contains(i)).map(|(_, &d)| d).collect() };
                T::new(shape, out)
            }
            "Identity" | "Dropout" => x0()?.clone(),
            op => return Err(format!("operator {op} is not supported")),
        })
    }
}

fn norm_axis(a: i64, r: usize) -> usize {
    if a < 0 { (a + r as i64) as usize } else { a as usize }
}
fn strides(shape: &[usize]) -> Vec<usize> {
    let mut s = vec![1; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        s[i] = s[i + 1] * shape[i + 1];
    }
    s
}
fn inc(idx: &mut [usize], shape: &[usize]) {
    for i in (0..shape.len()).rev() {
        idx[i] += 1;
        if idx[i] < shape[i] {
            return;
        }
        idx[i] = 0;
    }
}
fn map(t: &T, f: impl Fn(f32) -> f32 + Sync) -> T {
    T::new(t.shape.clone(), t.f.iter().map(|&v| f(v)).collect())
}

fn binary(a: &T, b: &T, f: impl Fn(f32, f32) -> f32) -> Result<T, String> {
    if a.shape == b.shape {
        return Ok(T::new(a.shape.clone(), a.f.iter().zip(&b.f).map(|(&p, &q)| f(p, q)).collect()));
    }
    let r = a.shape.len().max(b.shape.len());
    let pad = |s: &[usize]| -> Vec<usize> { std::iter::repeat(1).take(r - s.len()).chain(s.iter().cloned()).collect() };
    let (sa, sb) = (pad(&a.shape), pad(&b.shape));
    let mut out = vec![0usize; r];
    for i in 0..r {
        out[i] = match (sa[i], sb[i]) {
            (x, y) if x == y => x,
            (1, y) => y,
            (x, 1) => x,
            (x, y) => return Err(format!("cannot broadcast {x} and {y}")),
        };
    }
    let (ta, tb) = (strides(&sa), strides(&sb));
    let ea: Vec<usize> = (0..r).map(|i| if sa[i] == 1 { 0 } else { ta[i] }).collect();
    let eb: Vec<usize> = (0..r).map(|i| if sb[i] == 1 { 0 } else { tb[i] }).collect();
    let n: usize = out.iter().product();
    let mut res = Vec::with_capacity(n);
    let mut idx = vec![0usize; r];
    let (mut ia, mut ib) = (0usize, 0usize);
    for _ in 0..n {
        res.push(f(a.f[ia], b.f[ib]));
        // increment multi-index and offsets
        for i in (0..r).rev() {
            idx[i] += 1;
            ia += ea[i];
            ib += eb[i];
            if idx[i] < out[i] {
                break;
            }
            ia -= ea[i] * out[i];
            ib -= eb[i] * out[i];
            idx[i] = 0;
        }
    }
    Ok(T::new(out, res))
}

fn transpose(t: &T, perm: &[usize]) -> T {
    let r = t.shape.len();
    let shape: Vec<usize> = perm.iter().map(|&p| t.shape[p]).collect();
    let ist = strides(&t.shape);
    let st: Vec<usize> = perm.iter().map(|&p| ist[p]).collect();
    let n = t.numel();
    let mut f = Vec::with_capacity(n);
    let mut idx = vec![0usize; r];
    let mut off = 0usize;
    for _ in 0..n {
        f.push(t.f[off]);
        for i in (0..r).rev() {
            idx[i] += 1;
            off += st[i];
            if idx[i] < shape[i] {
                break;
            }
            off -= st[i] * shape[i];
            idx[i] = 0;
        }
    }
    let iv = t.i.as_ref().map(|_| f.iter().map(|&v| v as i64).collect());
    T { shape, f, i: iv }
}

fn concat(ts: &[&T], ax: usize) -> Result<T, String> {
    let r = ts[0].shape.len();
    for t in ts {
        if t.shape.len() != r || (0..r).any(|i| i != ax && t.shape[i] != ts[0].shape[i]) {
            return Err(format!("cannot concat {:?} and {:?}", ts[0].shape, t.shape));
        }
    }
    let outer: usize = ts[0].shape[..ax].iter().product();
    let inner: usize = ts[0].shape[ax + 1..].iter().product();
    let mut shape = ts[0].shape.clone();
    shape[ax] = ts.iter().map(|t| t.shape[ax]).sum();
    let mut f = Vec::with_capacity(shape.iter().product());
    for o in 0..outer {
        for t in ts {
            let blk = t.shape[ax] * inner;
            f.extend_from_slice(&t.f[o * blk..(o + 1) * blk]);
        }
    }
    let iv = if ts.iter().all(|t| t.i.is_some()) { Some(f.iter().map(|&v| v as i64).collect()) } else { None };
    Ok(T { shape, f, i: iv })
}

/// NCHW convolution (group 1, no dilation) by im2col + GEMM, one image at a time.
fn conv2d(x: &T, w: &T, b: Option<&T>, st: [usize; 2], pd: [usize; 4]) -> Result<T, String> {
    if x.shape.len() != 4 || w.shape.len() != 4 || x.shape[1] != w.shape[1] {
        return Err(format!("Conv {:?} with weight {:?}", x.shape, w.shape));
    }
    let (nb, c, h, wd) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
    let (m, kh, kw) = (w.shape[0], w.shape[2], w.shape[3]);
    let oh = (h + pd[0] + pd[2] - kh) / st[0] + 1;
    let ow = (wd + pd[1] + pd[3] - kw) / st[1] + 1;
    let (kk, nn) = (c * kh * kw, oh * ow);
    let mut out = vec![0f32; nb * m * nn];
    let mut col = vec![0f32; kk * nn];
    use rayon::prelude::*;
    for bi in 0..nb {
        let xi = &x.f[bi * c * h * wd..(bi + 1) * c * h * wd];
        col.par_chunks_mut(nn).enumerate().for_each(|(row, cr)| {
            let ci = row / (kh * kw);
            let ky = (row / kw) % kh;
            let kx = row % kw;
            for oy in 0..oh {
                let iy = (oy * st[0] + ky) as isize - pd[0] as isize;
                for ox in 0..ow {
                    let ix = (ox * st[1] + kx) as isize - pd[1] as isize;
                    cr[oy * ow + ox] = if iy >= 0 && (iy as usize) < h && ix >= 0 && (ix as usize) < wd { xi[ci * h * wd + iy as usize * wd + ix as usize] } else { 0.0 };
                }
            }
        });
        let o = &mut out[bi * m * nn..(bi + 1) * m * nn];
        super::ops::gemm(&w.f, &col, o, m, kk, nn, false);
        if let Some(b) = b {
            for (mi, row) in o.chunks_mut(nn).enumerate() {
                row.iter_mut().for_each(|v| *v += b.f[mi]);
            }
        }
    }
    Ok(T::new(vec![nb, m, oh, ow], out))
}

fn maxpool(x: &T, k: [usize; 2], st: [usize; 2]) -> Result<T, String> {
    if x.shape.len() != 4 {
        return Err(format!("MaxPool on {:?}", x.shape));
    }
    let (nb, c, h, w) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
    let oh = (h - k[0]) / st[0] + 1;
    let ow = (w - k[1]) / st[1] + 1;
    let mut out = vec![0f32; nb * c * oh * ow];
    for p in 0..nb * c {
        let xi = &x.f[p * h * w..(p + 1) * h * w];
        for oy in 0..oh {
            for ox in 0..ow {
                let mut mx = f32::NEG_INFINITY;
                for ky in 0..k[0] {
                    for kx in 0..k[1] {
                        mx = mx.max(xi[(oy * st[0] + ky) * w + ox * st[1] + kx]);
                    }
                }
                out[p * oh * ow + oy * ow + ox] = mx;
            }
        }
    }
    Ok(T::new(vec![nb, c, oh, ow], out))
}
