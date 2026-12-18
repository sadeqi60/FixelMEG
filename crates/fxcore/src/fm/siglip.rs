//! SigLIP image–text encoders in Rust, for Google's **MedSigLIP**
//! (`google/medsiglip-448`, Health AI Developer Foundations terms): a 400M
//! parameter ViT (448 px, 14 px patches, 1024 tokens) and a 400M parameter
//! text transformer (64 tokens) trained to put medical images and their
//! descriptions in one embedding space.
//!
//! Matches Hugging Face `transformers` `SiglipModel` (pre-LN encoder blocks,
//! tanh GELU, multi-head attention pooling for images, last-token pooling and
//! a linear head for text, sigmoid scores `exp(s) cos + b`) and its
//! SentencePiece Unigram tokenizer (lower case, ASCII punctuation removed,
//! byte fallback).
//!
//! Weights arrive one tensor at a time (`Builder::put`), so the browser can
//! stream them out of the Hub's safetensors file without ever holding two
//! copies; linear weights are kept transposed and, by default, as f16 (the
//! checkpoint is f32: 3.5 GB would not fit next to everything else in a
//! 4 GB WebAssembly memory). `Precision::F32` keeps the exact weights for
//! validation.

use super::ops::{attention, gelu_tanh, gemm, layer_norm};
use half::f16;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Size of one tower (`vision_config` or `text_config`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TowerCfg {
    pub hidden: usize,
    pub inter: usize,
    pub layers: usize,
    pub heads: usize,
    pub eps: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Config {
    pub vision: TowerCfg,
    pub text: TowerCfg,
    pub image_size: usize,
    pub patch: usize,
    pub vocab: usize,
    pub max_pos: usize,
    pub proj: usize,
}

impl Config {
    /// From a Hugging Face `config.json` (defaults of `SiglipConfig`).
    pub fn from_json(s: &str) -> Result<Config, String> {
        let v: serde_json::Value = serde_json::from_str(s).map_err(|e| format!("config.json: {e}"))?;
        let g = |o: &serde_json::Value, k: &str, d: u64| o.get(k).and_then(|x| x.as_u64()).unwrap_or(d) as usize;
        let tower = |o: &serde_json::Value| TowerCfg {
            hidden: g(o, "hidden_size", 768),
            inter: g(o, "intermediate_size", 3072),
            layers: g(o, "num_hidden_layers", 12),
            heads: g(o, "num_attention_heads", 12),
            eps: o.get("layer_norm_eps").and_then(|x| x.as_f64()).unwrap_or(1e-6) as f32,
        };
        let vc = v.get("vision_config").cloned().unwrap_or_default();
        let tc = v.get("text_config").cloned().unwrap_or_default();
        let text = tower(&tc);
        Ok(Config {
            vision: tower(&vc),
            image_size: g(&vc, "image_size", 224),
            patch: g(&vc, "patch_size", 16),
            vocab: g(&tc, "vocab_size", 32000),
            max_pos: g(&tc, "max_position_embeddings", 64),
            proj: g(&tc, "projection_size", text.hidden as u64),
            text,
        })
    }
    pub fn tokens(&self) -> usize {
        (self.image_size / self.patch).pow(2)
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Precision {
    F16,
    F32,
}

/// A weight matrix stored transposed (in x out), in f16 or f32.
#[derive(Clone)]
pub enum Store {
    F32(Vec<f32>),
    F16(Vec<f16>),
}

impl Store {
    fn new(v: Vec<f32>, p: Precision) -> Store {
        match p {
            Precision::F32 => Store::F32(v),
            Precision::F16 => Store::F16(v.into_iter().map(f16::from_f32).collect()),
        }
    }
    pub fn len(&self) -> usize {
        match self {
            Store::F32(v) => v.len(),
            Store::F16(v) => v.len(),
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// The values as f32 (borrowed when already f32).
    pub fn f32(&self) -> std::borrow::Cow<'_, [f32]> {
        match self {
            Store::F32(v) => std::borrow::Cow::Borrowed(v),
            Store::F16(v) => {
                let mut o = vec![0.0f32; v.len()];
                o.par_chunks_mut(4096).zip(v.par_chunks(4096)).for_each(|(a, b)| {
                    for (x, y) in a.iter_mut().zip(b) {
                        *x = y.to_f32();
                    }
                });
                std::borrow::Cow::Owned(o)
            }
        }
    }
    /// Raw f16 bits (converted when stored as f32): what the GPU uploads.
    pub fn f16_bits(&self) -> Vec<u16> {
        match self {
            Store::F32(v) => v.iter().map(|x| f16::from_f32(*x).to_bits()).collect(),
            Store::F16(v) => v.iter().map(|x| x.to_bits()).collect(),
        }
    }
}

#[derive(Clone)]
pub struct Lin {
    pub wt: Store,
    pub b: Vec<f32>,
    pub d_in: usize,
    pub d_out: usize,
}

impl Lin {
    pub fn forward(&self, x: &[f32], rows: usize) -> Vec<f32> {
        let w = self.wt.f32();
        let mut y = vec![0.0f32; rows * self.d_out];
        gemm(x, &w, &mut y, rows, self.d_in, self.d_out, false);
        let b = &self.b;
        y.par_chunks_mut(self.d_out).for_each(|r| r.iter_mut().zip(b).for_each(|(v, bb)| *v += bb));
        y
    }
}

#[derive(Clone)]
pub struct Norm {
    pub w: Vec<f32>,
    pub b: Vec<f32>,
}

#[derive(Clone)]
pub struct Block {
    pub ln1: Norm,
    /// q, k, v fused: (d x 3d)
    pub qkv: Lin,
    pub o: Lin,
    pub ln2: Norm,
    pub fc1: Lin,
    pub fc2: Lin,
}

/// Pre-LN transformer encoder over `nseq` sequences of `n` tokens.
fn encoder(blocks: &[Block], x: &mut Vec<f32>, nseq: usize, n: usize, c: &TowerCfg, progress: &mut dyn FnMut(usize)) {
    let d = c.hidden;
    let hd = d / c.heads;
    let rows = nseq * n;
    for (li, b) in blocks.iter().enumerate() {
        let h = layer_norm(x, Some(&b.ln1.w), Some(&b.ln1.b), d, c.eps);
        let qkv = b.qkv.forward(&h, rows);
        let mut att = vec![0.0f32; rows * d];
        for s in 0..nseq {
            let mut q = vec![0.0f32; n * d];
            let mut k = vec![0.0f32; n * d];
            let mut v = vec![0.0f32; n * d];
            for i in 0..n {
                let r = &qkv[(s * n + i) * 3 * d..(s * n + i + 1) * 3 * d];
                q[i * d..(i + 1) * d].copy_from_slice(&r[..d]);
                k[i * d..(i + 1) * d].copy_from_slice(&r[d..2 * d]);
                v[i * d..(i + 1) * d].copy_from_slice(&r[2 * d..]);
            }
            let a = attention(&q, &k, &v, n, c.heads, hd);
            att[s * n * d..(s + 1) * n * d].copy_from_slice(&a);
        }
        let o = b.o.forward(&att, rows);
        x.par_iter_mut().zip(o.par_iter()).for_each(|(a, b)| *a += b);
        let h = layer_norm(x, Some(&b.ln2.w), Some(&b.ln2.b), d, c.eps);
        let mut m = b.fc1.forward(&h, rows);
        m.par_iter_mut().for_each(|v| *v = gelu_tanh(*v));
        let m = b.fc2.forward(&m, rows);
        x.par_iter_mut().zip(m.par_iter()).for_each(|(a, b)| *a += b);
        progress(li + 1);
    }
}

#[derive(Clone)]
pub struct Vision {
    pub patch: Lin,
    pub pos: Vec<f32>,
    pub blocks: Vec<Block>,
    pub post: Norm,
    pub probe: Vec<f32>,
    pub head_q: Lin,
    pub head_kv: Lin,
    pub head_o: Lin,
    pub head_ln: Norm,
    pub head_fc1: Lin,
    pub head_fc2: Lin,
}

#[derive(Clone)]
pub struct Text {
    pub tok: Store,
    pub pos: Vec<f32>,
    pub blocks: Vec<Block>,
    pub fin: Norm,
    pub head: Lin,
}

pub struct Siglip {
    pub cfg: Config,
    pub vision: Option<Vision>,
    pub text: Option<Text>,
    pub logit_scale: f32,
    pub logit_bias: f32,
    pub tokenizer: Option<Tokenizer>,
}

/// Image patches (B, 3, H, W) → rows (B*N, 3*p*p) in the conv-weight order.
pub fn patchify(pix: &[f32], b: usize, size: usize, p: usize) -> Vec<f32> {
    let g = size / p;
    let k = 3 * p * p;
    let mut out = vec![0.0f32; b * g * g * k];
    out.par_chunks_mut(k).enumerate().for_each(|(r, row)| {
        let (bi, t) = (r / (g * g), r % (g * g));
        let (gy, gx) = (t / g, t % g);
        for c in 0..3 {
            for ky in 0..p {
                let src = ((bi * 3 + c) * size + gy * p + ky) * size + gx * p;
                row[(c * p + ky) * p..(c * p + ky + 1) * p].copy_from_slice(&pix[src..src + p]);
            }
        }
    });
    out
}

impl Vision {
    /// Encoder input: patch embeddings + position embeddings (B*N, D).
    pub fn embed(&self, pix: &[f32], b: usize, cfg: &Config) -> Vec<f32> {
        let n = cfg.tokens();
        let d = cfg.vision.hidden;
        let pt = patchify(pix, b, cfg.image_size, cfg.patch);
        let mut x = self.patch.forward(&pt, b * n);
        x.par_chunks_mut(n * d).for_each(|s| s.iter_mut().zip(&self.pos).for_each(|(a, p)| *a += p));
        x
    }

    /// Attention-pooling head on the post-LN tokens of each image → (B, D).
    pub fn pool(&self, x: &[f32], b: usize, cfg: &Config) -> Vec<f32> {
        let n = cfg.tokens();
        let kv = self.head_kv.forward(x, b * n);
        self.pool_kv(&kv, b, cfg)
    }

    /// The rest of the pooling head given its keys and values (B*N, 2D):
    /// the GPU path computes those and hands them back here.
    pub fn pool_kv(&self, kv: &[f32], b: usize, cfg: &Config) -> Vec<f32> {
        let n = cfg.tokens();
        let c = &cfg.vision;
        let d = c.hidden;
        let hd = d / c.heads;
        let q = self.head_q.forward(&self.probe, 1);
        let scale = 1.0 / (hd as f32).sqrt();
        let mut att = vec![0.0f32; b * d];
        att.par_chunks_mut(d).enumerate().for_each(|(bi, out)| {
            for h in 0..c.heads {
                let mut s = vec![0.0f32; n];
                for (i, si) in s.iter_mut().enumerate() {
                    let kr = &kv[(bi * n + i) * 2 * d + h * hd..(bi * n + i) * 2 * d + (h + 1) * hd];
                    *si = q[h * hd..(h + 1) * hd].iter().zip(kr).map(|(a, b)| a * b).sum::<f32>() * scale;
                }
                let m = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut t = 0.0f32;
                s.iter_mut().for_each(|v| {
                    *v = (*v - m).exp();
                    t += *v;
                });
                let o = &mut out[h * hd..(h + 1) * hd];
                for (i, si) in s.iter().enumerate() {
                    let vr = &kv[(bi * n + i) * 2 * d + d + h * hd..(bi * n + i) * 2 * d + d + (h + 1) * hd];
                    let w = si / t;
                    o.iter_mut().zip(vr).for_each(|(a, b)| *a += w * b);
                }
            }
        });
        let mut y = self.head_o.forward(&att, b);
        let h = layer_norm(&y, Some(&self.head_ln.w), Some(&self.head_ln.b), d, c.eps);
        let mut m = self.head_fc1.forward(&h, b);
        m.iter_mut().for_each(|v| *v = gelu_tanh(*v));
        let m = self.head_fc2.forward(&m, b);
        y.iter_mut().zip(&m).for_each(|(a, b)| *a += b);
        y
    }

    /// Pooled (un-normalised) image embeddings (B, D) of normalised pixels
    /// (B, 3, S, S) in [-1, 1].
    pub fn forward(&self, pix: &[f32], b: usize, cfg: &Config, progress: &mut dyn FnMut(usize)) -> Vec<f32> {
        let mut x = self.embed(pix, b, cfg);
        encoder(&self.blocks, &mut x, b, cfg.tokens(), &cfg.vision, progress);
        let x = layer_norm(&x, Some(&self.post.w), Some(&self.post.b), cfg.vision.hidden, cfg.vision.eps);
        self.pool(&x, b, cfg)
    }
}

impl Text {
    /// Pooled (un-normalised) text embeddings (B, proj) of token ids padded
    /// to `max_pos` (B, max_pos).
    pub fn forward(&self, ids: &[u32], b: usize, cfg: &Config) -> Vec<f32> {
        let n = cfg.max_pos;
        let d = cfg.text.hidden;
        let tok = self.tok.f32();
        let mut x = vec![0.0f32; b * n * d];
        for (r, &id) in ids.iter().enumerate() {
            let id = (id as usize).min(cfg.vocab - 1);
            let p = r % n;
            for j in 0..d {
                x[r * d + j] = tok[id * d + j] + self.pos[p * d + j];
            }
        }
        drop(tok);
        encoder(&self.blocks, &mut x, b, n, &cfg.text, &mut |_| {});
        let mut last = vec![0.0f32; b * d];
        for s in 0..b {
            last[s * d..(s + 1) * d].copy_from_slice(&x[(s * n + n - 1) * d..(s * n + n) * d]);
        }
        let last = layer_norm(&last, Some(&self.fin.w), Some(&self.fin.b), d, cfg.text.eps);
        self.head.forward(&last, b)
    }
}

pub fn l2norm(x: &mut [f32], d: usize) {
    for r in x.chunks_mut(d) {
        let n = r.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
        r.iter_mut().for_each(|v| *v /= n);
    }
}

// ---------------------------------------------------------------------------
// Streaming builder

/// Collects tensors one at a time and assembles the towers.
pub struct Builder {
    pub cfg: Config,
    pub prec: Precision,
    t: HashMap<String, (Vec<usize>, Vec<f32>)>,
    lins: HashMap<String, Lin>,
    pub n_params: usize,
}

pub fn decode(dtype: &str, b: &[u8]) -> Result<Vec<f32>, String> {
    Ok(match dtype {
        "F32" => b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
        "F16" => b.chunks_exact(2).map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
        "BF16" => b.chunks_exact(2).map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
        d => return Err(format!("MedSigLIP: unsupported dtype {d}")),
    })
}

/// Tensor names the vision tower needs (prefixes of the checkpoint keys).
pub const VISION_PREFIXES: [&str; 3] = ["vision_model.", "logit_scale", "logit_bias"];
pub const TEXT_PREFIXES: [&str; 3] = ["text_model.", "logit_scale", "logit_bias"];

impl Builder {
    pub fn new(cfg: Config, prec: Precision) -> Builder {
        Builder { cfg, prec, t: HashMap::new(), lins: HashMap::new(), n_params: 0 }
    }

    /// Add one tensor. Linear weights (2-D `*.weight` of projections and
    /// MLPs) are transposed and stored at the builder's precision at once;
    /// q/k/v are fused when the third arrives.
    pub fn put(&mut self, name: &str, dtype: &str, shape: &[usize], bytes: &[u8]) -> Result<(), String> {
        let v = decode(dtype, bytes)?;
        self.n_params += v.len();
        let is_lin = shape.len() == 2
            && name.ends_with(".weight")
            && (name.contains("_proj.") || name.contains(".fc1.") || name.contains(".fc2.") || name.ends_with("text_model.head.weight"));
        if is_lin {
            let (o, i) = (shape[0], shape[1]);
            let base = name.trim_end_matches(".weight");
            let wt = super::ops::transpose(&v, o, i);
            self.lins.insert(base.to_string(), Lin { wt: Store::new(wt, self.prec), b: vec![], d_in: i, d_out: o });
        } else if name.ends_with("token_embedding.weight") {
            self.lins.insert(name.to_string(), Lin { wt: Store::new(v, self.prec), b: vec![], d_in: shape[1], d_out: shape[0] });
        } else if name.ends_with("head.attention.in_proj_weight") {
            // (3D, D): q rows then k, v rows
            let d = shape[1];
            let base = name.trim_end_matches(".in_proj_weight");
            let q = super::ops::transpose(&v[..d * d], d, d);
            let kv = super::ops::transpose(&v[d * d..], 2 * d, d);
            self.lins.insert(format!("{base}.q"), Lin { wt: Store::new(q, self.prec), b: vec![], d_in: d, d_out: d });
            self.lins.insert(format!("{base}.kv"), Lin { wt: Store::new(kv, self.prec), b: vec![], d_in: d, d_out: 2 * d });
        } else if name.ends_with("patch_embedding.weight") {
            let o = shape[0];
            let i: usize = shape[1..].iter().product();
            let wt = super::ops::transpose(&v, o, i);
            self.lins.insert("vision_model.embeddings.patch_embedding".into(), Lin { wt: Store::new(wt, self.prec), b: vec![], d_in: i, d_out: o });
        } else {
            self.t.insert(name.to_string(), (shape.to_vec(), v));
        }
        Ok(())
    }

    fn vec(&mut self, k: &str) -> Result<Vec<f32>, String> {
        self.t.remove(k).map(|x| x.1).ok_or_else(|| format!("MedSigLIP: missing tensor {k}"))
    }
    fn norm(&mut self, k: &str) -> Result<Norm, String> {
        Ok(Norm { w: self.vec(&format!("{k}.weight"))?, b: self.vec(&format!("{k}.bias"))? })
    }
    fn lin(&mut self, k: &str) -> Result<Lin, String> {
        let mut l = self.lins.remove(k).ok_or_else(|| format!("MedSigLIP: missing tensor {k}.weight"))?;
        l.b = self.vec(&format!("{k}.bias"))?;
        Ok(l)
    }
    fn fuse(ls: Vec<Lin>, p: Precision) -> Lin {
        // transposed (in x out) stores side by side along out
        let d_in = ls[0].d_in;
        let d_out: usize = ls.iter().map(|l| l.d_out).sum();
        let mut w = vec![0.0f32; d_in * d_out];
        let mut off = 0;
        let mut b = Vec::with_capacity(d_out);
        for l in &ls {
            let lw = l.wt.f32();
            for i in 0..d_in {
                w[i * d_out + off..i * d_out + off + l.d_out].copy_from_slice(&lw[i * l.d_out..(i + 1) * l.d_out]);
            }
            off += l.d_out;
            b.extend_from_slice(&l.b);
        }
        Lin { wt: Store::new(w, p), b, d_in, d_out }
    }
    fn blocks(&mut self, pre: &str, n: usize) -> Result<Vec<Block>, String> {
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let p = format!("{pre}.encoder.layers.{i}");
            let q = self.lin(&format!("{p}.self_attn.q_proj"))?;
            let k = self.lin(&format!("{p}.self_attn.k_proj"))?;
            let v = self.lin(&format!("{p}.self_attn.v_proj"))?;
            out.push(Block {
                ln1: self.norm(&format!("{p}.layer_norm1"))?,
                qkv: Self::fuse(vec![q, k, v], self.prec),
                o: self.lin(&format!("{p}.self_attn.out_proj"))?,
                ln2: self.norm(&format!("{p}.layer_norm2"))?,
                fc1: self.lin(&format!("{p}.mlp.fc1"))?,
                fc2: self.lin(&format!("{p}.mlp.fc2"))?,
            });
        }
        Ok(out)
    }

    pub fn has_vision(&self) -> bool {
        self.t.contains_key("vision_model.post_layernorm.weight")
    }
    pub fn has_text(&self) -> bool {
        self.t.contains_key("text_model.final_layer_norm.weight")
    }

    pub fn build_vision(&mut self) -> Result<Vision, String> {
        let nl = self.cfg.vision.layers;
        let patch = self.lin("vision_model.embeddings.patch_embedding")?;
        let pos = self.vec("vision_model.embeddings.position_embedding.weight")?;
        let blocks = self.blocks("vision_model", nl)?;
        let post = self.norm("vision_model.post_layernorm")?;
        let probe = self.vec("vision_model.head.probe")?;
        let mut q = self.lins.remove("vision_model.head.attention.q").ok_or("MedSigLIP: missing head attention")?;
        let mut kv = self.lins.remove("vision_model.head.attention.kv").ok_or("MedSigLIP: missing head attention")?;
        let ib = self.vec("vision_model.head.attention.in_proj_bias")?;
        let d = self.cfg.vision.hidden;
        q.b = ib[..d].to_vec();
        kv.b = ib[d..].to_vec();
        Ok(Vision {
            patch,
            pos,
            blocks,
            post,
            probe,
            head_q: q,
            head_kv: kv,
            head_o: self.lin("vision_model.head.attention.out_proj")?,
            head_ln: self.norm("vision_model.head.layernorm")?,
            head_fc1: self.lin("vision_model.head.mlp.fc1")?,
            head_fc2: self.lin("vision_model.head.mlp.fc2")?,
        })
    }

    pub fn build_text(&mut self) -> Result<Text, String> {
        let nl = self.cfg.text.layers;
        let tok = self.lins.remove("text_model.embeddings.token_embedding.weight").ok_or("MedSigLIP: missing token embedding")?.wt;
        let pos = self.vec("text_model.embeddings.position_embedding.weight")?;
        let blocks = self.blocks("text_model", nl)?;
        Ok(Text { tok, pos, blocks, fin: self.norm("text_model.final_layer_norm")?, head: self.lin("text_model.head")? })
    }

    pub fn logit(&self) -> (f32, f32) {
        let g = |k: &str| self.t.get(k).and_then(|x| x.1.first().copied());
        (g("logit_scale").unwrap_or(0.0), g("logit_bias").unwrap_or(0.0))
    }
}

impl Siglip {
    /// Read a whole safetensors buffer (native tests; the browser streams
    /// tensors into a `Builder` instead).
    pub fn from_safetensors(cfg_json: &str, buf: &[u8], prec: Precision, vision: bool, text: bool) -> Result<Siglip, String> {
        let cfg = Config::from_json(cfg_json)?;
        let (hdr, base) = super::st::parse_header(buf)?;
        let mut b = Builder::new(cfg.clone(), prec);
        let mut names: Vec<_> = hdr.iter().collect();
        names.sort_by_key(|(_, e)| e.start);
        for (k, e) in names {
            let want = (vision && VISION_PREFIXES.iter().any(|p| k.starts_with(p))) || (text && TEXT_PREFIXES.iter().any(|p| k.starts_with(p)));
            if want {
                b.put(k, &e.dtype, &e.shape, &buf[base + e.start..base + e.end])?;
            }
        }
        let (logit_scale, logit_bias) = b.logit();
        let v = if vision { Some(b.build_vision()?) } else { None };
        let t = if text { Some(b.build_text()?) } else { None };
        Ok(Siglip { cfg, vision: v, text: t, logit_scale, logit_bias, tokenizer: None })
    }

    /// Normalised image embeddings (B, D).
    pub fn embed_images(&self, pix: &[f32], b: usize, progress: &mut dyn FnMut(usize)) -> Result<Vec<f32>, String> {
        let v = self.vision.as_ref().ok_or("MedSigLIP image encoder not loaded")?;
        let mut e = v.forward(pix, b, &self.cfg, progress);
        l2norm(&mut e, self.cfg.vision.hidden);
        Ok(e)
    }

    /// Normalised text embeddings (B, proj) of raw strings.
    pub fn embed_texts(&self, texts: &[String]) -> Result<Vec<f32>, String> {
        let t = self.text.as_ref().ok_or("MedSigLIP text encoder not loaded")?;
        let tk = self.tokenizer.as_ref().ok_or("MedSigLIP tokenizer not loaded")?;
        let mut ids = Vec::with_capacity(texts.len() * self.cfg.max_pos);
        for s in texts {
            ids.extend(tk.encode_padded(s, self.cfg.max_pos));
        }
        let mut e = t.forward(&ids, texts.len(), &self.cfg);
        l2norm(&mut e, self.cfg.proj);
        Ok(e)
    }

    /// Sigmoid probability that a text describes an image, from normalised
    /// embeddings.
    pub fn prob(&self, cos: f32) -> f32 {
        let z = cos * self.logit_scale.exp() + self.logit_bias;
        1.0 / (1.0 + (-z).exp())
    }
}

// ---------------------------------------------------------------------------
// Tokenizer: SentencePiece Unigram as serialised in `tokenizer.json`.

pub struct Tokenizer {
    pieces: HashMap<String, (u32, f64)>,
    max_len: usize,
    unk_id: u32,
    unk_score: f64,
    eos_id: u32,
    pad_id: u32,
    bytes: [u32; 256],
}

const PUNCT: &str = "!\"#$%&'()*+,-.:;=?@[\\]^_`{|}~";

impl Tokenizer {
    pub fn from_json(s: &str) -> Result<Tokenizer, String> {
        let v: serde_json::Value = serde_json::from_str(s).map_err(|e| format!("tokenizer.json: {e}"))?;
        let m = &v["model"];
        if m["type"].as_str() != Some("Unigram") {
            return Err("tokenizer.json: expected a Unigram model".into());
        }
        let voc = m["vocab"].as_array().ok_or("tokenizer.json: no vocab")?;
        let mut pieces = HashMap::with_capacity(voc.len());
        let mut min_score = f64::INFINITY;
        let mut max_len = 1;
        let mut bytes = [u32::MAX; 256];
        for (i, e) in voc.iter().enumerate() {
            let p = e[0].as_str().unwrap_or("").to_string();
            let sc = e[1].as_f64().unwrap_or(0.0);
            min_score = min_score.min(sc);
            if p.len() == 6 && p.starts_with("<0x") && p.ends_with('>') {
                if let Ok(b) = u8::from_str_radix(&p[3..5], 16) {
                    bytes[b as usize] = i as u32;
                    continue;
                }
            }
            max_len = max_len.max(p.chars().count());
            pieces.insert(p, (i as u32, sc));
        }
        let id_of = |t: &str, d: u32| pieces.get(t).map(|x| x.0).unwrap_or(d);
        let unk_id = m["unk_id"].as_u64().unwrap_or(2) as u32;
        let eos_id = id_of("</s>", 1);
        // specials are matched only as added tokens, never inside text
        for sp in ["<pad>", "</s>", "<unk>"] {
            pieces.remove(sp);
        }
        Ok(Tokenizer { pieces, max_len, unk_id, unk_score: min_score - 10.0, eos_id, pad_id: eos_id, bytes })
    }

    /// The normaliser chain of SigLIP's tokenizer: lower case, ASCII
    /// punctuation removed, whitespace collapsed and stripped, NFKC.
    pub fn normalize(s: &str) -> String {
        use unicode_normalization::UnicodeNormalization;
        let low = s.to_lowercase();
        let nop: String = low.chars().filter(|c| !PUNCT.contains(*c)).collect();
        let ws: Vec<&str> = nop.split_whitespace().collect();
        ws.join(" ").nfkc().collect()
    }

    fn viterbi(&self, word: &[char], out: &mut Vec<u32>) {
        let n = word.len();
        let mut best = vec![f64::NEG_INFINITY; n + 1];
        let mut back: Vec<(usize, Option<u32>)> = vec![(0, None); n + 1];
        best[0] = 0.0;
        let mut buf = String::new();
        for i in 0..n {
            if best[i] == f64::NEG_INFINITY {
                continue;
            }
            let mut single = false;
            buf.clear();
            for j in i..n.min(i + self.max_len) {
                buf.push(word[j]);
                if let Some(&(id, sc)) = self.pieces.get(&buf) {
                    if j == i {
                        single = true;
                    }
                    if best[i] + sc > best[j + 1] {
                        best[j + 1] = best[i] + sc;
                        back[j + 1] = (i, Some(id));
                    }
                }
            }
            if !single && best[i] + self.unk_score > best[i + 1] {
                best[i + 1] = best[i] + self.unk_score;
                back[i + 1] = (i, None);
            }
        }
        let mut seg = Vec::new();
        let mut e = n;
        while e > 0 {
            let (s, id) = back[e];
            seg.push((s, e, id));
            e = s;
        }
        for (s, e, id) in seg.into_iter().rev() {
            match id {
                Some(id) => out.push(id),
                None => {
                    // byte fallback
                    let st: String = word[s..e].iter().collect();
                    for b in st.as_bytes() {
                        let t = self.bytes[*b as usize];
                        out.push(if t == u32::MAX { self.unk_id } else { t });
                    }
                }
            }
        }
    }

    /// Token ids followed by `</s>` (no padding, truncated to `max`).
    pub fn encode(&self, s: &str, max: usize) -> Vec<u32> {
        let norm = Self::normalize(s);
        let mut out = Vec::new();
        if !norm.is_empty() {
            for w in norm.split(' ') {
                let word: Vec<char> = std::iter::once('▁').chain(w.chars()).collect();
                self.viterbi(&word, &mut out);
            }
        }
        out.truncate(max.saturating_sub(1));
        out.push(self.eos_id);
        out
    }

    /// Padded to `max` with the pad token, as the model expects.
    pub fn encode_padded(&self, s: &str, max: usize) -> Vec<u32> {
        let mut v = self.encode(s, max);
        v.resize(max, self.pad_id);
        v
    }
}
