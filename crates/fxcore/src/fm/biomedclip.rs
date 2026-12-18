//! **BiomedCLIP** (Microsoft, MIT licence, ungated on the Hugging Face Hub:
//! `microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`) in Rust: a
//! CLIP model trained on 15 million figure–caption pairs from PubMed Central.
//! Image tower = timm ViT-B/16 at 224 px (CLS token, linear projection to
//! 512); text tower = PubMedBERT (post-LN BERT, CLS token, 2-layer MLP
//! projection); scores are a softmax over prompts of `exp(s) cos`.
//!
//! Matches open_clip (`hf-hub:microsoft/BiomedCLIP-...`) and its BERT
//! WordPiece tokenizer. About 17 GFLOP per image, so the CPU threads are fast
//! enough and no token or GPU is needed.

use super::ops::{attention, gelu, gemm, layer_norm};
use super::siglip::{l2norm, Lin, Norm, Store};
use super::st::Weights;
use rayon::prelude::*;
use std::collections::HashMap;

pub const IMAGE: usize = 224;
pub const PATCH: usize = 16;
pub const MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
pub const STD: [f32; 3] = [0.268_629_54, 0.261_302_58, 0.275_777_1];

fn lin(ws: &Weights, name: &str, bias: bool) -> Result<Lin, String> {
    let w = ws.get(&format!("{name}.weight"))?;
    let (o, i) = (w.shape[0], w.shape[1..].iter().product::<usize>());
    let b = if bias { ws.vec(&format!("{name}.bias"))? } else { vec![0.0; o] };
    Ok(Lin { wt: Store::F32(super::ops::transpose(&w.data, o, i)), b, d_in: i, d_out: o })
}
fn norm(ws: &Weights, name: &str) -> Result<Norm, String> {
    Ok(Norm { w: ws.vec(&format!("{name}.weight"))?, b: ws.vec(&format!("{name}.bias"))? })
}

struct Block {
    ln1: Norm,
    qkv: Lin,
    o: Lin,
    ln2: Norm,
    fc1: Lin,
    fc2: Lin,
}

/// Multi-head self-attention of `nseq` sequences of `n` tokens with fused qkv.
fn mhsa(qkv: &[f32], nseq: usize, n: usize, d: usize, heads: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; nseq * n * d];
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
        let a = attention(&q, &k, &v, n, heads, d / heads);
        out[s * n * d..(s + 1) * n * d].copy_from_slice(&a);
    }
    out
}

fn add(x: &mut [f32], y: &[f32]) {
    x.par_iter_mut().zip(y.par_iter()).for_each(|(a, b)| *a += b);
}

pub struct Vision {
    patch: Lin,
    cls: Vec<f32>,
    pos: Vec<f32>,
    blocks: Vec<Block>,
    norm: Norm,
    proj: Lin,
    d: usize,
    heads: usize,
}

impl Vision {
    fn from(ws: &Weights) -> Result<Vision, String> {
        let p = "visual.trunk";
        let n = (0..).take_while(|i| ws.has(&format!("{p}.blocks.{i}.norm1.weight"))).count();
        let blocks = (0..n)
            .map(|i| {
                let b = format!("{p}.blocks.{i}");
                Ok(Block {
                    ln1: norm(ws, &format!("{b}.norm1"))?,
                    qkv: lin(ws, &format!("{b}.attn.qkv"), true)?,
                    o: lin(ws, &format!("{b}.attn.proj"), true)?,
                    ln2: norm(ws, &format!("{b}.norm2"))?,
                    fc1: lin(ws, &format!("{b}.mlp.fc1"), true)?,
                    fc2: lin(ws, &format!("{b}.mlp.fc2"), true)?,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let cls = ws.vec(&format!("{p}.cls_token"))?;
        let d = cls.len();
        Ok(Vision {
            patch: lin(ws, &format!("{p}.patch_embed.proj"), true)?,
            cls,
            pos: ws.vec(&format!("{p}.pos_embed"))?,
            blocks,
            norm: norm(ws, &format!("{p}.norm"))?,
            proj: lin(ws, "visual.head.proj", false)?,
            d,
            heads: d / 64,
        })
    }

    /// Projected (un-normalised) embeddings (B, 512) of normalised pixels
    /// (B, 3, 224, 224).
    pub fn forward(&self, pix: &[f32], b: usize) -> Vec<f32> {
        let g = IMAGE / PATCH;
        let np = g * g;
        let n = np + 1;
        let d = self.d;
        let pt = super::siglip::patchify(pix, b, IMAGE, PATCH);
        let pe = self.patch.forward(&pt, b * np);
        let mut x = vec![0.0f32; b * n * d];
        for s in 0..b {
            for t in 0..n {
                let src = if t == 0 { &self.cls[..] } else { &pe[(s * np + t - 1) * d..(s * np + t) * d] };
                for j in 0..d {
                    x[(s * n + t) * d + j] = src[j] + self.pos[t * d + j];
                }
            }
        }
        let rows = b * n;
        for bl in &self.blocks {
            let h = layer_norm(&x, Some(&bl.ln1.w), Some(&bl.ln1.b), d, 1e-6);
            let a = mhsa(&bl.qkv.forward(&h, rows), b, n, d, self.heads);
            add(&mut x, &bl.o.forward(&a, rows));
            let h = layer_norm(&x, Some(&bl.ln2.w), Some(&bl.ln2.b), d, 1e-6);
            let mut m = bl.fc1.forward(&h, rows);
            m.par_iter_mut().for_each(|v| *v = gelu(*v));
            add(&mut x, &bl.fc2.forward(&m, rows));
        }
        let mut cls = vec![0.0f32; b * d];
        for s in 0..b {
            cls[s * d..(s + 1) * d].copy_from_slice(&x[s * n * d..(s * n + 1) * d]);
        }
        let cls = layer_norm(&cls, Some(&self.norm.w), Some(&self.norm.b), d, 1e-6);
        self.proj.forward(&cls, b)
    }
}

struct BertLayer {
    q: Lin,
    k: Lin,
    v: Lin,
    o: Lin,
    ln1: Norm,
    fc1: Lin,
    fc2: Lin,
    ln2: Norm,
}

pub struct Text {
    word: Vec<f32>,
    pos: Vec<f32>,
    typ: Vec<f32>,
    ln: Norm,
    layers: Vec<BertLayer>,
    proj0: Lin,
    proj2: Lin,
    d: usize,
    heads: usize,
    pub max_len: usize,
}

impl Text {
    fn from(ws: &Weights) -> Result<Text, String> {
        let p = "text.transformer";
        let n = (0..).take_while(|i| ws.has(&format!("{p}.encoder.layer.{i}.attention.self.query.weight"))).count();
        let layers = (0..n)
            .map(|i| {
                let b = format!("{p}.encoder.layer.{i}");
                Ok(BertLayer {
                    q: lin(ws, &format!("{b}.attention.self.query"), true)?,
                    k: lin(ws, &format!("{b}.attention.self.key"), true)?,
                    v: lin(ws, &format!("{b}.attention.self.value"), true)?,
                    o: lin(ws, &format!("{b}.attention.output.dense"), true)?,
                    ln1: norm(ws, &format!("{b}.attention.output.LayerNorm"))?,
                    fc1: lin(ws, &format!("{b}.intermediate.dense"), true)?,
                    fc2: lin(ws, &format!("{b}.output.dense"), true)?,
                    ln2: norm(ws, &format!("{b}.output.LayerNorm"))?,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let typ = ws.vec(&format!("{p}.embeddings.token_type_embeddings.weight"))?;
        let d = typ.len() / 2;
        Ok(Text {
            word: ws.vec(&format!("{p}.embeddings.word_embeddings.weight"))?,
            pos: ws.vec(&format!("{p}.embeddings.position_embeddings.weight"))?,
            typ,
            ln: norm(ws, &format!("{p}.embeddings.LayerNorm"))?,
            layers,
            proj0: lin(ws, "text.proj.0", false)?,
            proj2: lin(ws, "text.proj.2", false)?,
            d,
            heads: d / 64,
            max_len: 256,
        })
    }

    /// Projected (un-normalised) embedding (512) of one token sequence
    /// ([CLS] … [SEP], no padding: padded keys are masked out in the
    /// reference, which is the same as leaving them out).
    pub fn forward(&self, ids: &[u32]) -> Vec<f32> {
        let n = ids.len();
        let d = self.d;
        let mut x = vec![0.0f32; n * d];
        for (t, &id) in ids.iter().enumerate() {
            for j in 0..d {
                x[t * d + j] = self.word[id as usize * d + j] + self.pos[t * d + j] + self.typ[j];
            }
        }
        let mut x = layer_norm(&x, Some(&self.ln.w), Some(&self.ln.b), d, 1e-12);
        for l in &self.layers {
            let (q, k, v) = (l.q.forward(&x, n), l.k.forward(&x, n), l.v.forward(&x, n));
            let a = attention(&q, &k, &v, n, self.heads, d / self.heads);
            let mut y = l.o.forward(&a, n);
            add(&mut y, &x);
            x = layer_norm(&y, Some(&l.ln1.w), Some(&l.ln1.b), d, 1e-12);
            let mut m = l.fc1.forward(&x, n);
            m.iter_mut().for_each(|v| *v = gelu(*v));
            let mut y = l.fc2.forward(&m, n);
            add(&mut y, &x);
            x = layer_norm(&y, Some(&l.ln2.w), Some(&l.ln2.b), d, 1e-12);
        }
        let mut h = l_forward(&self.proj0, &x[..d]);
        h.iter_mut().for_each(|v| *v = gelu(*v));
        l_forward(&self.proj2, &h)
    }
}

fn l_forward(l: &Lin, x: &[f32]) -> Vec<f32> {
    let w = l.wt.f32();
    let mut y = vec![0.0f32; l.d_out];
    gemm(x, &w, &mut y, 1, l.d_in, l.d_out, false);
    y.iter_mut().zip(&l.b).for_each(|(a, b)| *a += b);
    y
}

/// BERT uncased WordPiece tokenizer (`tokenizer.json` or `vocab.txt`).
pub struct WordPiece {
    vocab: HashMap<String, u32>,
    unk: u32,
    cls: u32,
    sep: u32,
}

fn is_punct(c: char) -> bool {
    let u = c as u32;
    (33..=47).contains(&u) || (58..=64).contains(&u) || (91..=96).contains(&u) || (123..=126).contains(&u) || (!c.is_ascii() && is_unicode_punct(c))
}
fn is_unicode_punct(c: char) -> bool {
    // general category P*: the common blocks (general punctuation, CJK/full-width, Latin-1)
    matches!(c as u32, 0xA1 | 0xA7 | 0xAB | 0xB6 | 0xB7 | 0xBB | 0xBF | 0x2010..=0x2027 | 0x2030..=0x205E | 0x3001..=0x3003 | 0x3008..=0x3011 | 0xFF01..=0xFF0F | 0xFF1A..=0xFF20 | 0xFF3B..=0xFF40 | 0xFF5B..=0xFF65)
}
fn is_cjk(c: char) -> bool {
    matches!(c as u32, 0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0x20000..=0x2A6DF | 0x2A700..=0x2B73F | 0x2B740..=0x2B81F | 0x2B820..=0x2CEAF | 0xF900..=0xFAFF | 0x2F800..=0x2FA1F)
}

impl WordPiece {
    pub fn from_json(s: &str) -> Result<WordPiece, String> {
        let v: serde_json::Value = serde_json::from_str(s).map_err(|e| format!("tokenizer.json: {e}"))?;
        let m = v["model"]["vocab"].as_object().ok_or("tokenizer.json: no WordPiece vocab")?;
        let vocab: HashMap<String, u32> = m.iter().map(|(k, i)| (k.clone(), i.as_u64().unwrap_or(0) as u32)).collect();
        let g = |t: &str| vocab.get(t).copied().ok_or(format!("tokenizer: no {t}"));
        Ok(WordPiece { unk: g("[UNK]")?, cls: g("[CLS]")?, sep: g("[SEP]")?, vocab })
    }

    /// open_clip "whitespace" clean + BertNormalizer (lower case, accents
    /// stripped, control characters dropped, CJK spaced).
    pub fn normalize(s: &str) -> String {
        use unicode_normalization::UnicodeNormalization;
        let ws: Vec<&str> = s.split_whitespace().collect();
        let mut out = String::new();
        for c in ws.join(" ").chars() {
            if c == '\0' || c == '\u{fffd}' || (c.is_control() && !c.is_whitespace()) {
                continue;
            }
            if c.is_whitespace() {
                out.push(' ');
            } else if is_cjk(c) {
                out.push(' ');
                out.push(c);
                out.push(' ');
            } else {
                out.push(c);
            }
        }
        out.to_lowercase().nfd().filter(|c| !unicode_normalization::char::is_combining_mark(*c)).collect()
    }

    /// [CLS] tokens [SEP], truncated to `max`.
    pub fn encode(&self, s: &str, max: usize) -> Vec<u32> {
        let norm = Self::normalize(s);
        let mut words: Vec<String> = Vec::new();
        for w in norm.split_whitespace() {
            let mut cur = String::new();
            for c in w.chars() {
                if is_punct(c) {
                    if !cur.is_empty() {
                        words.push(std::mem::take(&mut cur));
                    }
                    words.push(c.to_string());
                } else {
                    cur.push(c);
                }
            }
            if !cur.is_empty() {
                words.push(cur);
            }
        }
        let mut ids = vec![self.cls];
        for w in &words {
            let ch: Vec<char> = w.chars().collect();
            if ch.len() > 100 {
                ids.push(self.unk);
                continue;
            }
            let mut start = 0;
            let mut sub = Vec::new();
            let mut bad = false;
            while start < ch.len() {
                let mut end = ch.len();
                let mut found = None;
                while start < end {
                    let piece: String = ch[start..end].iter().collect();
                    let piece = if start > 0 { format!("##{piece}") } else { piece };
                    if let Some(&id) = self.vocab.get(&piece) {
                        found = Some(id);
                        break;
                    }
                    end -= 1;
                }
                match found {
                    Some(id) => {
                        sub.push(id);
                        start = end;
                    }
                    None => {
                        bad = true;
                        break;
                    }
                }
            }
            if bad {
                ids.push(self.unk);
            } else {
                ids.extend(sub);
            }
        }
        ids.truncate(max - 1);
        ids.push(self.sep);
        ids
    }
}

pub struct BiomedClip {
    pub vision: Vision,
    pub text: Text,
    pub tokenizer: WordPiece,
    pub logit_scale: f32,
    pub dim: usize,
}

impl BiomedClip {
    /// From open_clip_pytorch_model.bin (a torch zip) and tokenizer.json.
    pub fn from_torch(bin: &[u8], tokenizer: &str) -> Result<BiomedClip, String> {
        let ws = Weights::from_torch(bin)?;
        Self::from_weights(&ws, tokenizer)
    }
    pub fn from_weights(ws: &Weights, tokenizer: &str) -> Result<BiomedClip, String> {
        let vision = Vision::from(ws)?;
        let text = Text::from(ws)?;
        let dim = vision.proj.d_out;
        Ok(BiomedClip { vision, text, tokenizer: WordPiece::from_json(tokenizer)?, logit_scale: ws.vec("logit_scale")?[0], dim })
    }

    /// Normalised image embeddings (B, 512).
    pub fn embed_images(&self, pix: &[f32], b: usize) -> Vec<f32> {
        let mut e = self.vision.forward(pix, b);
        l2norm(&mut e, self.dim);
        e
    }

    /// Normalised text embeddings (B, 512).
    pub fn embed_texts(&self, texts: &[String]) -> Vec<f32> {
        let mut out: Vec<f32> = texts.iter().flat_map(|t| self.text.forward(&self.tokenizer.encode(t, self.text.max_len))).collect();
        l2norm(&mut out, self.dim);
        out
    }
}
