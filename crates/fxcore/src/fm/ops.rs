//! Neural-network building blocks for foundation-model inference on the CPU
//! (natively and in WebAssembly, where rayon runs on Web Workers and the
//! inner loops vectorise to SIMD128). Layouts follow PyTorch: a Linear weight
//! is (out, in), a Conv1d weight is (out, in, kernel), activations are
//! row-major (rows = tokens).

use rayon::prelude::*;

/// C (m x n) = A (m x k) * B (k x n), all row-major. Parallel over blocks of
/// rows; the inner loop runs along n (contiguous in B and C) so it
/// vectorises. When `acc` is false C is overwritten.
pub fn gemm(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize, acc: bool) {
    debug_assert!(a.len() >= m * k && b.len() >= k * n && c.len() >= m * n);
    const MR: usize = 4;
    // a block of rows per task; small enough to balance, large enough to amortise
    let rows_per_task = (((64 * 1024) / (n.max(1) * 4)).max(MR) / MR * MR).min(256);
    c[..m * n].par_chunks_mut(rows_per_task * n).enumerate().for_each(|(blk, cblk)| {
        let r0 = blk * rows_per_task;
        let nr = cblk.len() / n;
        if !acc {
            cblk.iter_mut().for_each(|x| *x = 0.0);
        }
        // k-blocking keeps a panel of B in cache
        const KB: usize = 128;
        let mut k0 = 0;
        while k0 < k {
            let k1 = (k0 + KB).min(k);
            let mut i = 0;
            while i + MR <= nr {
                let (c01, c23) = cblk[i * n..(i + MR) * n].split_at_mut(2 * n);
                let (c0, c1) = c01.split_at_mut(n);
                let (c2, c3) = c23.split_at_mut(n);
                let a0 = &a[(r0 + i) * k..(r0 + i + 1) * k];
                let a1 = &a[(r0 + i + 1) * k..(r0 + i + 2) * k];
                let a2 = &a[(r0 + i + 2) * k..(r0 + i + 3) * k];
                let a3 = &a[(r0 + i + 3) * k..(r0 + i + 4) * k];
                for p in k0..k1 {
                    let br = &b[p * n..(p + 1) * n];
                    let (x0, x1, x2, x3) = (a0[p], a1[p], a2[p], a3[p]);
                    for j in 0..n {
                        let bv = br[j];
                        c0[j] += x0 * bv;
                        c1[j] += x1 * bv;
                        c2[j] += x2 * bv;
                        c3[j] += x3 * bv;
                    }
                }
                i += MR;
            }
            while i < nr {
                let ci = &mut cblk[i * n..(i + 1) * n];
                let ai = &a[(r0 + i) * k..(r0 + i + 1) * k];
                for p in k0..k1 {
                    let br = &b[p * n..(p + 1) * n];
                    let x = ai[p];
                    for j in 0..n {
                        ci[j] += x * br[j];
                    }
                }
                i += 1;
            }
            k0 = k1;
        }
    });
}

/// Transpose a (r x c) row-major matrix.
pub fn transpose(x: &[f32], r: usize, c: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; r * c];
    for i in 0..r {
        for j in 0..c {
            y[j * r + i] = x[i * c + j];
        }
    }
    y
}

/// A linear layer with its weight stored transposed (in x out) for `gemm`.
#[derive(Clone)]
pub struct Linear {
    pub wt: Vec<f32>,
    pub b: Option<Vec<f32>>,
    pub d_in: usize,
    pub d_out: usize,
}

impl Linear {
    /// From a PyTorch (out, in) weight.
    pub fn new(w: &[f32], b: Option<Vec<f32>>, d_out: usize, d_in: usize) -> Linear {
        assert_eq!(w.len(), d_out * d_in, "linear weight shape");
        Linear { wt: transpose(w, d_out, d_in), b, d_in, d_out }
    }
    pub fn from(ws: &super::st::Weights, name: &str, bias: bool) -> Result<Linear, String> {
        let w = ws.get(&format!("{name}.weight"))?;
        let (o, i) = (w.shape[0], w.shape[1..].iter().product());
        let b = if bias { Some(ws.vec(&format!("{name}.bias"))?) } else { None };
        Ok(Linear::new(&w.data, b, o, i))
    }
    /// y (rows x out) = x (rows x in) W^T + b
    pub fn forward(&self, x: &[f32], rows: usize) -> Vec<f32> {
        let mut y = vec![0.0f32; rows * self.d_out];
        gemm(x, &self.wt, &mut y, rows, self.d_in, self.d_out, false);
        if let Some(b) = &self.b {
            y.par_chunks_mut(self.d_out).for_each(|r| r.iter_mut().zip(b).for_each(|(v, bb)| *v += bb));
        }
        y
    }
}

/// RMSNorm over the last dimension (PyTorch `nn.RMSNorm`).
pub fn rms_norm(x: &[f32], w: &[f32], d: usize, eps: f32) -> Vec<f32> {
    let mut y = vec![0.0f32; x.len()];
    y.par_chunks_mut(d).zip(x.par_chunks(d)).for_each(|(yr, xr)| {
        let ms = xr.iter().map(|v| v * v).sum::<f32>() / d as f32;
        let r = 1.0 / (ms + eps).sqrt();
        for j in 0..d {
            yr[j] = xr[j] * r * w[j];
        }
    });
    y
}

/// LayerNorm over the last dimension.
pub fn layer_norm(x: &[f32], w: Option<&[f32]>, b: Option<&[f32]>, d: usize, eps: f32) -> Vec<f32> {
    let mut y = vec![0.0f32; x.len()];
    y.par_chunks_mut(d).zip(x.par_chunks(d)).for_each(|(yr, xr)| {
        let m = xr.iter().sum::<f32>() / d as f32;
        let v = xr.iter().map(|t| (t - m) * (t - m)).sum::<f32>() / d as f32;
        let r = 1.0 / (v + eps).sqrt();
        for j in 0..d {
            let mut t = (xr[j] - m) * r;
            if let Some(w) = w {
                t *= w[j];
            }
            if let Some(b) = b {
                t += b[j];
            }
            yr[j] = t;
        }
    });
    y
}

/// Exact GELU, 0.5 x (1 + erf(x / sqrt 2)).
#[inline]
pub fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + libm::erff(x * std::f32::consts::FRAC_1_SQRT_2))
}

/// tanh-approximated GELU.
#[inline]
pub fn gelu_tanh(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044715 * x * x * x)).tanh())
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// In-place softmax of each row.
pub fn softmax_rows(x: &mut [f32], n: usize) {
    x.par_chunks_mut(n).for_each(|r| {
        let m = r.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut s = 0.0f32;
        for v in r.iter_mut() {
            *v = (*v - m).exp();
            s += *v;
        }
        let inv = 1.0 / s;
        r.iter_mut().for_each(|v| *v *= inv);
    });
}

/// Multi-head scaled dot-product attention without a mask.
/// q, k, v: (n x heads*hd), row-major (head h at columns h*hd..). Returns
/// (n x heads*hd). Query blocks run in parallel; each builds its score block
/// against all keys, so memory stays at block x n per task.
pub fn attention(q: &[f32], k: &[f32], v: &[f32], n: usize, heads: usize, hd: usize) -> Vec<f32> {
    let d = heads * hd;
    let scale = 1.0 / (hd as f32).sqrt();
    let mut out = vec![0.0f32; n * d];
    for h in 0..heads {
        // per-head contiguous copies: K^T (hd x n) and V (n x hd)
        let mut kt = vec![0.0f32; hd * n];
        let mut vh = vec![0.0f32; n * hd];
        for i in 0..n {
            for j in 0..hd {
                kt[j * n + i] = k[i * d + h * hd + j];
                vh[i * hd + j] = v[i * d + h * hd + j];
            }
        }
        const QB: usize = 32;
        let blocks: Vec<Vec<f32>> = (0..n.div_ceil(QB))
            .into_par_iter()
            .map(|b| {
                let r0 = b * QB;
                let nr = QB.min(n - r0);
                let mut qb = vec![0.0f32; nr * hd];
                for i in 0..nr {
                    for j in 0..hd {
                        qb[i * hd + j] = q[(r0 + i) * d + h * hd + j] * scale;
                    }
                }
                let mut s = vec![0.0f32; nr * n];
                gemm_serial(&qb, &kt, &mut s, nr, hd, n);
                for r in s.chunks_mut(n) {
                    let m = r.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let mut t = 0.0f32;
                    for x in r.iter_mut() {
                        *x = (*x - m).exp();
                        t += *x;
                    }
                    let inv = 1.0 / t;
                    r.iter_mut().for_each(|x| *x *= inv);
                }
                let mut o = vec![0.0f32; nr * hd];
                gemm_serial(&s, &vh, &mut o, nr, n, hd);
                o
            })
            .collect();
        for (b, o) in blocks.iter().enumerate() {
            let r0 = b * QB;
            for (i, row) in o.chunks(hd).enumerate() {
                out[(r0 + i) * d + h * hd..(r0 + i) * d + (h + 1) * hd].copy_from_slice(row);
            }
        }
    }
    out
}

/// Single-threaded gemm (C = A B) for use inside parallel tasks.
pub fn gemm_serial(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    c[..m * n].iter_mut().for_each(|x| *x = 0.0);
    let mut i = 0;
    while i + 4 <= m {
        let (c01, c23) = c[i * n..(i + 4) * n].split_at_mut(2 * n);
        let (c0, c1) = c01.split_at_mut(n);
        let (c2, c3) = c23.split_at_mut(n);
        for p in 0..k {
            let br = &b[p * n..(p + 1) * n];
            let (x0, x1, x2, x3) = (a[i * k + p], a[(i + 1) * k + p], a[(i + 2) * k + p], a[(i + 3) * k + p]);
            for j in 0..n {
                let bv = br[j];
                c0[j] += x0 * bv;
                c1[j] += x1 * bv;
                c2[j] += x2 * bv;
                c3[j] += x3 * bv;
            }
        }
        i += 4;
    }
    while i < m {
        let ci = &mut c[i * n..(i + 1) * n];
        for p in 0..k {
            let x = a[i * k + p];
            let br = &b[p * n..(p + 1) * n];
            for j in 0..n {
                ci[j] += x * br[j];
            }
        }
        i += 1;
    }
}

/// Conv1d over a batch of independent sequences, by im2col + gemm.
/// x: (batch, c_in, len); weight (c_out, c_in, k); returns (batch, c_out, len_out).
pub struct Conv1d {
    pub wt: Vec<f32>, // (c_in*k) x c_out
    pub b: Option<Vec<f32>>,
    pub c_in: usize,
    pub c_out: usize,
    pub k: usize,
    pub stride: usize,
    pub pad: usize,
}

impl Conv1d {
    pub fn from(ws: &super::st::Weights, name: &str, stride: usize, pad: usize, bias: bool) -> Result<Conv1d, String> {
        let w = ws.get(&format!("{name}.weight"))?;
        let (c_out, c_in, k) = (w.shape[0], w.shape[1], w.shape[2]);
        let b = if bias { Some(ws.vec(&format!("{name}.bias"))?) } else { None };
        Ok(Conv1d { wt: transpose(&w.data, c_out, c_in * k), b, c_in, c_out, k, stride, pad })
    }
    pub fn out_len(&self, len: usize) -> usize {
        (len + 2 * self.pad - self.k) / self.stride + 1
    }
    pub fn forward(&self, x: &[f32], batch: usize, len: usize) -> Vec<f32> {
        let lo = self.out_len(len);
        let ck = self.c_in * self.k;
        // im2col: rows (batch*lo) x (c_in*k)
        let mut col = vec![0.0f32; batch * lo * ck];
        col.par_chunks_mut(lo * ck).enumerate().for_each(|(bi, cb)| {
            let xb = &x[bi * self.c_in * len..(bi + 1) * self.c_in * len];
            for t in 0..lo {
                let row = &mut cb[t * ck..(t + 1) * ck];
                for ci in 0..self.c_in {
                    for kk in 0..self.k {
                        let pos = (t * self.stride + kk) as isize - self.pad as isize;
                        row[ci * self.k + kk] = if pos >= 0 && (pos as usize) < len { xb[ci * len + pos as usize] } else { 0.0 };
                    }
                }
            }
        });
        let mut y = vec![0.0f32; batch * lo * self.c_out];
        gemm(&col, &self.wt, &mut y, batch * lo, ck, self.c_out, false);
        // (batch, lo, c_out) -> (batch, c_out, lo) with bias
        let mut out = vec![0.0f32; batch * self.c_out * lo];
        out.par_chunks_mut(self.c_out * lo).enumerate().for_each(|(bi, ob)| {
            for t in 0..lo {
                for co in 0..self.c_out {
                    ob[co * lo + t] = y[(bi * lo + t) * self.c_out + co] + self.b.as_ref().map_or(0.0, |b| b[co]);
                }
            }
        });
        out
    }
}

/// GroupNorm over (batch, channels, len), affine, biased variance.
pub fn group_norm(x: &mut [f32], batch: usize, ch: usize, len: usize, groups: usize, w: &[f32], b: &[f32], eps: f32) {
    let cg = ch / groups;
    x.par_chunks_mut(ch * len).take(batch).for_each(|xb| {
        for g in 0..groups {
            let s = &mut xb[g * cg * len..(g + 1) * cg * len];
            let n = s.len() as f64;
            let m = s.iter().map(|&v| v as f64).sum::<f64>() / n;
            let var = s.iter().map(|&v| (v as f64 - m) * (v as f64 - m)).sum::<f64>() / n;
            let r = 1.0 / (var + eps as f64).sqrt();
            for c in 0..cg {
                let (wc, bc) = (w[g * cg + c], b[g * cg + c]);
                for t in 0..len {
                    let v = &mut s[c * len + t];
                    *v = ((*v as f64 - m) * r) as f32 * wc + bc;
                }
            }
        }
    });
}

/// Llama-style pre-norm transformer block (torchtitan): RMSNorm, multi-head
/// attention without bias, SwiGLU feed-forward.
pub struct LlamaBlock {
    pub wqkv: Linear, // fused q|k|v
    pub wo: Linear,
    pub w13: Linear, // fused w1|w3
    pub w2: Linear,
    pub attn_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub heads: usize,
    pub dim: usize,
    pub hidden: usize,
    pub eps: f32,
}

fn fuse(ls: &[&Linear]) -> Linear {
    let d_in = ls[0].d_in;
    let d_out: usize = ls.iter().map(|l| l.d_out).sum();
    let mut wt = vec![0.0f32; d_in * d_out];
    let mut off = 0;
    for l in ls {
        for i in 0..d_in {
            wt[i * d_out + off..i * d_out + off + l.d_out].copy_from_slice(&l.wt[i * l.d_out..(i + 1) * l.d_out]);
        }
        off += l.d_out;
    }
    Linear { wt, b: None, d_in, d_out }
}

impl LlamaBlock {
    pub fn from(ws: &super::st::Weights, prefix: &str, heads: usize, eps: f32) -> Result<LlamaBlock, String> {
        let l = |n: &str| Linear::from(ws, &format!("{prefix}.{n}"), false);
        let (wq, wk, wv, wo) = (l("attention.wq")?, l("attention.wk")?, l("attention.wv")?, l("attention.wo")?);
        let (w1, w2, w3) = (l("feed_forward.w1")?, l("feed_forward.w2")?, l("feed_forward.w3")?);
        let dim = wq.d_in;
        let hidden = w1.d_out;
        Ok(LlamaBlock {
            wqkv: fuse(&[&wq, &wk, &wv]),
            wo,
            w13: fuse(&[&w1, &w3]),
            w2,
            attn_norm: ws.vec(&format!("{prefix}.attention_norm.weight"))?,
            ffn_norm: ws.vec(&format!("{prefix}.ffn_norm.weight"))?,
            heads,
            dim,
            hidden,
            eps,
        })
    }

    /// x (n x dim) updated in place.
    pub fn forward(&self, x: &mut [f32], n: usize) {
        let d = self.dim;
        let h = rms_norm(x, &self.attn_norm, d, self.eps);
        let qkv = self.wqkv.forward(&h, n);
        let mut q = vec![0.0f32; n * d];
        let mut k = vec![0.0f32; n * d];
        let mut v = vec![0.0f32; n * d];
        for i in 0..n {
            q[i * d..(i + 1) * d].copy_from_slice(&qkv[i * 3 * d..i * 3 * d + d]);
            k[i * d..(i + 1) * d].copy_from_slice(&qkv[i * 3 * d + d..i * 3 * d + 2 * d]);
            v[i * d..(i + 1) * d].copy_from_slice(&qkv[i * 3 * d + 2 * d..(i + 1) * 3 * d]);
        }
        let a = attention(&q, &k, &v, n, self.heads, d / self.heads);
        let o = self.wo.forward(&a, n);
        x.par_iter_mut().zip(o.par_iter()).for_each(|(xi, oi)| *xi += oi);
        let h = rms_norm(x, &self.ffn_norm, d, self.eps);
        let u = self.w13.forward(&h, n);
        let hd = self.hidden;
        let mut g = vec![0.0f32; n * hd];
        g.par_chunks_mut(hd).zip(u.par_chunks(2 * hd)).for_each(|(gr, ur)| {
            for j in 0..hd {
                gr[j] = silu(ur[j]) * ur[hd + j];
            }
        });
        let o = self.w2.forward(&g, n);
        x.par_iter_mut().zip(o.par_iter()).for_each(|(xi, oi)| *xi += oi);
    }
}
