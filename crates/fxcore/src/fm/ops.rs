//! Neural-network building blocks for foundation-model inference on the CPU
//! (natively and in WebAssembly, where rayon runs on Web Workers and the
//! inner loops vectorise to SIMD128). Layouts follow PyTorch: a Linear weight
//! is (out, in), a Conv1d weight is (out, in, kernel), activations are
//! row-major (rows = tokens).

use super::simd::{self, L, V};
use rayon::prelude::*;

/// Columns per packed panel and rows per register tile of the GEMM kernel.
const NR: usize = 2 * L;
const MR: usize = 4;
/// Depth of a panel slice: KC x NR stays in the first-level cache.
const KC: usize = 256;

/// C (M x NR) = A (M x k) * B (k x NR panel), plus C when `acc`.
///
/// # Safety
/// `a` has M rows of k values `lda` apart, `b` k*NR values, `c` M rows of NR values `ldc` apart.
#[inline(always)]
unsafe fn tile<const M: usize>(k: usize, a: *const f32, lda: usize, b: *const f32, c: *mut f32, ldc: usize, acc: bool) {
    let mut t = [[V::splat(0.0); 2]; M];
    for p in 0..k {
        let b0 = V::load(b.add(p * NR));
        let b1 = V::load(b.add(p * NR + L));
        for (i, ti) in t.iter_mut().enumerate() {
            let x = V::splat(*a.add(i * lda + p));
            ti[0] = ti[0].fma(x, b0);
            ti[1] = ti[1].fma(x, b1);
        }
    }
    for (i, ti) in t.iter().enumerate() {
        let r = c.add(i * ldc);
        if acc {
            V::load(r).add(ti[0]).store(r);
            V::load(r.add(L)).add(ti[1]).store(r.add(L));
        } else {
            ti[0].store(r);
            ti[1].store(r.add(L));
        }
    }
}

/// [`tile`] for 1 to MR rows.
///
/// # Safety
/// As [`tile`].
#[inline(always)]
unsafe fn tile_m(m: usize, k: usize, a: *const f32, lda: usize, b: *const f32, c: *mut f32, ldc: usize, acc: bool) {
    match m {
        4 => tile::<4>(k, a, lda, b, c, ldc, acc),
        3 => tile::<3>(k, a, lda, b, c, ldc, acc),
        2 => tile::<2>(k, a, lda, b, c, ldc, acc),
        _ => tile::<1>(k, a, lda, b, c, ldc, acc),
    }
}

/// B (k x n) cut into panels of NR columns, zero-padded: panel j holds k rows of NR values.
fn pack(b: &[f32], k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n.div_ceil(NR) * k * NR];
    for (j, pan) in out.chunks_mut(k * NR).enumerate() {
        let (c0, w) = (j * NR, NR.min(n - j * NR));
        for (p, r) in pan.chunks_mut(NR).enumerate() {
            r[..w].copy_from_slice(&b[p * n + c0..p * n + c0 + w]);
        }
    }
    out
}

/// Rows of C (nr x n) = rows of A (nr x k) * packed B.
fn gemm_rows(a: &[f32], bp: &[f32], c: &mut [f32], nr: usize, k: usize, n: usize, acc: bool) {
    let mut k0 = 0;
    while k0 < k {
        let kc = KC.min(k - k0);
        let add = acc || k0 > 0;
        for j in 0..n.div_ceil(NR) {
            let (c0, w) = (j * NR, NR.min(n - j * NR));
            let mut i = 0;
            while i < nr {
                let m = MR.min(nr - i);
                // SAFETY: the slices hold the ranges `tile` reads and writes; a partial panel goes through a full tile on the stack
                unsafe {
                    let ap = a.as_ptr().add(i * k + k0);
                    let bpp = bp.as_ptr().add(j * k * NR + k0 * NR);
                    if w == NR {
                        tile_m(m, kc, ap, k, bpp, c.as_mut_ptr().add(i * n + c0), n, add);
                    } else {
                        let mut t = [0.0f32; MR * NR];
                        tile_m(m, kc, ap, k, bpp, t.as_mut_ptr(), NR, false);
                        for r in 0..m {
                            for q in 0..w {
                                let y = &mut c[(i + r) * n + c0 + q];
                                *y = if add { *y } else { 0.0 } + t[r * NR + q];
                            }
                        }
                    }
                }
                i += m;
            }
        }
        k0 += kc;
    }
}

/// C (m x n) = A (m x k) * B (k x n), all row-major. B is packed into panels
/// and blocks of rows run in parallel through a register-tiled kernel. When
/// `acc` is false C is overwritten.
pub fn gemm(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize, acc: bool) {
    debug_assert!(a.len() >= m * k && b.len() >= k * n && c.len() >= m * n);
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        if !acc {
            c[..m * n].fill(0.0);
        }
        return;
    }
    let bp = pack(b, k, n);
    // small enough to balance across threads, large enough to amortise a task
    let rows = ((1usize << 18) / (k * n).max(1)).clamp(1, 64) * MR;
    c[..m * n].par_chunks_mut(rows * n).enumerate().for_each(|(i, cb)| {
        let nr = cb.len() / n;
        gemm_rows(&a[i * rows * k..], &bp, cb, nr, k, n, acc);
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

/// GELU / SiLU of a whole array, in parallel and vectorised.
pub fn gelu_slice(x: &mut [f32]) {
    x.par_chunks_mut(4096).for_each(|c| simd::map_slice(c, simd::gelu));
}

/// SwiGLU gate: out[j] = silu(u[j]) * u[h + j] for each row of `u` (2h wide).
fn swiglu(u: &[f32], out: &mut [f32], h: usize) {
    out.par_chunks_mut(h * 16).zip(u.par_chunks(2 * h * 16)).for_each(|(gb, ub)| {
        for (g, u) in gb.chunks_mut(h).zip(ub.chunks(2 * h)) {
            g.copy_from_slice(&u[..h]);
            simd::map_slice(g, simd::silu);
            g.iter_mut().zip(&u[h..]).for_each(|(a, b)| *a *= b);
        }
    });
}

/// In-place softmax of each row.
pub fn softmax_rows(x: &mut [f32], n: usize) {
    x.par_chunks_mut(n).for_each(|r| {
        let m = r.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        simd::map_slice(r, |v| simd::exp(v.sub(V::splat(m))));
        let inv = 1.0 / r.iter().sum::<f32>();
        r.iter_mut().for_each(|v| *v *= inv);
    });
}

/// Multi-head scaled dot-product attention without a mask.
/// q, k, v: (n x heads*hd), row-major (head h at columns h*hd..). Returns
/// (n x heads*hd).
pub fn attention(q: &[f32], k: &[f32], v: &[f32], n: usize, heads: usize, hd: usize) -> Vec<f32> {
    attention_ld(q, k, v, heads * hd, n, heads, hd)
}

/// [`attention`] on rows that are `ld` values apart (a fused q|k|v array needs
/// no copies). Keys and values are packed once per head; blocks of queries run
/// in parallel and walk the keys in tiles that stay in cache, with a running
/// maximum so the softmax needs no second pass over the scores.
pub fn attention_ld(q: &[f32], k: &[f32], v: &[f32], ld: usize, n: usize, heads: usize, hd: usize) -> Vec<f32> {
    let d = heads * hd;
    let scale = 1.0 / (hd as f32).sqrt();
    let mut out = vec![0.0f32; n * d];
    if n == 0 {
        return out;
    }
    let np = n.div_ceil(NR); // key panels
    let nv = np * NR; // keys, padded
    let vp = hd.div_ceil(NR); // value panels
    // per head: keys as panels of NR keys (hd rows of NR), values as panels of NR columns (nv rows of NR)
    let (klen, vlen) = (np * hd * NR, vp * nv * NR);
    let mut kv = vec![0.0f32; heads * (klen + vlen)];
    kv.par_chunks_mut(klen + vlen).enumerate().for_each(|(h, b)| {
        let (kb, vb) = b.split_at_mut(klen);
        for i in 0..n {
            let kr = &k[i * ld + h * hd..i * ld + (h + 1) * hd];
            let (p, lane) = (i / NR, i % NR);
            for (j, x) in kr.iter().enumerate() {
                kb[p * hd * NR + j * NR + lane] = *x;
            }
            let vr = &v[i * ld + h * hd..i * ld + (h + 1) * hd];
            for (j, c) in vr.chunks(NR).enumerate() {
                let at = (j * nv + i) * NR;
                vb[at..at + c.len()].copy_from_slice(c);
            }
        }
    });
    const T: usize = 256; // keys per tile
    const QB: usize = 8 * MR;
    out.par_chunks_mut(QB * d).enumerate().for_each(|(qb, ob)| {
        let nq = ob.len() / d;
        let hp = vp * NR;
        let mut s = vec![0.0f32; MR * T];
        let mut o = vec![0.0f32; MR * hp];
        let mut qs = vec![0.0f32; MR * hd];
        for h in 0..heads {
            let (kb, vb) = kv[h * (klen + vlen)..(h + 1) * (klen + vlen)].split_at(klen);
            let mut i = 0;
            while i < nq {
                let m = MR.min(nq - i);
                for r in 0..m {
                    let at = (qb * QB + i + r) * ld + h * hd;
                    for j in 0..hd {
                        qs[r * hd + j] = q[at + j] * scale;
                    }
                }
                o.fill(0.0);
                let mut top = [f32::NEG_INFINITY; MR];
                let mut sum = [0.0f32; MR];
                let mut k0 = 0;
                while k0 < nv {
                    let t = T.min(nv - k0);
                    // SAFETY: tiles stay inside s (MR x T), o (MR x hp) and the packed panels
                    unsafe {
                        let mut p = 0;
                        while p < t {
                            tile_m(m, hd, qs.as_ptr(), hd, kb.as_ptr().add((k0 + p) / NR * hd * NR), s.as_mut_ptr().add(p), T, false);
                            p += NR;
                        }
                    }
                    for r in 0..m {
                        let row = &mut s[r * T..r * T + t];
                        if k0 + t > n {
                            row[n - k0..].fill(f32::NEG_INFINITY);
                        }
                        let mut mx = V::splat(f32::NEG_INFINITY);
                        // SAFETY: t is a multiple of NR, so of L
                        unsafe {
                            for c in row.chunks_exact(L) {
                                mx = mx.max(V::load(c.as_ptr()));
                            }
                            let mx = mx.hmax();
                            if mx > top[r] {
                                if top[r] > f32::NEG_INFINITY {
                                    let f = (top[r] - mx).exp();
                                    sum[r] *= f;
                                    o[r * hp..(r + 1) * hp].iter_mut().for_each(|x| *x *= f);
                                }
                                top[r] = mx;
                            }
                            let base = V::splat(top[r]);
                            let mut acc = V::splat(0.0);
                            for c in row.chunks_exact_mut(L) {
                                let e = simd::exp(V::load(c.as_ptr()).sub(base));
                                acc = acc.add(e);
                                e.store(c.as_mut_ptr());
                            }
                            sum[r] += acc.sum();
                        }
                    }
                    // SAFETY: as above
                    unsafe {
                        for j in 0..vp {
                            tile_m(m, t, s.as_ptr(), T, vb.as_ptr().add((j * nv + k0) * NR), o.as_mut_ptr().add(j * NR), hp, true);
                        }
                    }
                    k0 += t;
                }
                for r in 0..m {
                    let inv = 1.0 / sum[r];
                    let dst = &mut ob[(i + r) * d + h * hd..(i + r) * d + (h + 1) * hd];
                    dst.iter_mut().zip(&o[r * hp..]).for_each(|(a, b)| *a = b * inv);
                }
                i += m;
            }
        }
    });
    out
}

/// Single-threaded gemm (C = A B) for use inside parallel tasks.
pub fn gemm_serial(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    if m < 4 {
        // too few rows to pay for packing B
        c[..m * n].fill(0.0);
        for i in 0..m {
            let ci = &mut c[i * n..(i + 1) * n];
            for p in 0..k {
                let x = a[i * k + p];
                ci.iter_mut().zip(&b[p * n..(p + 1) * n]).for_each(|(y, z)| *y += x * z);
            }
        }
        return;
    }
    if k == 0 {
        c[..m * n].fill(0.0);
        return;
    }
    gemm_rows(a, &pack(b, k, n), &mut c[..m * n], m, k, n, false);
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

fn add(x: &mut [f32], o: &[f32]) {
    x.par_chunks_mut(8192).zip(o.par_chunks(8192)).for_each(|(a, b)| a.iter_mut().zip(b).for_each(|(x, y)| *x += y));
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
        let a = attention_ld(&qkv, &qkv[d..], &qkv[2 * d..], 3 * d, n, self.heads, d / self.heads);
        let o = self.wo.forward(&a, n);
        add(x, &o);
        let h = rms_norm(x, &self.ffn_norm, d, self.eps);
        let u = self.w13.forward(&h, n);
        let hd = self.hidden;
        let mut g = vec![0.0f32; n * hd];
        swiglu(&u, &mut g, hd);
        let o = self.w2.forward(&g, n);
        add(x, &o);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rnd(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((s >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
            })
            .collect()
    }
    fn close(a: &[f32], b: &[f64], tol: f64) {
        let m = b.iter().fold(0.0f64, |m, x| m.max(x.abs())).max(1e-30);
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            assert!((*x as f64 - y).abs() <= tol * m, "{i}: {x} vs {y}");
        }
    }

    #[test]
    fn gemm_matches_definition() {
        for (m, k, n) in [(1, 1, 1), (3, 7, 5), (4, 16, 16), (9, 300, 33), (67, 64, 50), (130, 17, 129)] {
            let (a, b) = (rnd(m * k, 1), rnd(k * n, 2));
            let mut want = vec![0f64; m * n];
            for i in 0..m {
                for p in 0..k {
                    for j in 0..n {
                        want[i * n + j] += a[i * k + p] as f64 * b[p * n + j] as f64;
                    }
                }
            }
            let mut c = vec![9.0f32; m * n];
            gemm(&a, &b, &mut c, m, k, n, false);
            close(&c, &want, 2e-6);
            gemm_serial(&a, &b, &mut c, m, k, n);
            close(&c, &want, 2e-6);
            gemm(&a, &b, &mut c, m, k, n, true);
            close(&c, &want.iter().map(|x| 2.0 * x).collect::<Vec<_>>(), 2e-6);
        }
    }

    #[test]
    fn attention_matches_definition() {
        for (n, heads, hd) in [(1, 1, 4), (5, 2, 6), (259, 3, 20), (700, 2, 64)] {
            let d = heads * hd;
            let qkv: Vec<f32> = rnd(n * 3 * d, 5).iter().map(|x| x * 3.0).collect();
            let mut want = vec![0f64; n * d];
            for h in 0..heads {
                for i in 0..n {
                    let q = &qkv[i * 3 * d + h * hd..][..hd];
                    let s: Vec<f64> = (0..n).map(|j| (0..hd).map(|c| q[c] as f64 * qkv[j * 3 * d + d + h * hd + c] as f64).sum::<f64>() / (hd as f64).sqrt()).collect();
                    let m = s.iter().cloned().fold(f64::MIN, f64::max);
                    let e: Vec<f64> = s.iter().map(|x| (x - m).exp()).collect();
                    let t: f64 = e.iter().sum();
                    for j in 0..n {
                        for c in 0..hd {
                            want[i * d + h * hd + c] += e[j] / t * qkv[j * 3 * d + 2 * d + h * hd + c] as f64;
                        }
                    }
                }
            }
            close(&attention_ld(&qkv, &qkv[d..], &qkv[2 * d..], 3 * d, n, heads, hd), &want, 1e-5); // scores reach 30, so f32 rounding alone gives a few 1e-6 after exp
        }
    }

    #[test]
    fn vector_functions_match_libm() {
        let xs: Vec<f32> = (0..4003).map(|i| (i as f32 - 2001.0) * 0.01).collect();
        let mut g = xs.clone();
        gelu_slice(&mut g);
        let mut e = xs.clone();
        simd::map_slice(&mut e, simd::exp);
        let mut s = xs.clone();
        simd::map_slice(&mut s, simd::silu);
        for (i, &x) in xs.iter().enumerate() {
            let x6 = x as f64;
            let ge = 0.5 * x6 * libm::erfc(-x6 * std::f64::consts::FRAC_1_SQRT_2);
            assert!((g[i] as f64 - ge).abs() < 3e-7 * x6.abs().max(1.0), "gelu {x}: {} {ge}", g[i]);
            assert!((e[i] as f64 / x6.exp() - 1.0).abs() < 3e-7, "exp {x}: {}", e[i]);
            let si = x6 / (1.0 + (-x6).exp());
            assert!((s[i] as f64 - si).abs() < 3e-7 * x6.abs().max(1.0), "silu {x}: {} {si}", s[i]);
        }
    }
}
