//! Hidden Markov models of brain-state dynamics, after osl-dynamic
//! (Gohil et al. 2024; Vidaurre et al. 2018).
//!
//! * Data preparation: time-delay embedding (TDE) of parcel / sensor time
//!   courses, PCA to a lower dimension and standardisation (TDE-HMM), or
//!   amplitude envelopes with a moving average (AE-HMM).
//! * Observation model: multivariate Gaussian per state; zero mean with a full
//!   covariance for TDE-HMM (the covariance of the embedded data encodes each
//!   state's power spectra and coherence), or learned mean + covariance.
//! * Inference: exact Baum–Welch EM with the scaled forward–backward algorithm,
//!   several random initialisations, best log-likelihood kept.
//! * Summary statistics: fractional occupancy, mean lifetime, mean interval and
//!   switching rate (osl_dynamic.analysis.modes), state power spectra and
//!   coherence from state-weighted multitaper spectra
//!   (osl_dynamic.analysis.spectral.multitaper_spectra).
//!
//! The per-time likelihoods and the weighted covariances are the expensive
//! parts (T·K·D² each); they are exposed as separate steps so a WebGPU backend
//! (fxgpu::hmm) can replace them while the recursion stays on the CPU.

use crate::linalg::{eigh, Mat};
use rayon::prelude::*;
use rustfft::{num_complex::Complex64, FftPlanner};
use serde::{Deserialize, Serialize};

const LN_2PI: f64 = 1.8378770664093453;

// ------------------------------------------------------------------ data prep

/// Row-major time series: `x[t * d + j]`.
#[derive(Clone, Debug)]
pub struct Series {
    pub x: Vec<f64>,
    pub t: usize,
    pub d: usize,
}

impl Series {
    /// From channel-major `[n_ch x nt]` f32 data.
    pub fn from_channels(data: &[f32], n_ch: usize, nt: usize) -> Series {
        let mut x = vec![0.0; nt * n_ch];
        for c in 0..n_ch {
            for t in 0..nt {
                x[t * n_ch + c] = data[c * nt + t] as f64;
            }
        }
        Series { x, t: nt, d: n_ch }
    }
    pub fn row(&self, t: usize) -> &[f64] {
        &self.x[t * self.d..(t + 1) * self.d]
    }
    /// z-score every column (population SD, like osl-dynamic / sklearn).
    pub fn standardize(&mut self) {
        let (t, d) = (self.t, self.d);
        let mut mu = vec![0.0; d];
        for r in 0..t {
            for j in 0..d {
                mu[j] += self.x[r * d + j];
            }
        }
        mu.iter_mut().for_each(|m| *m /= t as f64);
        let mut var = vec![0.0; d];
        for r in 0..t {
            for j in 0..d {
                let v = self.x[r * d + j] - mu[j];
                var[j] += v * v;
            }
        }
        let sd: Vec<f64> = var.iter().map(|v| (v / t as f64).sqrt().max(1e-300)).collect();
        self.x.par_chunks_mut(d).for_each(|row| {
            for j in 0..d {
                row[j] = (row[j] - mu[j]) / sd[j];
            }
        });
    }
}

/// Time-delay embedding with `n_emb` lags (osl_dynamic.data.processing.time_embed):
/// row t holds x[t .. t + n_emb) for every channel; length T - n_emb + 1. The
/// sample at the centre lag ((n_emb-1)/2) is the time stamp of each row.
pub fn time_embed(s: &Series, n_emb: usize) -> Series {
    let n_emb = n_emb.max(1);
    let t = s.t + 1 - n_emb;
    let d = s.d * n_emb;
    let mut x = vec![0.0; t * d];
    x.par_chunks_mut(d).enumerate().for_each(|(r, row)| {
        for l in 0..n_emb {
            // reversed lag order like osl-dynamic ([:, ::-1] on the strided view)
            let src = s.row(r + n_emb - 1 - l);
            for c in 0..s.d {
                row[c * n_emb + l] = src[c];
            }
        }
    });
    Series { x, t, d }
}

/// Covariance (1/T, centred) of a series.
pub fn covariance(s: &Series, center: bool) -> (Mat, Vec<f64>) {
    let d = s.d;
    let mu: Vec<f64> = if center {
        let mut m = vec![0.0; d];
        for r in 0..s.t {
            for j in 0..d {
                m[j] += s.x[r * d + j];
            }
        }
        m.iter().map(|v| v / s.t as f64).collect()
    } else {
        vec![0.0; d]
    };
    let w = vec![1.0; s.t];
    let mut c = weighted_scatter(s, &w, &mu);
    c.data.iter_mut().for_each(|v| *v /= s.t as f64);
    (c, mu)
}

/// Σ_t w_t (x_t - mu)(x_t - mu)^T, parallel over time blocks.
pub fn weighted_scatter(s: &Series, w: &[f64], mu: &[f64]) -> Mat {
    let d = s.d;
    const BL: usize = 512;
    let parts: Vec<Vec<f64>> = (0..s.t.div_ceil(BL))
        .into_par_iter()
        .map(|b| {
            let mut acc = vec![0.0; d * d];
            let mut v = vec![0.0; d];
            for t in b * BL..((b + 1) * BL).min(s.t) {
                let wt = w[t];
                if wt == 0.0 {
                    continue;
                }
                let r = s.row(t);
                for j in 0..d {
                    v[j] = r[j] - mu[j];
                }
                for i in 0..d {
                    let a = wt * v[i];
                    let row = &mut acc[i * d..i * d + i + 1];
                    for j in 0..=i {
                        row[j] += a * v[j];
                    }
                }
            }
            acc
        })
        .collect();
    let mut m = Mat::zeros(d, d);
    for p in parts {
        for (a, b) in m.data.iter_mut().zip(p) {
            *a += b;
        }
    }
    for i in 0..d {
        for j in 0..i {
            let v = m.at(i, j);
            m.set(j, i, v);
        }
    }
    m
}

/// PCA (osl_dynamic.data.processing: eigenvectors of the covariance, largest
/// first, deterministic sign). Returns the projected series, the components
/// (n_pca x d) and the explained-variance ratio.
pub fn pca(s: &Series, n_pca: usize) -> (Series, Mat, f64) {
    let (c, mu) = covariance(s, true);
    let (vals, vecs) = eigh(&c); // ascending
    let d = s.d;
    let n = n_pca.min(d).max(1);
    let mut comp = Mat::zeros(n, d);
    for k in 0..n {
        let col = d - 1 - k;
        let mut v: Vec<f64> = (0..d).map(|i| vecs.at(i, col)).collect();
        // sign: largest absolute loading positive
        let imax = (0..d).max_by(|&a, &b| v[a].abs().partial_cmp(&v[b].abs()).unwrap()).unwrap();
        if v[imax] < 0.0 {
            v.iter_mut().for_each(|x| *x = -*x);
        }
        comp.row_mut(k).copy_from_slice(&v);
    }
    let tot: f64 = vals.iter().map(|v| v.max(0.0)).sum();
    let kept: f64 = vals.iter().rev().take(n).map(|v| v.max(0.0)).sum();
    let mut x = vec![0.0; s.t * n];
    x.par_chunks_mut(n).enumerate().for_each(|(t, out)| {
        let r = s.row(t);
        for k in 0..n {
            let cr = comp.row(k);
            let mut a = 0.0;
            for j in 0..d {
                a += cr[j] * (r[j] - mu[j]);
            }
            out[k] = a;
        }
    });
    (Series { x, t: s.t, d: n }, comp, if tot > 0.0 { kept / tot } else { 0.0 })
}

/// Amplitude envelope (|analytic signal|) of every column, then a centred moving
/// average of `win` samples (valid part only, like osl-dynamic's moving_average).
pub fn amplitude_envelope(s: &Series, win: usize) -> Series {
    let (t, d) = (s.t, s.d);
    let cols: Vec<Vec<f64>> = (0..d)
        .into_par_iter()
        .map(|j| {
            let x: Vec<f64> = (0..t).map(|r| s.x[r * d + j]).collect();
            let mut pl = FftPlanner::new();
            crate::signal::hilbert(&x, &mut pl).iter().map(|c| c.norm()).collect()
        })
        .collect();
    let w = win.max(1);
    let tn = t + 1 - w;
    let mut x = vec![0.0; tn * d];
    for j in 0..d {
        let c = &cols[j];
        let mut acc: f64 = c[..w].iter().sum();
        for r in 0..tn {
            x[r * d + j] = acc / w as f64;
            if r + w < t {
                acc += c[r + w] - c[r];
            }
        }
    }
    Series { x, t: tn, d }
}

/// Symmetric orthogonalisation (Colclough et al. 2015) of parcel time courses to
/// remove zero-lag spatial leakage: X <- U V^T * diag(norms), the closest
/// orthogonal set of time courses. `x` is channel-major [n x nt].
pub fn symmetric_orthogonalise(x: &mut [f32], n: usize, nt: usize) {
    // M = X^T (nt x n); closest orthonormal-columns matrix is U V^T (thin SVD)
    // = M (M^T M)^{-1/2}; keep the original column norms.
    let mut g = Mat::zeros(n, n);
    for i in 0..n {
        for j in 0..=i {
            let mut s = 0.0;
            let (a, b) = (&x[i * nt..(i + 1) * nt], &x[j * nt..(j + 1) * nt]);
            for t in 0..nt {
                s += a[t] as f64 * b[t] as f64;
            }
            g.set(i, j, s);
            g.set(j, i, s);
        }
    }
    let norms: Vec<f64> = (0..n).map(|i| g.at(i, i).sqrt()).collect();
    let (vals, vecs) = eigh(&g);
    let mut ih = Mat::zeros(n, n); // G^{-1/2}
    let vmax = vals.iter().cloned().fold(0.0, f64::max);
    for k in 0..n {
        if vals[k] <= vmax * 1e-12 {
            continue;
        }
        let s = 1.0 / vals[k].sqrt();
        for i in 0..n {
            for j in 0..n {
                ih.data[i * n + j] += s * vecs.at(i, k) * vecs.at(j, k);
            }
        }
    }
    let old = x.to_vec();
    x.par_chunks_mut(nt).enumerate().for_each(|(j, row)| {
        for t in 0..nt {
            let mut s = 0.0;
            for i in 0..n {
                s += old[i * nt + t] as f64 * ih.at(i, j);
            }
            row[t] = (s * norms[j]) as f32;
        }
    });
}

// ------------------------------------------------------------------ the model

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HmmParams {
    pub k: usize,
    pub d: usize,
    pub pi: Vec<f64>,
    /// row-stochastic K x K
    pub trans: Vec<f64>,
    /// K x D
    pub means: Vec<f64>,
    /// K x D x D
    pub covs: Vec<f64>,
    pub learn_means: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct FitOptions {
    pub k: usize,
    pub learn_means: bool,
    pub n_init: usize,
    pub n_init_iter: usize,
    pub max_iter: usize,
    pub tol: f64,
    pub seed: u64,
    /// diagonal loading added to every covariance (standardised units)
    pub cov_eps: f64,
    /// initial self-transition probability (osl-dynamic: 0.9)
    pub init_stay: f64,
}

impl Default for FitOptions {
    fn default() -> Self {
        FitOptions { k: 8, learn_means: false, n_init: 3, n_init_iter: 5, max_iter: 200, tol: 1e-5, seed: 42, cov_eps: 1e-6, init_stay: 0.9 }
    }
}

/// Small deterministic RNG (splitmix64 / xorshift*), shared with the tests.
pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed ^ 0x9E37_79B9_7F4A_7C15)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    pub fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn normal(&mut self) -> f64 {
        let u1 = self.uniform().max(1e-300);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
    pub fn gamma1(&mut self) -> f64 {
        -self.uniform().max(1e-300).ln()
    }
}

/// Per-state precomputation for the Gaussian likelihood: W = L^{-1} (lower
/// triangular, Σ = L L^T) and log|Σ|.
pub struct StatePrec {
    pub w: Vec<f64>,
    pub logdet: f64,
}

pub fn cholesky(a: &[f64], d: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0; d * d];
    for i in 0..d {
        for j in 0..=i {
            let mut s = a[i * d + j];
            for k in 0..j {
                s -= l[i * d + k] * l[j * d + k];
            }
            if i == j {
                if s <= 0.0 {
                    return None;
                }
                l[i * d + i] = s.sqrt();
            } else {
                l[i * d + j] = s / l[j * d + j];
            }
        }
    }
    Some(l)
}

fn tri_inverse(l: &[f64], d: usize) -> Vec<f64> {
    let mut w = vec![0.0; d * d];
    for c in 0..d {
        // solve L w_c = e_c (column c of L^{-1})
        for i in c..d {
            let mut s = if i == c { 1.0 } else { 0.0 };
            for k in c..i {
                s -= l[i * d + k] * w[k * d + c];
            }
            w[i * d + c] = s / l[i * d + i];
        }
    }
    w
}

pub fn state_prec(cov: &[f64], d: usize) -> StatePrec {
    let mut c = cov.to_vec();
    let mut eps = 0.0;
    let tr: f64 = (0..d).map(|i| cov[i * d + i]).sum::<f64>() / d as f64;
    loop {
        if let Some(l) = cholesky(&c, d) {
            let logdet = 2.0 * (0..d).map(|i| l[i * d + i].ln()).sum::<f64>();
            return StatePrec { w: tri_inverse(&l, d), logdet };
        }
        eps = if eps == 0.0 { 1e-10 * tr.max(1e-300) } else { eps * 10.0 };
        for i in 0..d {
            c[i * d + i] = cov[i * d + i] + eps;
        }
    }
}

/// log N(x_t | mu_k, Σ_k) for all t, k → T x K (row-major).
pub fn log_likelihoods(s: &Series, p: &HmmParams) -> Vec<f64> {
    let (d, k) = (s.d, p.k);
    let prec: Vec<StatePrec> = (0..k).map(|j| state_prec(&p.covs[j * d * d..(j + 1) * d * d], d)).collect();
    let mut out = vec![0.0; s.t * k];
    out.par_chunks_mut(k * 64).enumerate().for_each(|(b, blk)| {
        let mut v = vec![0.0; d];
        for (r, o) in blk.chunks_mut(k).enumerate() {
            let t = b * 64 + r;
            let x = s.row(t);
            for j in 0..k {
                let mu = &p.means[j * d..(j + 1) * d];
                for i in 0..d {
                    v[i] = x[i] - mu[i];
                }
                let w = &prec[j].w;
                let mut q = 0.0;
                for i in 0..d {
                    let wr = &w[i * d..i * d + i + 1];
                    let mut z = 0.0;
                    for (a, b) in wr.iter().zip(&v[..=i]) {
                        z += a * b;
                    }
                    q += z * z;
                }
                o[j] = -0.5 * (d as f64 * LN_2PI + prec[j].logdet + q);
            }
        }
    });
    out
}

pub struct EStep {
    /// T x K posterior state probabilities
    pub gamma: Vec<f64>,
    /// expected transition counts K x K
    pub xi: Vec<f64>,
    pub loglik: f64,
}

/// Scaled forward–backward given log-likelihoods (T x K).
pub fn forward_backward(ll: &[f64], t: usize, k: usize, pi: &[f64], trans: &[f64]) -> EStep {
    // b_t(j) = exp(ll - max_t) ; scale factors absorb the max
    let mut b = vec![0.0; t * k];
    let mut lmax = vec![0.0; t];
    b.par_chunks_mut(k).zip(lmax.par_iter_mut()).enumerate().for_each(|(r, (br, lm))| {
        let row = &ll[r * k..(r + 1) * k];
        let m = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        *lm = m;
        for j in 0..k {
            br[j] = (row[j] - m).exp();
        }
    });
    let mut alpha = vec![0.0; t * k];
    let mut c = vec![0.0; t];
    for j in 0..k {
        alpha[j] = pi[j] * b[j];
    }
    c[0] = alpha[..k].iter().sum::<f64>().max(1e-300);
    for j in 0..k {
        alpha[j] /= c[0];
    }
    for r in 1..t {
        let (prev, cur) = alpha.split_at_mut(r * k);
        let prev = &prev[(r - 1) * k..];
        let cur = &mut cur[..k];
        for j in 0..k {
            let mut s = 0.0;
            for i in 0..k {
                s += prev[i] * trans[i * k + j];
            }
            cur[j] = s * b[r * k + j];
        }
        let cs = cur.iter().sum::<f64>().max(1e-300);
        c[r] = cs;
        cur.iter_mut().for_each(|v| *v /= cs);
    }
    let mut beta = vec![0.0; t * k];
    for j in 0..k {
        beta[(t - 1) * k + j] = 1.0;
    }
    let mut xi = vec![0.0; k * k];
    for r in (0..t - 1).rev() {
        let (cur, next) = beta.split_at_mut((r + 1) * k);
        let next = &next[..k];
        let cur = &mut cur[r * k..];
        let bn = &b[(r + 1) * k..(r + 2) * k];
        let mut tmp = vec![0.0; k];
        for j in 0..k {
            tmp[j] = bn[j] * next[j];
        }
        for i in 0..k {
            let mut s = 0.0;
            for j in 0..k {
                s += trans[i * k + j] * tmp[j];
            }
            cur[i] = s / c[r + 1];
        }
        let ar = &alpha[r * k..(r + 1) * k];
        for i in 0..k {
            for j in 0..k {
                xi[i * k + j] += ar[i] * trans[i * k + j] * tmp[j] / c[r + 1];
            }
        }
    }
    let mut gamma = vec![0.0; t * k];
    gamma.par_chunks_mut(k).enumerate().for_each(|(r, g)| {
        let mut s = 0.0;
        for j in 0..k {
            g[j] = alpha[r * k + j] * beta[r * k + j];
            s += g[j];
        }
        let s = s.max(1e-300);
        g.iter_mut().for_each(|v| *v /= s);
    });
    let loglik = c.iter().map(|v| v.ln()).sum::<f64>() + lmax.iter().sum::<f64>();
    EStep { gamma, xi, loglik }
}

/// M-step for the transition model.
pub fn mstep_trans(e: &EStep, k: usize, p: &mut HmmParams) {
    p.pi.copy_from_slice(&e.gamma[..k]);
    for i in 0..k {
        let s: f64 = e.xi[i * k..(i + 1) * k].iter().sum();
        if s > 0.0 {
            for j in 0..k {
                p.trans[i * k + j] = e.xi[i * k + j] / s;
            }
        }
    }
}

/// M-step for the observation model (CPU): weighted means and covariances.
pub fn mstep_obs(s: &Series, gamma: &[f64], k: usize, p: &mut HmmParams, eps: f64) {
    let d = s.d;
    let covs: Vec<(Vec<f64>, Vec<f64>)> = (0..k)
        .map(|j| {
            let w: Vec<f64> = (0..s.t).map(|t| gamma[t * k + j]).collect();
            let n: f64 = w.iter().sum::<f64>().max(1e-12);
            let mu = if p.learn_means {
                let mut m = vec![0.0; d];
                for t in 0..s.t {
                    let r = s.row(t);
                    for i in 0..d {
                        m[i] += w[t] * r[i];
                    }
                }
                m.iter().map(|v| v / n).collect()
            } else {
                vec![0.0; d]
            };
            let sc = weighted_scatter(s, &w, &mu);
            let mut c: Vec<f64> = sc.data.iter().map(|v| v / n).collect();
            for i in 0..d {
                c[i * d + i] += eps;
            }
            (mu, c)
        })
        .collect();
    for (j, (mu, c)) in covs.into_iter().enumerate() {
        p.means[j * d..(j + 1) * d].copy_from_slice(&mu);
        p.covs[j * d * d..(j + 1) * d * d].copy_from_slice(&c);
    }
}

/// Observation model from a hard / soft state time course.
pub fn init_from_assignment(s: &Series, gamma: &[f64], o: &FitOptions) -> HmmParams {
    let (k, d) = (o.k, s.d);
    let stay = o.init_stay.clamp(1.0 / k as f64, 0.999);
    let off = if k > 1 { (1.0 - stay) / (k - 1) as f64 } else { 0.0 };
    let mut p = HmmParams {
        k,
        d,
        pi: vec![1.0 / k as f64; k],
        trans: (0..k * k).map(|i| if i / k == i % k { stay } else { off }).collect(),
        means: vec![0.0; k * d],
        covs: vec![0.0; k * d * d],
        learn_means: o.learn_means,
    };
    if k == 1 {
        p.trans = vec![1.0];
    }
    mstep_obs(s, gamma, k, &mut p, o.cov_eps);
    p
}

/// Random state time course initialisation (osl-dynamic
/// `random_state_time_course_initialization`): sample a state sequence from a
/// Markov chain with the initial transition matrix, then estimate the
/// observation model from it.
pub fn random_init(s: &Series, o: &FitOptions, rng: &mut Rng) -> HmmParams {
    let k = o.k;
    let stay = o.init_stay.clamp(1.0 / k as f64, 0.999);
    let mut g = vec![0.0; s.t * k];
    let mut st = (rng.uniform() * k as f64) as usize % k;
    for t in 0..s.t {
        if t > 0 && rng.uniform() > stay {
            let mut n = (rng.uniform() * (k - 1) as f64) as usize % (k - 1).max(1);
            if n >= st {
                n += 1;
            }
            st = n.min(k - 1);
        }
        g[t * k + st] = 1.0;
    }
    init_from_assignment(s, &g, o)
}

pub struct FitResult {
    pub params: HmmParams,
    pub gamma: Vec<f64>,
    pub loglik: f64,
    pub history: Vec<f64>,
    pub n_iter: usize,
    pub init_logliks: Vec<f64>,
}

/// One EM iteration (CPU); returns the E-step of the current parameters.
pub fn em_step(s: &Series, p: &mut HmmParams, eps: f64) -> EStep {
    let ll = log_likelihoods(s, p);
    let e = forward_backward(&ll, s.t, p.k, &p.pi, &p.trans);
    mstep_trans(&e, p.k, p);
    mstep_obs(s, &e.gamma, p.k, p, eps);
    e
}

pub fn fit(s: &Series, o: &FitOptions, progress: &dyn Fn(&str, f64)) -> FitResult {
    let mut rng = Rng::new(o.seed);
    let mut best: Option<(f64, HmmParams)> = None;
    let mut init_ll = vec![];
    for i in 0..o.n_init.max(1) {
        let mut p = random_init(s, o, &mut rng);
        let mut ll = f64::NEG_INFINITY;
        for _ in 0..o.n_init_iter.max(1) {
            ll = em_step(s, &mut p, o.cov_eps).loglik;
        }
        progress(&format!("initialisation {}/{}: log-likelihood {:.1}", i + 1, o.n_init, ll), (i + 1) as f64 / (o.n_init + 1) as f64 * 0.3);
        init_ll.push(ll);
        if best.as_ref().map_or(true, |b| ll > b.0) {
            best = Some((ll, p));
        }
    }
    let mut p = best.unwrap().1;
    let mut hist = vec![];
    let mut prev = f64::NEG_INFINITY;
    let mut it = 0;
    while it < o.max_iter {
        let e = em_step(s, &mut p, o.cov_eps);
        hist.push(e.loglik);
        it += 1;
        let rel = (e.loglik - prev).abs() / e.loglik.abs().max(1.0);
        progress(&format!("EM iteration {it}: log-likelihood {:.2}", e.loglik), 0.3 + 0.7 * (it as f64 / o.max_iter as f64));
        if rel < o.tol {
            break;
        }
        prev = e.loglik;
    }
    let ll = log_likelihoods(s, &p);
    let e = forward_backward(&ll, s.t, p.k, &p.pi, &p.trans);
    FitResult { params: p, gamma: e.gamma, loglik: e.loglik, history: hist, n_iter: it, init_logliks: init_ll }
}

/// Most probable state sequence (Viterbi, log domain).
pub fn viterbi(ll: &[f64], t: usize, k: usize, pi: &[f64], trans: &[f64]) -> Vec<usize> {
    let lt: Vec<f64> = trans.iter().map(|v| v.max(1e-300).ln()).collect();
    let mut delta: Vec<f64> = (0..k).map(|j| pi[j].max(1e-300).ln() + ll[j]).collect();
    let mut back = vec![0u8; t * k];
    for r in 1..t {
        let mut nd = vec![0.0; k];
        for j in 0..k {
            let (mut bi, mut bv) = (0, f64::NEG_INFINITY);
            for i in 0..k {
                let v = delta[i] + lt[i * k + j];
                if v > bv {
                    bv = v;
                    bi = i;
                }
            }
            nd[j] = bv + ll[r * k + j];
            back[r * k + j] = bi as u8;
        }
        delta = nd;
    }
    let mut path = vec![0; t];
    path[t - 1] = (0..k).max_by(|&a, &b| delta[a].partial_cmp(&delta[b]).unwrap()).unwrap();
    for r in (1..t).rev() {
        path[r - 1] = back[r * k + path[r]] as usize;
    }
    path
}

pub fn argmax_states(gamma: &[f64], k: usize) -> Vec<usize> {
    gamma.chunks(k).map(|g| (0..k).max_by(|&a, &b| g[a].partial_cmp(&g[b]).unwrap()).unwrap()).collect()
}

// ------------------------------------------------------------ summary stats

#[derive(Clone, Debug, Serialize)]
pub struct SummaryStats {
    pub fractional_occupancy: Vec<f64>,
    /// mean lifetime (s)
    pub mean_lifetime: Vec<f64>,
    /// mean interval between visits (s)
    pub mean_interval: Vec<f64>,
    /// visits per second
    pub switching_rate: Vec<f64>,
    pub n_visits: Vec<usize>,
    /// all lifetimes (s) per state, for histograms
    pub lifetimes: Vec<Vec<f64>>,
}

/// osl_dynamic.analysis.modes: fractional_occupancies, lifetimes, intervals,
/// switching_rates on a hard state time course.
pub fn summary_stats(states: &[usize], k: usize, fs: f64) -> SummaryStats {
    let t = states.len();
    let mut fo = vec![0.0; k];
    for &s in states {
        fo[s] += 1.0;
    }
    fo.iter_mut().for_each(|v| *v /= t.max(1) as f64);
    // runs
    let mut runs: Vec<(usize, usize, usize)> = vec![]; // (state, start, len)
    let mut i = 0;
    while i < t {
        let s = states[i];
        let mut j = i;
        while j < t && states[j] == s {
            j += 1;
        }
        runs.push((s, i, j - i));
        i = j;
    }
    let mut lifetimes = vec![vec![]; k];
    let mut intervals = vec![vec![]; k];
    let mut last_end: Vec<Option<usize>> = vec![None; k];
    let mut onsets = vec![0usize; k];
    for &(s, st, len) in &runs {
        lifetimes[s].push(len as f64 / fs);
        if let Some(e) = last_end[s] {
            intervals[s].push((st - e) as f64 / fs);
        }
        last_end[s] = Some(st + len);
        if st > 0 {
            onsets[s] += 1;
        }
    }
    let mean = |v: &Vec<f64>| if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 };
    let dur = t as f64 / fs;
    SummaryStats {
        fractional_occupancy: fo,
        mean_lifetime: lifetimes.iter().map(mean).collect(),
        mean_interval: intervals.iter().map(mean).collect(),
        switching_rate: onsets.iter().map(|&n| n as f64 / dur).collect(),
        n_visits: lifetimes.iter().map(|v| v.len()).collect(),
        lifetimes,
    }
}

// ------------------------------------------------------------ state spectra

/// DPSS (Slepian) tapers by the tridiagonal eigenproblem (Percival & Walden),
/// normalised to unit energy; same as scipy.signal.windows.dpss(norm=2).
pub fn dpss(n: usize, nw: f64, k: usize) -> Vec<Vec<f64>> {
    let w = nw / n as f64;
    let c = (2.0 * std::f64::consts::PI * w).cos();
    let mut m = Mat::zeros(n, n);
    for i in 0..n {
        let x = i as f64;
        m.set(i, i, ((n as f64 - 1.0 - 2.0 * x) / 2.0).powi(2) * c);
        if i + 1 < n {
            let v = (i + 1) as f64 * (n - i - 1) as f64 / 2.0;
            m.set(i, i + 1, v);
            m.set(i + 1, i, v);
        }
    }
    let (_, vecs) = eigh(&m);
    (0..k)
        .map(|q| {
            let col = n - 1 - q;
            let mut v: Vec<f64> = (0..n).map(|i| vecs.at(i, col)).collect();
            let nrm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            v.iter_mut().for_each(|x| *x /= nrm);
            // scipy sign convention: symmetric tapers have positive sum,
            // antisymmetric tapers a positive first lobe
            let s: f64 = if q % 2 == 0 { v.iter().sum() } else { v.iter().enumerate().map(|(i, x)| (n as f64 - 1.0 - 2.0 * i as f64) * x).sum() };
            if s < 0.0 {
                v.iter_mut().for_each(|x| *x = -*x);
            }
            v
        })
        .collect()
}

pub struct StateSpectra {
    pub freqs: Vec<f64>,
    /// K x C x F
    pub psd: Vec<f64>,
    /// K x C x C (band-averaged coherence)
    pub coh: Vec<f64>,
}

/// State-conditioned multitaper spectra (osl_dynamic.analysis.spectral.multitaper_spectra):
/// the data (`c` channels, row-major Series) are multiplied by each state's
/// probability, cut into non-overlapping windows, multitapered, and the
/// cross-spectra averaged and rescaled by the state's total weight. Coherence
/// is averaged over [fmin, fmax].
pub fn state_spectra(x: &Series, alpha: &[f64], k: usize, fs: f64, win: usize, nw: f64, n_tapers: usize, fmin: f64, fmax: f64) -> StateSpectra {
    state_spectra_opt(x, alpha, k, fs, win, nw, n_tapers, fmin, fmax, true)
}

/// As [`state_spectra`]; with `with_coh = false` only the power spectra are
/// computed (memory O(C·F) instead of O(C²·F)), and `coh` is empty.
#[allow(clippy::too_many_arguments)]
pub fn state_spectra_opt(x: &Series, alpha: &[f64], k: usize, fs: f64, win: usize, nw: f64, n_tapers: usize, fmin: f64, fmax: f64, with_coh: bool) -> StateSpectra {
    let (t, c) = (x.t, x.d);
    let win = win.min(t).max(8);
    let nfft = win.next_power_of_two();
    let tapers = dpss(win, nw, n_tapers);
    let fidx: Vec<usize> = (0..=nfft / 2).filter(|&i| { let f = i as f64 * fs / nfft as f64; f >= fmin && f <= fmax }).collect();
    let freqs: Vec<f64> = fidx.iter().map(|&i| i as f64 * fs / nfft as f64).collect();
    let nf = fidx.len();
    let nwin = t / win;
    let res: Vec<(Vec<f64>, Vec<f64>)> = (0..k)
        .into_par_iter()
        .map(|j| {
            let cc = if with_coh { c } else { 1 };
            let mut csd = vec![Complex64::new(0.0, 0.0); nf * c * cc];
            let mut auto = vec![0.0; nf * c];
            let mut pl = FftPlanner::new();
            let fft = pl.plan_fft_forward(nfft);
            let mut wsum = 0.0;
            for wi in 0..nwin {
                let a: Vec<f64> = (0..win).map(|s| alpha[(wi * win + s) * k + j]).collect();
                let aw: f64 = a.iter().sum();
                if aw <= 0.0 {
                    continue;
                }
                wsum += a.iter().map(|v| v * v).sum::<f64>();
                for tp in &tapers {
                    let spec: Vec<Vec<Complex64>> = (0..c)
                        .map(|ch| {
                            let mut buf = vec![Complex64::new(0.0, 0.0); nfft];
                            for s in 0..win {
                                buf[s].re = x.x[(wi * win + s) * c + ch] * a[s] * tp[s];
                            }
                            fft.process(&mut buf);
                            fidx.iter().map(|&i| buf[i]).collect()
                        })
                        .collect();
                    for f in 0..nf {
                        for p in 0..c {
                            let sp = spec[p][f];
                            auto[f * c + p] += sp.norm_sqr();
                            if with_coh {
                                for q in 0..c {
                                    csd[(f * c + p) * c + q] += sp * spec[q][f].conj();
                                }
                            }
                        }
                    }
                }
            }
            let norm = if wsum > 0.0 { 2.0 / (fs * n_tapers as f64 * wsum / win as f64) } else { 0.0 };
            // one-sided PSD: unit-energy tapers, normalised by the mean squared state weight per window
            let mut psd = vec![0.0; c * nf];
            for p in 0..c {
                for f in 0..nf {
                    psd[p * nf + f] = auto[f * c + p] * norm;
                }
            }
            let mut coh = vec![0.0; if with_coh { c * c } else { 0 }];
            for p in 0..if with_coh { c } else { 0 } {
                for q in 0..c {
                    let mut s = 0.0;
                    for f in 0..nf {
                        let den = (auto[f * c + p] * auto[f * c + q]).sqrt();
                        s += if den > 0.0 { csd[(f * c + p) * c + q].norm() / den } else { 0.0 };
                    }
                    coh[p * c + q] = s / nf.max(1) as f64;
                }
            }
            (psd, coh)
        })
        .collect();
    let mut psd = vec![];
    let mut coh = vec![];
    for (p, q) in res {
        psd.extend(p);
        coh.extend(q);
    }
    StateSpectra { freqs, psd, coh }
}

/// Simulate an HMM with multivariate normal observations (osl-dynamic
/// simulation.HMM_MVN equivalent) for tests and the built-in demo.
pub fn simulate(p: &HmmParams, t: usize, seed: u64) -> (Series, Vec<usize>) {
    let mut rng = Rng::new(seed);
    let (k, d) = (p.k, p.d);
    let chols: Vec<Vec<f64>> = (0..k).map(|j| cholesky(&p.covs[j * d * d..(j + 1) * d * d], d).expect("SPD")).collect();
    let mut st = 0;
    let mut states = Vec::with_capacity(t);
    let mut x = vec![0.0; t * d];
    for r in 0..t {
        if r > 0 {
            let u = rng.uniform();
            let mut acc = 0.0;
            for j in 0..k {
                acc += p.trans[st * k + j];
                if u < acc {
                    st = j;
                    break;
                }
            }
        }
        states.push(st);
        let z: Vec<f64> = (0..d).map(|_| rng.normal()).collect();
        let l = &chols[st];
        for i in 0..d {
            let mut s = p.means[st * d + i];
            for q in 0..=i {
                s += l[i * d + q] * z[q];
            }
            x[r * d + i] = s;
        }
    }
    (Series { x, t, d }, states)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rand_spd(d: usize, rng: &mut Rng, scale: f64) -> Vec<f64> {
        let a: Vec<f64> = (0..d * d).map(|_| rng.normal()).collect();
        let mut c = vec![0.0; d * d];
        for i in 0..d {
            for j in 0..d {
                let mut s = 0.0;
                for q in 0..d {
                    s += a[i * d + q] * a[j * d + q];
                }
                c[i * d + j] = scale * s / d as f64 + if i == j { 0.2 } else { 0.0 };
            }
        }
        c
    }

    #[test]
    fn recovers_simulated_states() {
        let (k, d) = (4, 6);
        let mut rng = Rng::new(3);
        let mut covs = vec![];
        for j in 0..k {
            covs.extend(rand_spd(d, &mut rng, 1.0 + j as f64));
        }
        let trans: Vec<f64> = (0..k * k).map(|i| if i / k == i % k { 0.95 } else { 0.05 / 3.0 }).collect();
        let p = HmmParams { k, d, pi: vec![0.25; 4], trans, means: vec![0.0; k * d], covs, learn_means: false };
        let (s, truth) = simulate(&p, 20000, 7);
        let o = FitOptions { k, n_init: 3, max_iter: 100, ..Default::default() };
        let r = fit(&s, &o, &|_, _| {});
        let est = argmax_states(&r.gamma, k);
        // best permutation accuracy
        let mut conf = vec![0usize; k * k];
        for (a, b) in truth.iter().zip(&est) {
            conf[a * k + b] += 1;
        }
        let mut used = vec![false; k];
        let mut acc = 0;
        for a in 0..k {
            let b = (0..k).filter(|&b| !used[b]).max_by_key(|&b| conf[a * k + b]).unwrap();
            used[b] = true;
            acc += conf[a * k + b];
        }
        let acc = acc as f64 / truth.len() as f64;
        assert!(acc > 0.95, "accuracy {acc}");
        // monotone EM
        for w in r.history.windows(2) {
            assert!(w[1] >= w[0] - 1e-6 * w[0].abs(), "EM decreased {:?}", w);
        }
    }

    #[test]
    fn summary_stats_small() {
        let s = vec![0, 0, 1, 1, 1, 0, 2, 2, 0, 0];
        let st = summary_stats(&s, 3, 10.0);
        assert!((st.fractional_occupancy[0] - 0.5).abs() < 1e-12);
        assert_eq!(st.n_visits, vec![3, 1, 1]);
        assert!((st.mean_lifetime[0] - (2.0 + 1.0 + 2.0) / 3.0 / 10.0).abs() < 1e-12);
        assert!((st.mean_interval[0] - (3.0 + 2.0) / 2.0 / 10.0).abs() < 1e-12);
        assert!((st.switching_rate[0] - 2.0 / 1.0).abs() < 1e-12);
    }

    #[test]
    fn symmetric_orth_is_orthogonal() {
        let mut rng = Rng::new(1);
        let (n, nt) = (5, 400);
        let mut x: Vec<f32> = (0..n * nt).map(|_| rng.normal() as f32).collect();
        for t in 0..nt {
            x[nt + t] += x[t];
        }
        symmetric_orthogonalise(&mut x, n, nt);
        for i in 0..n {
            for j in 0..i {
                let s: f64 = (0..nt).map(|t| x[i * nt + t] as f64 * x[j * nt + t] as f64).sum();
                assert!(s.abs() < 1e-2, "{i} {j} {s}");
            }
        }
    }
}
