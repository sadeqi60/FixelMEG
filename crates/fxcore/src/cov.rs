//! Covariance estimation, SSP projectors and whitening (MNE-compatible).

use crate::fif::{MeasInfo, Projector};
use crate::linalg::{eigh, svd_thin, Mat};
use rayon::prelude::*;

#[derive(Clone, Debug)]
pub struct Covariance {
    pub names: Vec<String>,
    pub data: Mat,
    pub nfree: usize,
}

/// Empirical covariance of a set of segments (each n_ch x n_t, channel-major f32),
/// with per-segment mean removed when `demean` (baseline/epochs) or global mean.
pub fn empirical_cov(segments: &[(&[f32], usize)], n_ch: usize, names: Vec<String>) -> Covariance {
    let mut total = 0usize;
    let acc: Vec<f64> = segments
        .par_iter()
        .map(|(seg, nt)| {
            let nt = *nt;
            let mut c = vec![0.0f64; n_ch * n_ch];
            let mut x = vec![0.0f64; n_ch * nt];
            for ch in 0..n_ch {
                let row = &seg[ch * nt..(ch + 1) * nt];
                let m: f64 = row.iter().map(|&v| v as f64).sum::<f64>() / nt as f64;
                for t in 0..nt {
                    x[ch * nt + t] = row[t] as f64 - m;
                }
            }
            for i in 0..n_ch {
                let a = &x[i * nt..(i + 1) * nt];
                for j in 0..=i {
                    let b = &x[j * nt..(j + 1) * nt];
                    let s = crate::linalg::dot(a, b);
                    c[i * n_ch + j] = s;
                    c[j * n_ch + i] = s;
                }
            }
            c
        })
        .reduce(|| vec![0.0; n_ch * n_ch], |mut a, b| {
            for (x, y) in a.iter_mut().zip(b.iter()) {
                *x += y;
            }
            a
        });
    for (_, nt) in segments {
        total += nt;
    }
    let dof = (total as isize - segments.len() as isize).max(1) as f64;
    Covariance { names, data: Mat::from_vec(n_ch, n_ch, acc.iter().map(|v| v / dof).collect()), nfree: dof as usize }
}

/// Ledoit-Wolf style diagonal shrinkage applied per channel-type block after scaling.
/// alpha in [0,1]: C' = (1-alpha) C + alpha * mean(diag) I, per block.
pub fn shrink_cov(cov: &mut Covariance, blocks: &[Vec<usize>], alpha: f64) {
    for b in blocks {
        if b.is_empty() {
            continue;
        }
        let mu: f64 = b.iter().map(|&i| cov.data.at(i, i)).sum::<f64>() / b.len() as f64;
        for &i in b {
            for &j in b {
                let v = cov.data.at(i, j) * (1.0 - alpha) + if i == j { alpha * mu } else { 0.0 };
                cov.data.set(i, j, v);
            }
        }
    }
}

/// Regularize like `mne.cov.regularize`: add reg * mean(diag) per channel type.
pub fn regularize(cov: &mut Covariance, blocks: &[(Vec<usize>, f64)]) {
    for (b, reg) in blocks {
        if b.is_empty() {
            continue;
        }
        let mu: f64 = b.iter().map(|&i| cov.data.at(i, i)).sum::<f64>() / b.len() as f64;
        for &i in b {
            let v = cov.data.at(i, i) + reg * mu;
            cov.data.set(i, i, v);
        }
    }
}

/// Build an SSP projection operator for the given channel names using active
/// (or all, if `include_inactive`) projectors. Returns (P, n_components).
pub fn make_projector(projs: &[Projector], ch_names: &[String], include_inactive: bool) -> (Mat, usize) {
    let n = ch_names.len();
    let vt = projector_basis(projs, ch_names, include_inactive);
    let nc = vt.rows;
    let mut p = Mat::eye(n);
    for k in 0..nc {
        let v = vt.row(k);
        for i in 0..n {
            for j in 0..n {
                p.data[i * n + j] -= v[i] * v[j];
            }
        }
    }
    (p, nc)
}

/// Orthonormal basis (k x n) of the SSP subspace for the given channels.
pub fn projector_basis(projs: &[Projector], ch_names: &[String], include_inactive: bool) -> Mat {
    let n = ch_names.len();
    let mut vecs: Vec<Vec<f64>> = vec![];
    for p in projs {
        if !p.active && !include_inactive {
            continue;
        }
        let sel: Vec<(usize, usize)> = ch_names
            .iter()
            .enumerate()
            .filter_map(|(i, c)| p.ch_names.iter().position(|x| x == c).map(|j| (i, j)))
            .collect();
        if sel.is_empty() {
            continue;
        }
        for v in 0..p.nvec {
            let mut vec = vec![0.0; n];
            for &(i, j) in &sel {
                vec[i] = p.data[v * p.ch_names.len() + j];
            }
            let nrm = vec.iter().map(|x| x * x).sum::<f64>().sqrt();
            if nrm > 1e-10 {
                for x in vec.iter_mut() {
                    *x /= nrm;
                }
                vecs.push(vec);
            }
        }
    }
    if vecs.is_empty() {
        return Mat::zeros(0, n);
    }
    let m = Mat::from_vec(vecs.len(), n, vecs.concat());
    let (_u, s, vt) = svd_thin(&m, 1e-8);
    Mat::from_vec(s.len(), n, vt.data[..s.len() * n].to_vec())
}

/// Prepared noise covariance with eigen decomposition per channel-type block
/// (MEG combined, EEG separate), like MNE's prepare_noise_cov.
#[derive(Clone, Debug)]
pub struct PreparedCov {
    pub eig: Vec<f64>,
    pub eigvec: Mat, // columns are eigenvectors (block diagonal)
    pub rank: usize,
}

/// `blocks`: channel index groups (relative to cov) e.g. [meg, eeg];
/// `ranks`: rank per block.
pub fn prepare_noise_cov(cov: &Mat, proj: &Mat, blocks: &[Vec<usize>], ranks: &[usize]) -> PreparedCov {
    let n = cov.rows;
    let c = proj.matmul(cov).matmul(&proj.t());
    let mut eig = vec![0.0; n];
    let mut eigvec = Mat::zeros(n, n);
    let mut rank_tot = 0;
    for (b, &rank) in blocks.iter().zip(ranks.iter()) {
        if b.is_empty() {
            continue;
        }
        let sub = c.select(b, b);
        let (vals, vecs) = eigh(&sub);
        let nb = b.len();
        for k in 0..nb {
            // keep the top `rank` eigenvalues
            let keep = k >= nb - rank.min(nb);
            eig[b[k]] = if keep { vals[k] } else { 0.0 };
            for (r, &bi) in b.iter().enumerate() {
                eigvec.set(bi, b[k], vecs.at(r, k));
            }
        }
        rank_tot += rank.min(nb);
    }
    PreparedCov { eig, eigvec, rank: rank_tot }
}

/// Whitener with pca='white' semantics: W[k, :] = eigvec[:, k]^T / sqrt(eig_k) (0 rows for zero eigs).
pub fn whitener(p: &PreparedCov) -> Mat {
    let n = p.eig.len();
    let mut w = Mat::zeros(n, n);
    for k in 0..n {
        if p.eig[k] > 0.0 {
            let s = 1.0 / p.eig[k].sqrt();
            for i in 0..n {
                w.data[k * n + i] = p.eigvec.at(i, k) * s;
            }
        }
    }
    w
}

/// Estimate the numerical rank of a covariance block using MNE-like scaling.
pub fn estimate_rank(cov: &Mat, idx: &[usize], scalings: &[f64], tol_rel: f64) -> usize {
    let sub = cov.select(idx, idx);
    let mut s = sub.clone();
    for i in 0..idx.len() {
        for j in 0..idx.len() {
            s.data[i * idx.len() + j] *= scalings[i] * scalings[j];
        }
    }
    let (vals, _) = eigh(&s);
    let max = vals.iter().cloned().fold(0.0f64, f64::max);
    vals.iter().filter(|&&v| v > max * tol_rel).count()
}

pub fn channel_scalings(info: &MeasInfo, idx: &[usize]) -> Vec<f64> {
    idx.iter()
        .map(|&i| match info.chs[i].type_str() {
            "mag" => 1e15,
            "grad" => 1e13,
            "eeg" => 1e6,
            _ => 1.0,
        })
        .collect()
}
