//! Time-resolved decoding (MVPA): at every time sample, a standardised
//! shrinkage LDA (scikit-learn `StandardScaler` + `LinearDiscriminantAnalysis
//! (solver="lsqr", shrinkage="auto")`, Ledoit–Wolf) is cross-validated with
//! scikit-learn's `StratifiedKFold` folds and scored by ROC AUC, as MNE's
//! `SlidingEstimator` + `cross_val_multiscore`.

use crate::linalg::Mat;
use rayon::prelude::*;

/// scikit-learn `StratifiedKFold(n_splits, shuffle=False)` test-fold index per sample.
pub fn stratified_kfold(y: &[usize], n_splits: usize) -> Vec<usize> {
    // classes encoded by order of first appearance
    let mut first: Vec<(usize, usize)> = vec![];
    for (i, &c) in y.iter().enumerate() {
        if !first.iter().any(|f| f.0 == c) {
            first.push((c, i));
        }
    }
    let mut labels: Vec<usize> = first.iter().map(|f| f.0).collect();
    labels.sort_unstable();
    // np.unique sorts labels; class_perm ranks labels by first appearance
    let mut by_first: Vec<(usize, usize)> = labels.iter().map(|&l| (first.iter().find(|f| f.0 == l).unwrap().1, l)).collect();
    by_first.sort_unstable();
    let enc = |c: usize| by_first.iter().position(|f| f.1 == c).unwrap();
    let ye: Vec<usize> = y.iter().map(|&c| enc(c)).collect();
    let nc = by_first.len();
    let mut yo = ye.clone();
    yo.sort_unstable();
    let alloc: Vec<Vec<usize>> = (0..n_splits)
        .map(|i| {
            let mut cnt = vec![0usize; nc];
            for v in yo.iter().skip(i).step_by(n_splits) {
                cnt[*v] += 1;
            }
            cnt
        })
        .collect();
    let mut test = vec![0usize; y.len()];
    for k in 0..nc {
        let folds: Vec<usize> = (0..n_splits).flat_map(|f| std::iter::repeat(f).take(alloc[f][k])).collect();
        let mut j = 0;
        for i in 0..y.len() {
            if ye[i] == k {
                test[i] = folds[j];
                j += 1;
            }
        }
    }
    test
}

fn mean_std(x: &[Vec<f64>]) -> (Vec<f64>, Vec<f64>) {
    let n = x.len() as f64;
    let d = x[0].len();
    let mut m = vec![0.0; d];
    for r in x {
        for j in 0..d {
            m[j] += r[j];
        }
    }
    m.iter_mut().for_each(|v| *v /= n);
    let mut s = vec![0.0; d];
    for r in x {
        for j in 0..d {
            s[j] += (r[j] - m[j]).powi(2);
        }
    }
    let s = s.iter().map(|v| { let sd = (v / n).sqrt(); if sd < 10.0 * f64::EPSILON { 1.0 } else { sd } }).collect();
    (m, s)
}

/// scikit-learn `ledoit_wolf` (assume_centered=False): shrunk covariance.
pub fn ledoit_wolf(x: &[Vec<f64>]) -> Mat {
    let n = x.len();
    let d = x[0].len();
    let nf = n as f64;
    let mut mu = vec![0.0; d];
    for r in x {
        for j in 0..d {
            mu[j] += r[j] / nf;
        }
    }
    let xc: Vec<Vec<f64>> = x.iter().map(|r| r.iter().zip(&mu).map(|(a, b)| a - b).collect()).collect();
    let mut emp = Mat::zeros(d, d);
    for r in &xc {
        for i in 0..d {
            for j in 0..d {
                emp.data[i * d + j] += r[i] * r[j];
            }
        }
    }
    emp.data.iter_mut().for_each(|v| *v /= nf);
    let tr: Vec<f64> = (0..d).map(|j| xc.iter().map(|r| r[j] * r[j]).sum::<f64>() / nf).collect();
    let m = tr.iter().sum::<f64>() / d as f64;
    // beta_ = sum((X2^T X2)), delta_ = sum((X^T X)^2) / n^2
    let mut beta_ = 0.0;
    for i in 0..d {
        for j in 0..d {
            let s: f64 = xc.iter().map(|r| r[i] * r[i] * r[j] * r[j]).sum();
            beta_ += s;
        }
    }
    let delta_ = emp.data.iter().map(|v| (v * nf) * (v * nf)).sum::<f64>() / (nf * nf);
    let beta = 1.0 / (d as f64 * nf) * (beta_ / nf - delta_);
    let mut delta = delta_ - 2.0 * m * tr.iter().sum::<f64>() + d as f64 * m * m;
    delta /= d as f64;
    let beta = beta.min(delta);
    let s = if beta == 0.0 { 0.0 } else { beta / delta };
    let mut out = emp.clone();
    out.data.iter_mut().for_each(|v| *v *= 1.0 - s);
    for i in 0..d {
        out.data[i * d + i] += s * m;
    }
    out
}

/// LDA `_cov(X, "auto")`: Ledoit–Wolf on standardised features, rescaled.
fn shrunk_cov(x: &[Vec<f64>]) -> Mat {
    let (m, s) = mean_std(x);
    let z: Vec<Vec<f64>> = x.iter().map(|r| r.iter().enumerate().map(|(j, v)| (v - m[j]) / s[j]).collect()).collect();
    let mut c = ledoit_wolf(&z);
    let d = c.rows;
    for i in 0..d {
        for j in 0..d {
            c.data[i * d + j] *= s[i] * s[j];
        }
    }
    c
}

/// Fit binary shrinkage LDA; returns (coef, intercept) of the decision function.
pub fn lda_fit(x: &[Vec<f64>], y: &[bool]) -> (Vec<f64>, f64) {
    let d = x[0].len();
    let x0: Vec<Vec<f64>> = x.iter().zip(y).filter(|(_, &c)| !c).map(|(r, _)| r.clone()).collect();
    let x1: Vec<Vec<f64>> = x.iter().zip(y).filter(|(_, &c)| c).map(|(r, _)| r.clone()).collect();
    let n = x.len() as f64;
    let (p0, p1) = (x0.len() as f64 / n, x1.len() as f64 / n);
    let (m0, _) = mean_std(&x0);
    let (m1, _) = mean_std(&x1);
    let c0 = shrunk_cov(&x0);
    let c1 = shrunk_cov(&x1);
    let mut cov = Mat::zeros(d, d);
    for i in 0..d * d {
        cov.data[i] = p0 * c0.data[i] + p1 * c1.data[i];
    }
    // coef_k = cov^-1 m_k
    let mut rhs = Mat::zeros(d, 2);
    for j in 0..d {
        rhs.data[j * 2] = m0[j];
        rhs.data[j * 2 + 1] = m1[j];
    }
    let sol = Mat::from_na(&cov.to_na().lu().solve(&rhs.to_na()).unwrap_or_else(|| nalgebra::DMatrix::zeros(d, 2)));
    let w0: Vec<f64> = (0..d).map(|j| sol.data[j * 2]).collect();
    let w1: Vec<f64> = (0..d).map(|j| sol.data[j * 2 + 1]).collect();
    let i0 = -0.5 * m0.iter().zip(&w0).map(|(a, b)| a * b).sum::<f64>() + p0.ln();
    let i1 = -0.5 * m1.iter().zip(&w1).map(|(a, b)| a * b).sum::<f64>() + p1.ln();
    (w1.iter().zip(&w0).map(|(a, b)| a - b).collect(), i1 - i0)
}

/// ROC AUC (Mann–Whitney with average ranks for ties).
pub fn roc_auc(score: &[f64], y: &[bool]) -> f64 {
    let n = score.len();
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| score[a].partial_cmp(&score[b]).unwrap());
    let mut rank = vec![0.0; n];
    let mut i = 0;
    while i < n {
        let mut j = i;
        while j + 1 < n && score[idx[j + 1]] == score[idx[i]] {
            j += 1;
        }
        let r = (i + j) as f64 / 2.0 + 1.0;
        for k in i..=j {
            rank[idx[k]] = r;
        }
        i = j + 1;
    }
    let np = y.iter().filter(|&&v| v).count() as f64;
    let nn = n as f64 - np;
    let sp: f64 = (0..n).filter(|&k| y[k]).map(|k| rank[k]).sum();
    (sp - np * (np + 1.0) / 2.0) / (np * nn)
}

/// Time-resolved decoding. `x[e][c * n_times + t]`, labels `y[e]`.
/// Returns (mean AUC over folds per time, AUC per fold per time).
pub fn sliding_auc(x: &[Vec<f32>], y: &[bool], n_chan: usize, n_times: usize, n_splits: usize) -> (Vec<f64>, Vec<Vec<f64>>) {
    let yl: Vec<usize> = y.iter().map(|&b| b as usize).collect();
    let folds = stratified_kfold(&yl, n_splits);
    let per_t: Vec<Vec<f64>> = (0..n_times)
        .into_par_iter()
        .map(|t| {
            let feats: Vec<Vec<f64>> = x.iter().map(|e| (0..n_chan).map(|c| e[c * n_times + t] as f64).collect()).collect();
            (0..n_splits)
                .map(|f| {
                    let tr: Vec<usize> = (0..x.len()).filter(|&i| folds[i] != f).collect();
                    let te: Vec<usize> = (0..x.len()).filter(|&i| folds[i] == f).collect();
                    let xtr: Vec<Vec<f64>> = tr.iter().map(|&i| feats[i].clone()).collect();
                    let (m, s) = mean_std(&xtr);
                    let z = |r: &Vec<f64>| -> Vec<f64> { r.iter().enumerate().map(|(j, v)| (v - m[j]) / s[j]).collect() };
                    let ztr: Vec<Vec<f64>> = xtr.iter().map(z).collect();
                    let ytr: Vec<bool> = tr.iter().map(|&i| y[i]).collect();
                    let (w, b) = lda_fit(&ztr, &ytr);
                    let sc: Vec<f64> = te.iter().map(|&i| z(&feats[i]).iter().zip(&w).map(|(a, c)| a * c).sum::<f64>() + b).collect();
                    let yte: Vec<bool> = te.iter().map(|&i| y[i]).collect();
                    roc_auc(&sc, &yte)
                })
                .collect()
        })
        .collect();
    let mean = per_t.iter().map(|v| v.iter().sum::<f64>() / v.len() as f64).collect();
    (mean, per_t)
}
