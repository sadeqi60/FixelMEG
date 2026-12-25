//! Analyses on foundation-model embeddings: PCA, exact t-SNE (scikit-learn's
//! algorithm), ridge classification with leave-one-out alpha selection
//! (scikit-learn's `RidgeClassifierCV`), few-shot prototype decoding,
//! representational similarity, robust outlier scores and k-means states.
//! Validated against scikit-learn / SciPy in validation/val_fm_analysis.py.

use crate::linalg::{eigh, Mat};
use rayon::prelude::*;

pub type Rows = Vec<Vec<f64>>;

fn mean_cols(x: &[Vec<f64>]) -> Vec<f64> {
    let p = x[0].len();
    let mut m = vec![0.0; p];
    for r in x {
        for (a, b) in m.iter_mut().zip(r) {
            *a += b;
        }
    }
    m.iter_mut().for_each(|v| *v /= x.len() as f64);
    m
}

/// Gram matrix of rows (n x n), in parallel.
pub fn gram(x: &[Vec<f64>]) -> Mat {
    let n = x.len();
    let rows: Vec<Vec<f64>> = (0..n).into_par_iter().map(|i| (0..n).map(|j| if j < i { 0.0 } else { x[i].iter().zip(&x[j]).map(|(a, b)| a * b).sum() }).collect()).collect();
    let mut g = Mat::zeros(n, n);
    for i in 0..n {
        for j in i..n {
            g.data[i * n + j] = rows[i][j];
            g.data[j * n + i] = rows[i][j];
        }
    }
    g
}

/// Cross Gram (a rows x b rows).
pub fn cross_gram(a: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<Vec<f64>> {
    a.par_iter().map(|r| b.iter().map(|s| r.iter().zip(s).map(|(x, y)| x * y).sum()).collect()).collect()
}

/// PCA scores (n x k) and explained-variance ratios, scikit-learn sign
/// convention (largest |loading| of each component positive is not
/// reproducible from the Gram route, so signs follow the scores: the
/// largest |score| of each component is positive).
pub fn pca(x: &[Vec<f64>], k: usize) -> (Rows, Vec<f64>) {
    let n = x.len();
    let m = mean_cols(x);
    let xc: Rows = x.iter().map(|r| r.iter().zip(&m).map(|(a, b)| a - b).collect()).collect();
    let g = gram(&xc);
    let (vals, vecs) = eigh(&g);
    let total: f64 = vals.iter().map(|v| v.max(0.0)).sum();
    let k = k.min(n);
    let mut scores = vec![vec![0.0; k]; n];
    let mut ratio = vec![0.0; k];
    for c in 0..k {
        let idx = n - 1 - c;
        let s = vals[idx].max(0.0).sqrt();
        ratio[c] = if total > 0.0 { vals[idx].max(0.0) / total } else { 0.0 };
        let col: Vec<f64> = (0..n).map(|r| vecs.at(r, idx) * s).collect();
        let imax = (0..n).max_by(|&a, &b| col[a].abs().partial_cmp(&col[b].abs()).unwrap()).unwrap_or(0);
        let sg = if col[imax] < 0.0 { -1.0 } else { 1.0 };
        for r in 0..n {
            scores[r][c] = col[r] * sg;
        }
    }
    (scores, ratio)
}

// ------------------------------------------------------------------- t-SNE

/// Conditional probabilities by binary search of the precision for the
/// target perplexity (scikit-learn `_binary_search_perplexity`), on squared
/// distances.
fn binary_search_perplexity(d2: &[f64], n: usize, perplexity: f64) -> Vec<f64> {
    let desired = perplexity.ln();
    let mut p = vec![0.0; n * n];
    p.par_chunks_mut(n).enumerate().for_each(|(i, pr)| {
        let (mut beta_min, mut beta_max, mut beta) = (f64::NEG_INFINITY, f64::INFINITY, 1.0);
        for _ in 0..100 {
            let mut sum_p = 0.0;
            for j in 0..n {
                pr[j] = if j != i { (-d2[i * n + j] * beta).exp() } else { 0.0 };
                sum_p += pr[j];
            }
            if sum_p == 0.0 {
                sum_p = 1e-8;
            }
            let mut sum_dp = 0.0;
            for j in 0..n {
                pr[j] /= sum_p;
                sum_dp += d2[i * n + j] * pr[j];
            }
            let entropy = sum_p.ln() + beta * sum_dp;
            let diff = entropy - desired;
            if diff.abs() <= 1e-5 {
                break;
            }
            if diff > 0.0 {
                beta_min = beta;
                beta = if beta_max == f64::INFINITY { beta * 2.0 } else { (beta + beta_max) / 2.0 };
            } else {
                beta_max = beta;
                beta = if beta_min == f64::NEG_INFINITY { beta / 2.0 } else { (beta + beta_min) / 2.0 };
            }
        }
    });
    p
}

/// Exact t-SNE (scikit-learn `TSNE(method="exact", init="pca",
/// learning_rate="auto")`): 2-D embedding of the rows.
pub fn tsne(x: &[Vec<f64>], perplexity: f64, max_iter: usize) -> Rows {
    let n = x.len();
    if n < 4 {
        return pca(x, 2).0;
    }
    let perplexity = perplexity.min((n - 1) as f64 / 3.0).max(1.0);
    let d2: Vec<f64> = (0..n * n).into_par_iter().map(|ij| {
        let (i, j) = (ij / n, ij % n);
        x[i].iter().zip(&x[j]).map(|(a, b)| (a - b) * (a - b)).sum()
    }).collect();
    let cond = binary_search_perplexity(&d2, n, perplexity);
    let mut p = vec![0.0; n * n];
    let mut s = 0.0;
    for i in 0..n {
        for j in 0..n {
            p[i * n + j] = cond[i * n + j] + cond[j * n + i];
            s += p[i * n + j];
        }
    }
    // squareform(P) keeps each pair once; normalise by the full sum
    let eps = f64::EPSILON;
    p.iter_mut().for_each(|v| *v = (*v / s).max(eps));
    // PCA initialisation scaled to std 1e-4 on the first axis
    let (init, _) = pca_svd_sklearn(x, 2);
    let m0 = init.iter().map(|r| r[0]).sum::<f64>() / n as f64;
    let sd = (init.iter().map(|r| (r[0] - m0) * (r[0] - m0)).sum::<f64>() / n as f64).sqrt().max(1e-300);
    let mut y: Vec<f64> = init.iter().flat_map(|r| [r[0] / sd * 1e-4, r[1] / sd * 1e-4]).collect();
    let early = 12.0;
    let lr = (n as f64 / early / 4.0).max(50.0);
    let mut update = vec![0.0f64; 2 * n];
    let mut gains = vec![1.0f64; 2 * n];
    let mut run = |y: &mut Vec<f64>, it0: usize, n_iter: usize, momentum: f64, exag: f64, nwp: usize| {
        let mut best_error = f64::INFINITY;
        let mut best_iter = it0;
        for it in it0..n_iter {
            let (err, grad) = kl_grad(&p, y, n, exag);
            for k in 0..2 * n {
                let inc = update[k] * grad[k] < 0.0;
                if inc {
                    gains[k] += 0.2;
                } else {
                    gains[k] *= 0.8;
                }
                gains[k] = gains[k].max(0.01);
                let g = grad[k] * gains[k];
                update[k] = momentum * update[k] - lr * g;
                y[k] += update[k];
            }
            let gnorm = grad.iter().map(|g| g * g).sum::<f64>().sqrt();
            if (it + 1) % 50 == 0 {
                if err < best_error {
                    best_error = err;
                    best_iter = it;
                } else if it - best_iter > nwp {
                    return it;
                }
                if gnorm <= 1e-7 {
                    return it;
                }
            }
        }
        n_iter - 1
    };
    let it = run(&mut y, 0, 250, 0.5, early, 250);
    run(&mut y, it + 1, max_iter, 0.8, 1.0, 300);
    (0..n).map(|i| vec![y[2 * i], y[2 * i + 1]]).collect()
}

/// KL divergence and its gradient (scikit-learn `_kl_divergence`, dof = 1).
fn kl_grad(p: &[f64], y: &[f64], n: usize, exag: f64) -> (f64, Vec<f64>) {
    let mut w = vec![0.0; n * n];
    w.par_chunks_mut(n).enumerate().for_each(|(i, r)| {
        for j in 0..n {
            if i != j {
                let dx = y[2 * i] - y[2 * j];
                let dy = y[2 * i + 1] - y[2 * j + 1];
                r[j] = 1.0 / (1.0 + dx * dx + dy * dy);
            }
        }
    });
    let sw: f64 = w.iter().sum();
    let eps = f64::EPSILON;
    let kl: f64 = (0..n * n).filter(|ij| ij / n < ij % n).map(|ij| {
        let pp = p[ij] * exag;
        let q = (w[ij] / sw).max(eps);
        2.0 * pp * (pp.max(eps) / q).ln()
    }).sum();
    let grad: Vec<f64> = (0..n).into_par_iter().flat_map_iter(|i| {
        let (mut gx, mut gy) = (0.0, 0.0);
        for j in 0..n {
            if i == j {
                continue;
            }
            let q = (w[i * n + j] / sw).max(eps);
            let pq = (p[i * n + j] * exag - q) * w[i * n + j];
            gx += pq * (y[2 * i] - y[2 * j]);
            gy += pq * (y[2 * i + 1] - y[2 * j + 1]);
        }
        [4.0 * gx, 4.0 * gy]
    }).collect();
    (kl, grad)
}

/// PCA scores with scikit-learn's SVD sign convention (svd_flip on V: the
/// largest |loading| of each component is positive); used for t-SNE init.
pub fn pca_svd_sklearn(x: &[Vec<f64>], k: usize) -> (Rows, Vec<f64>) {
    let n = x.len();
    let p = x[0].len();
    let m = mean_cols(x);
    let xc: Rows = x.iter().map(|r| r.iter().zip(&m).map(|(a, b)| a - b).collect()).collect();
    let g = gram(&xc);
    let (vals, vecs) = eigh(&g);
    let k = k.min(n);
    let mut scores = vec![vec![0.0; k]; n];
    let mut ev = vec![0.0; k];
    for c in 0..k {
        let idx = n - 1 - c;
        let s = vals[idx].max(0.0).sqrt();
        ev[c] = vals[idx].max(0.0) / (n as f64 - 1.0);
        let u: Vec<f64> = (0..n).map(|r| vecs.at(r, idx)).collect();
        // loading v = Xc^T u / s; sign so that max |v| is positive
        let mut best = (0.0f64, 1.0f64);
        for j in 0..p {
            let v: f64 = (0..n).map(|r| xc[r][j] * u[r]).sum::<f64>();
            if v.abs() > best.0 {
                best = (v.abs(), v.signum());
            }
        }
        for r in 0..n {
            scores[r][c] = u[r] * s * best.1;
        }
    }
    (scores, ev)
}

// --------------------------------------------------------------- decoding

/// StandardScaler fitted on `train` rows (ddof 0; constant features scale 1).
pub fn standardize(train: &[Vec<f64>], others: &[&[Vec<f64>]]) -> (Rows, Vec<Rows>) {
    let p = train[0].len();
    let m = mean_cols(train);
    let mut sd = vec![0.0; p];
    for r in train {
        for j in 0..p {
            sd[j] += (r[j] - m[j]) * (r[j] - m[j]);
        }
    }
    sd.iter_mut().for_each(|v| {
        *v = (*v / train.len() as f64).sqrt();
        if *v == 0.0 || !v.is_finite() {
            *v = 1.0;
        }
    });
    let tf = |rs: &[Vec<f64>]| -> Rows { rs.par_iter().map(|r| r.iter().enumerate().map(|(j, v)| (v - m[j]) / sd[j]).collect()).collect() };
    (tf(train), others.iter().map(|o| tf(o)).collect())
}

/// Ridge classifier with leave-one-out (generalised cross-validation)
/// choice of alpha, as scikit-learn `RidgeClassifierCV(alphas)` with
/// fit_intercept=True on dense data with more features than samples.
/// Works on Gram matrices: `k_train` (n x n) of the *centred* training
/// rows and `k_test` (m x n) of the centred test rows against them.
/// Returns predicted class indices for the test rows and the chosen alpha.
pub fn ridge_classifier_gcv(k_train: &Mat, k_test: &[Vec<f64>], y: &[usize], n_classes: usize, alphas: &[f64]) -> (Vec<usize>, f64) {
    let n = y.len();
    // targets: LabelBinarizer(-1, 1); binary problems use one column
    let ncol = if n_classes == 2 { 1 } else { n_classes };
    let mut yt = vec![vec![-1.0; ncol]; n];
    for i in 0..n {
        if n_classes == 2 {
            yt[i][0] = if y[i] == 1 { 1.0 } else { -1.0 };
        } else {
            yt[i][y[i]] = 1.0;
        }
    }
    let ym: Vec<f64> = (0..ncol).map(|c| yt.iter().map(|r| r[c]).sum::<f64>() / n as f64).collect();
    for r in yt.iter_mut() {
        for c in 0..ncol {
            r[c] -= ym[c];
        }
    }
    // K + 1 1^T (the intercept column), eigendecomposition
    let mut k = k_train.clone();
    k.data.iter_mut().for_each(|v| *v += 1.0);
    let (vals, q) = eigh(&k);
    // the eigenvector closest to the normalised ones vector carries the intercept
    let s1 = 1.0 / (n as f64).sqrt();
    let idim = (0..n).max_by(|&a, &b| {
        let ca: f64 = (0..n).map(|r| q.at(r, a) * s1).sum::<f64>().abs();
        let cb: f64 = (0..n).map(|r| q.at(r, b) * s1).sum::<f64>().abs();
        ca.partial_cmp(&cb).unwrap()
    }).unwrap();
    let qty: Vec<Vec<f64>> = (0..n).map(|e| (0..ncol).map(|c| (0..n).map(|r| q.at(r, e) * yt[r][c]).sum()).collect()).collect();
    let mut best = (f64::INFINITY, alphas[0], vec![vec![0.0; ncol]; n]);
    for &a in alphas {
        let w: Vec<f64> = (0..n).map(|e| if e == idim { 0.0 } else { 1.0 / (vals[e] + a) }).collect();
        // c = Q diag(w) Q^T y ; G^-1 diag = sum_e w_e Q_ie^2
        let c: Vec<Vec<f64>> = (0..n).map(|r| (0..ncol).map(|cc| (0..n).map(|e| q.at(r, e) * w[e] * qty[e][cc]).sum()).collect()).collect();
        let gd: Vec<f64> = (0..n).map(|r| (0..n).map(|e| w[e] * q.at(r, e) * q.at(r, e)).sum()).collect();
        let err: f64 = (0..n).map(|r| (0..ncol).map(|cc| (c[r][cc] / gd[r]).powi(2)).sum::<f64>()).sum::<f64>() / (n * ncol) as f64;
        if err < best.0 {
            best = (err, a, c);
        }
    }
    let (_, alpha, _) = best;
    // final dual coefficients without the leave-one-out correction: the same
    // c (ridge solution of the centred problem, intercept unpenalised)
    let w: Vec<f64> = (0..n).map(|e| if e == idim { 0.0 } else { 1.0 / (vals[e] + alpha) }).collect();
    let c: Vec<Vec<f64>> = (0..n).map(|r| (0..ncol).map(|cc| (0..n).map(|e| q.at(r, e) * w[e] * qty[e][cc]).sum()).collect()).collect();
    // decision = K_test (c) + y_mean (the intercept column contributes 1 * sum(c) = 0 for centred y)
    let csum: Vec<f64> = (0..ncol).map(|cc| c.iter().map(|r| r[cc]).sum()).collect();
    let pred = k_test.iter().map(|kr| {
        let d: Vec<f64> = (0..ncol).map(|cc| kr.iter().zip(&c).map(|(kv, cr)| kv * cr[cc]).sum::<f64>() + csum[cc] + ym[cc]).collect();
        if n_classes == 2 {
            if d[0] > 0.0 { 1 } else { 0 }
        } else {
            (0..ncol).max_by(|&a, &b| d[a].partial_cmp(&d[b]).unwrap()).unwrap()
        }
    }).collect();
    (pred, alpha)
}

/// Cross-validated accuracy of standardise + `ridge_classifier_gcv` over
/// the given fold labels (fold index per sample).
pub fn ridge_cv_accuracy(x: &[Vec<f64>], y: &[usize], n_classes: usize, folds: &[usize], alphas: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n_f = folds.iter().max().map_or(0, |m| m + 1);
    let mut accs = vec![];
    let mut chosen = vec![];
    for f in 0..n_f {
        let tr: Vec<usize> = (0..y.len()).filter(|&i| folds[i] != f).collect();
        let te: Vec<usize> = (0..y.len()).filter(|&i| folds[i] == f).collect();
        if te.is_empty() || tr.is_empty() {
            continue;
        }
        let xtr: Rows = tr.iter().map(|&i| x[i].clone()).collect();
        let xte: Rows = te.iter().map(|&i| x[i].clone()).collect();
        let (str_, ste) = standardize(&xtr, &[&xte]);
        // centre on the training mean (zero after standardising)
        let ktr = gram(&str_);
        let kte = cross_gram(&ste[0], &str_);
        let ytr: Vec<usize> = tr.iter().map(|&i| y[i]).collect();
        let (pred, a) = ridge_classifier_gcv(&ktr, &kte, &ytr, n_classes, alphas);
        let acc = te.iter().zip(&pred).filter(|(&i, &p)| y[i] == p).count() as f64 / te.len() as f64;
        accs.push(acc);
        chosen.push(a);
    }
    (accs, chosen)
}

/// Stratified, shuffled k-fold assignment (seeded).
pub fn stratified_folds(y: &[usize], k: usize, seed: u64) -> Vec<usize> {
    let mut rng = Rng(seed ^ 0x9E37_79B9_7F4A_7C15);
    let nc = y.iter().max().map_or(0, |m| m + 1);
    let mut folds = vec![0; y.len()];
    let mut off = 0;
    for c in 0..nc {
        let mut idx: Vec<usize> = (0..y.len()).filter(|&i| y[i] == c).collect();
        rng.shuffle(&mut idx);
        for (j, &i) in idx.iter().enumerate() {
            folds[i] = (off + j) % k;
        }
        off += idx.len();
    }
    folds
}

/// Few-shot decoding: `k` training items per class drawn at random,
/// nearest class prototype (cosine) on the remaining items; mean and SD of
/// the accuracy over `reps` draws for each k.
pub fn few_shot_curve(x: &[Vec<f64>], y: &[usize], n_classes: usize, ks: &[usize], reps: usize, seed: u64) -> Vec<(usize, f64, f64)> {
    let mut rng = Rng(seed);
    let by: Vec<Vec<usize>> = (0..n_classes).map(|c| (0..y.len()).filter(|&i| y[i] == c).collect()).collect();
    let minc = by.iter().map(|v| v.len()).min().unwrap_or(0);
    let norm = |v: &[f64]| v.iter().map(|a| a * a).sum::<f64>().sqrt().max(1e-300);
    let mut out = vec![];
    for &k in ks {
        if k >= minc {
            break;
        }
        let mut accs = vec![];
        for _ in 0..reps {
            let mut train = vec![];
            let mut test = vec![];
            for c in 0..n_classes {
                let mut v = by[c].clone();
                rng.shuffle(&mut v);
                train.push(v[..k].to_vec());
                test.extend(v[k..].iter().map(|&i| (i, c)));
            }
            let protos: Vec<Vec<f64>> = train.iter().map(|ix| {
                let rows: Vec<Vec<f64>> = ix.iter().map(|&i| x[i].clone()).collect();
                mean_cols(&rows)
            }).collect();
            let pn: Vec<f64> = protos.iter().map(|p| norm(p)).collect();
            let correct = test.par_iter().filter(|(i, c)| {
                let xi = &x[*i];
                let xn = norm(xi);
                let best = (0..n_classes).max_by(|&a, &b| {
                    let sa = xi.iter().zip(&protos[a]).map(|(u, v)| u * v).sum::<f64>() / (xn * pn[a]);
                    let sb = xi.iter().zip(&protos[b]).map(|(u, v)| u * v).sum::<f64>() / (xn * pn[b]);
                    sa.partial_cmp(&sb).unwrap()
                }).unwrap();
                best == *c
            }).count();
            accs.push(correct as f64 / test.len().max(1) as f64);
        }
        let m = accs.iter().sum::<f64>() / accs.len() as f64;
        let sd = (accs.iter().map(|a| (a - m) * (a - m)).sum::<f64>() / accs.len() as f64).sqrt();
        out.push((k, m, sd));
    }
    out
}

// -------------------------------------------------------------------- RSA

/// Pearson correlation of two vectors.
pub fn pearson(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len() as f64;
    let ma = a.iter().sum::<f64>() / n;
    let mb = b.iter().sum::<f64>() / n;
    let (mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        sab += (x - ma) * (y - mb);
        saa += (x - ma) * (x - ma);
        sbb += (y - mb) * (y - mb);
    }
    sab / (saa * sbb).sqrt().max(1e-300)
}

/// Average ranks (ties share their mean rank), as scipy.stats.rankdata.
pub fn rankdata(v: &[f64]) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    idx.sort_by(|&a, &b| v[a].partial_cmp(&v[b]).unwrap());
    let mut r = vec![0.0; v.len()];
    let mut i = 0;
    while i < idx.len() {
        let mut j = i;
        while j + 1 < idx.len() && v[idx[j + 1]] == v[idx[i]] {
            j += 1;
        }
        let avg = (i + j) as f64 / 2.0 + 1.0;
        for k in i..=j {
            r[idx[k]] = avg;
        }
        i = j + 1;
    }
    r
}

pub fn spearman(a: &[f64], b: &[f64]) -> f64 {
    pearson(&rankdata(a), &rankdata(b))
}

/// Correlation-distance RDM (1 - Pearson) between rows.
pub fn rdm(x: &[Vec<f64>]) -> Mat {
    use rayon::prelude::*;
    let n = x.len();
    // standardised rows, so each correlation is one dot product
    let z: Vec<Vec<f64>> = x
        .par_iter()
        .map(|r| {
            let m = r.iter().sum::<f64>() / r.len().max(1) as f64;
            let s = r.iter().map(|v| (v - m) * (v - m)).sum::<f64>().sqrt();
            let k = if s > 0.0 { 1.0 / s } else { 0.0 };
            r.iter().map(|v| (v - m) * k).collect()
        })
        .collect();
    let rows: Vec<Vec<f64>> = (0..n).into_par_iter().map(|i| (i + 1..n).map(|j| 1.0 - dot(&z[i], &z[j])).collect()).collect();
    let mut m = Mat::zeros(n, n);
    for (i, r) in rows.iter().enumerate() {
        for (o, &d) in r.iter().enumerate() {
            let j = i + 1 + o;
            m.data[i * n + j] = d;
            m.data[j * n + i] = d;
        }
    }
    m
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut s = [0.0f64; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let tail: f64 = ca.remainder().iter().zip(cb.remainder()).map(|(x, y)| x * y).sum();
    for (x, y) in ca.zip(cb) {
        for k in 0..8 {
            s[k] += x[k] * y[k];
        }
    }
    s.iter().sum::<f64>() + tail
}

pub fn upper(m: &Mat) -> Vec<f64> {
    let n = m.rows;
    let mut v = vec![];
    for i in 0..n {
        for j in i + 1..n {
            v.push(m.data[i * n + j]);
        }
    }
    v
}

/// Mantel permutation test of the Spearman correlation between two RDMs
/// (rows and columns of `b` permuted together). Returns (rho, p).
pub fn mantel(a: &Mat, b: &Mat, n_perm: usize, seed: u64) -> (f64, f64) {
    let n = a.rows;
    let (ra, rb) = (rankdata(&upper(a)), rankdata(&upper(b)));
    let rho = pearson(&ra, &rb);
    // relabeling moves the ranks with their entries, so they are computed once and only the cross product changes
    let centre = |v: &[f64]| {
        let m = v.iter().sum::<f64>() / v.len().max(1) as f64;
        let c: Vec<f64> = v.iter().map(|x| x - m).collect();
        let ss = c.iter().map(|x| x * x).sum::<f64>();
        (c, ss)
    };
    let ((ca, sa), (cb, sb)) = (centre(&ra), centre(&rb));
    let mut full = vec![0.0f64; n * n];
    let mut k = 0;
    for i in 0..n {
        for j in i + 1..n {
            full[i * n + j] = cb[k];
            full[j * n + i] = cb[k];
            k += 1;
        }
    }
    let mut rng = Rng(seed);
    let perms: Vec<Vec<usize>> = (0..n_perm)
        .map(|_| {
            let mut p: Vec<usize> = (0..n).collect();
            rng.shuffle(&mut p);
            p
        })
        .collect();
    let limit = (rho - 1e-12) * (sa * sb).sqrt();
    let ge = perms
        .par_iter()
        .filter(|p| {
            let (mut num, mut k) = (0.0, 0);
            for i in 0..n {
                let row = &full[p[i] * n..(p[i] + 1) * n];
                for (&pj, x) in p[i + 1..].iter().zip(&ca[k..]) {
                    num += row[pj] * x;
                }
                k += n - i - 1;
            }
            num >= limit
        })
        .count();
    (rho, (ge + 1) as f64 / (n_perm + 1) as f64)
}

// ---------------------------------------------------------------- outliers

/// Median and scaled MAD robust z-scores.
pub fn robust_z(v: &[f64]) -> Vec<f64> {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = median_sorted(&s);
    let mut d: Vec<f64> = v.iter().map(|x| (x - med).abs()).collect();
    d.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mad = 1.4826 * median_sorted(&d);
    v.iter().map(|x| (x - med) / mad.max(1e-12)).collect()
}

fn median_sorted(s: &[f64]) -> f64 {
    let n = s.len();
    if n == 0 {
        return 0.0;
    }
    if n % 2 == 1 {
        s[n / 2]
    } else {
        0.5 * (s[n / 2 - 1] + s[n / 2])
    }
}

/// Distance of each row to the coordinate-wise median row.
pub fn distance_to_median(x: &[Vec<f64>]) -> Vec<f64> {
    let p = x[0].len();
    let med: Vec<f64> = (0..p).map(|j| {
        let mut c: Vec<f64> = x.iter().map(|r| r[j]).collect();
        c.sort_by(|a, b| a.partial_cmp(b).unwrap());
        median_sorted(&c)
    }).collect();
    x.iter().map(|r| r.iter().zip(&med).map(|(a, b)| (a - b) * (a - b)).sum::<f64>().sqrt()).collect()
}

// ----------------------------------------------------------------- k-means

/// k-means++ with `n_init` restarts (seeded); returns labels and centres.
pub fn kmeans(x: &[Vec<f64>], k: usize, n_init: usize, seed: u64) -> (Vec<usize>, Rows, f64) {
    let n = x.len();
    let k = k.min(n).max(1);
    let d2 = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(u, v)| (u - v) * (u - v)).sum::<f64>();
    let mut rng = Rng(seed);
    let mut best: (f64, Vec<usize>, Rows) = (f64::INFINITY, vec![], vec![]);
    for _ in 0..n_init {
        let mut cent: Rows = vec![x[rng.below(n)].clone()];
        while cent.len() < k {
            let dist: Vec<f64> = x.iter().map(|r| cent.iter().map(|c| d2(r, c)).fold(f64::INFINITY, f64::min)).collect();
            let tot: f64 = dist.iter().sum();
            let mut t = rng.unif() * tot;
            let mut pick = n - 1;
            for (i, d) in dist.iter().enumerate() {
                t -= d;
                if t <= 0.0 {
                    pick = i;
                    break;
                }
            }
            cent.push(x[pick].clone());
        }
        let mut lab = vec![0; n];
        for _ in 0..300 {
            let nl: Vec<usize> = x.par_iter().map(|r| (0..k).min_by(|&a, &b| d2(r, &cent[a]).partial_cmp(&d2(r, &cent[b])).unwrap()).unwrap()).collect();
            let changed = nl != lab;
            lab = nl;
            for c in 0..k {
                let m: Rows = (0..n).filter(|&i| lab[i] == c).map(|i| x[i].clone()).collect();
                if !m.is_empty() {
                    cent[c] = mean_cols(&m);
                }
            }
            if !changed {
                break;
            }
        }
        let inertia: f64 = (0..n).map(|i| d2(&x[i], &cent[lab[i]])).sum();
        if inertia < best.0 {
            best = (inertia, lab, cent);
        }
    }
    (best.1, best.2, best.0)
}

/// Small deterministic RNG (xorshift64*).
pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> u64 {
        let mut x = self.0.max(1);
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    pub fn unif(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.unif() * n as f64) as usize % n.max(1)
    }
    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            let j = self.below(i + 1);
            v.swap(i, j);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The definition: rank the permuted entries again for every relabeling.
    #[test]
    fn mantel_matches_definition() {
        let n = 14;
        let sym = |seed: u64, base: Option<&Mat>| {
            let (mut r, mut m) = (Rng(seed), Mat::zeros(n, n));
            for i in 0..n {
                for j in i + 1..n {
                    let v = (r.next() % 50) as f64 + base.map_or(0.0, |b| 0.4 * b.data[i * n + j]);
                    m.data[i * n + j] = v;
                    m.data[j * n + i] = v;
                }
            }
            m
        };
        let a = sym(3, None);
        let b = sym(8, Some(&a));
        let (ua, mut rng, mut ge) = (rankdata(&upper(&a)), Rng(5), 1);
        let want = pearson(&ua, &rankdata(&upper(&b)));
        for _ in 0..200 {
            let mut p: Vec<usize> = (0..n).collect();
            rng.shuffle(&mut p);
            let v: Vec<f64> = (0..n).flat_map(|i| (i + 1..n).map(move |j| (i, j))).map(|(i, j)| b.data[p[i] * n + p[j]]).collect();
            ge += (pearson(&ua, &rankdata(&v)) >= want - 1e-12) as usize;
        }
        let (rho, p) = mantel(&a, &b, 200, 5);
        assert!((rho - want).abs() < 1e-12);
        assert_eq!(p, ge as f64 / 201.0);
    }
}
