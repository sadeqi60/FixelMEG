//! Statistics: t / F tests, Student-t and F quantiles, spatio-temporal
//! cluster-based permutation tests (MNE `permutation_cluster_1samp_test` and
//! `permutation_cluster_test`), FDR correction, and Delaunay channel adjacency.

use crate::hmm::Rng;

// ------------------------------------------------------ special functions

pub fn ln_gamma(x: f64) -> f64 {
    // Lanczos (g = 7, n = 9)
    const C: [f64; 9] = [0.999_999_999_999_809_9, 676.520_368_121_885_1, -1_259.139_216_722_402_8, 771.323_428_777_653_1, -176.615_029_162_140_6, 12.507_343_278_686_905, -0.138_571_095_265_720_12, 9.984_369_578_019_572e-6, 1.505_632_735_149_311_6e-7];
    if x < 0.5 {
        return (std::f64::consts::PI / (std::f64::consts::PI * x).sin()).ln() - ln_gamma(1.0 - x);
    }
    let x = x - 1.0;
    let mut a = C[0];
    let t = x + 7.5;
    for (i, c) in C.iter().enumerate().skip(1) {
        a += c / (x + i as f64);
    }
    0.5 * (2.0 * std::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + a.ln()
}

fn betacf(a: f64, b: f64, x: f64) -> f64 {
    let (qab, qap, qam) = (a + b, a + 1.0, a - 1.0);
    let tiny = 1e-300;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < tiny {
        d = tiny;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..400 {
        let m = m as f64;
        let m2 = 2.0 * m;
        let aa = m * (b - m) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < tiny {
            d = tiny;
        }
        c = 1.0 + aa / c;
        if c.abs() < tiny {
            c = tiny;
        }
        d = 1.0 / d;
        h *= d * c;
        let aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if d.abs() < tiny {
            d = tiny;
        }
        c = 1.0 + aa / c;
        if c.abs() < tiny {
            c = tiny;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < 1e-15 {
            break;
        }
    }
    h
}

/// Regularized incomplete beta I_x(a, b).
pub fn betainc(a: f64, b: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let bt = (ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b) + a * x.ln() + b * (1.0 - x).ln()).exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        bt * betacf(a, b, x) / a
    } else {
        1.0 - bt * betacf(b, a, 1.0 - x) / b
    }
}

/// Student t CDF.
pub fn t_cdf(t: f64, df: f64) -> f64 {
    let x = df / (df + t * t);
    let p = 0.5 * betainc(df / 2.0, 0.5, x);
    if t > 0.0 {
        1.0 - p
    } else {
        p
    }
}

/// F CDF.
pub fn f_cdf(f: f64, d1: f64, d2: f64) -> f64 {
    if f <= 0.0 {
        return 0.0;
    }
    betainc(d1 / 2.0, d2 / 2.0, d1 * f / (d1 * f + d2))
}

fn invert(cdf: impl Fn(f64) -> f64, p: f64, mut lo: f64, mut hi: f64) -> f64 {
    while cdf(hi) < p {
        hi *= 2.0;
    }
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if cdf(mid) < p {
            lo = mid;
        } else {
            hi = mid;
        }
        if hi - lo < 1e-14 * hi.abs().max(1.0) {
            break;
        }
    }
    0.5 * (lo + hi)
}

pub fn t_ppf(p: f64, df: f64) -> f64 {
    if p == 0.5 {
        return 0.0;
    }
    if p < 0.5 {
        return -t_ppf(1.0 - p, df);
    }
    invert(|t| t_cdf(t, df), p, 0.0, 10.0)
}

pub fn f_ppf(p: f64, d1: f64, d2: f64) -> f64 {
    invert(|f| f_cdf(f, d1, d2), p, 0.0, 10.0)
}

// ------------------------------------------------------------- tests

/// One-sample t (MNE `ttest_1samp_no_p`, sigma = 0). `x`: n_obs x n_vars.
pub fn ttest_1samp(x: &[Vec<f64>]) -> Vec<f64> {
    let n = x.len() as f64;
    let nv = x[0].len();
    (0..nv)
        .map(|j| {
            let m = x.iter().map(|r| r[j]).sum::<f64>() / n;
            let v = x.iter().map(|r| (r[j] - m) * (r[j] - m)).sum::<f64>() / (n - 1.0);
            m / (v / n).sqrt()
        })
        .collect()
}

/// One-way ANOVA F for two or more groups (scipy `f_oneway`, as MNE's default
/// `permutation_cluster_test` statistic).
pub fn f_oneway(groups: &[&[Vec<f64>]]) -> Vec<f64> {
    let nv = groups[0][0].len();
    let k = groups.len() as f64;
    let n: f64 = groups.iter().map(|g| g.len() as f64).sum();
    (0..nv)
        .map(|j| {
            let grand = groups.iter().flat_map(|g| g.iter().map(|r| r[j])).sum::<f64>() / n;
            let mut ssb = 0.0;
            let mut ssw = 0.0;
            for g in groups {
                let m = g.iter().map(|r| r[j]).sum::<f64>() / g.len() as f64;
                ssb += g.len() as f64 * (m - grand) * (m - grand);
                ssw += g.iter().map(|r| (r[j] - m) * (r[j] - m)).sum::<f64>();
            }
            (ssb / (k - 1.0)) / (ssw / (n - k))
        })
        .collect()
}

// ---------------------------------------------------------- clustering

/// Clusters of supra-threshold points in a (n_times x n_chan) map, adjacency
/// between channels plus ±1 sample in time (MNE spatio-temporal, max_step 1).
/// Returns (indices into the flattened map, sum of the statistic) per cluster;
/// with `tail = 0` positive and negative clusters are found separately
/// (strict inequality, as MNE).
pub fn find_clusters(stat: &[f64], n_times: usize, n_chan: usize, adj: &[Vec<usize>], thr: f64, tail: i32) -> Vec<(Vec<usize>, f64)> {
    let mut out = vec![];
    let dirs: Vec<i32> = match tail {
        1 => vec![1],
        -1 => vec![-1],
        _ => vec![1, -1],
    };
    for d in dirs {
        let inside: Vec<bool> = stat.iter().map(|&v| if d > 0 { v > thr } else { v < -thr }).collect();
        let mut seen = vec![false; stat.len()];
        for s0 in 0..stat.len() {
            if !inside[s0] || seen[s0] {
                continue;
            }
            let mut comp = vec![];
            let mut stack = vec![s0];
            seen[s0] = true;
            while let Some(p) = stack.pop() {
                comp.push(p);
                let (t, c) = (p / n_chan, p % n_chan);
                let mut push = |q: usize, stack: &mut Vec<usize>| {
                    if inside[q] && !seen[q] {
                        seen[q] = true;
                        stack.push(q);
                    }
                };
                if t > 0 {
                    push(p - n_chan, &mut stack);
                }
                if t + 1 < n_times {
                    push(p + n_chan, &mut stack);
                }
                for &c2 in &adj[c] {
                    push(t * n_chan + c2, &mut stack);
                }
            }
            comp.sort_unstable();
            let sum: f64 = comp.iter().map(|&i| stat[i]).sum();
            out.push((comp, sum));
        }
    }
    out
}

fn max_abs_cluster(stat: &[f64], n_times: usize, n_chan: usize, adj: &[Vec<usize>], thr: f64, tail: i32) -> f64 {
    let cl = find_clusters(stat, n_times, n_chan, adj, thr, tail);
    let mut best = 0.0f64;
    for (_, s) in cl {
        if s.abs() > best.abs() {
            best = s;
        }
    }
    best
}

pub struct ClusterResult {
    pub stat: Vec<f64>,
    pub threshold: f64,
    pub clusters: Vec<(Vec<usize>, f64)>,
    pub p_values: Vec<f64>,
    pub h0: Vec<f64>,
    pub exact: bool,
}

fn pvals(clusters: &[(Vec<usize>, f64)], h0: &[f64], tail: i32) -> Vec<f64> {
    clusters
        .iter()
        .map(|(_, t)| {
            let n = h0.len() as f64;
            let c = match tail {
                1 => h0.iter().filter(|&&h| h >= *t).count(),
                -1 => h0.iter().filter(|&&h| h <= *t).count(),
                _ => h0.iter().filter(|&&h| h.abs() >= t.abs()).count(),
            };
            c as f64 / n
        })
        .collect()
}

/// MNE `bin_perm_rep`: all 2^n binary vectors in MNE's order.
fn bin_perm_rep(n: usize) -> Vec<Vec<u8>> {
    let np = 1usize << n;
    let mut p = vec![vec![0u8; n]; np];
    let half = np / 2;
    for row in p.iter_mut().skip(half) {
        row[0] = 1;
    }
    for j in 1..n {
        let col: Vec<u8> = (0..np).step_by(2).map(|i| p[i][j - 1]).collect();
        for i in 0..half {
            p[i][j] = col[i];
            p[half + i][j] = col[i];
        }
    }
    p
}

/// One-sample (paired) cluster permutation test by sign flips. `x`: n_obs rows of
/// n_times * n_chan values (time-major). Exact when 2^(n - 1) - 1 < n_perm.
/// `threshold` None: t quantile for p = 0.05 (two-sided when tail = 0).
pub fn cluster_1samp(x: &[Vec<f64>], n_times: usize, n_chan: usize, adj: &[Vec<usize>], threshold: Option<f64>, tail: i32, n_perm: usize, seed: u64) -> ClusterResult {
    let n = x.len();
    let thr = threshold.unwrap_or_else(|| {
        let p = if tail == 0 { 0.05 / 2.0 } else { 0.05 };
        t_ppf(1.0 - p, n as f64 - 1.0)
    });
    let stat = ttest_1samp(x);
    let clusters = find_clusters(&stat, n_times, n_chan, adj, thr, tail);
    if clusters.is_empty() {
        return ClusterResult { stat, threshold: thr, clusters, p_values: vec![], h0: vec![], exact: false };
    }
    let max_perms = (1usize << (n - (tail == 0) as usize).min(62)) - 1;
    let (orders, exact): (Vec<Vec<u8>>, bool) = if max_perms < n_perm && n <= 20 {
        (bin_perm_rep(n)[1..max_perms + 1].to_vec(), true)
    } else {
        let mut rng = Rng::new(seed);
        let mut set = std::collections::HashSet::new();
        let want = (n_perm.saturating_sub(1)).min(max_perms);
        let mut v = vec![];
        while v.len() < want {
            let code = (rng.next_u64() as usize) % max_perms + 1;
            if set.insert(code) {
                // binary expansion of the permutation index (MNE's rng.choice + bin rep)
                v.push((0..n).map(|j| ((code >> (n - 1 - j)) & 1) as u8).collect());
            }
        }
        (v, false)
    };
    let orig = {
        let mut best = 0.0f64;
        for (_, s) in &clusters {
            if s.abs() > best.abs() {
                best = *s;
            }
        }
        best
    };
    use rayon::prelude::*;
    let mut h0: Vec<f64> = orders
        .par_iter()
        .map(|o| {
            let xs: Vec<Vec<f64>> = x.iter().zip(o).map(|(r, &b)| if b == 1 { r.clone() } else { r.iter().map(|v| -v).collect() }).collect();
            let st = ttest_1samp(&xs);
            max_abs_cluster(&st, n_times, n_chan, adj, thr, tail)
        })
        .collect();
    h0.insert(0, orig);
    let p_values = pvals(&clusters, &h0, tail);
    ClusterResult { stat, threshold: thr, clusters, p_values, h0, exact }
}

/// Two-group (independent) cluster permutation test with the F statistic
/// (MNE `permutation_cluster_test` defaults: tail 1, F threshold at p = 0.05).
pub fn cluster_2group(a: &[Vec<f64>], b: &[Vec<f64>], n_times: usize, n_chan: usize, adj: &[Vec<usize>], threshold: Option<f64>, n_perm: usize, seed: u64) -> ClusterResult {
    let (na, nb) = (a.len(), b.len());
    let thr = threshold.unwrap_or_else(|| f_ppf(0.95, 1.0, (na + nb) as f64 - 2.0));
    let stat = f_oneway(&[a, b]);
    let clusters = find_clusters(&stat, n_times, n_chan, adj, thr, 1);
    if clusters.is_empty() {
        return ClusterResult { stat, threshold: thr, clusters, p_values: vec![], h0: vec![], exact: false };
    }
    let all: Vec<&Vec<f64>> = a.iter().chain(b.iter()).collect();
    use rayon::prelude::*;
    let seeds: Vec<u64> = (0..n_perm.saturating_sub(1)).map(|i| seed.wrapping_mul(6364136223846793005).wrapping_add(i as u64 * 1442695040888963407 + 1)).collect();
    let mut h0: Vec<f64> = seeds
        .par_iter()
        .map(|&s| {
            let mut rng = Rng::new(s);
            let mut idx: Vec<usize> = (0..na + nb).collect();
            for i in (1..idx.len()).rev() {
                let j = (rng.next_u64() % (i as u64 + 1)) as usize;
                idx.swap(i, j);
            }
            let ga: Vec<Vec<f64>> = idx[..na].iter().map(|&i| all[i].clone()).collect();
            let gb: Vec<Vec<f64>> = idx[na..].iter().map(|&i| all[i].clone()).collect();
            let st = f_oneway(&[&ga, &gb]);
            max_abs_cluster(&st, n_times, n_chan, adj, thr, 1)
        })
        .collect();
    let orig = clusters.iter().map(|c| c.1).fold(0.0f64, f64::max);
    h0.insert(0, orig);
    let p_values = pvals(&clusters, &h0, 1);
    ClusterResult { stat, threshold: thr, clusters, p_values, h0, exact: false }
}

/// Benjamini–Hochberg FDR: adjusted p-values (MNE `fdr_correction`).
pub fn fdr_bh(p: &[f64]) -> Vec<f64> {
    let n = p.len();
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| p[a].partial_cmp(&p[b]).unwrap());
    let mut adj = vec![0.0; n];
    let mut prev = 1.0f64;
    for r in (0..n).rev() {
        let i = idx[r];
        let v = (p[i] * n as f64 / (r + 1) as f64).min(prev).min(1.0);
        adj[i] = v;
        prev = v;
    }
    adj
}

// ------------------------------------------------------- channel adjacency

/// Delaunay triangulation (Bowyer–Watson) of 2-D points → neighbour lists
/// (MNE `find_ch_adjacency` for EEG: Delaunay of the topomap coordinates).
pub fn delaunay_adjacency(pts: &[[f64; 2]]) -> Vec<Vec<usize>> {
    let n = pts.len();
    let mut adj = vec![vec![]; n];
    if n < 2 {
        return adj;
    }
    if n == 2 {
        adj[0].push(1);
        adj[1].push(0);
        return adj;
    }
    let (mut minx, mut miny, mut maxx, mut maxy) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
    for p in pts {
        minx = minx.min(p[0]);
        miny = miny.min(p[1]);
        maxx = maxx.max(p[0]);
        maxy = maxy.max(p[1]);
    }
    let d = (maxx - minx).max(maxy - miny).max(1e-9) * 20.0;
    let (cx, cy) = ((minx + maxx) / 2.0, (miny + maxy) / 2.0);
    let mut p: Vec<[f64; 2]> = pts.to_vec();
    p.push([cx - d, cy - d]);
    p.push([cx + d, cy - d]);
    p.push([cx, cy + d]);
    let mut tris: Vec<[usize; 3]> = vec![[n, n + 1, n + 2]];
    let circ = |t: &[usize; 3], p: &[[f64; 2]], q: [f64; 2]| -> bool {
        let (a, b, c) = (p[t[0]], p[t[1]], p[t[2]]);
        let (ax, ay, bx, by, cx, cy) = (a[0] - q[0], a[1] - q[1], b[0] - q[0], b[1] - q[1], c[0] - q[0], c[1] - q[1]);
        let det = (ax * ax + ay * ay) * (bx * cy - cx * by) - (bx * bx + by * by) * (ax * cy - cx * ay) + (cx * cx + cy * cy) * (ax * by - bx * ay);
        let orient = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        if orient > 0.0 {
            det > 0.0
        } else {
            det < 0.0
        }
    };
    for i in 0..n {
        let q = p[i];
        let bad: Vec<usize> = (0..tris.len()).filter(|&k| circ(&tris[k], &p, q)).collect();
        let mut edges: Vec<(usize, usize)> = vec![];
        for &k in &bad {
            let t = tris[k];
            for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                let shared = bad.iter().any(|&k2| k2 != k && {
                    let u = tris[k2];
                    (u.contains(&a)) && (u.contains(&b))
                });
                if !shared {
                    edges.push((a, b));
                }
            }
        }
        let mut keep: Vec<[usize; 3]> = tris.iter().enumerate().filter(|(k, _)| !bad.contains(k)).map(|(_, t)| *t).collect();
        for (a, b) in edges {
            keep.push([a, b, i]);
        }
        tris = keep;
    }
    for t in tris {
        if t.iter().any(|&v| v >= n) {
            continue;
        }
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            if !adj[a].contains(&b) {
                adj[a].push(b);
            }
            if !adj[b].contains(&a) {
                adj[b].push(a);
            }
        }
    }
    for a in adj.iter_mut() {
        a.sort_unstable();
    }
    adj
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn quantiles() {
        assert!((t_ppf(0.975, 10.0) - 2.228138851986274).abs() < 1e-9);
        assert!((t_ppf(0.975, 1.0) - 12.706204736174698).abs() < 1e-8);
        assert!((f_ppf(0.95, 1.0, 20.0) - 4.351243503329889).abs() < 1e-9);
    }
    #[test]
    fn delaunay_square() {
        let a = delaunay_adjacency(&[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.1], [0.5, 0.45]]);
        assert_eq!(a[4], vec![0, 1, 2, 3]);
    }
}
