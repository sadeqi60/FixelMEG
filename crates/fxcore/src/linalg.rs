//! Dense linear algebra helpers (row-major f64), parallelized with rayon.

use rayon::prelude::*;

#[derive(Clone, Debug)]
pub struct Mat {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f64>,
}

impl Mat {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Mat { rows, cols, data: vec![0.0; rows * cols] }
    }
    pub fn eye(n: usize) -> Self {
        let mut m = Mat::zeros(n, n);
        for i in 0..n {
            m.data[i * n + i] = 1.0;
        }
        m
    }
    pub fn from_vec(rows: usize, cols: usize, data: Vec<f64>) -> Self {
        assert_eq!(rows * cols, data.len());
        Mat { rows, cols, data }
    }
    #[inline]
    pub fn at(&self, r: usize, c: usize) -> f64 {
        self.data[r * self.cols + c]
    }
    #[inline]
    pub fn set(&mut self, r: usize, c: usize, v: f64) {
        self.data[r * self.cols + c] = v;
    }
    pub fn row(&self, r: usize) -> &[f64] {
        &self.data[r * self.cols..(r + 1) * self.cols]
    }
    pub fn row_mut(&mut self, r: usize) -> &mut [f64] {
        let c = self.cols;
        &mut self.data[r * c..(r + 1) * c]
    }
    pub fn t(&self) -> Mat {
        let mut out = Mat::zeros(self.cols, self.rows);
        const B: usize = 32;
        for rb in (0..self.rows).step_by(B) {
            for cb in (0..self.cols).step_by(B) {
                for r in rb..(rb + B).min(self.rows) {
                    for c in cb..(cb + B).min(self.cols) {
                        out.data[c * self.rows + r] = self.data[r * self.cols + c];
                    }
                }
            }
        }
        out
    }
    /// self @ other
    pub fn matmul(&self, other: &Mat) -> Mat {
        assert_eq!(self.cols, other.rows, "matmul shape mismatch");
        let n = other.cols;
        let k = self.cols;
        let mut out = Mat::zeros(self.rows, n);
        out.data.par_chunks_mut(n.max(1)).enumerate().for_each(|(i, orow)| {
            let arow = &self.data[i * k..(i + 1) * k];
            for (p, &a) in arow.iter().enumerate() {
                if a == 0.0 {
                    continue;
                }
                let brow = &other.data[p * n..(p + 1) * n];
                for (o, &b) in orow.iter_mut().zip(brow.iter()) {
                    *o += a * b;
                }
            }
        });
        out
    }
    /// self @ other^T  (dot products of rows; cache-friendly)
    pub fn matmul_t(&self, other: &Mat) -> Mat {
        assert_eq!(self.cols, other.cols);
        let n = other.rows;
        let k = self.cols;
        let mut out = Mat::zeros(self.rows, n);
        out.data.par_chunks_mut(n.max(1)).enumerate().for_each(|(i, orow)| {
            let arow = &self.data[i * k..(i + 1) * k];
            for (j, o) in orow.iter_mut().enumerate() {
                let brow = &other.data[j * k..(j + 1) * k];
                *o = dot(arow, brow);
            }
        });
        out
    }
    /// A A^T (symmetric), exploiting symmetry
    pub fn gram_rows(&self) -> Mat {
        let n = self.rows;
        let k = self.cols;
        let mut out = Mat::zeros(n, n);
        let rows: Vec<Vec<f64>> = (0..n)
            .into_par_iter()
            .map(|i| {
                let a = &self.data[i * k..(i + 1) * k];
                (0..=i).map(|j| dot(a, &self.data[j * k..(j + 1) * k])).collect()
            })
            .collect();
        for i in 0..n {
            for j in 0..=i {
                out.data[i * n + j] = rows[i][j];
                out.data[j * n + i] = rows[i][j];
            }
        }
        out
    }
    pub fn scale_rows(&mut self, s: &[f64]) {
        let c = self.cols;
        self.data.par_chunks_mut(c).zip(s.par_iter()).for_each(|(r, &v)| r.iter_mut().for_each(|x| *x *= v));
    }
    pub fn scale_cols(&mut self, s: &[f64]) {
        let c = self.cols;
        self.data.par_chunks_mut(c).for_each(|r| r.iter_mut().zip(s.iter()).for_each(|(x, v)| *x *= v));
    }
    pub fn select_rows(&self, idx: &[usize]) -> Mat {
        let mut out = Mat::zeros(idx.len(), self.cols);
        for (o, &i) in idx.iter().enumerate() {
            out.row_mut(o).copy_from_slice(self.row(i));
        }
        out
    }
    pub fn select(&self, ridx: &[usize], cidx: &[usize]) -> Mat {
        let mut out = Mat::zeros(ridx.len(), cidx.len());
        for (o, &i) in ridx.iter().enumerate() {
            for (p, &j) in cidx.iter().enumerate() {
                out.data[o * cidx.len() + p] = self.at(i, j);
            }
        }
        out
    }
    pub fn frob2(&self) -> f64 {
        self.data.par_iter().map(|v| v * v).sum()
    }
    pub fn trace(&self) -> f64 {
        (0..self.rows.min(self.cols)).map(|i| self.at(i, i)).sum()
    }
    pub fn to_na(&self) -> nalgebra::DMatrix<f64> {
        nalgebra::DMatrix::from_row_slice(self.rows, self.cols, &self.data)
    }
    pub fn from_na(m: &nalgebra::DMatrix<f64>) -> Mat {
        let mut out = Mat::zeros(m.nrows(), m.ncols());
        for r in 0..m.nrows() {
            for c in 0..m.ncols() {
                out.data[r * m.ncols() + c] = m[(r, c)];
            }
        }
        out
    }
}

#[inline]
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    // 4-way unrolled for vectorization
    let n = a.len();
    let mut s = [0.0f64; 4];
    let chunks = n / 4;
    for i in 0..chunks {
        let j = 4 * i;
        s[0] += a[j] * b[j];
        s[1] += a[j + 1] * b[j + 1];
        s[2] += a[j + 2] * b[j + 2];
        s[3] += a[j + 3] * b[j + 3];
    }
    let mut r = s[0] + s[1] + s[2] + s[3];
    for j in 4 * chunks..n {
        r += a[j] * b[j];
    }
    r
}

/// Symmetric eigendecomposition, eigenvalues ascending; eigenvectors as columns of returned Mat.
pub fn eigh(a: &Mat) -> (Vec<f64>, Mat) {
    let n = a.rows;
    let mut sym = a.to_na();
    // enforce symmetry
    for i in 0..n {
        for j in 0..i {
            let v = 0.5 * (sym[(i, j)] + sym[(j, i)]);
            sym[(i, j)] = v;
            sym[(j, i)] = v;
        }
    }
    let e = nalgebra::linalg::SymmetricEigen::new(sym);
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&i, &j| e.eigenvalues[i].partial_cmp(&e.eigenvalues[j]).unwrap_or(std::cmp::Ordering::Equal));
    let vals: Vec<f64> = idx.iter().map(|&i| e.eigenvalues[i]).collect();
    let mut vecs = Mat::zeros(n, n);
    for (c, &i) in idx.iter().enumerate() {
        for r in 0..n {
            vecs.data[r * n + c] = e.eigenvectors[(r, i)];
        }
    }
    (vals, vecs)
}

/// Thin SVD of a wide (or tall) matrix via eigendecomposition of the smaller Gram matrix.
/// Returns (U [m x r], s [r], Vt [r x n]) with singular values descending, r = rank.
pub fn svd_thin(a: &Mat, rel_tol: f64) -> (Mat, Vec<f64>, Mat) {
    let (m, n) = (a.rows, a.cols);
    if m <= n {
        let g = a.gram_rows(); // m x m
        let (vals, vecs) = eigh(&g);
        let smax = vals.last().cloned().unwrap_or(0.0).max(0.0).sqrt();
        let mut keep = vec![];
        for i in (0..m).rev() {
            let s = vals[i].max(0.0).sqrt();
            if s > smax * rel_tol && s > 0.0 {
                keep.push((i, s));
            }
        }
        let r = keep.len();
        let mut u = Mat::zeros(m, r);
        let mut s = vec![0.0; r];
        for (c, &(i, sv)) in keep.iter().enumerate() {
            s[c] = sv;
            for row in 0..m {
                u.data[row * r + c] = vecs.at(row, i);
            }
        }
        // Vt = diag(1/s) U^T A
        let ut = u.t();
        let mut vt = ut.matmul(a);
        let inv: Vec<f64> = s.iter().map(|v| 1.0 / v).collect();
        vt.scale_rows(&inv);
        (u, s, vt)
    } else {
        let (v, s, ut) = svd_thin(&a.t(), rel_tol);
        (ut.t(), s, v.t())
    }
}

/// In-place LU factorisation with partial pivoting (row-major n x n). Returns pivots.
/// Right-looking, with the trailing update parallelized over rows.
pub fn lu_factor(a: &mut Mat) -> Vec<usize> {
    let n = a.rows;
    let mut piv: Vec<usize> = (0..n).collect();
    for k in 0..n {
        // pivot
        let mut p = k;
        let mut best = a.at(k, k).abs();
        for r in k + 1..n {
            let v = a.at(r, k).abs();
            if v > best {
                best = v;
                p = r;
            }
        }
        if p != k {
            for c in 0..n {
                a.data.swap(k * n + c, p * n + c);
            }
            piv.swap(k, p);
        }
        let d = a.at(k, k);
        if d == 0.0 {
            continue;
        }
        let (top, bottom) = a.data.split_at_mut((k + 1) * n);
        let pivot_row = &top[k * n..(k + 1) * n];
        bottom.par_chunks_mut(n).for_each(|row| {
            let f = row[k] / d;
            row[k] = f;
            if f != 0.0 {
                let (dst, src) = (&mut row[k + 1..], &pivot_row[k + 1..]);
                for (x, y) in dst.iter_mut().zip(src.iter()) {
                    *x -= f * y;
                }
            }
        });
    }
    piv
}

/// Solve A X = B given LU factors (B: n x m, row-major), returns X.
pub fn lu_solve(lu: &Mat, piv: &[usize], b: &Mat) -> Mat {
    let n = lu.rows;
    let m = b.cols;
    // permute rows of B
    let mut x = Mat::zeros(n, m);
    for i in 0..n {
        x.row_mut(i).copy_from_slice(b.row(piv[i]));
    }
    // solve column-blocks in parallel: transpose so each RHS is contiguous
    let mut xt = x.t(); // m x n
    xt.data.par_chunks_mut(n).for_each(|col| {
        // forward (unit lower)
        for i in 0..n {
            let row = &lu.data[i * n..i * n + i];
            let s = dot(row, &col[..i]);
            col[i] -= s;
        }
        // backward
        for i in (0..n).rev() {
            let row = &lu.data[i * n + i + 1..(i + 1) * n];
            let s = dot(row, &col[i + 1..]);
            col[i] = (col[i] - s) / lu.data[i * n + i];
        }
    });
    xt.t()
}

/// Inverse of a symmetric positive (semi)definite matrix via eigendecomposition,
/// discarding eigenvalues below rel_tol * max.
pub fn pinv_sym(a: &Mat, rel_tol: f64) -> Mat {
    let n = a.rows;
    let (vals, vecs) = eigh(a);
    let emax = vals.iter().cloned().fold(0.0f64, f64::max);
    let mut out = Mat::zeros(n, n);
    for k in 0..n {
        if vals[k] > emax * rel_tol {
            let inv = 1.0 / vals[k];
            for i in 0..n {
                let vi = vecs.at(i, k) * inv;
                if vi == 0.0 {
                    continue;
                }
                for j in 0..n {
                    out.data[i * n + j] += vi * vecs.at(j, k);
                }
            }
        }
    }
    out
}

/// Inverse of a small general 3x3 matrix
pub fn inv3(m: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    let id = 1.0 / det;
    [
        [
            (m[1][1] * m[2][2] - m[1][2] * m[2][1]) * id,
            (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * id,
            (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * id,
        ],
        [
            (m[1][2] * m[2][0] - m[1][0] * m[2][2]) * id,
            (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * id,
            (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * id,
        ],
        [
            (m[1][0] * m[2][1] - m[1][1] * m[2][0]) * id,
            (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * id,
            (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * id,
        ],
    ]
}

/// Eigen decomposition of a symmetric 3x3 (returns ascending eigenvalues and column eigenvectors).
pub fn eigh3(a: &[[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let m = nalgebra::Matrix3::new(a[0][0], a[0][1], a[0][2], a[1][0], a[1][1], a[1][2], a[2][0], a[2][1], a[2][2]);
    let e = nalgebra::linalg::SymmetricEigen::new(m);
    let mut idx = [0usize, 1, 2];
    idx.sort_by(|&i, &j| e.eigenvalues[i].partial_cmp(&e.eigenvalues[j]).unwrap());
    let mut vals = [0.0; 3];
    let mut vecs = [[0.0; 3]; 3];
    for (c, &i) in idx.iter().enumerate() {
        vals[c] = e.eigenvalues[i];
        for r in 0..3 {
            vecs[r][c] = e.eigenvectors[(r, i)];
        }
    }
    (vals, vecs)
}
