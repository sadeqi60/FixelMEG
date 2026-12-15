"""Validate fxcore::hmm against reference Python implementations.

* Baum-Welch EM (forward-backward, M-step, Viterbi) vs hmmlearn GaussianHMM
  (full covariances; zero-mean TDE-HMM and learned-mean AE-HMM variants).
* Time-delay embedding + PCA vs a NumPy port of osl-dynamic's time_embed / pca.
* Summary statistics vs a NumPy port of osl_dynamic.analysis.modes.
* DPSS tapers vs scipy.signal.windows.dpss.
* State multitaper spectra (alpha = 1) vs a direct scipy multitaper PSD.
* Symmetric orthogonalisation vs the SVD formula (Colclough et al. 2015).

usage: python val_hmm.py path/to/fxcli
"""
import json, subprocess, sys, tempfile, os
import numpy as np
from hmmlearn.hmm import GaussianHMM
from scipy.signal.windows import dpss

CLI = sys.argv[1] if len(sys.argv) > 1 else "target/release/fxcli"
tmp = tempfile.mkdtemp()
rep = {}


def run(spec, arrays):
    for k, v in arrays.items():
        p = os.path.join(tmp, k + ".bin")
        np.ascontiguousarray(v, dtype="<f8").tofile(p)
        spec[k] = p
    sp, out = os.path.join(tmp, "spec.json"), os.path.join(tmp, "out.json")
    json.dump(spec, open(sp, "w"))
    subprocess.run([CLI, "hmm", sp, out], check=True)
    return json.load(open(out))


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))


rng = np.random.default_rng(0)

# ---------------------------------------------------------------- EM
for learn_means in (False, True):
    K, D, T, n_iter, eps = 3, 5, 4000, 15, 0.0
    covs = []
    for k in range(K):
        A = rng.standard_normal((D, D))
        covs.append(A @ A.T / D + 0.3 * np.eye(D) * (k + 1))
    means = rng.standard_normal((K, D)) * (1.0 if learn_means else 0.0)
    tm = np.full((K, K), 0.03); np.fill_diagonal(tm, 1 - 0.03 * (K - 1))
    gen = GaussianHMM(K, covariance_type="full", init_params="", params="")
    gen.startprob_ = np.ones(K) / K; gen.transmat_ = tm; gen.means_ = means; gen.covars_ = np.array(covs)
    X, _ = gen.sample(T, random_state=1)
    # perturbed initial parameters (shared by both implementations)
    pi0 = np.ones(K) / K
    A0 = np.full((K, K), 0.1 / (K - 1)); np.fill_diagonal(A0, 0.9)
    m0 = means + 0.3 * rng.standard_normal((K, D)) if learn_means else np.zeros((K, D))
    c0 = np.array([c * (1 + 0.3 * k) + 0.2 * np.eye(D) for k, c in enumerate(covs[::-1])])
    # hmmlearn only accumulates state occupancies when means are learned, so the
    # zero-mean model is emulated with a zero mean prior of overwhelming weight.
    h = GaussianHMM(K, covariance_type="full", init_params="", params="stmc", covars_prior=0.0, covars_weight=1.0,
                    means_prior=0.0, means_weight=0.0 if learn_means else 1e12, n_iter=n_iter, tol=-np.inf, implementation="scaling")
    h.startprob_, h.transmat_, h.means_, h.covars_ = pi0.copy(), A0.copy(), m0.copy(), c0.copy()
    h.fit(X)
    lls_ref = list(h.monitor_.history)
    out = run({"op": "em", "t": T, "d": D, "k": K, "pi": pi0.tolist(), "trans": A0.ravel().tolist(), "means": m0.ravel().tolist(),
               "covs": c0.ravel().tolist(), "learn_means": learn_means, "eps": eps, "n_iter": n_iter}, {"x": X})
    gam_ref = h.predict_proba(X)
    key = "em_ae_learned_means" if learn_means else "em_tde_zero_mean"
    rep[key] = {
        "loglik_history": rel(out["logliks"], lls_ref),
        "transmat": rel(out["trans"], h.transmat_.ravel()),
        "covariances": rel(out["covs"], h.covars_.ravel()),
        "means": rel(out["means"], h.means_.ravel()) if learn_means else 0.0,
        "gamma_max_abs": float(np.max(np.abs(np.array(out["gamma"]).reshape(T, K) - gam_ref))),
        "final_loglik": rel(out["final_loglik"], h.score(X)),
        "viterbi_agreement": float(np.mean(np.array(out["viterbi"]) == h.predict(X))),
    }

# ---------------------------------------------------------------- TDE + PCA
T, C, n_emb, n_pca = 3000, 6, 15, 20
Xs = rng.standard_normal((T, C)).cumsum(0) * 0.1 + rng.standard_normal((T, C))


def time_embed(x, n):  # osl_dynamic.data.processing.time_embed
    te_shape = (x.shape[0] - (n - 1), x.shape[1] * n)
    return np.lib.stride_tricks.as_strided(x, shape=te_shape, strides=x.strides)[:, ::-1]


te = time_embed(np.ascontiguousarray(Xs), n_emb)
cov = np.cov(te, rowvar=False, bias=True)
w, V = np.linalg.eigh(cov)
order = np.argsort(w)[::-1]
V = V[:, order[:n_pca]]
pc = (te - te.mean(0)) @ V
pc = (pc - pc.mean(0)) / pc.std(0)
out = run({"op": "tde_pca", "t": T, "d": C, "n_emb": n_emb, "n_pca": n_pca}, {"x": Xs})
# fxcore orders TDE columns channel-major (c * n_emb + lag); permute to compare rows
perm = np.array([((n_emb * C - 1 - j) % C) * n_emb + (n_emb - 1 - (n_emb * C - 1 - j) // C) for j in range(n_emb * C)])
te_row = np.array(out["te_first_row"])
pco = np.array(out["pc"]).reshape(out["pc_t"], n_pca)
signs = np.sign(np.sum(pco * pc, 0))
rep["tde_pca"] = {
    "embedded_length": [out["te_t"], te.shape[0]],
    "embedded_first_row": rel(te_row[perm], te[0]),
    "pca_scores_after_standardize": rel(pco * signs, pc),
    "explained_variance": rel(out["explained"], w[order[:n_pca]].sum() / w.sum()),
}

# ---------------------------------------------------------------- summary stats
def ref_stats(stc, K, fs):
    oh = np.eye(K)[stc]
    fo = oh.mean(0)
    lts, ints, sr = [], [], []
    for k in range(K):
        x = np.r_[0, oh[:, k], 0]
        d = np.diff(x)
        on, off = np.where(d == 1)[0], np.where(d == -1)[0]
        lts.append((off - on) / fs)
        ints.append((on[1:] - off[:-1]) / fs)
        sr.append(np.sum(np.diff(oh[:, k]) == 1) / (len(stc) / fs))
    m = lambda v: float(np.mean(v)) if len(v) else 0.0
    return fo, [m(v) for v in lts], [m(v) for v in ints], sr


stc = h.predict(X)  # a realistic state time course
fo, lt, it, sr = ref_stats(stc, 3, 250.0)
o = run({"op": "stats", "states": stc.tolist(), "k": 3, "fs": 250.0}, {})
rep["summary_stats"] = {
    "fractional_occupancy": rel(o["fractional_occupancy"], fo),
    "mean_lifetime": rel(o["mean_lifetime"], lt),
    "mean_interval": rel(o["mean_interval"], it),
    "switching_rate": rel(o["switching_rate"], sr),
}

# ---------------------------------------------------------------- DPSS
n, nw, k = 500, 4.0, 7
o = run({"op": "dpss", "n": n, "nw": nw, "k": k}, {})
rep["dpss"] = rel(o["tapers"], dpss(n, nw, k, norm=2))

# ---------------------------------------------------------------- spectra (alpha = 1)
fs, win, T, C = 250.0, 500, 25000, 3
t = np.arange(T) / fs
Xsp = rng.standard_normal((T, C)) + np.c_[np.sin(2 * np.pi * 10 * t), np.sin(2 * np.pi * 10 * t + 0.5), np.zeros(T)] * 2
alpha = np.ones((T, 1))
o = run({"op": "spectra", "t": T, "d": C, "k": 1, "fs": fs, "win": win, "nw": 4.0, "n_tapers": 7, "fmin": 1.0, "fmax": 45.0}, {"x": Xsp, "alpha": alpha})
tap = dpss(win, 4.0, 7, norm=2)
nfft = 512
f = np.fft.rfftfreq(nfft, 1 / fs)
sel = (f >= 1) & (f <= 45)
nwin = T // win
P = np.zeros((C, nfft // 2 + 1)); S = np.zeros((nfft // 2 + 1, C, C), complex)
for wi in range(nwin):
    seg = Xsp[wi * win:(wi + 1) * win]
    for tp in tap:
        F = np.fft.rfft(seg * tp[:, None], nfft, axis=0)
        S += F[:, :, None] * F[:, None, :].conj()
psd_ref = 2 * np.real(np.einsum("fcc->cf", S)) / (fs * 7 * nwin)
coh_ref = np.abs(S) / np.sqrt(np.einsum("fii->fi", S).real[:, :, None] * np.einsum("fjj->fj", S).real[:, None, :])
rep["state_spectra_alpha1"] = {
    "psd": rel(np.array(o["psd"]).reshape(C, -1), psd_ref[:, sel]),
    "coherence_band_mean": rel(np.array(o["coh"]).reshape(C, C), coh_ref[sel].mean(0)),
}

# ---------------------------------------------------------------- symmetric orthogonalisation
n, nt = 6, 2000
Z = rng.standard_normal((n, nt)); Z[1] += 0.8 * Z[0]; Z[4] += 0.5 * Z[2]
o = run({"op": "orth", "n": n, "nt": nt}, {"x": Z})
U, s, Vt = np.linalg.svd(Z.T, full_matrices=False)
ref = (U @ Vt).T * np.linalg.norm(Z, axis=1)[:, None]
rep["symmetric_orthogonalisation"] = rel(np.array(o["x"]).reshape(n, nt), ref)

print(json.dumps(rep, indent=1))
json.dump(rep, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "val_hmm.json"), "w"), indent=1)
