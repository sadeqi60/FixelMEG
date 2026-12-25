"""Validate FixelFellow's Morlet TFR, cluster permutation tests and time-resolved
decoding against MNE-Python and scikit-learn on synthetic data.
Usage: python val_analyses.py <fxcli> <workdir>"""
import json, subprocess, sys
import numpy as np, scipy.sparse as sp
import mne
from mne.time_frequency import tfr_array_morlet
from mne.stats import permutation_cluster_1samp_test, permutation_cluster_test
from mne.decoding import SlidingEstimator, cross_val_multiscore
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold

fx, wd = sys.argv[1], sys.argv[2]
rng = np.random.default_rng(0)
sf = 250.0
# --- TFR: 20 epochs, 4 channels, 1.2 s with a phase-locked 10 Hz burst
ne, nc, nt = 20, 4, 300
t = np.arange(nt) / sf
X = rng.standard_normal((ne, nc, nt)) * 1e-12
X += 2e-12 * np.sin(2 * np.pi * 10 * t) * np.exp(-((t - .6) / .15) ** 2)
freqs = np.arange(6., 31., 2.)
n_cycles = freqs / 2.
# --- clusters: 8 subjects, 40 times, 10 channels on a ring with chords
nn, ct, cc = 8, 40, 10
adj = [[(c - 1) % cc, (c + 1) % cc] for c in range(cc)]
adj[0].append(5); adj[5].append(0)
A = sp.lil_matrix((cc, cc))
for c, ns in enumerate(adj):
    for k in ns: A[c, k] = 1
A = A.tocsr()
C = rng.standard_normal((nn, ct, cc))
C[:, 15:25, 2:5] += 1.5
C[:, 30:36, 7:9] -= 1.4
# --- decoding: 60 epochs, 12 channels, 30 times
de, dc, dt = 60, 12, 30
y = np.r_[np.zeros(30, int), np.ones(30, int)]
rng.shuffle(y)
D = rng.standard_normal((de, dc, dt))
pat = rng.standard_normal(dc)
D += (y[:, None, None] * 0.6) * pat[None, :, None] * np.r_[np.zeros(10), np.ones(20)][None, None, :]

meta = dict(sfreq=sf, freqs=freqs.tolist(), n_cycles=n_cycles.tolist(), tfr_e=ne, tfr_c=nc, tfr_t=nt,
            clu_n=nn, clu_t=ct, clu_c=cc, adj=adj, clu2_na=4, dec_e=de, dec_c=dc, dec_t=dt, dec_y=y.tolist())
json.dump(meta, open(f"{wd}/meta.json", "w"))
X.astype("<f8").tofile(f"{wd}/tfr_x.bin")
C.reshape(nn, -1).astype("<f8").tofile(f"{wd}/clu_x.bin")
D.astype("<f8").tofile(f"{wd}/dec_x.bin")
subprocess.run([fx, "anaval", wd], check=True)
out = json.load(open(f"{wd}/out.json"))
res = {}

# TFR (single precision input in FixelFellow)
ref = tfr_array_morlet(X.astype(np.float32).astype(np.float64), sf, freqs, n_cycles, output="avg_power_itc", zero_mean=True)
pw = np.fromfile(f"{wd}/out_tfr_power.bin").reshape(ref.shape)
itc = np.fromfile(f"{wd}/out_tfr_itc.bin").reshape(ref.shape)
res["tfr_power_rel"] = float(np.abs(pw - ref.real).max() / np.abs(ref.real).max())
res["tfr_itc_abs"] = float(np.abs(itc - ref.imag).max())

# one-sample cluster test (exact sign-flip enumeration)
T, cl, p, H0 = permutation_cluster_1samp_test(C, adjacency=A, n_permutations=1024, tail=0, out_type="indices", verbose=False)
o = out["c1"]
res["c1_stat_abs"] = float(np.abs(np.array(o["stat"]) - T.ravel()).max())
def keyset(clusters_mne):
    return sorted(tuple(sorted((np.ravel_multi_index(c, (ct, cc))).tolist())) for c in clusters_mne)
ours = sorted(tuple(sorted(c[0])) for c in o["clusters"])
res["c1_clusters_equal"] = keyset(cl) == ours
pm = {tuple(sorted(np.ravel_multi_index(c, (ct, cc)).tolist())): pv for c, pv in zip(cl, p)}
po = {tuple(sorted(c[0])): pv for c, pv in zip(o["clusters"], o["p"])}
res["c1_p_abs"] = float(max(abs(pm[k] - po[k]) for k in pm)) if pm else 0.0
res["c1_h0_abs"] = float(np.abs(np.sort(np.abs(H0)) - np.sort(np.abs(o["h0"]))).max())
res["c1_n_clusters"] = len(cl)

# two-group F cluster test (random permutations: p-values agree within Monte-Carlo error)
F, cl2, p2, _ = permutation_cluster_test([C[:4], C[4:]], adjacency=A, n_permutations=2000, out_type="indices", rng=0, verbose=False)
o2 = out["c2"]
res["c2_stat_abs"] = float(np.abs(np.array(o2["stat"]) - F.ravel()).max())
res["c2_thr_abs"] = float(abs(o2["thr"] - __import__("scipy").stats.f.ppf(0.95, 1, 6)))
res["c2_clusters_equal"] = keyset(cl2) == sorted(tuple(sorted(c[0])) for c in o2["clusters"])
pm2 = {tuple(sorted(np.ravel_multi_index(c, (ct, cc)).tolist())): pv for c, pv in zip(cl2, p2)}
po2 = {tuple(sorted(c[0])): pv for c, pv in zip(o2["clusters"], o2["p"])}
res["c2_p_maxdiff"] = float(max(abs(pm2[k] - po2[k]) for k in pm2)) if pm2 else 0.0

# decoding
clf = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
sl = SlidingEstimator(clf, scoring="roc_auc", verbose=False)
sc = cross_val_multiscore(sl, D.astype(np.float32).astype(np.float64), y, cv=StratifiedKFold(5), verbose=False).mean(0)
res["auc_abs"] = float(np.abs(np.array(out["auc"]) - sc).max())
res["auc_peak"] = float(sc.max())
print(json.dumps(res, indent=1))
json.dump(res, open(sys.argv[3] if len(sys.argv) > 3 else "val_analyses.json", "w"), indent=1)
