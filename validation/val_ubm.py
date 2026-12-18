"""Validate fxcore::fm (Universal Brain Model) against Meta's reference code.

* Preprocessing (notch, 0.1-75 Hz FIR, resample to 200 Hz, RobustScaler, clip)
  and channel features (MNI positions, sensor direction, coil type):
  `fxcli ubmpre` vs universal_brain.load_processor (neuralset).
* Encoder tokens: `fxcli ubmenc` fed the reference processor output vs the
  PyTorch encoder (universal_brain.load_encoder), for MEG and EEG.
* Analyses on the embeddings (`fxcli fm ... epochs`): ridge decoding per fold
  and chosen alpha vs sklearn RidgeClassifierCV, PCA explained variance vs
  sklearn PCA, RSA condition RDMs vs NumPy, t-SNE quality (KL, trustworthiness)
  vs sklearn TSNE.

Needs: pip install universal-brain mne scikit-learn (and torch). The tiny
checkpoint is downloaded from huggingface.co/facebook/universal-brain-tiny
(CC BY-NC 4.0). The sample recording must be >= ~40 s for neuralset's FIR
length check, so the 20 s MNE testing file is tiled to 60 s first.

usage: python val_ubm.py path/to/fxcli path/to/sample_audvis_trunc_raw.fif
"""
import json, os, subprocess, sys, tempfile
import numpy as np
import mne, torch
import universal_brain as ub
from huggingface_hub import hf_hub_download
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeClassifierCV
from sklearn.manifold import TSNE, trustworthiness
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CLI = sys.argv[1] if len(sys.argv) > 1 else "target/release/fxcli"
SRC = sys.argv[2] if len(sys.argv) > 2 else "/tmp/data/mtd/MEG/sample/sample_audvis_trunc_raw.fif"
tmp = tempfile.mkdtemp()
torch.set_num_threads(4)
rep = {}

# 60 s recording: tile the 20 s sample with mirrored copies (continuous at the joins)
raw0 = mne.io.read_raw_fif(SRC, preload=True, verbose=False)
d = raw0.get_data()
tiled = np.concatenate([d, d[:, ::-1], d], axis=1)
raw = mne.io.RawArray(tiled, raw0.info, first_samp=raw0.first_samp, verbose=False)
fif = os.path.join(tmp, "long_raw.fif")
raw.save(fif, overwrite=True, verbose=False)

st = hf_hub_download("facebook/universal-brain-tiny", "model.safetensors")
cfg = hf_hub_download("facebook/universal-brain-tiny", "config.json")


def rd(p, shape=None):
    a = np.fromfile(p, "<f4")
    return a.reshape(shape) if shape else a


for dev, starts in [("meg", [0.0, 8.0]), ("eeg", [0.0, 24.0])]:
    proc = ub.load_processor("tiny", device=dev)
    inp = proc(raw.copy(), starts=starts, duration=8.0)
    x, pos = inp["x"].numpy(), inp["channel_positions"].numpy()
    nw, nc, ns = x.shape
    # preprocessing + channel features
    out = json.loads(subprocess.run([CLI, "ubmpre", fif, dev, os.path.join(tmp, "pre")], check=True, capture_output=True, text=True).stdout)
    xr = rd(os.path.join(tmp, "pre_x.f32"), (out["n_ch"], out["n_times"]))
    pr = rd(os.path.join(tmp, "pre_pos.f32")).reshape(out["n_ch"], -1)
    errs = [np.abs(xr[:, int(round(s * 200)):int(round(s * 200)) + ns] - x[w]).max() for w, s in enumerate(starts)]
    rep[f"{dev}_preprocess_max_abs"] = float(max(errs))
    rep[f"{dev}_preprocess_scale"] = float(np.abs(x).max())
    rep[f"{dev}_positions_max_abs"] = float(np.abs(pr - pos[0]).max())
    # encoder
    enc = ub.load_encoder("tiny", device=dev, progress=False).eval()
    with torch.no_grad():
        tok = enc(**inp).numpy()
    x.astype("<f4").tofile(os.path.join(tmp, "x.f32"))
    pos.astype("<f4").tofile(os.path.join(tmp, "pos.f32"))
    subprocess.run([CLI, "ubmenc", st, cfg, dev, os.path.join(tmp, "x.f32"), os.path.join(tmp, "pos.f32"), str(nw), str(nc), os.path.join(tmp, "enc")], check=True)
    tr = rd(os.path.join(tmp, "enc_tok.f32")).reshape(tok.shape)
    rep[f"{dev}_tokens_max_abs"] = float(np.abs(tr - tok).max())
    rep[f"{dev}_tokens_scale"] = float(np.abs(tok).max())
    rep[f"{dev}_tokens_rel"] = rep[f"{dev}_tokens_max_abs"] / rep[f"{dev}_tokens_scale"]
    print(dev, {k: v for k, v in rep.items() if k.startswith(dev)})

# analyses on epoch embeddings (conditions 1-4, 1 s after each event)
aj, pre = os.path.join(tmp, "fm.json"), os.path.join(tmp, "fmd")
subprocess.run([CLI, "fm", fif, st, cfg, "epochs", aj, pre], check=True)
a = json.load(open(aj))
lab = rd(pre + "_lab.f32").astype(int)
N = len(lab)
X = {"model": rd(pre + "_tok.f32").reshape(N, -1).astype(np.float64), "signal": rd(pre + "_sig.f32").reshape(N, -1).astype(np.float64)}
pooled = rd(pre + "_pooled.f32").reshape(N, -1).astype(np.float64)
folds = np.array(a["decode"]["fold_of"])
for name, F in X.items():
    accs, als = [], []
    for f in range(folds.max() + 1):
        trn, te = folds != f, folds == f
        p = make_pipeline(StandardScaler(), RidgeClassifierCV(alphas=np.logspace(0, 6, 7))).fit(F[trn], lab[trn])
        accs.append((p.predict(F[te]) == lab[te]).mean())
        als.append(float(p[-1].alpha_))
    rep[f"decode_{name}_acc_max_abs"] = float(np.abs(np.array(accs) - np.array(a["decode"][name]["per_fold"])).max())
    rep[f"decode_{name}_alphas_equal"] = bool(np.allclose(als, a["decode"][name]["alphas"]))
    rep[f"decode_{name}_acc"] = float(np.mean(accs))
    Z = StandardScaler().fit_transform(F)
    cm = np.stack([Z[lab == c].mean(0) for c in range(lab.max() + 1)])
    rep[f"rsa_{name}_rdm_max_abs"] = float(np.abs((1 - np.corrcoef(cm)) - np.array(a["rsa"][name])).max())
rep["pca_ratio_max_abs"] = float(np.abs(PCA(len(a["pca_ratio"])).fit(pooled).explained_variance_ratio_ - np.array(a["pca_ratio"])).max())
# t-SNE: compare embedding quality (optimisation is chaotic; sklearn uses float32)
ts = TSNE(2, perplexity=min(30, (N - 1) / 3), init="pca", method="exact", random_state=0).fit(pooled)
Yr = np.array(a["tsne"]).reshape(N, 2)
rep["tsne_kl_sklearn"] = float(ts.kl_divergence_)
rep["tsne_trust_sklearn"] = float(trustworthiness(pooled, ts.embedding_, n_neighbors=5))
rep["tsne_trust_rust"] = float(trustworthiness(pooled, Yr, n_neighbors=5))
if "tsne_kl" in a:
    rep["tsne_kl_rust"] = float(a["tsne_kl"])

print(json.dumps(rep, indent=1))
json.dump(rep, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "val_ubm.json"), "w"), indent=1)
