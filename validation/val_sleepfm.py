"""Validate the Rust SleepFM stager (fxcore fm/sleepfm.rs, session_sleepfm.rs)
against braindecode's SleepFMStager and the upstream SleepFM encoder code.

usage: python val_sleepfm.py <fxcli> <SleepFMStager dir (config.json + model.safetensors)>
                             <psg.edf> <assign.json> [sleepfm-clinical clone or -]
                             [scored PSG.edf Hypnogram.edf ...]

assign.json lists [channel name, modality index] pairs (0 BAS, 1 RESP, 2 EKG,
3 EMG). Writes val_sleepfm.json next to this script.

* Preprocessing: the release's (mne.io.read_raw_edf, 4th-order Butterworth
  low-pass filtfilt above 128 Hz, np.interp to 128 Hz, standardisation).
* Stager: braindecode 2.1 SleepFMStager (bit-identical to the upstream
  model_base + model_sleep_staging checkpoints) on the same channels, cut to
  whole 5 s patches.
* Scored nights (e.g. Sleep-EDF SC4001E0-PSG.edf + SC4001EC-Hypnogram.edf):
  the app's automatic channel grouping and cropping, agreement with the
  human scoring, and kappa / F1 checked against scikit-learn.
* Encoder: with the upstream repository, its SetTransformer class (weights
  from the same safetensors file, no pickle) on every whole 5-minute chunk,
  compared with the Rust modality embeddings.
"""
import json, os, subprocess, sys, tempfile
import numpy as np
import mne, torch
from scipy.signal import butter, filtfilt
from safetensors.torch import load_file

fxcli, mdir, edf, assign_path = sys.argv[1:5]
upstream = sys.argv[5] if len(sys.argv) > 5 and sys.argv[5] != "-" else None
scored = sys.argv[6:]
assign = json.load(open(assign_path))
MOD = ["BAS", "RESP", "EKG", "EMG"]

raw = mne.io.read_raw_edf(edf, preload=True, verbose=False)
sf = raw.info["sfreq"]


def preprocess(sig, rate, target=128):
    # sleepfm/preprocessing/preprocessing.py EDFToHDF5Converter.resample_signals
    duration = len(sig) / rate
    t0 = np.linspace(0, duration, num=len(sig), endpoint=False)
    t1 = np.linspace(0, duration, num=int(duration * target), endpoint=False)
    if rate > target:
        nyq = rate / 2
        b, a = butter(4, min(target / 2, nyq) / nyq, btype="low", analog=False)
        sig = filtfilt(b, a, sig)
    y = np.interp(t1, t0, sig)
    m, s = np.mean(y), np.std(y)
    return (y - m) / s if s != 0 else y - m


chans = [c for c, m in assign if m >= 0]
mods = [MOD[m] for c, m in assign if m >= 0]
x = np.stack([preprocess(raw.get_data(picks=[c])[0], sf) for c in chans])
n_p = x.shape[1] // 640
x = x[:, : n_p * 640].astype(np.float32)

# Rust
with tempfile.TemporaryDirectory() as td:
    out = os.path.join(td, "rs")
    subprocess.run([fxcli, "sleepfm", os.path.join(mdir, "model.safetensors"), edf, out, assign_path], check=True, capture_output=True)
    rs_p = np.fromfile(out + "_probs5.f32", dtype=np.float32).reshape(-1, 5)
    rs_emb = np.fromfile(out + "_emb.f32", dtype=np.float32).reshape(4, -1, 128)
    rs_j = json.load(open(out + ".json"))

# braindecode
from braindecode.models import SleepFMStager
model = SleepFMStager.from_pretrained(mdir, n_chans=len(chans), n_outputs=5, n_times=x.shape[1], sfreq=128, channel_modalities=mods).eval()
with torch.no_grad():
    logits = model(torch.from_numpy(x)[None])[0].T.numpy()
bd_p = torch.softmax(torch.from_numpy(logits), -1).numpy()
assert bd_p.shape == rs_p.shape, (bd_p.shape, rs_p.shape)
d_p = float(np.abs(bd_p - rs_p).max())
bd_h = bd_p[: (n_p // 6) * 6].reshape(-1, 6, 5).mean(1).argmax(1)
rs_h = np.array(rs_j["hypnogram"])
res = {
    "edf": os.path.basename(edf), "channels": dict(zip(chans, mods)), "n_patches": int(n_p),
    "probs_max_abs_diff": d_p,
    "patch_argmax_agreement": float((bd_p.argmax(1) == rs_p.argmax(1)).mean()),
    "epoch_hypnogram_agreement": float((bd_h == rs_h).mean()),
}

# upstream encoder class on whole 5-minute chunks
if upstream:
    sys.path.insert(0, os.path.join(upstream, "sleepfm"))
    from models.models import SetTransformer
    enc = SetTransformer(1, 640, 128, 8, 6, pooling_head=8, dropout=0.0)
    st = load_file(os.path.join(mdir, "model.safetensors"))
    sd = {}
    for k, v in st.items():
        if k.startswith(("staging_head.", "final_layer.")):
            continue
        sd["positional_encoding.pe" if k == "positional_encoding" else k] = v
    missing, unexpected = enc.load_state_dict(sd, strict=False)
    assert all(k.startswith("temporal_pooling.") for k in missing) and not unexpected, (missing, unexpected)
    enc.eval()
    n_chunk = n_p // 60
    diffs = {}
    for mi, m in enumerate(MOD):
        sel = [i for i, mm in enumerate(mods) if mm == m]
        if not sel or n_chunk == 0:
            continue
        xm = torch.from_numpy(x[sel, : n_chunk * 60 * 640]).reshape(len(sel), n_chunk, 60 * 640).permute(1, 0, 2).contiguous()
        with torch.no_grad():
            _, e = enc(xm, torch.zeros(n_chunk, len(sel), dtype=torch.bool))
        up = e.reshape(-1, 128).numpy()
        ours = rs_emb[mi, : n_chunk * 60]
        diffs[m] = float(np.abs(up - ours).max() / np.abs(up).max())
    res["upstream_encoder_rel_diff"] = diffs

# scored nights: agreement with human staging; kappa and F1 against scikit-learn
from sklearn.metrics import cohen_kappa_score, f1_score
nights, metric_ok = [], True
for psg, hyp in zip(scored[::2], scored[1::2]):
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "n")
        subprocess.run([fxcli, "sleepfm", os.path.join(mdir, "model.safetensors"), psg, out, "-", hyp], check=True, capture_output=True)
        j = json.load(open(out + ".json"))
    r, p = np.array(j["reference"]), np.array(j["hypnogram"])
    m = r >= 0
    k_sk = cohen_kappa_score(r[m], p[m])
    f1_sk = f1_score(r[m], p[m], average=None, labels=range(5))
    metric_ok &= abs(k_sk - j["agreement"]["kappa"]) < 1e-12 and np.allclose(f1_sk, [v if v is not None else 0 for v in j["agreement"]["f1"]], atol=1e-12)
    nights.append({"psg": os.path.basename(psg), "hours": (j["t1"] - j["t0"]) / 3600, "epochs": int(m.sum()), "kappa": j["agreement"]["kappa"],
                   "accuracy": j["agreement"]["accuracy"], "macro_f1": j["agreement"]["macro_f1"], "f1": j["agreement"]["f1"],
                   "modalities": {x["modality"]: x["channels"] for x in j["modalities"] if x["channels"]},
                   "ablation_kappa": {x["modality"]: x["vs_reference"]["kappa"] for x in j["ablation"]}})
if nights:
    res["scored_nights"] = nights
    res["metrics_match_sklearn"] = bool(metric_ok)

res["pass"] = bool(metric_ok) and d_p < 1e-3 and res["patch_argmax_agreement"] > 0.995 and all(v < 1e-4 for v in res.get("upstream_encoder_rel_diff", {}).values())
print(json.dumps(res, indent=1))
json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "val_sleepfm.json"), "w"), indent=1)
