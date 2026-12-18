"""Validate fxcore::fm::eegfm (LaBraM, CBraMod, EEGPT, BIOT) against braindecode.

* Encoders: the same preprocessed window of the MNE sample EEG through the
  Rust port (`fxcli eegfm`) and the braindecode model loaded from the
  Hugging Face weights (braindecode/{labram,cbramod,eegpt}-pretrained,
  braindecode/biot-pretrained-six-datasets-18chs; BSD-3-Clause):
  - LaBraM: patch tokens (after its fresh unit-affine fc_norm, as braindecode
    returns them) and the mean-pooled feature, 19 channels named by their
    LaBraM vocabulary entries, 4 s;
  - CBraMod: encoder tokens, their mean, and the pretraining head (proj_out)
    rebuilding a random half of the 1 s patches hidden with mask_encoding;
  - EEGPT: the 4 summary tokens of each 64-sample patch (stride 32) from the
    target encoder, 58 channels, 4 s at 256 Hz, chan_proj_type='none';
  - BIOT: tokens and mean feature, 18 channels, 10 s, each channel divided by
    its 95th percentile of |x|.
* Preprocessing: the session pipeline (`fxcli eegfmpre`: channel mapping,
  EEGPT's average reference, BIOT's bipolar pairs, MNE FIR notch 50/60 Hz,
  FFT resampling, MNE FIR band-pass) vs MNE on the same channels.
* Detection: CBraMod reconstruction scores (`fxcli eegfmrun`) on a 60 s
  mirror-tiled copy of the sample recording with the bad-channel list
  cleared, after injecting a white-noise channel (EEG 025), a drifting channel
  (EEG 040), a 2 s muscle-like burst on a third of the channels (40-42 s) and
  an electrode-pop decay on ten channels (20-21 s).

The sample cap's channels are numbered (EEG 001..060), so the session maps
them to 10-20 names by position: directions from fitted head-sphere centres,
standard_1005 vs the digitised electrodes, greedy nearest pairs within 15 deg.

Needs: pip install braindecode mne huggingface_hub (torch comes with them).
usage: python val_eegfm.py path/to/fxcli path/to/sample_audvis_trunc_raw.fif [weights_dir]
"""
import json, os, subprocess, sys, tempfile
import numpy as np
import mne, torch
from braindecode.models import Labram, CBraMod, EEGPT, BIOT
from braindecode.models.labram import LABRAM_CHANNEL_ORDER
from braindecode.models.eegpt import CHANNEL_DICT
from huggingface_hub import snapshot_download

CLI = sys.argv[1] if len(sys.argv) > 1 else "target/release/fxcli"
SRC = sys.argv[2] if len(sys.argv) > 2 else "/tmp/data/mtd/MEG/sample/sample_audvis_trunc_raw.fif"
WD = sys.argv[3] if len(sys.argv) > 3 else None
TMP = tempfile.mkdtemp()
REPOS = {"labram": "braindecode/labram-pretrained", "cbramod": "braindecode/cbramod-pretrained",
         "eegpt": "braindecode/eegpt-pretrained", "biot": "braindecode/biot-pretrained-six-datasets-18chs"}
def wdir(k):
    if WD and os.path.isdir(os.path.join(WD, REPOS[k].split("/")[1])):
        return os.path.join(WD, REPOS[k].split("/")[1])
    return snapshot_download(REPOS[k], allow_patterns=["model.safetensors", "config.json"])
torch.manual_seed(0)
rel = lambda a, b: float(np.abs(np.asarray(a) - np.asarray(b)).max() / np.abs(b).max())

# 60 s recording: the sample data mirror-tiled three times
raw0 = mne.io.read_raw_fif(SRC, preload=True, verbose=False)
d = raw0.get_data()
long = mne.io.RawArray(np.concatenate([d, d[:, ::-1], d], 1), raw0.info, first_samp=raw0.first_samp, verbose=False)
LONG = os.path.join(TMP, "long_raw.fif"); long.save(LONG, overwrite=True, verbose=False)
raw = long.copy().pick("eeg")

def run(kind, x, ids, mask=None):
    x = np.ascontiguousarray(x, np.float32); x.tofile(f"{TMP}/x.f32")
    a = [CLI, "eegfm", kind, f"{wdir(kind)}/model.safetensors", f"{TMP}/x.f32", str(x.shape[0]), str(x.shape[1]), ",".join(map(str, ids)), f"{TMP}/o"]
    if mask is not None:
        np.asarray(mask, np.float32).tofile(f"{TMP}/m.f32"); a.append(f"{TMP}/m.f32")
    subprocess.run(a, check=True)
    r = lambda s: np.fromfile(f"{TMP}/o_{s}.f32", np.float32)
    return r("tok"), r("pool"), (r("rec") if mask is not None else None)

def seg(sf, n, nch, scale):
    return (raw.copy().resample(sf, verbose=False).get_data()[:nch, 1000:1000 + n] * scale).astype(np.float32)

out = {"encoders": {}}
# LaBraM
names = ["FP1", "FP2", "F7", "F3", "FZ", "F4", "F8", "T7", "C3", "CZ", "C4", "T8", "P7", "P3", "PZ", "P4", "P8", "O1", "O2"]
m = Labram.from_pretrained(wdir("labram"), n_times=800, n_chans=19, n_outputs=2).eval()
x = seg(200, 800, 19, 1e4); ids = [LABRAM_CHANNEL_ORDER.index(n) for n in names]
with torch.no_grad():
    f = m(torch.from_numpy(x)[None], return_features=True, ch_names=names)
    pooled = m.forward_features(torch.from_numpy(x)[None], input_chans=torch.tensor([0] + [i + 1 for i in ids]))
t, p, _ = run("labram", x, ids)
out["encoders"]["labram"] = dict(tokens=rel(t, f["features"][0].numpy().ravel()), pooled=rel(p, pooled[0].numpy()))
# CBraMod
m = CBraMod.from_pretrained(wdir("cbramod"), n_chans=19, n_times=2000, n_outputs=2).eval()
x = seg(200, 2000, 19, 1e4)
with torch.no_grad():
    f = m(torch.from_numpy(x)[None], return_features=True)["features"][0]
    mask = (torch.rand(19, 10) < 0.5).long()
    fe = m.encoder(m.patch_embedding(torch.from_numpy(x).reshape(1, 19, 10, 200), mask[None]))
    rec = m.proj_out(fe)[0]
t, p, r = run("cbramod", x, list(range(19)), mask.numpy().ravel())
out["encoders"]["cbramod"] = dict(tokens=rel(t, f.numpy().ravel()), pooled=rel(p, f.reshape(-1, 200).mean(0).numpy()), masked_reconstruction=rel(r, rec.numpy().ravel()))
# EEGPT
en = list(CHANNEL_DICT)[:58]
m = EEGPT.from_pretrained(wdir("eegpt"), chs_info=[{"ch_name": n, "kind": 2} for n in en], n_chans=58, n_times=1024, chan_proj_type="none").eval()
x = seg(256, 1024, 58, 1e3)
with torch.no_grad():
    z = m.target_encoder(torch.from_numpy(x)[None], m.chans_id)[0]
t, p, _ = run("eegpt", x, [CHANNEL_DICT[n] for n in en])
out["encoders"]["eegpt"] = dict(summary_tokens=rel(t, z.permute(1, 0, 2).numpy().ravel()), pooled=rel(p, z.reshape(-1, 512).mean(0).numpy()))
# BIOT
m = BIOT.from_pretrained(wdir("biot"), n_chans=18, n_times=2000).eval()
x = seg(200, 2000, 18, 1.0); x = (x / (np.quantile(np.abs(x), 0.95, axis=-1, keepdims=True) + 1e-8)).astype(np.float32)
with torch.no_grad():
    f = m(torch.from_numpy(x)[None], return_features=True)
t, p, _ = run("biot", x, list(range(18)))
out["encoders"]["biot"] = dict(tokens=rel(t, f["tokens"][0].numpy().ravel()), pooled=rel(p, f["features"][0].numpy()))

# Preprocessing and channel mapping
out["preprocessing"] = {}
band = {"labram": (0.1, 75.0, 200), "cbramod": (0.3, 75.0, 200), "eegpt": (None, None, 256), "biot": (0.1, 75.0, 200)}
for k in REPOS:
    subprocess.run([CLI, "eegfmpre", LONG, k, f"{wdir(k)}/model.safetensors", f"{TMP}/p"], check=True)
    mp = json.load(open(f"{TMP}/p_map.json")); rows = mp["map"]["rows"]
    xr = np.fromfile(f"{TMP}/p_x.f32", np.float32).reshape(len(rows), mp["nt"])
    r = long.copy().pick("eeg")
    dat = r.get_data()
    if k == "eegpt":  # average reference over the good EEG channels
        dat = dat - dat[[i for i, n in enumerate(r.ch_names) if n not in r.info["bads"]]].mean(0)
    if k == "biot":
        pairs = [x["recording"].split(" − ") for x in rows]
        dat = np.stack([dat[r.ch_names.index(a)] - dat[r.ch_names.index(b)] for a, b in pairs])
    else:
        dat = dat[[r.ch_names.index(x["recording"]) for x in rows]]
    ra = mne.io.RawArray(dat, mne.create_info(len(rows), r.info["sfreq"], "eeg"), verbose=False)
    ra.notch_filter([50, 60], verbose=False); ra.resample(band[k][2], verbose=False)
    if band[k][0] is not None:
        ra.filter(band[k][0], band[k][1], verbose=False)
    out["preprocessing"][k] = dict(rows=len(rows), by_position=sum(x["how"].startswith("position") for x in rows), unmapped=len(mp["map"]["unmapped"]),
                                   rel_err=rel(xr, ra.get_data()), mapping={x["model"]: x["recording"] for x in rows})

# Detection on injected artifacts
art = long.copy(); sf = art.info["sfreq"]; dd = art._data; eeg = mne.pick_types(art.info, meg=False, eeg=True)
rng = np.random.default_rng(1); nm = [art.ch_names[i] for i in eeg]; sd = np.std(dd[eeg], axis=1, keepdims=True)
dd[eeg[nm.index("EEG 025")]] = rng.standard_normal(dd.shape[1]) * sd[nm.index("EEG 025")] * 3
dd[eeg[nm.index("EEG 040")]] = np.cumsum(rng.standard_normal(dd.shape[1])) * sd[nm.index("EEG 040")] * 0.05
a, b = int(40 * sf), int(42 * sf); sel = eeg[::3]; dd[sel, a:b] += rng.standard_normal((len(sel), b - a)) * np.std(dd[sel], axis=1, keepdims=True) * 6
a, b = int(20 * sf), int(21 * sf); tt = np.arange(b - a) / sf; sel = eeg[10:20]; dd[sel, a:b] += np.exp(-tt / 0.2)[None] * np.std(dd[sel], axis=1, keepdims=True) * 15
ART = os.path.join(TMP, "art_raw.fif"); art.save(ART, overwrite=True, verbose=False)
out["detection"] = {}
for name, f, keep in [("clean, sample bads kept (EEG 053 bad)", LONG, "1"), ("injected artifacts, bads cleared", ART, "0")]:
    subprocess.run([CLI, "eegfmrun", f, "cbramod", f"{wdir('cbramod')}/model.safetensors", keep, f"{TMP}/r.json"], check=True, capture_output=True)
    o = json.load(open(f"{TMP}/r.json"))
    low = sorted(o["channels"], key=lambda c: c["score"] if c["score"] is not None else -9)[:5]
    out["detection"][name] = dict(flagged=o["flagged"], segments=o["segments"], lowest=[(c["name"], round(c["score"], 3), round(c["z"] or 0, 2)) for c in low])
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "val_eegfm.json"), "w"), indent=1)
