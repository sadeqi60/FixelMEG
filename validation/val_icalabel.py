"""Validate fxcore::icalabel (ICLabel and MEGnet ICA component labels) against mne-icalabel.

* EEG / ICLabel: the MNE sample EEG (60 channels, average reference, 1-100 Hz,
  80 s = the 20 s sample mirror-tiled four times), MNE extended-infomax ICA
  with 15 components. The same data, electrode positions and ICA weights go
  through the Rust features (`fxcli icalabelval`): scalp map (EEGLAB
  topoplotFast with v4 biharmonic gridding), median PSD and Welch
  autocorrelation (scipy resample_poly), then the network.
* MEG / MEGnet: the same recording's MEG channels at 250 Hz, MNE infomax ICA
  with 20 components. Compared: the 2D sensor layout, the Clough-Tocher
  field, the 120x120 RGB topomap (mne-icalabel renders it with matplotlib; the
  Rust renderer reproduces that geometry and the bwr colour map), and the
  chunk-voted probabilities, both from the Rust image and from the reference
  image (network and voting alone).
* Networks: ICLabelNet.onnx and megnet.onnx from mne-icalabel, run by
  fxcore::fm::onnx and compared with onnxruntime.
* End to end (`fxcli icalabele2e`): the session's own FastICA and labels on
  both modalities, reported next to the channel-based EOG/ECG correlations
  (different ICA, so no numeric reference).

Needs: pip install mne mne-icalabel onnxruntime onnx matplotlib scipy
usage: python val_icalabel.py path/to/fxcli path/to/sample_audvis_trunc_raw.fif
"""
import json, os, subprocess, sys, tempfile
import numpy as np
import mne, onnx, onnxruntime as ort
from importlib.resources import files
from scipy import interpolate
from scipy.spatial import ConvexHull
from mne.viz.topomap import _setup_interp
from mne_icalabel.iclabel.features import get_iclabel_features, _retrieve_eeglab_icawinv
from mne_icalabel.iclabel.network import run_iclabel
from mne_icalabel.megnet.features import get_megnet_features, _make_head_outlines
from mne_icalabel.megnet.label_components import megnet_label_components
from mne_icalabel.utils.transform import cart2sph, pol2cart

CLI = sys.argv[1] if len(sys.argv) > 1 else "target/release/fxcli"
SRC = sys.argv[2] if len(sys.argv) > 2 else "/tmp/data/mtd/MEG/sample/sample_audvis_trunc_raw.fif"
D = tempfile.mkdtemp()
ICL = str(files("mne_icalabel.iclabel.network") / "assets" / "ICLabelNet.onnx")
MEG = str(files("mne_icalabel.megnet") / "assets" / "megnet.onnx")
res = {}

def w(name, a, dt=np.float64):
    np.ascontiguousarray(a, dt).tofile(os.path.join(D, name))
def r(name, dt=np.float32):
    return np.fromfile(os.path.join(D, name), dt)

raw0 = mne.io.read_raw_fif(SRC, preload=True, verbose=False)
d = raw0.get_data()
long = mne.io.RawArray(np.concatenate([d, d[:, ::-1], d, d[:, ::-1]], 1), raw0.info, verbose=False)
LONG = os.path.join(D, "long_raw.fif"); long.save(LONG, overwrite=True, verbose=False)
meta = {}

# ---------------------------------------------------------------- reference: EEG / ICLabel
eeg = long.copy().pick("eeg", exclude="bads").set_eeg_reference("average", verbose=False)
eeg.filter(1., 100., verbose=False)
ica = mne.preprocessing.ICA(n_components=15, method="infomax", fit_params=dict(extended=True), random_state=0, max_iter=500)
ica.fit(eeg, verbose=False)
_, weights = _retrieve_eeglab_icawinv(ica)
topo, psd, ac = get_iclabel_features(eeg, ica)
probs = run_iclabel(topo, psd, ac, backend="onnx")
X = eeg.get_data(picks=ica.ch_names)
pos = np.array([eeg.info["chs"][eeg.ch_names.index(n)]["loc"][:3] for n in ica.ch_names])
w("eeg_data.f64", X); w("eeg_pos.f64", pos); w("eeg_weights.f64", weights)
meta["eeg"] = dict(n_ch=X.shape[0], n_times=X.shape[1], n_comp=ica.n_components_, sfreq=eeg.info["sfreq"])

# ---------------------------------------------------------------- reference: MEG / MEGnet
meg = long.copy().pick("meg", exclude="bads")
meg.filter(1., 100., verbose=False).resample(250, verbose=False)
icm = mne.preprocessing.ICA(n_components=20, method="infomax", random_state=0, max_iter=500)
icm.fit(meg, verbose=False)
ts, imgs = get_megnet_features(meg, icm)
pm = megnet_label_components(meg, icm)
mags = mne.pick_types(icm.info, meg="mag")
loc = np.array([icm.info["chs"][i]["loc"][:3] for i in mags])
comps = icm.get_components()[mags]
w("meg_loc.f64", loc); w("meg_comps.f64", comps); w("meg_ts.f64", ts); w("meg_img.u8", imgs, np.uint8)
meta["meg"] = dict(n_mag=len(mags), n_comp=icm.n_components_, n_times=ts.shape[1])
json.dump(meta, open(os.path.join(D, "meta.json"), "w"))

# MNE's layout and Clough-Tocher field for component 0
s = np.transpose(cart2sph(loc[:, 0], loc[:, 1], loc[:, 2])); TH, PHI = s[:, 1], s[:, 2]
newR = 1 - PHI / np.pi * 2; b = ConvexHull(np.transpose(pol2cart(TH, newR))).vertices
f = interpolate.interp1d(np.hstack([TH[b] - 2 * np.pi, TH[b], TH[b] + 2 * np.pi]), np.hstack([1 / newR[b]] * 3))
R = np.minimum(newR * f(TH), 1); pos2 = np.vstack(pol2cart(TH, R)).T
outl = _make_head_outlines(np.array([0, 0, 0, 1]), pos2, (0, 0))
_, Xi, Yi, gi = _setup_interp(pos2, 120, "cubic", "head", outl, "mean")
gi.set_values(comps[:, 0]); Z0 = gi.set_locations(Xi, Yi)()

# ---------------------------------------------------------------- Rust
out = subprocess.run([CLI, "icalabelval", D, ICL, MEG], capture_output=True, text=True)
print(out.stderr.strip())
n = meta["eeg"]["n_comp"]
for k, ref, sh in [("topo", topo[:, :, 0, :].transpose(2, 0, 1), (n, 32, 32)), ("psd", psd[0, :, 0, :].T, (n, 100)), ("ac", ac[0, :, 0, :].T, (n, 100))]:
    g = r(f"rs_eeg_{k}.f32").reshape(sh)
    res[f"iclabel_{k}_max_abs"] = float(np.abs(g - ref).max())
g = r("rs_eeg_probs.f32").reshape(n, 7)
res["iclabel_probs_max_abs"] = float(np.abs(g - probs).max())
res["iclabel_argmax_agree"] = int((g.argmax(1) == probs.argmax(1)).sum()); res["iclabel_n"] = n

nc = meta["meg"]["n_comp"]
res["megnet_layout_max_abs"] = float(np.abs(r("rs_meg_pos.f64", np.float64).reshape(-1, 2) - pos2).max())
fld = r("rs_meg_field0.f64", np.float64).reshape(120, 120); inside = np.hypot(Xi, Yi) < 1.01
res["megnet_field_max_rel"] = float(np.abs(fld - Z0)[inside].max() / np.abs(Z0[inside]).max())
gi_ = r("rs_meg_img.f32").reshape(nc, 120, 120, 3); dimg = np.abs(gi_ - imgs.astype(float)).mean(-1)
rad = np.hypot(np.arange(120)[:, None] - 59.5, np.arange(120)[None] - 59.5)
res["megnet_image_mean_abs"] = float(dimg.mean()); res["megnet_image_interior_mean_abs"] = float(dimg[:, rad < 52].mean())
res["megnet_image_p99_abs"] = float(np.percentile(dimg, 99))
p1 = r("rs_meg_probs.f32").reshape(nc, 4); p2 = r("rs_meg_probs_refimg.f32").reshape(nc, 4)
res["megnet_probs_ref_image_max_abs"] = float(np.abs(p2 - pm).max())
res["megnet_probs_max_abs"] = float(np.abs(p1 - pm).max()); res["megnet_n"] = nc

# ---------------------------------------------------------------- networks vs onnxruntime
T = np.concatenate([topo, -topo, np.flip(topo, 1), np.flip(-topo, 1)], 3).transpose(3, 2, 0, 1).astype(np.float32)
Pp = np.tile(psd, (1, 1, 1, 4)).transpose(3, 2, 0, 1).astype(np.float32); Ac = np.tile(ac, (1, 1, 1, 4)).transpose(3, 2, 0, 1).astype(np.float32)
def onnx_cmp(model, feeds, name, outname):
    m = onnx.load(model)
    if outname not in [o.name for o in m.graph.output]:
        m.graph.output.insert(0, onnx.helper.make_tensor_value_info(outname, onnx.TensorProto.FLOAT, None))
    ref = ort.InferenceSession(m.SerializeToString()).run([outname], feeds)[0]
    args = [CLI, "onnxrun", model, os.path.join(D, "o"), outname]
    for k, v in feeds.items():
        v.tofile(os.path.join(D, k + ".f32")); args.append(f"{k}={os.path.join(D, k + '.f32')}:" + ",".join(map(str, v.shape)))
    subprocess.run(args, capture_output=True, check=True)
    got = r("o_0.f32").reshape(ref.shape)
    res[name] = float(np.abs(got - ref).max() / np.abs(ref).max())
onnx_cmp(ICL, dict(topo=T, psds=Pp, autocorr=Ac), "onnx_iclabel_max_rel", "labels")
onnx_cmp(MEG, dict(spatial_input=imgs[:4].astype(np.float32), temporal_input=ts[:4, :15000, None].astype(np.float32)), "onnx_megnet_logits_max_rel",
         "StatefulPartitionedCall/model/merge_output/BiasAdd:0")

# ---------------------------------------------------------------- end to end in the session
e2e = subprocess.run([CLI, "icalabele2e", LONG, ICL, MEG], capture_output=True, text=True)
res["e2e"] = e2e.stderr.strip().splitlines()
print(e2e.stderr.strip())
print(json.dumps({k: v for k, v in res.items() if k != "e2e"}, indent=1))
json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "val_icalabel.json"), "w"), indent=1)
