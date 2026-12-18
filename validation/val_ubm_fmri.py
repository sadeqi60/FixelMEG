"""Validate fxcore's UBM fMRI encoder (fm/fslr.rs, fm/ubm.rs encode_fmri,
session_fmrifm.rs) against Meta's reference code (universal-brain /
neuraltrain / neuralset).

* Grayordinate layout: `fxcli fslr` (built from the HCP template, hcp-utils'
  HCP-MMP1.0 labels and TemplateFlow's fs_LR 32k surfaces) vs neuraltrain's
  FsLRPatches patch table and centroids (407 x 839, must be identical).
* Preprocessing of a CIFTI dense series (detrend + z-score per grayordinate,
  1 Hz resampling, 5 s BOLD delay): the series `fxcli fmrifm` feeds the encoder
  vs universal_brain.load_processor(device="fmri") windows.
* Encoder tokens: `fxcli ubmfmri` on the reference processor output vs the
  PyTorch encoder (universal_brain.load_encoder(device="fmri")), with one
  subcortical structure left empty (the reference marks its patches missing).
* End to end: pooled window embeddings of `fxcli fmrifm` vs the reference.

The test series is synthetic (TR 0.8 s, so the 1 Hz resampling is exercised).
Needs: pip install universal-brain nibabel (and torch); the tiny checkpoint is
downloaded from huggingface.co/facebook/universal-brain-tiny (CC BY-NC 4.0).

usage: python val_ubm_fmri.py path/to/fxcli
"""
import json, os, subprocess, sys, tempfile
import numpy as np
import nibabel as nib
import torch
import universal_brain as ub
from huggingface_hub import hf_hub_download
from neuraltrain.models.sit import fslr_file
from neuraltrain.pretrain.device_patching import _CIFTI_91K_GLASSER, _CIFTI_91K_TEMPLATE, _pinned_file

CLI = sys.argv[1] if len(sys.argv) > 1 else "target/release/fxcli"
tmp = tempfile.mkdtemp()
torch.set_num_threads(4)
rep = {}

st = hf_hub_download("facebook/universal-brain-tiny", "model.safetensors")
cfg = hf_hub_download("facebook/universal-brain-tiny", "config.json")
layout = [str(_pinned_file(*_CIFTI_91K_TEMPLATE)), str(_pinned_file(*_CIFTI_91K_GLASSER))]
layout += [str(fslr_file(f"tpl-fsLR_hemi-{h}_den-32k_desc-nomedialwall_dparc.label.gii")) for h in "LR"]
layout += [str(fslr_file(f"tpl-fsLR_den-32k_hemi-{h}_midthickness.surf.gii")) for h in "LR"]
enc = ub.load_encoder("tiny", device="fmri", progress=False).eval()
proc = ub.load_processor("tiny", device="fmri")

# ---------------------------------------------------------------- layout
subprocess.run([CLI, "fslr", *layout, os.path.join(tmp, "l_")], check=True, capture_output=True)
idx = np.fromfile(os.path.join(tmp, "l_idx.u32"), np.uint32).reshape(-1, 839)
cent = np.fromfile(os.path.join(tmp, "l_cent.f32"), np.float32).reshape(-1, 3)
space = enc.model.config.tokenizers["fmri"].patchifiers["space"]
ridx = space.patch_indices(91282).numpy()
rcent = space.patch_centroids().numpy()
rep["layout"] = {"patches": int(idx.shape[0]), "width": int(idx.shape[1]), "index_mismatches": int((idx != ridx).sum()),
                 "centroid_max_abs_m": float(np.abs(cent - rcent).max())}
print("layout", rep["layout"])

# --------------------------------------------------------- synthetic series
tpl = nib.load(layout[0])
bm = tpl.header.get_axis(1)
TR, NT = 0.8, 120
rng = np.random.default_rng(0)
data = np.cumsum(rng.standard_normal((NT, len(bm))), 0) * 0.3 + rng.standard_normal((NT, len(bm)))
data = (data * 40 + 1000 + 0.05 * np.arange(NT)[:, None]).astype(np.float32)
empty = None
for name, rows, _ in bm.iter_structures():
    if name.endswith("AMYGDALA_LEFT"):
        data[:, rows] = 0.0  # no signal: its patch is missing for the model
        empty = name
ser = nib.cifti2.SeriesAxis(start=0, step=TR, size=NT)
cif = os.path.join(tmp, "test.dtseries.nii")
nib.Cifti2Image(data, header=(ser, bm)).to_filename(cif)

# ----------------------------------------------------- preprocessing + tokens
starts = [0.0, 16.0, 32.0, 48.0, 64.0]
inp = proc(cif, starts=starts, duration=16.0)
x = inp["x"].numpy()
with torch.no_grad():
    rtok = enc(**inp).numpy()
out = os.path.join(tmp, "f_")
r = subprocess.run([CLI, "fmrifm", st, cfg, *layout, cif, "-", out], capture_output=True, text=True)
if r.returncode:
    print(r.stderr)
    sys.exit(1)
meta = json.load(open(out + "y.json"))
y = np.fromfile(out + "y.f32", np.float32).reshape(91282, meta["n_s"])
pre_err = max(float(np.abs(y[:, int(s) + 5:int(s) + 21] - x[k]).max()) for k, s in enumerate(starts))
rep["preprocessing"] = {"tr_s": TR, "samples_1hz": meta["n_s"], "max_abs_diff": pre_err, "max_abs": float(np.abs(x).max())}
print("preprocessing", rep["preprocessing"])

x.astype("<f4").tofile(os.path.join(tmp, "x.f32"))
subprocess.run([CLI, "ubmfmri", st, cfg, *layout, os.path.join(tmp, "x.f32"), str(len(starts)), "16", os.path.join(tmp, "tok.f32")], check=True, capture_output=True)
tok = np.fromfile(os.path.join(tmp, "tok.f32"), np.float32).reshape(len(starts), 407, 8, 192)
rt = rtok.reshape(len(starts), 407, 8, 192)
present = np.array([(x[:, idx[p][idx[p] < 91282]] != 0).any() for p in range(407)])
valid = np.arange(407) < 360
valid |= present
rep["tokens"] = {"valid_patches": int(valid.sum()), "empty_structure": empty,
                 "max_abs_diff": float(np.abs(tok[:, valid] - rt[:, valid]).max()),
                 "rel": float(np.abs(tok[:, valid] - rt[:, valid]).max() / np.abs(rt[:, valid]).max())}
print("tokens", rep["tokens"])

# ---------------------------------------------------------------- end to end
pooled = np.fromfile(out + "pooled.f32", np.float32).reshape(-1, 192)
ref_pooled = rt[:, valid].mean(axis=(1, 2))
e2e = [float(np.abs(pooled[int(s) // 16] - ref_pooled[k]).max() / np.abs(ref_pooled[k]).max()) for k, s in enumerate(starts)]
rep["pooled_end_to_end_rel"] = max(e2e)
print("pooled end to end", max(e2e))

ok = rep["layout"]["index_mismatches"] == 0 and rep["layout"]["centroid_max_abs_m"] < 1e-7 and pre_err < 1e-5 and rep["tokens"]["rel"] < 1e-4 and max(e2e) < 1e-4
rep["pass"] = bool(ok)
json.dump(rep, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "val_ubm_fmri.json"), "w"), indent=1)
print("PASS" if ok else "FAIL")
