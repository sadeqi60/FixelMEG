"""Validate fxcore::fm::brainomni against the official BrainOmni code.

* Preprocessing (MNE notch 50/60 Hz, resample to 256 Hz, 0.1-96 Hz FIR) and
  sensor features (position + orientation, normalised per modality):
  `fxcli bopre` vs MNE + BrainOmni's factory/utils.py.
* BrainTokenizer (SEANet encoder + LSTM, backward-solution attention onto 16
  sources, residual VQ, forward solution, SEANet decoder): sensor embeddings,
  codebook indices, quantised tokens, reconstruction, and reconstruction with
  a quarter of the channels hidden from the encoder.
* BrainOmni tiny and base `encode`: 11 spatial-temporal transformer blocks,
  fed the same source tokens.
* Detection on the MNE sample data: leave-out reconstruction scores
  (`fxcli borec`) on the recording with its bad-channel list cleared, and on
  a copy with an injected movement-like and a muscle-like artifact.

Two quirks of the reference are handled explicitly:
  - its SelfAttention passes dropout_p=0.1 to scaled_dot_product_attention
    even in eval mode, so `encode` is random; the deterministic model (the
    expectation of that dropout) is compared, with dropout set to 0;
  - the released checkpoints store the RoPE table `rotate` as real values
    (the imaginary part was lost in a bf16 cast); the reference loads it into
    its complex buffer with a zero imaginary part, and so does the Rust port.

Needs: git clone https://github.com/OpenTSLab/BrainOmni (MIT); pip install
torch mne einops einx huggingface_hub. deepspeed is stubbed (only used for
distributed training) and torch.jit.script is made a no-op on new PyTorch.

usage: python val_brainomni.py path/to/fxcli path/to/BrainOmni-repo path/to/sample_audvis_trunc_raw.fif
"""
import json, os, subprocess, sys, tempfile, types
import numpy as np
import mne, torch

CLI = sys.argv[1] if len(sys.argv) > 1 else "target/release/fxcli"
REPO = sys.argv[2] if len(sys.argv) > 2 else "/tmp/bo"
SRC = sys.argv[3] if len(sys.argv) > 3 else "/tmp/data/mtd/MEG/sample/sample_audvis_trunc_raw.fif"
sys.path.insert(0, REPO)
_ds = types.ModuleType("deepspeed"); _dc = types.ModuleType("deepspeed.comm")
_dc.is_initialized = lambda: False; _dc.ReduceOp = types.SimpleNamespace(SUM=None)
_ds.comm = _dc; sys.modules["deepspeed"] = _ds; sys.modules["deepspeed.comm"] = _dc
if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda f: f
from braintokenizer.model import BrainTokenizer  # noqa: E402
from brainomni.model import BrainOmni  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402

torch.set_num_threads(4)
tmp = tempfile.mkdtemp()
rep = {}
REPO_ID = "OpenTSLab/BrainOmni"
dl = lambda f: hf_hub_download(REPO_ID, f)

# 60 s recording: the 20 s sample tiled with a mirrored copy in the middle
raw0 = mne.io.read_raw_fif(SRC, preload=True, verbose=False)
d = raw0.get_data()
raw = mne.io.RawArray(np.concatenate([d, d[:, ::-1], d], axis=1), raw0.info, first_samp=raw0.first_samp, verbose=False)
fif = os.path.join(tmp, "long_raw.fif"); raw.save(fif, overwrite=True, verbose=False)
# artifacts: 2 s slow 1.5 Hz drift on all MEG channels at 30 s (movement-like),
# 1 s of broadband noise on 40 MEG channels at 12 s (muscle-like)
art = raw.copy(); sf = art.info["sfreq"]; x = art._data; meg = mne.pick_types(art.info, meg=True)
a, b = int(30 * sf), int(32 * sf); t = np.arange(b - a) / sf
x[meg, a:b] += np.sin(2 * np.pi * 1.5 * t) * np.std(x[meg], axis=1, keepdims=True) * 8
rng = np.random.default_rng(0); a, b = int(12 * sf), int(13 * sf)
x[meg[200:240], a:b] += rng.standard_normal((40, b - a)) * np.std(x[meg[200:240]], axis=1, keepdims=True) * 5
fart = os.path.join(tmp, "art_raw.fif"); art.save(fart, overwrite=True, verbose=False)

# ---- reference preprocessing (factory/utils.py, pretraining order)
r = raw.copy().pick(mne.pick_types(raw.info, meg=True, eeg=True, ref_meg=False, exclude=[]))
pos, st = [], []
for c in r.info["chs"]:
    if int(c["kind"]) == 2:
        pos.append(np.hstack([c["loc"][:3], [0, 0, 0]])); st.append(0)
    else:
        ct = str(c["coil_type"]); di = 1 if "PLANAR" in ct else 3
        pos.append(np.hstack([c["loc"][:3], c["loc"][3 * di:3 * di + 3]])); st.append(1 if "MAG" in ct else 2)
pos = np.stack(pos).astype(np.float32); st = np.array(st).astype(np.int32)
for m in [st == 0, st > 0]:
    if m.any():
        pos[m, :3] -= pos[m, :3].mean(0, keepdims=True)
        pos[m, :3] /= np.sqrt(3 * np.mean(np.sum(pos[m, :3] ** 2, 1)))
r.notch_filter(freqs=[50, 60], verbose=False); r.resample(256, verbose=False); r.filter(0.1, 96, verbose=False)
data = r.get_data()
out = json.loads(subprocess.run([CLI, "bopre", fif, os.path.join(tmp, "p")], check=True, capture_output=True, text=True).stdout)
xr = np.fromfile(os.path.join(tmp, "p_x.f32"), "<f4").reshape(out["n_ch"], out["n_times"])
rep["preprocess_rel_max"] = float((np.abs(xr - data) / np.abs(data).max(1, keepdims=True)).max())
rep["positions_max_abs"] = float(np.abs(np.fromfile(os.path.join(tmp, "p_pos.f32"), "<f4").reshape(-1, 6) - pos).max())
rep["types_equal"] = bool((np.fromfile(os.path.join(tmp, "p_types.f32"), "<f4") == st).all())


def norm(dd):
    dd = dd.copy()
    for ty, eps in [(0, 1e-5), (1, 1e-13), (2, 1e-13)]:
        m = st == ty
        if m.any():
            y = dd[m] - dd[m].mean(0, keepdims=True); dd[m] = y / (np.std(y) + eps)
    return dd.astype(np.float32)


seg = norm(data[:, 256 * 20:256 * 30])
nc = len(st)
for k, v in dict(seg=seg, pos=pos, st=st.astype(np.float32)).items():
    v.astype("<f4").tofile(os.path.join(tmp, k + ".f32"))
X = torch.from_numpy(seg)[None]; Pp = torch.from_numpy(pos)[None]; St = torch.from_numpy(st).long()[None]


def run_bo(kind, ckpt, cfg, prefix, extra=()):
    subprocess.run([CLI, "bo", kind, ckpt, cfg, os.path.join(tmp, "seg.f32"), os.path.join(tmp, "pos.f32"), os.path.join(tmp, "st.f32"), str(nc), str(seg.shape[1]), os.path.join(tmp, prefix), *extra], check=True)
    return lambda n: np.fromfile(os.path.join(tmp, f"{prefix}_{n}.f32"), "<f4")


# ---- tokenizer
tcfg, tpt = dl("braintokenizer/model_cfg.json"), dl("braintokenizer/BrainTokenizer.pt")
tk = BrainTokenizer(**json.load(open(tcfg))); tk.load_state_dict(torch.load(tpt, weights_only=True), strict=False); tk.eval()
keep = np.setdiff1d(np.arange(nc), np.sort(np.random.default_rng(0).choice(nc, nc // 4, replace=False)))
keep.astype("<f4").tofile(os.path.join(tmp, "keep.f32"))
with torch.no_grad():
    semb = tk.sensor_embed(Pp, St)
    vis = tk.visualize(X, Pp, St); feat, idx = tk.tokenize(X, Pp, St, 0.0)
    f = tk.encoder(tk.unfold(X)[:, keep], semb[:, keep]); fq, _, _ = tk.quantizer(f); recm = tk.decoder(fq, semb)
g = run_bo("tok", tpt, tcfg, "t")
gm = run_bo("tok", tpt, tcfg, "tm", [os.path.join(tmp, "keep.f32")])
rel = lambda a, b: float(np.abs(a.reshape(b.shape) - b).max() / np.abs(b).max())
rep["tokenizer_sensor_embedding_rel"] = rel(g("semb"), semb[0].numpy())
rep["tokenizer_codes_agree"] = float((g("idx").reshape(idx[0].shape) == idx[0].numpy()).mean())
rep["tokenizer_tokens_rel"] = rel(g("feat"), feat[0].numpy())
rep["tokenizer_reconstruction_rel"] = rel(g("rec"), vis["x_rec"][0].numpy())
rep["tokenizer_masked_reconstruction_rel"] = rel(gm("rec"), recm[0].numpy())

# ---- BrainOmni encode (transformer fed the Rust source tokens, which equal the reference's up to bf16 codebook ties)
for size in ["tiny", "base"]:
    cfg, pt = dl(f"{size}/model_cfg.json"), dl(f"{size}/BrainOmni.pt")
    om = BrainOmni(**json.load(open(cfg))); om.load_state_dict(torch.load(pt, weights_only=True), strict=False); om.eval(); om.float()
    for mod in om.modules():
        if hasattr(mod, "dropout") and isinstance(mod.dropout, float):
            mod.dropout = 0.0
    env = dict(os.environ, FX_BO_DEBUG=os.path.join(tmp, f"dbg_{size}"))
    subprocess.run([CLI, "bo", "omni", pt, cfg, os.path.join(tmp, "seg.f32"), os.path.join(tmp, "pos.f32"), os.path.join(tmp, "st.f32"), str(nc), str(seg.shape[1]), os.path.join(tmp, f"o_{size}")], check=True, env=env)
    with torch.no_grad():
        full = om.encode(X, Pp, St)[0].numpy()
        h = torch.from_numpy(np.fromfile(os.path.join(tmp, f"dbg_{size}_h0.f32"), "<f4")).reshape(1, 16, -1, om.lm_dim)
        for blk in om.blocks[:-1]:
            h = blk(h)
        ref = torch.nn.functional.normalize(h, p=2.0, dim=-1, eps=1e-6)[0].numpy()
        f0, _ = om.tokenizer.tokenize(X, Pp, St, om.overlap_ratio)
    rust = np.fromfile(os.path.join(tmp, f"o_{size}_enc.f32"), "<f4").reshape(ref.shape)
    rep[f"omni_{size}_blocks_max_abs"] = float(np.abs(rust - ref).max())
    rep[f"omni_{size}_end_to_end_max_abs"] = float(np.abs(rust - full).max())
    rep[f"omni_{size}_end_to_end_median_abs"] = float(np.median(np.abs(rust - full).max(-1)))
    print(size, {k: v for k, v in rep.items() if size in k})

# ---- detection
for name, path in [("clean", fif), ("artifacts", fart)]:
    oj = os.path.join(tmp, f"rec_{name}.json")
    subprocess.run([CLI, "borec", path, tpt, tcfg, "0", oj], check=True)
    o = json.load(open(oj))
    ch = sorted(o["channels"], key=lambda c: c["z"] if c["z"] is not None else 0)
    rep[f"detect_{name}_flagged_channels"] = o["flagged"]
    rep[f"detect_{name}_lowest_meg"] = [c["name"] for c in ch if c["type"] != "eeg"][:3]
    rep[f"detect_{name}_segments"] = o["segments"]
print(json.dumps(rep, indent=1))
json.dump(rep, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "val_brainomni.json"), "w"), indent=1)
