# SynthMorph in Rust (fxcore dbs/synthmorph.rs) vs onnxruntime, and its normalisation accuracy.
#   python val_synthmorph.py FXCLI MODEL.onnx [N]
# 1) network forward pass on a smooth random (2, N, N, N) input: Rust vs onnxruntime (CPU EP).
# 2) the aseg benchmark of val_dbs.py is run separately with `fxcli dbsnorm BRAIN TEMPLATE synthmorph 48 box.json`
#    (FX_SYNTHMORPH=MODEL); numbers in REPORT.md.
import sys, json, subprocess, tempfile, time, os, numpy as np, onnxruntime as ort
from scipy.ndimage import gaussian_filter
fx, model = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 32
rng = np.random.default_rng(0)
x = np.stack([gaussian_filter(rng.random((N, N, N)), 3) for _ in range(2)]).astype(np.float32)
x = (x - x.min()) / (x.max() - x.min())
d = tempfile.mkdtemp()
x.tofile(f'{d}/in.f32')
t = time.time(); ref = ort.InferenceSession(model, providers=['CPUExecutionProvider']).run(None, {'images': x[None]})[0][0]; t_ort = time.time() - t
t = time.time(); subprocess.run([fx, 'synthmorph', model, f'{d}/in.f32', str(N), f'{d}/out.f32'], check=True); t_fx = time.time() - t
y = np.fromfile(f'{d}/out.f32', np.float32).reshape(ref.shape)
res = {'N': N, 'max_abs_ref': float(np.abs(ref).max()), 'max_abs_diff': float(np.abs(ref - y).max()),
       'rel_rms': float(np.sqrt(((ref - y) ** 2).mean() / (ref ** 2).mean())), 'secs_ort': round(t_ort, 2), 'secs_fxcli': round(t_fx, 2)}
print(json.dumps(res, indent=1))
json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'val_synthmorph.json'), 'w'), indent=1)
