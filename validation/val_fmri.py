"""Validate FixelFellow's fMRI numerics against nilearn: signal.clean (Butterworth
band/high/low-pass, confounds, z-scoring), high_variance_confounds, the SPM-HRF
first-level design matrix, OLS and AR(1) GLM t/z contrasts, Ledoit-Wolf
connectivity and Gaussian smoothing.  Usage: python val_fmri.py <fxcli> <workdir> [out.json]"""
import json, subprocess, sys
import numpy as np, pandas as pd, nibabel as nib
from nilearn import signal, image
from nilearn.glm.first_level import make_first_level_design_matrix, run_glm
from nilearn.glm.contrasts import compute_contrast
from nilearn.connectome import ConnectivityMeasure

fx, wd = sys.argv[1], sys.argv[2]
rng = np.random.default_rng(1)
T, N, M, tr = 200, 30, 6, 2.0
t = np.arange(T) * tr
sig = np.cumsum(rng.standard_normal((T, N)), 0) * .3 + np.sin(2 * np.pi * .05 * t)[:, None] * rng.standard_normal(N) + 100 + .02 * t[:, None]
conf = np.cumsum(rng.standard_normal((T, M)), 0)
hv = rng.standard_normal((T, 500)); hv[:, :20] *= 5; hv[:, 20:30] += np.linspace(0, 3, T)[:, None]
events = [[o, d, c] for o, d, c in zip(np.arange(10, 380, 18.0), np.tile([2., 4., 0.], 7)[:21], np.tile(['faces', 'houses', 'words'], 7)[:21])]
ev = pd.DataFrame(events, columns=['onset', 'duration', 'trial_type'])
X = make_first_level_design_matrix(t, ev, hrf_model='spm', drift_model='cosine', high_pass=.01)
GN = 400
beta = rng.standard_normal((X.shape[1], GN)) * .5
noise = np.zeros((T, GN)); e = rng.standard_normal((T, GN))
for k in range(T): noise[k] = (.4 * noise[k - 1] if k else 0) + e[k]
Y = X.values @ beta + noise
c = np.zeros(X.shape[1]); c[list(X.columns).index('faces')] = 1; c[list(X.columns).index('houses')] = -1
vol = rng.standard_normal((20, 22, 18))
meta = dict(t=T, n=N, m=M, tr=tr, hv_n=500, events=events, glm_n=GN, contrast=c.tolist(), vx=20, vy=22, vz=18)
json.dump(meta, open(f'{wd}/meta.json', 'w'))
for a, nm in [(sig, 'sig'), (conf, 'conf'), (hv, 'hv'), (Y, 'glm_y')]: a.astype('<f8').tofile(f'{wd}/{nm}.bin')
vol.ravel(order='F').astype('<f8').tofile(f'{wd}/vol.bin')
subprocess.run([fx, 'fmrival', wd], check=True)
rd = lambda nm, shape: np.fromfile(f'{wd}/out_{nm}.bin').reshape(shape)
out = json.load(open(f'{wd}/out.json'))
res = {}
rel = lambda a, b: float(np.abs(a - b).max() / np.abs(b).max())
for nm, hp, lp in [('band', .01, .1), ('hp', .01, None), ('lp', None, .08)]:
    ref = signal.clean(sig.copy(), detrend=True, standardize='zscore_sample', confounds=conf, high_pass=hp, low_pass=lp, t_r=tr)
    res[f'clean_{nm}_rel'] = rel(rd(f'clean_{nm}', (T, N)), ref)
ref = signal.high_variance_confounds(hv, n_confounds=5, percentile=2.0, detrend=True)
mine = rd('hv', (T, 5))
res['hv_conf_abs_corr_min'] = float(min(abs(np.corrcoef(mine[:, k], ref[:, k])[0, 1]) for k in range(5)))
res['design_names_equal'] = out['names'] == list(X.columns)
res['design_rel'] = rel(rd('design', X.shape), X.values)
labels, results = {}, {}
for nm in ['ols', 'ar1']:
    lab, rs = run_glm(Y, X.values, noise_model=nm)
    con = compute_contrast(lab, rs, c, stat_type='t')
    res[f'{nm}_effect_rel'] = rel(rd(f'{nm}_eff', (GN,)), con.effect_size())
    res[f'{nm}_t_rel'] = rel(rd(f'{nm}_t', (GN,)), con.stat())
    res[f'{nm}_z_abs'] = float(np.abs(rd(f'{nm}_z', (GN,)) - con.z_score()).max())
for kind, nm in [('correlation', 'corr'), ('partial correlation', 'pcorr')]:
    ref = ConnectivityMeasure(kind=kind).fit_transform([sig])[0]
    res[f'{nm}_abs'] = float(np.abs(rd(nm, (N, N)) - ref).max())
img = nib.Nifti1Image(vol.astype(np.float32), np.diag([3., 3., 4., 1.]))
ref = image.smooth_img(img, 6.0).get_fdata()
res['smooth_rel'] = rel(np.fromfile(f'{wd}/out_smooth.bin').reshape((20, 22, 18), order='F'), ref)
print(json.dumps(res, indent=1))
json.dump(res, open(sys.argv[3] if len(sys.argv) > 3 else 'val_fmri.json', 'w'), indent=1)
