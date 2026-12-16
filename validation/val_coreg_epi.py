"""EPI -> T1 registration accuracy: a synthetic 'EPI' (MNE sample T1 resampled to
a 4 mm grid with inverted, non-linear contrast, smoothing and noise) displaced by a
known rigid transform is registered back to the T1 by normalised mutual information.
Error = displacement of brain voxels between the true and estimated transforms.
Usage: python val_coreg_epi.py <fxcli> <workdir> [out.json]"""
import json, subprocess, sys
import numpy as np, nibabel as nib
from scipy import ndimage
fx, wd = sys.argv[1], sys.argv[2]
rng = np.random.default_rng(5)
img = nib.load('/tmp/data/mtd/subjects/sample/mri/T1.mgz')
t1 = img.get_fdata(); taff = img.affine
def rot(a, b, c):
    ca, sa, cb, sb, cc, sc = np.cos(a), np.sin(a), np.cos(b), np.sin(b), np.cos(c), np.sin(c)
    return np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]]) @ np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]]) @ np.array([[cc, -sc, 0], [sc, cc, 0], [0, 0, 1]])
res = {'cases': []}
for case in range(4):
    q = np.r_[rng.uniform(-8, 8, 3), np.deg2rad(rng.uniform(-6, 6, 3))]
    # EPI grid: 4 mm, axial, covering the head
    edims = (52, 60, 40)
    eaff = np.array([[-4, 0, 0, 102], [0, 4, 0, -118], [0, 0, 4, -70], [0, 0, 0, 1.]])
    c = np.array([0., -10., 10.])
    R = rot(*q[3:]); M = np.eye(4); M[:3, :3] = R; M[:3, 3] = c + q[:3] - R @ c  # EPI scanner -> T1 scanner (truth)
    g = np.stack(np.meshgrid(*[np.arange(s) for s in edims], indexing='ij'), -1).reshape(-1, 3)
    p = np.c_[g, np.ones(len(g))] @ eaff.T @ M.T
    v = p @ np.linalg.inv(taff).T
    epi = ndimage.map_coordinates(ndimage.gaussian_filter(t1, 1.0), v[:, :3].T, order=1, mode='constant').reshape(edims)
    epi = np.where(epi > 20, 300 - epi * 0.9 + 40 * np.sqrt(np.maximum(epi, 0)), 0) * (epi > 20)  # inverted, non-linear contrast
    epi = ndimage.gaussian_filter(epi, 0.7) + rng.normal(0, 5, edims)
    epi = np.maximum(epi, 0)
    json.dump(dict(edims=edims, eaff=eaff.tolist(), tdims=t1.shape, taff=taff.tolist()), open(f'{wd}/co.json', 'w'), default=int)
    epi.ravel(order='F').astype('<f8').tofile(f'{wd}/epi.bin'); t1.ravel(order='F').astype('<f8').tofile(f'{wd}/t1.bin')
    subprocess.run([fx, 'coregval', wd], check=True)
    Me = np.array(json.load(open(f'{wd}/out_co.json')))
    brain = np.c_[g, np.ones(len(g))][epi.ravel() > 0.2 * epi.max()] @ eaff.T
    err = np.linalg.norm(brain @ M.T - brain @ Me.T, axis=1)[:, ]
    res['cases'].append(dict(true_translation_mm=np.round(q[:3], 2).tolist(), true_rotation_deg=np.round(np.rad2deg(q[3:]), 2).tolist(), mean_error_mm=float(err.mean()), max_error_mm=float(err.max())))
res['mean_error_mm'] = float(np.mean([c['mean_error_mm'] for c in res['cases']]))
print(json.dumps(res, indent=1))
json.dump(res, open(sys.argv[3] if len(sys.argv) > 3 else 'val_coreg_epi.json', 'w'), indent=1)
