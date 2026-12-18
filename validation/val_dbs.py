"""Validate the DBS engine (fxcore::dbs, ported from FixeLead) against ANTs (antspyx).

1. MNI normalisation on a real brain: the MNE `sample` subject (brain.mgz) is normalised to
   MNI152NLin2009cAsym; its FreeSurfer aseg is carried into MNI and compared with FreeSurfer's aseg of
   the template itself (TemplateFlow). Dice and centroid error over 16 subcortical structures
   (thalamus, caudate, putamen, pallidum, hippocampus, amygdala, accumbens, ventral DC incl. STN/SN).
2. Co-registration with known motion: post-op MRI and a pseudo-CT (HU from T1 tissue classes, bone =
   T1-dark voxels in the head) moved by a random rigid motion (+-12 deg, +-15 mm) on a 0.7x0.7x1.5 mm grid;
   error = distance at four STN/GPi-like points.

Usage: python val_dbs.py FXCLI SAMPLE_MRI_DIR TEMPLATEFLOW_DIR OUT.json
  SAMPLE_MRI_DIR: mne-testing-data subjects/sample/mri (brain.mgz, T1.mgz, aseg.mgz, seghead.mgz)
  TEMPLATEFLOW_DIR: tpl-MNI152NLin2009cAsym_res-01_desc-brain_T1w.nii.gz, ..._res-01_seg-aseg_dseg.nii.gz
"""
import json, subprocess, sys, tempfile, time
import numpy as np, nibabel as nib, pandas as pd, ants
from nibabel.processing import resample_from_to
from scipy.ndimage import map_coordinates

FX, D, TF, OUT = sys.argv[1:5]
W = tempfile.mkdtemp() + '/'
tpl = TF + '/tpl-MNI152NLin2009cAsym_res-01_desc-brain_T1w.nii.gz'


def to_nii(src, dst, ref=None, order=1):
    i = nib.load(src)
    i = nib.Nifti1Image(np.asarray(i.dataobj).astype(np.float32), i.affine)
    if ref is not None:
        i = resample_from_to(i, ref, order=order)
    nib.save(i, dst)
    return i


brain = to_nii(D + '/brain.mgz', W + 'brain.nii.gz')
to_nii(D + '/aseg.mgz', W + 'aseg.nii.gz')


def fx(*a):
    return json.loads(subprocess.run([FX, *a], capture_output=True, text=True, check=True).stdout)


def ants_pts(r, pts):
    o = ants.apply_transforms_to_points(3, pd.DataFrame({'x': -pts[:, 0], 'y': -pts[:, 1], 'z': pts[:, 2]}), r['fwdtransforms'])
    return np.c_[-o.x, -o.y, o.z]


# ---------------------------------------------------------------- 1. normalisation
ta = nib.load(TF + '/tpl-MNI152NLin2009cAsym_res-01_seg-aseg_dseg.nii.gz'); td = np.asarray(ta.dataobj).astype(int)
S = {'Thal': (10, 49), 'Caud': (11, 50), 'Put': (12, 51), 'Pall': (13, 52), 'Hipp': (17, 53), 'Amyg': (18, 54), 'Acc': (26, 58), 'VentDC': (28, 60)}
labs = [l for p in S.values() for l in p]
ijk = np.argwhere(np.isin(td, labs)); lo = ijk.min(0) - 6; hi = ijk.max(0) + 7
box = np.indices(hi - lo).reshape(3, -1).T + lo
xyz = nib.affines.apply_affine(ta.affine, box)
json.dump(xyz.round(3).tolist(), open(W + 'box.json', 'w'))
ref = td[box[:, 0], box[:, 1], box[:, 2]]
sa = nib.load(W + 'aseg.nii.gz'); sd = np.asarray(sa.dataobj).astype(int); sinv = np.linalg.inv(sa.affine)


def labels_at(mm):
    v = np.rint(nib.affines.apply_affine(sinv, mm)).astype(int)
    ok = np.all((v >= 0) & (v < sd.shape), 1); out = np.zeros(len(v), int); out[ok] = sd[v[ok, 0], v[ok, 1], v[ok, 2]]
    return out


def score(lab):
    d = [2 * ((lab == l) & (ref == l)).sum() / max((lab == l).sum() + (ref == l).sum(), 1) for l in labs]
    c = [np.linalg.norm(xyz[lab == l].mean(0) - xyz[ref == l].mean(0)) for l in labs]
    return np.array(d), np.array(c)


norm = {}
for m in ['ANTs Affine', 'ANTs SyN', 'linear', 'ants_syn', 'fireants', 'elastix']:
    if m.startswith('ANTs'):
        fi, mo = ants.image_read(tpl), ants.image_read(W + 'brain.nii.gz')
        t0 = time.time(); r = ants.registration(fi, mo, type_of_transform=m.split()[1]); s = time.time() - t0
        w = ants.apply_transforms(fi, ants.image_read(W + 'aseg.nii.gz'), r['fwdtransforms'], interpolator='nearestNeighbor').numpy().astype(int)
        lab = w[box[:, 0], box[:, 1], box[:, 2]]
    else:
        o = fx('dbsnorm', W + 'brain.nii.gz', tpl, m, '48', W + 'box.json'); s = o['secs']; lab = labels_at(np.array(o['mapped']))
    d, c = score(lab)
    norm[m] = {'secs': round(s, 2), 'dice_mean': round(d.mean(), 3), 'dice': dict(zip(map(str, labs), d.round(3).tolist())),
               'centroid_mean_mm': round(c.mean(), 2), 'centroid_max_mm': round(c.max(), 2)}
    print('norm', m, norm[m]['secs'], 's  Dice', norm[m]['dice_mean'], ' centroid', norm[m]['centroid_mean_mm'], 'mm', flush=True)

# ---------------------------------------------------------------- 2. co-registration
t1 = to_nii(D + '/T1.mgz', W + 'T1.nii.gz', brain); T = t1.get_fdata().astype(np.float32)
br = brain.get_fdata() > 0
head = to_nii(D + '/seghead.mgz', W + 'head.nii.gz', brain, 0).get_fdata() > 0
ct = np.full(T.shape, -1000, np.float32)
outer = head & ~br
ct[outer] = np.where(T[outer] < 45, 1000.0, np.where(T[outer] > 120, -90.0, 40.0))
ct[br] = np.interp(T[br], [0, 30, 75, 110, 255], [0, 8, 38, 28, 28])
ct += np.random.default_rng(0).normal(0, 6, ct.shape).astype(np.float32)
c = nib.affines.apply_affine(t1.affine, np.argwhere(br).mean(0))
pts = np.array([c + [-12, -5, -12], c + [12, -5, -12], c + [-20, 2, -9], c + [20, 2, -9]])
json.dump(pts.tolist(), open(W + 'pts.json', 'w'))


def rot(a, b, g):
    ca, sa_, cb, sb, cg, sg = np.cos(a), np.sin(a), np.cos(b), np.sin(b), np.cos(g), np.sin(g)
    return np.array([[1, 0, 0], [0, ca, -sa_], [0, sa_, ca]]) @ np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]]) @ np.array([[cg, -sg, 0], [sg, cg, 0], [0, 0, 1]])


co = {}
for seed in range(3):
    rng = np.random.default_rng(100 + seed)
    R = rot(*np.deg2rad(rng.uniform(-12, 12, 3))); t = rng.uniform(-15, 15, 3)
    sp = np.array([0.7, 0.7, 1.5]); sh = (330, 330, 150); org = c - np.array(sh) * sp / 2
    aff = np.diag([*sp, 1.]); aff[:3, 3] = org
    q = np.indices(sh).reshape(3, -1).T * sp + org
    vox = nib.affines.apply_affine(np.linalg.inv(t1.affine), (q - t) @ R).T
    truth = pts @ R.T + t
    for mod, src in [('ct', ct), ('mri', T)]:
        img = map_coordinates(src, vox, order=1, cval=(-1000 if mod == 'ct' else 0)).reshape(sh).astype(np.float32)
        if mod == 'mri':
            img = img * 1.1 + rng.normal(0, 3, img.shape).astype(np.float32)
        nib.save(nib.Nifti1Image(img, aff), W + 'post.nii.gz')
        t0 = time.time(); r = ants.registration(ants.image_read(W + 'T1.nii.gz'), ants.image_read(W + 'post.nii.gz'), type_of_transform='Rigid')
        co.setdefault(f'{mod} ANTs Rigid', []).append((np.linalg.norm(ants_pts(r, pts) - truth, axis=1), time.time() - t0))
        o = fx('dbscoreg', W + 'post.nii.gz', W + 'T1.nii.gz', '1' if mod == 'ct' else '0', 'rigid', '40', W + 'pts.json')
        co.setdefault(f'{mod} fixelMEG rigid', []).append((np.linalg.norm(np.array(o['mapped']) - truth, axis=1), o['secs']))
coreg = {}
for k, v in co.items():
    e = np.concatenate([a for a, _ in v])
    coreg[k] = {'secs': round(float(np.mean([s for _, s in v])), 2), 'err_mean_mm': round(e.mean(), 3), 'err_max_mm': round(e.max(), 3)}
    print('coreg', k, coreg[k], flush=True)
json.dump({'normalisation': norm, 'coregistration': coreg}, open(OUT, 'w'), indent=1)
