"""Motion-correction accuracy: frames made from the MNE sample T1 (resampled to
3 mm) moved by known rigid transforms (cubic spline resampling + 1 % noise),
then registered back by FixelFellow. Usage: python val_motion.py <fxcli> <workdir> [out.json]"""
import json, subprocess, sys
import numpy as np, nibabel as nib
from scipy import ndimage
fx, wd = sys.argv[1], sys.argv[2]
rng = np.random.default_rng(3)
t1 = nib.load('/tmp/data/mtd/subjects/sample/mri/T1.mgz').get_fdata()
ref = ndimage.gaussian_filter(t1, 0.5)[8:-8, 8:-8, 8:-8].astype(np.float64)  # testing T1 is 86^3 at 3 mm
nx, ny, nz = ref.shape
vox = 3.0
ctr = (np.array(ref.shape) - 1) / 2
def rot(a, b, c):
    ca, sa, cb, sb, cc, sc = np.cos(a), np.sin(a), np.cos(b), np.sin(b), np.cos(c), np.sin(c)
    return np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]]) @ np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]]) @ np.array([[cc, -sc, 0], [sc, cc, 0], [0, 0, 1]])
NT = 24
qs = [np.zeros(6)]
for t in range(1, NT):
    qs.append(qs[-1] + np.r_[rng.normal(0, .4, 3), np.deg2rad(rng.normal(0, .4, 3))])
frames = []
grid = np.stack(np.meshgrid(*[np.arange(s) for s in ref.shape], indexing='ij'), -1).reshape(-1, 3).astype(float)
for q in qs:
    # mov(T_q(p)) = ref(p)  =>  mov(y) = ref(T_q^{-1}(y))
    R = rot(*q[3:])
    y = (grid - ctr) * vox
    x = (y - q[:3]) @ R  # R^T (y - t)
    src = x / vox + ctr
    mov = ndimage.map_coordinates(ref, src.T, order=3, mode='constant').reshape(ref.shape)
    mov += rng.normal(0, .01 * ref.max(), ref.shape)
    frames.append(mov)
frames[0] = ref.copy()
json.dump(dict(nx=nx, ny=ny, nz=nz, vox=vox, nt=NT), open(f'{wd}/mc.json', 'w'))
np.concatenate([f.ravel(order='F') for f in frames]).astype('<f8').tofile(f'{wd}/mc.bin')
subprocess.run([fx, 'mcval', wd], check=True)
est = np.fromfile(f'{wd}/out_mc.bin').reshape(NT, 6)
truth = np.array(qs)
tr_err = np.abs(est[:, :3] - truth[:, :3]).max()
rot_err = np.rad2deg(np.abs(est[:, 3:] - truth[:, 3:])).max()
res = dict(frames=NT, grid=[nx, ny, nz], voxel_mm=vox, max_true_translation_mm=float(np.abs(truth[:, :3]).max()), max_true_rotation_deg=float(np.rad2deg(np.abs(truth[:, 3:])).max()),
           max_translation_error_mm=float(tr_err), max_rotation_error_deg=float(rot_err))
print(json.dumps(res, indent=1))
json.dump(res, open(sys.argv[3] if len(sys.argv) > 3 else 'val_motion.json', 'w'), indent=1)
