import sys, numpy as np, nibabel as nib
a = np.asanyarray(nib.load(sys.argv[1]).dataobj).astype(int)
b = np.asanyarray(nib.load(sys.argv[2]).dataobj).astype(int)
print('voxel agreement', (a == b).mean(), 'differing voxels', (a != b).sum())
ds = []
for k in np.unique(b):
    if k == 0: continue
    x, y = a == k, b == k
    ds.append(2 * (x & y).sum() / max(x.sum() + y.sum(), 1))
print('mean Dice over %d classes: %.4f  min %.4f' % (len(ds), np.mean(ds), np.min(ds)))
