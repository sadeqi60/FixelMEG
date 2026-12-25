"""Validate FixelFellow inverse solutions against MNE-Python."""
import json, subprocess, time
import numpy as np, mne
D = '/tmp/data/mtd'
mne.set_log_level('ERROR')
evoked = mne.read_evokeds(f'{D}/MEG/sample/sample_audvis_trunc-ave.fif', 0, baseline=(None, 0))
evoked.pick('meg', exclude='bads')
cov = mne.read_cov(f'{D}/MEG/sample/sample_audvis_trunc-cov.fif')
trans = mne.read_trans(f'{D}/MEG/sample/sample_audvis_trunc-trans.fif')
src = mne.read_source_spaces(f'{D}/subjects/sample/bem/sample-oct-4-src.fif')
surfs = mne.read_bem_surfaces(f'{D}/subjects/sample/bem/sample-1280-bem.fif')
inner = [s for s in surfs if s['id'] == 1]
bem = mne.make_bem_solution(inner)
fwd = mne.make_forward_solution(evoked.info, trans, src, bem, meg=True, eeg=False, mindist=0)
fwd = mne.pick_channels_forward(fwd, evoked.ch_names, ordered=True)
t0 = time.time()
inv = mne.minimum_norm.make_inverse_operator(evoked.info, fwd, cov, loose=0.2, depth=0.8)
print(f'MNE make_inverse_operator {time.time()-t0:.2f}s')
ch = evoked.ch_names
nn = inv['source_nn'][2::3]  # cortical-patch-statistics normals used by MNE
P, ncomp, _ = mne._fiff.proj.make_projector(evoked.info['projs'], ch)
Cm = cov.data[np.ix_([cov.ch_names.index(c) for c in ch], [cov.ch_names.index(c) for c in ch])]
rank = int((inv['noise_cov']['eig'] > 0).sum())
grad_idx = [i for i, c in enumerate(ch) if mne.channel_type(evoked.info, i) == 'grad']
spec = dict(gain=fwd['sol']['data'].tolist(), nn=nn.tolist(), cov=Cm.tolist(), proj=P.tolist(),
            data=evoked.data.tolist(), nave=float(evoked.nave), rank=rank, grad_idx=grad_idx)
json.dump(spec, open('/tmp/inv_spec.json', 'w'))
subprocess.run(['/home/user/fixelmeg/target/release/fxcli', 'inv', '/tmp/inv_spec.json', '/tmp/fx_inv'], check=True)
for m in ['MNE', 'dSPM', 'sLORETA', 'eLORETA']:
    for po in [None, 'normal']:
        t0 = time.time()
        stc = mne.minimum_norm.apply_inverse(evoked, inv, 1 / 9., m, pick_ori=po)
        dt = time.time() - t0
        suf = '' if po is None else '_normal'
        mine = np.fromfile(f'/tmp/fx_inv_{m}{suf}.bin', dtype=np.float32).reshape(stc.data.shape)
        rel = np.linalg.norm(mine - stc.data) / np.linalg.norm(stc.data)
        cc = np.corrcoef(mine.ravel(), stc.data.ravel())[0, 1]
        print(f'{m:8s} pick_ori={str(po):6s}: rel err {rel:.2e}  corr {cc:.6f}  (MNE apply {dt:.2f}s)')
