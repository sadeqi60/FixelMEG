"""Validate the EEG source-imaging path (3-layer BEM forward from MNE's sample BEM,
average-reference projector, EEG noise covariance) of FixelFellow against MNE-Python."""
import json, subprocess, time
import numpy as np, mne
D = '/tmp/data/mtd'
mne.set_log_level('ERROR')
evoked = mne.read_evokeds(f'{D}/MEG/sample/sample_audvis_trunc-ave.fif', 0, baseline=(None, 0))
evoked.pick('eeg', exclude='bads')
assert any('Average EEG' in p['desc'] for p in evoked.info['projs'])
cov = mne.read_cov(f'{D}/MEG/sample/sample_audvis_trunc-cov.fif')
trans = mne.read_trans(f'{D}/MEG/sample/sample_audvis_trunc-trans.fif')
src = mne.read_source_spaces(f'{D}/subjects/sample/bem/sample-oct-4-src.fif')
bem = mne.make_bem_solution(mne.read_bem_surfaces(f'{D}/subjects/sample/bem/sample-1280-1280-1280-bem.fif'))
fwd = mne.make_forward_solution(evoked.info, trans, src, bem, meg=False, eeg=True, mindist=0)
fwd = mne.pick_channels_forward(fwd, evoked.ch_names, ordered=True)
inv = mne.minimum_norm.make_inverse_operator(evoked.info, fwd, cov, loose=0.2, depth=0.8)
ch = evoked.ch_names
n = len(ch)
# FixelFellow's projector: one unit vector 1/sqrt(n) over the good EEG channels
u = np.full((1, n), 1 / np.sqrt(n))
P = np.eye(n) - u.T @ u
Pm, _, _ = mne._fiff.proj.make_projector(evoked.info['projs'], ch)
print('avg-ref projector vs MNE: max abs diff %.1e' % np.abs(P - Pm).max())
Cm = cov.data[np.ix_([cov.ch_names.index(c) for c in ch], [cov.ch_names.index(c) for c in ch])]
rank = int((inv['noise_cov']['eig'] > 0).sum())
spec = dict(gain=fwd['sol']['data'].tolist(), nn=inv['source_nn'][2::3].tolist(), cov=Cm.tolist(), proj=P.tolist(),
            data=evoked.data.tolist(), nave=float(evoked.nave), rank=rank, grad_idx=list(range(n)))
json.dump(spec, open('/tmp/eeginv_spec.json', 'w'))
subprocess.run(['/home/user/fixelmeg/target/release/fxcli', 'inv', '/tmp/eeginv_spec.json', '/tmp/fx_eeginv'], check=True, capture_output=True)
out = dict(n_eeg=n, rank=rank, methods={})
for m in ['MNE', 'dSPM', 'sLORETA', 'eLORETA']:
    for po in [None, 'normal']:
        stc = mne.minimum_norm.apply_inverse(evoked, inv, 1 / 9., m, pick_ori=po)
        suf = '' if po is None else '_normal'
        mine = np.fromfile(f'/tmp/fx_eeginv_{m}{suf}.bin', dtype=np.float32).reshape(stc.data.shape)
        rel = float(np.linalg.norm(mine - stc.data) / np.linalg.norm(stc.data))
        out['methods'][f'{m}{suf}'] = rel
        print(f'{m:8s} pick_ori={str(po):6s}: rel err {rel:.2e}')
json.dump(out, open('/home/user/fixelmeg/validation/val_eeginv.json', 'w'), indent=1)
