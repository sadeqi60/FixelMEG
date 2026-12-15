"""Validate the mixed (cortex + subcortical volume) inverse against MNE-Python:
surface sources with loose=0.2, volume sources with free orientation
(loose=dict(surface=0.2, volume=1.0)), depth 0.8, all four methods."""
import json, subprocess, time
import numpy as np, mne
D = '/tmp/data/mtd'
SD = f'{D}/subjects'
mne.set_log_level('ERROR')
evoked = mne.read_evokeds(f'{D}/MEG/sample/sample_audvis_trunc-ave.fif', 0, baseline=(None, 0))
evoked.pick('meg', exclude='bads')
cov = mne.read_cov(f'{D}/MEG/sample/sample_audvis_trunc-cov.fif')
trans = mne.read_trans(f'{D}/MEG/sample/sample_audvis_trunc-trans.fif')
src = mne.read_source_spaces(f'{SD}/sample/bem/sample-oct-4-src.fif')
surfs = mne.read_bem_surfaces(f'{SD}/sample/bem/sample-1280-bem.fif')
inner = [s for s in surfs if s['id'] == 1]
bem = mne.make_bem_solution(inner)
labels_vol = ['Left-Thalamus-Proper', 'Right-Thalamus-Proper', 'Left-Putamen', 'Right-Putamen', 'Left-Hippocampus', 'Right-Hippocampus',
              'Left-Amygdala', 'Right-Amygdala', 'Left-Cerebellum-Cortex', 'Right-Cerebellum-Cortex']
lut = mne.read_freesurfer_lut()[0]
labels_vol = [l if l in lut else l.replace('-Proper', '') for l in labels_vol]
vol = mne.setup_volume_source_space('sample', mri='aseg.mgz', pos=7.0, bem=bem, volume_label=labels_vol, subjects_dir=SD, add_interpolator=False)
mixed = src + vol
fwd = mne.make_forward_solution(evoked.info, trans, mixed, bem, meg=True, eeg=False, mindist=0)
fwd = mne.pick_channels_forward(fwd, evoked.ch_names, ordered=True)
n_surf = sum(s['nuse'] for s in fwd['src'][:2])
n_vol = sum(s['nuse'] for s in fwd['src'][2:])
print(f'mixed source space: {n_surf} surface + {n_vol} volume sources')
inv = mne.minimum_norm.make_inverse_operator(evoked.info, fwd, cov, loose=dict(surface=0.2, volume=1.0), depth=0.8)
ch = evoked.ch_names
nn = inv['source_nn'][2::3][:n_surf]
P, ncomp, _ = mne._fiff.proj.make_projector(evoked.info['projs'], ch)
Cm = cov.data[np.ix_([cov.ch_names.index(c) for c in ch], [cov.ch_names.index(c) for c in ch])]
rank = int((inv['noise_cov']['eig'] > 0).sum())
grad_idx = [i for i, c in enumerate(ch) if mne.channel_type(evoked.info, i) == 'grad']
spec = dict(gain=fwd['sol']['data'].tolist(), nn=nn.tolist(), n_surf=int(n_surf), cov=Cm.tolist(), proj=P.tolist(),
            data=evoked.data.tolist(), nave=float(evoked.nave), rank=rank, grad_idx=grad_idx)
json.dump(spec, open('/tmp/inv_mixed_spec.json', 'w'))
subprocess.run(['/home/user/fixelmeg/target/release/fxcli', 'inv', '/tmp/inv_mixed_spec.json', '/tmp/fx_mixed'], check=True, stderr=subprocess.DEVNULL)
for m in ['MNE', 'dSPM', 'sLORETA', 'eLORETA']:
    stc = mne.minimum_norm.apply_inverse(evoked, inv, 1 / 9., m, pick_ori=None)
    mine = np.fromfile(f'/tmp/fx_mixed_{m}.bin', dtype=np.float32).reshape(stc.data.shape)
    rel = np.linalg.norm(mine - stc.data) / np.linalg.norm(stc.data)
    rs = np.linalg.norm(mine[:n_surf] - stc.data[:n_surf]) / np.linalg.norm(stc.data[:n_surf])
    rv = np.linalg.norm(mine[n_surf:] - stc.data[n_surf:]) / np.linalg.norm(stc.data[n_surf:])
    print(f'{m:8s}: rel err all {rel:.2e}  surface {rs:.2e}  volume {rv:.2e}  corr {np.corrcoef(mine.ravel(), stc.data.ravel())[0, 1]:.7f}')
