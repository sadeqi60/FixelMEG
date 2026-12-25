"""Validate FixelFellow forward models (sphere + single-shell BEM) against MNE-Python."""
import json, subprocess, sys, time
import numpy as np, mne
D = '/tmp/data/mtd'
raw_f = f'{D}/MEG/sample/sample_audvis_trunc_raw.fif'
info = mne.io.read_info(raw_f, verbose=False)
trans = mne.read_trans(f'{D}/MEG/sample/sample_audvis_trunc-trans.fif')
src = mne.read_source_spaces(f'{D}/subjects/sample/bem/sample-oct-4-src.fif', verbose=False)
surfs = mne.read_bem_surfaces(f'{D}/subjects/sample/bem/sample-1280-bem.fif', verbose=False)
inner = [s for s in surfs if s['id'] == mne.io.constants.FIFF.FIFFV_BEM_SURF_ID_BRAIN][0]
info = mne.pick_info(info, mne.pick_types(info, meg=True, exclude=[]))
t0 = time.time()
sph = mne.make_sphere_model(r0=(0., 0., 0.04), head_radius=None, verbose=False)
fwd_s = mne.make_forward_solution(info, trans, src, sph, meg=True, eeg=False, mindist=0, verbose=False)
t1 = time.time()
bem = mne.make_bem_solution([inner], verbose=False)
t2 = time.time()
fwd_b = mne.make_forward_solution(info, trans, src, bem, meg=True, eeg=False, mindist=0, verbose=False)
t3 = time.time()
print(f'MNE: sphere fwd {t1-t0:.2f}s  bem solution {t2-t1:.2f}s  bem fwd {t3-t2:.2f}s')
rr = np.concatenate([s0['rr'][s['vertno']] for s0, s in zip(src, fwd_b['src'])])  # MRI coords
keep_s = np.concatenate([s['rr'][s['vertno']] for s in fwd_s['src']])
assert len(rr) == len(keep_s)
spec = dict(head_mri_t=trans['trans'].tolist(), ch_names=fwd_b['info']['ch_names'], src_rr=rr.tolist(),
            bem_rr=inner['rr'].tolist(), bem_tris=inner['tris'].tolist())
json.dump(spec, open('/tmp/fwd_spec.json', 'w'))
t0 = time.time()
subprocess.run(['/home/user/fixelmeg/target/release/fxcli', 'fwd', '/tmp/fwd_spec.json', raw_f, '/tmp/fx_fwd'], check=True)
print(f'FixelFellow total wall {time.time()-t0:.2f}s')
R = trans['trans'][:3, :3]  # head->mri rotation; MNE orientation basis is head coords
for name, fwd in [('sphere', fwd_s), ('bem', fwd_b)]:
    G = fwd['sol']['data']
    mine = np.fromfile(f'/tmp/fx_fwd_{name}.bin').reshape(G.shape[0], -1)
    # mine in MRI basis -> head basis: G_head = G_mri @ R
    n = mine.shape[1] // 3
    mh = np.einsum('cnj,jk->cnk', mine.reshape(-1, n, 3), R).reshape(mine.shape)
    rel = np.linalg.norm(mh - G) / np.linalg.norm(G)
    # per-source correlation
    cc = [np.corrcoef(mh[:, 3*i:3*i+3].ravel(), G[:, 3*i:3*i+3].ravel())[0, 1] for i in range(n)]
    print(f'{name}: relative Frobenius error {rel:.2e}, min per-source corr {np.min(cc):.6f}')
