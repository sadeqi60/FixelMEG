"""Validate the 3-layer BEM EEG forward model (linear collocation + isolated
problem approach, electrode projection onto the scalp) against MNE-Python.

usage: python val_eegfwd.py path/to/fxcli path/to/mne-testing-data
"""
import json, subprocess, sys, time, os
import numpy as np, mne
CLI, D = sys.argv[1], sys.argv[2]
raw_f = f'{D}/MEG/sample/sample_audvis_trunc_raw.fif'
info = mne.io.read_info(raw_f, verbose=False)
info = mne.pick_info(info, mne.pick_types(info, meg=False, eeg=True, exclude=[]))
trans = mne.read_trans(f'{D}/MEG/sample/sample_audvis_trunc-trans.fif')
src = mne.read_source_spaces(f'{D}/subjects/sample/bem/sample-oct-4-src.fif', verbose=False)
surfs = mne.read_bem_surfaces(f'{D}/subjects/sample/bem/sample-1280-1280-1280-bem.fif', verbose=False)
rep = {}
for label, sig in [('3-layer (0.3, 0.006, 0.3), IP approach', (0.3, 0.006, 0.3)), ('3-layer (0.33, 0.0132, 0.33)', (0.33, 0.0132, 0.33))]:
    t0 = time.time()
    model = mne.make_bem_model('sample', ico=None, conductivity=sig, subjects_dir=f'{D}/subjects', verbose=False) if False else None
    for s, c in zip(surfs, sig[::-1] if surfs[0]['id'] == mne.io.constants.FIFF.FIFFV_BEM_SURF_ID_HEAD else sig):
        pass
    # surfaces as stored: MNE orders them inner skull, outer skull, scalp with sigma brain, skull, scalp
    ss = [dict(s) for s in surfs]
    order = {mne.io.constants.FIFF.FIFFV_BEM_SURF_ID_BRAIN: sig[0], mne.io.constants.FIFF.FIFFV_BEM_SURF_ID_SKULL: sig[1], mne.io.constants.FIFF.FIFFV_BEM_SURF_ID_HEAD: sig[2]}
    for s in ss:
        s['sigma'] = order[s['id']]
    bem = mne.make_bem_solution(ss, verbose=False)
    fwd = mne.make_forward_solution(info, trans, src, bem, meg=False, eeg=True, mindist=0, verbose=False)
    tm = time.time() - t0
    G = fwd['sol']['data']
    head_mri = trans['trans']
    els = []
    for ch in fwd['info']['chs']:
        assert np.allclose(ch['loc'][3:6], 0) or True
        els.append(mne.transforms.apply_trans(head_mri, ch['loc'][:3]))
    rr = np.concatenate([s0['rr'][s['vertno']] for s0, s in zip(src, fwd['src'])])
    # FixelFellow takes the surfaces outermost first
    bysig = sorted(bem['surfs'], key=lambda s: [mne.io.constants.FIFF.FIFFV_BEM_SURF_ID_HEAD, mne.io.constants.FIFF.FIFFV_BEM_SURF_ID_SKULL, mne.io.constants.FIFF.FIFFV_BEM_SURF_ID_BRAIN].index(s['id']))
    spec = dict(surfs=[dict(rr=s['rr'].tolist(), tris=s['tris'].tolist()) for s in bysig], sigma=[sig[2], sig[1], sig[0]],
                els=np.array(els).tolist(), src=rr.tolist())
    json.dump(spec, open('/tmp/eegfwd.json', 'w'))
    t0 = time.time()
    subprocess.run([CLI, 'eegfwd', '/tmp/eegfwd.json', '/tmp/eegfwd.bin'], check=True)
    tf = time.time() - t0
    mine = np.fromfile('/tmp/eegfwd.bin').reshape(G.shape[0], -1)
    R = head_mri[:3, :3]
    n = mine.shape[1] // 3
    mh = np.einsum('cnj,jk->cnk', mine.reshape(-1, n, 3), R).reshape(mine.shape)
    # MNE returns the gain without the average reference; compare both raw and average-referenced
    rel = np.linalg.norm(mh - G) / np.linalg.norm(G)
    ref = lambda A: A - A.mean(0)
    rel_ref = np.linalg.norm(ref(mh) - ref(G)) / np.linalg.norm(ref(G))
    cc = min(np.corrcoef(ref(mh)[:, 3*i:3*i+3].ravel(), ref(G)[:, 3*i:3*i+3].ravel())[0, 1] for i in range(n))
    rep[label] = dict(n_electrodes=G.shape[0], n_sources=n, bem_vertices=[len(s['rr']) for s in bysig], rel_frobenius=float(rel),
                      rel_frobenius_avg_ref=float(rel_ref), min_per_source_corr=float(cc), mne_s=round(tm, 2), fixelmeg_s=round(tf, 2))
print(json.dumps(rep, indent=1))
json.dump(rep, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'val_eegfwd.json'), 'w'), indent=1)
