"""EEG forward through the FixelFellow session (fxcli eege2e): MNE-Python is given
the same three BEM surfaces built by FixelFellow from the T1, the same source
points and the same head->MRI transform, and its gain is compared with
FixelFellow's after average referencing."""
import json, numpy as np, mne
mne.set_log_level('ERROR')
D = '/tmp/data/mtd'
A = json.load(open('/tmp/work/eeg_anat.json'))
raw = mne.io.read_raw_fif(f'{D}/MEG/sample/sample_audvis_trunc_raw.fif')
raw.pick('eeg', exclude='bads')
info = raw.info
surfs = []
# MNE takes the surfaces outermost first and does not reorder them
for k, sid, sig in [('scalp', 4, 0.3), ('outer', 3, 0.006), ('inner', 1, 0.3)]:
    surfs.append(dict(rr=np.array(A[k]['rr']) * 1e-3, tris=np.array(A[k]['tris']), id=sid, sigma=sig,
                      coord_frame=mne.io.constants.FIFF.FIFFV_COORD_MRI, ntri=len(A[k]['tris']), np=len(A[k]['rr'])))
surfs = [mne.surface.complete_surface_info(s) for s in surfs]
bem = mne.make_bem_solution(surfs)
rr = np.array(A['src'])
src = mne.setup_volume_source_space(pos=dict(rr=rr, nn=np.tile([0, 0, 1.0], (len(rr), 1))))
trans = mne.read_trans(f'{D}/MEG/sample/sample_audvis_trunc-trans.fif')
fwd = mne.make_forward_solution(info, trans, src, bem, meg=False, eeg=True, mindist=0)
G = fwd['sol']['data']
n_used = fwd['src'][0]['nuse']
mine = np.fromfile('/tmp/work/gain_eeg.bin', dtype=np.float64).reshape(G.shape[0], -1)
used = fwd['src'][0]['vertno']
cols = np.concatenate([[3 * v, 3 * v + 1, 3 * v + 2] for v in used])
mine = mine[:, cols]
# FixelFellow works in MRI coordinates, MNE's free-orientation columns are in head coordinates
R = trans['trans'][:3, :3]
mine = np.einsum('esi,ij->esj', mine.reshape(mine.shape[0], -1, 3), R).reshape(mine.shape[0], -1)
avg = lambda X: X - X.mean(0, keepdims=True)
rel = np.linalg.norm(avg(mine) - avg(G)) / np.linalg.norm(avg(G))
cc = [np.corrcoef(avg(mine)[:, j], avg(G)[:, j])[0, 1] for j in range(G.shape[1])]
print(f'sources {n_used}/{len(rr)} electrodes {G.shape[0]}: rel err (avg ref) {rel:.2e}, median corr {np.median(cc):.8f}, min corr {np.min(cc):.6f}')
json.dump(dict(n_src=int(n_used), n_el=int(G.shape[0]), rel_avgref=float(rel), median_corr=float(np.median(cc)), min_corr=float(np.min(cc))),
          open('/home/user/fixelmeg/validation/val_eegsession.json', 'w'), indent=1)
