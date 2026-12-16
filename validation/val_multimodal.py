"""Validate the multimodal MEG + fMRI tools.

1. fMRI-weighted minimum norm (Liu et al. 1998; MNE-C mne_inverse_operator --fmri):
   MNE-Python has no fMRI option, so the reference multiplies MNE's own depth prior by the
   same per-source weights (exactly where MNE-C applies them) and runs make_inverse_operator /
   apply_inverse unchanged.
2. MEG/fMRI network comparison statistics: Pearson and Spearman edge correlations vs scipy,
   Mantel permutation p-value vs an independent numpy permutation test.
"""
import json, subprocess
import numpy as np, mne, scipy.stats
import mne.minimum_norm.inverse as mninv
D = '/tmp/data/mtd'
FX = '/home/user/fixelmeg/target/release/fxcli'
mne.set_log_level('ERROR')
out = {}

evoked = mne.read_evokeds(f'{D}/MEG/sample/sample_audvis_trunc-ave.fif', 0, baseline=(None, 0))
evoked.pick('meg', exclude='bads')
cov = mne.read_cov(f'{D}/MEG/sample/sample_audvis_trunc-cov.fif')
trans = mne.read_trans(f'{D}/MEG/sample/sample_audvis_trunc-trans.fif')
src = mne.read_source_spaces(f'{D}/subjects/sample/bem/sample-oct-4-src.fif')
surfs = mne.read_bem_surfaces(f'{D}/subjects/sample/bem/sample-1280-bem.fif')
bem = mne.make_bem_solution([s for s in surfs if s['id'] == 1])
fwd = mne.make_forward_solution(evoked.info, trans, src, bem, meg=True, eeg=False, mindist=0)
fwd = mne.pick_channels_forward(fwd, evoked.ch_names, ordered=True)

# "fMRI-active" sources: a 30 mm sphere in the right hemisphere, centred on the source that the
# plain dSPM ranks 50th (not the peak, so the prior has something to change)
rr = np.concatenate([s['rr'][s['vertno']] for s in fwd['src']])
inv0 = mne.minimum_norm.make_inverse_operator(evoked.info, fwd, cov, loose=0.2, depth=0.8)
s0 = mne.minimum_norm.apply_inverse(evoked, inv0, 1 / 9., 'dSPM').data.max(axis=1)
centre = rr[np.argsort(s0)[::-1][50]]
w = np.where(np.linalg.norm(rr - centre, axis=1) < 0.03, 1.0, 0.1)
out['n_active'] = int((w == 1).sum()); out['n_src'] = int(len(w))

orig = mninv.compute_depth_prior
def weighted(*a, **k):
    return orig(*a, **k) * np.repeat(w, 3)
mninv.compute_depth_prior = weighted
inv = mne.minimum_norm.make_inverse_operator(evoked.info, fwd, cov, loose=0.2, depth=0.8)
mninv.compute_depth_prior = orig

ch = evoked.ch_names
nn = inv['source_nn'][2::3]
P, _, _ = mne._fiff.proj.make_projector(evoked.info['projs'], ch)
Cm = cov.data[np.ix_([cov.ch_names.index(c) for c in ch], [cov.ch_names.index(c) for c in ch])]
rank = int((inv['noise_cov']['eig'] > 0).sum())
grad_idx = [i for i, c in enumerate(ch) if mne.channel_type(evoked.info, i) == 'grad']
spec = dict(gain=fwd['sol']['data'].tolist(), nn=nn.tolist(), cov=Cm.tolist(), proj=P.tolist(), data=evoked.data.tolist(),
            nave=float(evoked.nave), rank=rank, grad_idx=grad_idx, fmri_w=w.tolist())
json.dump(spec, open('/tmp/mm_spec.json', 'w'))
subprocess.run([FX, 'inv', '/tmp/mm_spec.json', '/tmp/fx_mm'], check=True, stderr=subprocess.DEVNULL)
act = w == 1
for m in ['MNE', 'dSPM', 'sLORETA', 'eLORETA']:
    for po in [None, 'normal']:
        stc = mne.minimum_norm.apply_inverse(evoked, inv, 1 / 9., m, pick_ori=po)
        suf = '' if po is None else '_normal'
        mine = np.fromfile(f'/tmp/fx_mm_{m}{suf}.bin', dtype=np.float32).reshape(stc.data.shape)
        rel = float(np.linalg.norm(mine - stc.data) / np.linalg.norm(stc.data))
        out[f'{m}{suf}_rel'] = rel
        print(f'fMRI-weighted {m:8s} {str(po):6s} rel err {rel:.2e}')
# effect of the prior (MNE reference): share of source power inside the active region
for name, iv in [('plain', inv0), ('weighted', inv)]:
    s = mne.minimum_norm.apply_inverse(evoked, iv, 1 / 9., 'dSPM').data
    out[f'dSPM_power_in_active_{name}'] = float((s[act] ** 2).sum() / (s ** 2).sum())
print('dSPM power share in active region: plain %.3f, weighted %.3f' % (out['dSPM_power_in_active_plain'], out['dSPM_power_in_active_weighted']))

# network statistics
rng = np.random.default_rng(3)
n = 30
x = rng.standard_normal((200, n)); a = np.corrcoef(x.T)
b = 0.4 * a + 0.6 * np.corrcoef(rng.standard_normal((200, n)).T)
np.fill_diagonal(a, 0); np.fill_diagonal(b, 0)
iu = np.triu_indices(n, 1)
json.dump(dict(a=a.ravel().tolist(), b=b.ravel().tolist(), n=n, n_perm=20000), open('/tmp/mm_net.json', 'w'))
subprocess.run([FX, 'mmval', '/tmp/mm_net.json', '/tmp/mm_net_out.json'], check=True)
fx = json.load(open('/tmp/mm_net_out.json'))
r_ref = scipy.stats.pearsonr(a[iu], b[iu])[0]; rho_ref = scipy.stats.spearmanr(a[iu], b[iu])[0]
ge = 0; NP = 20000
for _ in range(NP):
    p = rng.permutation(n)
    if np.corrcoef(a[iu], b[np.ix_(p, p)][iu])[0, 1] >= r_ref: ge += 1
p_ref = (1 + ge) / (1 + NP)
out.update(pearson_abs=float(abs(fx['pearson'] - r_ref)), spearman_abs=float(abs(fx['spearman'] - rho_ref)), mantel_p=fx['mantel_p'], mantel_p_ref=p_ref, pearson=float(r_ref))
# weaker coupling, so the p-value is not at its floor
b2 = 0.03 * a + np.corrcoef(rng.standard_normal((200, n)).T); np.fill_diagonal(b2, 0)
json.dump(dict(a=a.ravel().tolist(), b=b2.ravel().tolist(), n=n, n_perm=20000), open('/tmp/mm_net.json', 'w'))
subprocess.run([FX, 'mmval', '/tmp/mm_net.json', '/tmp/mm_net_out.json'], check=True)
fx2 = json.load(open('/tmp/mm_net_out.json'))
r2 = np.corrcoef(a[iu], b2[iu])[0, 1]; ge = 0
for _ in range(NP):
    p = rng.permutation(n)
    if np.corrcoef(a[iu], b2[np.ix_(p, p)][iu])[0, 1] >= r2: ge += 1
out.update(weak_pearson_abs=float(abs(fx2['pearson'] - r2)), weak_mantel_p=fx2['mantel_p'], weak_mantel_p_ref=(1 + ge) / (1 + NP))
print({k: v for k, v in out.items() if 'rel' not in k})
json.dump(out, open('/home/user/fixelmeg/validation/val_multimodal.json', 'w'), indent=1)
