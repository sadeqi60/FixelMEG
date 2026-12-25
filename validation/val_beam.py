"""Validate FixelFellow's LCMV and DICS beamformers (and the Morlet CSD) against
MNE-Python on the MNE sample data (oct-4 MEG forward)."""
import json, subprocess, sys
import numpy as np, mne
from mne.beamformer import make_lcmv, apply_lcmv, make_dics, apply_dics_csd
from mne.time_frequency import csd_morlet
mne.set_log_level('ERROR')
D = '/tmp/data/mtd/MEG/sample'
fx = sys.argv[1] if len(sys.argv) > 1 else '/home/user/fixelmeg/target/release/fxcli'
raw = mne.io.read_raw_fif(f'{D}/sample_audvis_trunc_raw.fif', preload=True)
events = mne.find_events(raw, 'STI 014')
ep = mne.Epochs(raw, events, [1, 2, 3, 4], -0.5, 0.6, picks='meg', baseline=None, proj=True, preload=True, reject=None)
ep.pick('meg', exclude='bads')
ep.apply_proj()
ev = ep.average()
ch = ev.ch_names
cov = mne.read_cov(f'{D}/sample_audvis_trunc-cov.fif')
fwd = mne.read_forward_solution(f'{D}/sample_audvis_trunc-meg-eeg-oct-4-fwd.fif')
fwd = mne.pick_channels_forward(fwd, ch, ordered=True)
fwd = mne.convert_forward_solution(fwd, surf_ori=False, force_fixed=False)
G = fwd['sol']['data']
ns = G.shape[1] // 3
data_cov = mne.compute_covariance(ep, tmin=0.0, tmax=0.5, method='empirical')
P, nproj, _ = mne._fiff.proj.make_projector(ev.info['projs'], ch)
Cn = cov.data[np.ix_([cov.ch_names.index(c) for c in ch], [cov.ch_names.index(c) for c in ch])]
Cd = data_cov.data[np.ix_([data_cov.ch_names.index(c) for c in ch], [data_cov.ch_names.index(c) for c in ch])]
filt = make_lcmv(ev.info, fwd, data_cov, reg=0.05, noise_cov=cov, pick_ori='max-power', weight_norm='unit-noise-gain', rank='info')
print('MNE LCMV rank', filt['rank'])
# DICS
freqs = np.arange(15., 26., 2.)
ncyc = 3.
csd_a = csd_morlet(ep, freqs, tmin=0.05, tmax=0.35, n_cycles=ncyc).mean()
csd_b = csd_morlet(ep, freqs, tmin=-0.5, tmax=0.0, n_cycles=ncyc).mean()
fd = make_dics(ev.info, fwd, csd_a, noise_csd=csd_b, reg=0.05, pick_ori='max-power', weight_norm='unit-noise-gain', real_filter=True, rank='info')
drank = int(len(ch) - nproj)
pw, _ = apply_dics_csd(csd_a, fd)
X = ep.get_data()
X.astype('<f8').tofile('/tmp/beam_epochs.bin')
nn0 = np.tile([0., 0., 1.], (ns, 1))
grad_idx = [i for i, c in enumerate(ch) if mne.channel_type(ev.info, i) == 'grad']
spec = dict(gain=G.tolist(), nn=nn0.tolist(), cov=Cn.tolist(), proj=P.tolist(), data=ev.data.tolist(), nave=float(ev.nave),
            rank=int(len(ch) - nproj), grad_idx=grad_idx, data_cov=Cd.tolist(), lcmv_rank=int(filt['rank']),
            epochs_bin='/tmp/beam_epochs.bin', n_epochs=X.shape[0], n_times=X.shape[2], sfreq=ep.info['sfreq'], t0=float(ep.times[0]),
            freqs=freqs.tolist(), n_cycles=[ncyc], active=[0.05, 0.35], baseline=[-0.5, 0.0], dics_rank=drank)
json.dump(spec, open('/tmp/beam_spec.json', 'w'))
subprocess.run([fx, 'inv', '/tmp/beam_spec.json', '/tmp/fx_beam'], check=True)
res = {}
W = np.fromfile('/tmp/fx_beam_lcmv_w.bin').reshape(ns, len(ch))
Wm = filt['weights'] @ filt['whitener'] @ filt['proj']
res['lcmv_filter_rel'] = float(np.linalg.norm(W - Wm) / np.linalg.norm(Wm))
stc = apply_lcmv(ev, filt)
mine = W @ ev.data
res['lcmv_stc_rel'] = float(np.linalg.norm(mine - stc.data) / np.linalg.norm(stc.data))
ca = np.fromfile('/tmp/fx_beam_csd_active.bin').reshape(len(ch), len(ch))
ref = csd_a.get_data().real
res['csd_rel'] = float(np.linalg.norm(ca - ref) / np.linalg.norm(ref))
p = np.fromfile('/tmp/fx_beam_dics_power.bin')
res['dics_power_rel'] = float(np.linalg.norm(p - pw.data[:, 0]) / np.linalg.norm(pw.data[:, 0]))
res['dics_peak_same'] = int(np.argmax(p)) == int(np.argmax(pw.data[:, 0]))
print(json.dumps(res, indent=1))
json.dump(res, open('/home/user/fixelmeg/validation/val_beam.json', 'w'), indent=1)
if '--dbg' in sys.argv:
    num = np.abs((W * Wm).sum(1)) / np.linalg.norm(W, axis=1) / np.linalg.norm(Wm, axis=1)
    print('per-source |cos|: min', num.min(), 'median', np.median(num))
    print('sign flips', int(((W * Wm).sum(1) < 0).sum()), 'of', ns)
    print('norm ratio', np.median(np.linalg.norm(W, axis=1) / np.linalg.norm(Wm, axis=1)))
    print('mne whitener shape', filt['whitener'].shape, 'max ori', filt['max_power_ori'][:3])
