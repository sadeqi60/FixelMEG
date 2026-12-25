"""Validate FixelFellow connectivity against MNE-Connectivity on synthetic coupled signals."""
import numpy as np, subprocess, time, warnings, sys, json
warnings.filterwarnings('ignore')
import mne; mne.set_log_level('ERROR')
from mne_connectivity import spectral_connectivity_epochs, envelope_correlation
FX = sys.argv[1] if len(sys.argv) > 1 else 'target/release/fxcli'
rng = np.random.default_rng(0)
ne, nl, nt, sf = 60, 20, 500, 250.
t = np.arange(nt) / sf
data = rng.standard_normal((ne, nl, nt))
for e in range(ne):
    ph = rng.uniform(0, 2*np.pi)
    s = np.sin(2*np.pi*10*t + ph)
    data[e, 0] += 2*s; data[e, 1] += 2*np.sin(2*np.pi*10*t + ph - 0.8); data[e, 2] += 1.5*np.roll(s, 3)
    # directed: 3 drives 4 with lag
    data[e, 4] += 0.8*np.roll(data[e, 3], 2)
data = data.astype(np.float32)
data.tofile('/tmp/conn_in.f32')
res = {}
for m in ['coh', 'imcoh', 'plv', 'pli', 'wpli', 'wpli2_debiased']:
    t0 = time.time()
    c = spectral_connectivity_epochs(data.astype(np.float64), method=m, mode='fourier', sfreq=sf, fmin=8, fmax=13, faverage=True)
    tm = time.time() - t0
    ref = c.get_data('dense')[:, :, 0]; ref = ref + ref.T
    if m == 'imcoh': ref = np.abs(ref)
    t0 = time.time()
    subprocess.run([FX, 'conn', '/tmp/conn_in.f32', str(ne), str(nl), str(nt), str(sf), m, '8', '13', '/tmp/conn_out.f64'], check=True, capture_output=True)
    tr = time.time() - t0
    ours = np.fromfile('/tmp/conn_out.f64').reshape(nl, nl)
    iu = np.triu_indices(nl, 1)
    err = np.max(np.abs(ours[iu] - ref[iu]))
    res[m] = dict(max_abs_err=float(err), mne_s=tm, fx_s=tr)
    print(f'{m:16s} max|err| {err:.2e}  MNE {tm*1000:.0f} ms  FixelFellow {tr*1000:.0f} ms (incl. process start)')
for orth in [False, True]:
    m = 'aec_orth' if orth else 'aec'
    an = mne.filter.filter_data(data.astype(np.float64), sf, 8, 13)
    from scipy.signal import hilbert
    t0 = time.time()
    c = envelope_correlation(hilbert(an, axis=-1), orthogonalize='pairwise' if orth else False).combine()
    tm = time.time() - t0
    ref = c.get_data('dense')[:, :, 0]
    subprocess.run([FX, 'conn', '/tmp/conn_in.f32', str(ne), str(nl), str(nt), str(sf), m, '8', '13', '/tmp/conn_out.f64'], check=True, capture_output=True)
    ours = np.fromfile('/tmp/conn_out.f64').reshape(nl, nl)
    iu = np.triu_indices(nl, 1)
    err = np.max(np.abs(np.abs(ours[iu]) - np.abs(ref[iu])))
    corr = np.corrcoef(ours[iu], ref[iu])[0, 1]
    res[m] = dict(max_abs_err=float(err), corr=float(corr))
    print(f'{m:16s} max|err| {err:.2e} corr {corr:.4f}')
for m in ['pdc', 'dtf', 'granger']:
    subprocess.run([FX, 'conn', '/tmp/conn_in.f32', str(ne), str(nl), str(nt), str(sf), m, '1', '40', '/tmp/conn_out.f64', '5'], check=True, capture_output=True)
    ours = np.fromfile('/tmp/conn_out.f64').reshape(nl, nl)
    print(f'{m:16s} 3->4 {ours[4,3]:.3f}  4->3 {ours[3,4]:.3f}  median offdiag {np.median(ours[~np.eye(nl,dtype=bool)]):.3f}')
    res[m] = dict(fwd=float(ours[4, 3]), rev=float(ours[3, 4]))
json.dump(res, open('/tmp/val_conn.json', 'w'), indent=1)
