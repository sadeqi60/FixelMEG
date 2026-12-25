"""Validate FixelFellow spindle and slow-wave detection against YASA on synthetic
sleep EEG (1/f background, sigma-band spindles, large slow oscillations)."""
import json, subprocess, sys, time
import numpy as np, yasa
FX = sys.argv[1] if len(sys.argv) > 1 else '/home/user/fixelmeg/target/release/fxcli'
rng = np.random.default_rng(7)
sf = 100.0
n = int(sf * 600)  # 10 min
t = np.arange(n) / sf
# 1/f background, ~15 µV RMS
w = rng.standard_normal(n)
W = np.fft.rfft(w); f = np.fft.rfftfreq(n, 1 / sf); W[1:] /= np.sqrt(f[1:]); W[0] = 0
x = np.fft.irfft(W, n); x *= 15 / x.std()
truth_sp = []
for k in range(60):
    c = rng.uniform(5, 595); d = rng.uniform(0.6, 1.6); fr = rng.uniform(12, 14.5); a = rng.uniform(15, 40)
    env = np.exp(-0.5 * ((t - c) / (d / 4)) ** 2)
    x += a * env * np.sin(2 * np.pi * fr * (t - c)); truth_sp.append(c)
for k in range(80):
    c = rng.uniform(5, 595); fr = rng.uniform(0.6, 1.2); a = rng.uniform(40, 90)
    seg = np.abs(t - c) < 0.5 / fr
    x[seg] += -a * np.cos(2 * np.pi * fr * (t[seg] - c)) * np.hanning(seg.sum()) ** 0.3
x.astype(np.float64).tofile('/tmp/sleep_x.bin')
t0 = time.time(); sp = yasa.spindles_detect(x, sf); t_sp = time.time() - t0
t0 = time.time(); sw = yasa.sw_detect(x, sf); t_sw = time.time() - t0
subprocess.run([FX, 'sleepdet', '/tmp/sleep_x.bin', str(sf), '/tmp/sleep_fx.json'], check=True)
R = json.load(open('/tmp/sleep_fx.json'))
out = {}
def compare(name, ref, mine, cols):
    print(f'{name}: YASA {len(ref)}  FixelFellow {len(mine)}')
    res = dict(n_yasa=len(ref), n_fixelmeg=len(mine))
    if len(ref) == len(mine) and len(ref):
        for yc, fc in cols:
            a = ref[yc].to_numpy(float); b = np.array([m[fc] for m in mine], float)
            err = float(np.nanmax(np.abs(a - b)) / max(1e-12, np.nanmax(np.abs(a))))
            res[yc] = err
            print(f'   {yc:13s} max rel err {err:.1e}')
    out[name] = res
compare('spindles', sp.summary() if sp is not None else [], R['spindles'],
        [('Start', 'start'), ('Peak', 'peak'), ('End', 'end'), ('Duration', 'duration'), ('Amplitude', 'amplitude'), ('AmpFiltered', 'amp_filtered'), ('RMS', 'rms'),
         ('AbsPower', 'abs_power'), ('RelPower', 'rel_power'), ('Frequency', 'frequency'), ('Oscillations', 'oscillations'), ('Symmetry', 'symmetry')])
compare('slow_waves', sw.summary() if sw is not None else [], R['sw'],
        [('Start', 'start'), ('NegPeak', 'neg_peak'), ('MidCrossing', 'mid_crossing'), ('PosPeak', 'pos_peak'), ('End', 'end'), ('Duration', 'duration'),
         ('ValNegPeak', 'val_neg_peak'), ('ValPosPeak', 'val_pos_peak'), ('PTP', 'ptp'), ('Slope', 'slope'), ('Frequency', 'frequency')])
out['yasa_seconds'] = dict(spindles=t_sp, sw=t_sw)
json.dump(out, open('/home/user/fixelmeg/validation/val_sleep.json', 'w'), indent=1)
