"""Registration QC of the DBS step (fxcore::dbs::qc, Session::dbs_qc): accuracy and sensitivity.

Case: the MNE `sample` subject (T1 with skull, brain, FreeSurfer aseg) and a pseudo-CT with two directional leads
(as in val_dbs_leads.py) moved by a random rigid motion onto a 0.5x0.5x1 mm grid. `fxcli dbsqc` normalises (SyN) and
co-registers (rigid), then reports the QC of both registrations:
 1. Dice of the patient's aseg carried to MNI vs the template aseg, recomputed here from the dumped label grids
    (must match exactly) and compared with val_dbs.py's independent evaluation of the same method;
 2. sensitivity: a known translation t is composed into each transform (x_moving = M (x + t)), which displaces the
    moving image's content by -t on the QC grid; the residual-shift estimate must recover -t and the status must
    leave "pass".

Usage: python val_dbs_qc.py FXCLI SAMPLE_MRI_DIR TEMPLATE_2MM QC_TPL_1MM QC_ASEG [OUT.json] [CASE_DIR]
"""
import json, os, subprocess, sys, tempfile, numpy as np, nibabel as nib
from nibabel.processing import resample_from_to
from scipy.ndimage import map_coordinates, gaussian_filter

FX, D, TPL, QT, QA = sys.argv[1:6]
OUT = sys.argv[6] if len(sys.argv) > 6 else 'val_dbs_qc.json'
W = (sys.argv[7].rstrip('/') + '/') if len(sys.argv) > 7 else tempfile.mkdtemp() + '/'
os.makedirs(W, exist_ok=True)
b = nib.load(D + '/brain.mgz'); bn = nib.Nifti1Image(np.asarray(b.dataobj).astype(np.float32), b.affine); nib.save(bn, W + 'brain.nii.gz')
for f, o in [('T1', 1), ('aseg', 0), ('seghead', 0)]:
    i = nib.load(D + '/' + f + '.mgz'); i = nib.Nifti1Image(np.asarray(i.dataobj).astype(np.float32), i.affine)
    nib.save(resample_from_to(i, bn, order=o), W + f + '1mm.nii.gz')
t1 = nib.load(W + 'T11mm.nii.gz'); T = t1.get_fdata().astype(np.float32)
br = np.asarray(bn.dataobj) > 0; head = np.asarray(nib.load(W + 'seghead1mm.nii.gz').dataobj) > 0
ct = np.full(T.shape, -1000, np.float32)
outer = head & ~br
ct[outer] = np.where(T[outer] < 45, 1000.0, np.where(T[outer] > 120, -90.0, 40.0))
ct[br] = np.interp(T[br], [0, 30, 75, 110, 255], [0, 8, 38, 28, 28])
ct = gaussian_filter(ct, 0.7) + np.random.default_rng(0).normal(0, 6, ct.shape).astype(np.float32)
c_nat = nib.affines.apply_affine(t1.affine, np.argwhere(br).mean(0))


def rot(a, b_, c):
    ca, sa, cb, sb, cc, sc = np.cos(a), np.sin(a), np.cos(b_), np.sin(b_), np.cos(c), np.sin(c)
    return np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]]) @ np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]]) @ np.array([[cc, -sc, 0], [sc, cc, 0], [0, 0, 1]])


# two straight bright shafts (enough for the QC; val_dbs_leads.py draws contacts and markers)
rng = np.random.default_rng(7)
aff = t1.affine
ijk = np.indices(T.shape).reshape(3, -1).T
xyz = nib.affines.apply_affine(aff, ijk)
for sgn in (-1, 1):
    tip = c_nat + np.array([sgn * 12, -5, -12])
    d = np.array([sgn * 0.2, 0.35, 0.92]); d /= np.linalg.norm(d)
    v = xyz - tip; proj = v @ d; rad = np.linalg.norm(v - np.outer(proj, d), axis=1)
    on = (proj >= -0.6) & (proj <= 60) & (rad < 1.55)
    ct.reshape(-1)[on] = np.maximum(ct.reshape(-1)[on], 2900 - rad[on] * 520)
R = rot(*np.deg2rad(rng.uniform(-10, 10, 3))); t = rng.uniform(-10, 10, 3)
sp = np.array([0.5, 0.5, 1.0]); sh = (400, 400, 180); org = c_nat - np.array(sh) * sp / 2
a2 = np.diag([*sp, 1.]); a2[:3, 3] = org
q = np.indices(sh).reshape(3, -1).T * sp + org; p = (q - t) @ R
vv = nib.affines.apply_affine(np.linalg.inv(aff), p).T
post = map_coordinates(ct, vv, order=1, cval=-1000).reshape(sh).astype(np.float32)
nib.save(nib.Nifti1Image(post, a2), W + 'post_ct.nii.gz')


def run(perturb=(), dump=None):
    env = dict(os.environ)
    if dump: env['FX_QC_DUMP'] = dump
    cmd = [FX, 'dbsqc', f'{W}T11mm.nii.gz,{W}brain.nii.gz,{W}aseg1mm.nii.gz', TPL, QT, QA, W + 'post_ct.nii.gz', '1', 'ants_syn', *perturb]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if r.returncode: print(r.stderr); raise SystemExit(1)
    return json.loads(r.stdout)


dump = tempfile.mkdtemp()
base = run(dump=dump)
n, c = base['norm'], base['coreg']
print(f"registration {base['reg_secs']:.1f} s, QC {base['qc_secs']:.1f} s")
print(f"coreg: status {c['status']}, NMI {c['nmi_header']:.3f} -> {c['nmi']:.3f}, residual {c['residual']['magnitude_mm']:.2f} mm, "
      f"edges {c['edges']['mean_mm']:.2f} mm (HD95 {c['edges']['hd95_mm']:.2f}, <=2 mm {c['edges']['within_2mm_pct']:.0f}%)")
print(f"norm: status {n['status']}, NMI {n['nmi']:.3f}, subcortical NCC {n['ncc_subcortex']:.3f}, residual {n['residual_subcortex']['magnitude_mm']:.2f} mm, "
      f"edges {n['edges']['mean_mm']:.2f} mm, brain Dice {n['brain_dice']:.3f}, folding {n['jacobian']['folding_pct']:.3f}%, Dice mean {n['dice_mean']:.3f}")

# 1. Dice recomputed from the dumped label grids
shape = tuple(n['grid']['shape'])
rl = np.fromfile(dump + '/norm_ref_lab.u8', np.uint8).reshape(shape[::-1])
ml = np.fromfile(dump + '/norm_mov_lab.u8', np.uint8).reshape(shape[::-1])
dmax = 0.0
for row in n['dice']:
    a, b_ = rl == row['code'], ml == row['code']
    d = 2 * (a & b_).sum() / (a.sum() + b_.sum())
    dmax = max(dmax, abs(d - row['dice']))
print(f"Dice recomputed from the label grids: max |diff| {dmax:.2e}")
vd = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'val_dbs.json')))
ref_syn = vd['normalisation'].get('ants_syn')  # fixelMEG SyN evaluated with ANTs-resampled labels in val_dbs.py
print(f"val_dbs.py's Dice for the same method: {ref_syn['dice_mean']:.3f}")

# 2. sensitivity to known misregistration
sens = []
for dom, tr in [('coreg', (2, 0, 0)), ('coreg', (0, -3, 0)), ('coreg', (0, 0, 1.5)), ('coreg', (1, 1, -1)),
                ('norm', (2, 0, 0)), ('norm', (0, 3, 0)), ('norm', (0, 0, -2)), ('norm', (1.5, -1.5, 1.5))]:
    o = run([f'{dom}:{tr[0]},{tr[1]},{tr[2]}'])
    q = o[dom]
    res = q['residual_subcortex'] if dom == 'norm' else q['residual']
    est = np.array(res['shift_mm']) - np.array((n['residual_subcortex'] if dom == 'norm' else c['residual'])['shift_mm'])
    err = float(np.linalg.norm(est + np.array(tr, float)))
    sens.append(dict(domain=dom, true_mm=list(map(float, tr)), estimated_mm=[round(float(x), 2) for x in est], error_mm=round(err, 2),
                     edges_mean_mm=round(q['edges']['mean_mm'], 2), nmi=round(q['nmi'], 4), ncc_subcortex=round(q.get('ncc_subcortex', np.nan), 3),
                     dice_mean=q.get('dice_mean'), status=q['status']))
    print(f"{dom} perturbed by {tr}: displacement estimate {np.round(est, 2)} (truth {tuple(-x for x in tr)}, error {err:.2f} mm), NMI {q['nmi']:.3f}, "
          f"{'subcortical NCC %.3f, Dice %.3f, ' % (q['ncc_subcortex'], q['dice_mean']) if dom == 'norm' else ''}status {q['status']}")
errs = [s['error_mm'] for s in sens]
out = dict(
    coreg=dict(status=c['status'], nmi_header=c['nmi_header'], nmi=c['nmi'], residual_mm=c['residual']['magnitude_mm'], edges=c['edges']),
    norm=dict(status=n['status'], nmi=n['nmi'], ncc_subcortex=n['ncc_subcortex'], residual_subcortex_mm=n['residual_subcortex']['magnitude_mm'], edges=n['edges'],
              brain_dice=n['brain_dice'], jacobian=n['jacobian'], dice_mean=n['dice_mean'], dice={r['name']: round(r['dice'], 3) for r in n['dice']}),
    dice_recompute_max_abs_diff=dmax, val_dbs_reference_dice_mean=(ref_syn or {}).get('dice_mean'),
    sensitivity=sens, residual_error_mean_mm=float(np.mean(errs)), residual_error_max_mm=float(np.max(errs)),
    reg_secs=base['reg_secs'], qc_secs=base['qc_secs'])
json.dump(out, open(OUT, 'w'), indent=1)
print(f"residual-shift recovery: mean error {np.mean(errs):.2f} mm, max {np.max(errs):.2f} mm")
