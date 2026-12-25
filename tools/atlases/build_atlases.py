"""Build the MNI atlas library shipped with FixelFellow (web/atlases/) and the
MNI reference centroids used for subject -> MNI registration
(crates/fxcore/src/mni_ref.json).

Sources (downloaded once into SRC, see README.md in this folder):
  TemplateFlow tpl-MNI152NLin2009cAsym (FreeSurfer aparc+aseg of the template,
  Schaefer 2018, Harvard-Oxford, MIAL thalamic nuclei, MASSP 2.0) and the
  DiedrichsenLab cerebellar_atlases collection (Diedrichsen 2009 lobules,
  Buckner 2011 networks).
Every volume is cropped to its labelled bounding box and stored as an
8/16-bit NIfTI with its own MNI affine; the app registers the subject to MNI
from the brainchop labels and samples these volumes.
usage: python build_atlases.py SRC OUT_WEB OUT_REF
"""
import colorsys, json, os, sys
import numpy as np, nibabel as nib

SRC, OUT, REF = sys.argv[1], sys.argv[2], sys.argv[3]
T = 'tpl-MNI152NLin2009cAsym'
os.makedirs(OUT, exist_ok=True)


def tsv(path):
    rows = [l.rstrip('\n').split('\t') for l in open(path) if l.strip()]
    head = rows[0]
    return [dict(zip(head, r)) for r in rows[1:]]


def hexrgb(h):
    h = h.lstrip('#')
    return [int(h[i:i + 2], 16) for i in (0, 2, 4)]


def golden_colors(n, s=0.62, v=0.93):
    out, h = [], 0.07
    for i in range(n):
        h = (h + 0.618033988749895) % 1.0
        r, g, b = colorsys.hsv_to_rgb(h, s + 0.25 * ((i % 3) / 2), v - 0.12 * ((i // 3) % 2))
        out.append([int(r * 255), int(g * 255), int(b * 255)])
    return out


def hemi_of(name):
    n = name.lower()
    if n.startswith(('lh', 'left')) or '_lh_' in n or ' lh ' in n or n.startswith('thal-lh') or 'left' in n.split()[:1]:
        return 0
    if n.startswith(('rh', 'right')) or '_rh_' in n or n.startswith('thal-rh'):
        return 1
    return 2


def save(aid, data, affine, labels, meta):
    """labels: list of (value, name, rgb, hemi). Crops to the labelled box."""
    keep = {v for v, *_ in labels}
    data = np.where(np.isin(data, list(keep)), data, 0)
    nz = np.argwhere(data > 0)
    lo, hi = nz.min(0), nz.max(0) + 1
    crop = data[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    aff = affine.copy()
    aff[:3, 3] = affine[:3, :3] @ lo + affine[:3, 3]
    dt = np.uint8 if max(keep) < 256 else np.uint16
    img = nib.Nifti1Image(crop.astype(dt), aff)
    img.header.set_data_dtype(dt)
    img.header['descrip'] = aid.encode()[:79]
    fn = f'{aid}.nii.gz'
    nib.save(img, os.path.join(OUT, fn))
    present = set(np.unique(crop).tolist())
    meta.update(id=aid, file=fn, labels=[dict(value=int(v), name=n, color=c, hemi=h) for v, n, c, h in labels if v in present])
    print(f'{aid:22s} {len(meta["labels"]):4d} labels  {crop.shape}  {os.path.getsize(os.path.join(OUT, fn)) / 1024:.0f} KB')
    return meta


def load(path):
    im = nib.load(path)
    return np.asarray(im.dataobj).astype(np.int32), im.affine


index = []
TF = 'TemplateFlow tpl-MNI152NLin2009cAsym'

# ------------------------------------------------------------ Schaefer 2018
for n in (100, 200, 400):
    for k in (7, 17):
        d, a = load(f'{SRC}/{T}_res-01_atlas-Schaefer2018_desc-{n}Parcels{k}Networks_dseg.nii.gz')
        rows = tsv(f'{SRC}/{T}_atlas-Schaefer2018_desc-{n}Parcels{k}Networks_dseg.tsv')
        labs = []
        for r in rows:
            nm = r['name'].replace(f'{k}Networks_', '').replace('_', ' ')
            labs.append((int(r['index']), nm, hexrgb(r['color']), 0 if nm.startswith('LH') else 1))
        index.append(save(f'schaefer{n}_{k}n', d, a, labs, dict(
            name=f'Schaefer 2018 · {n} parcels · {k} networks', group='cortical', restrict='cortex', space='MNI152NLin2009cAsym',
            license='MIT', citation='Schaefer A. et al. (2018) Cereb Cortex 28:3095. Templates: ' + TF)))
        # Yeo networks merged from the 400-parcel version
        if n == 400:
            nets = []
            for v, nm, c, h in labs:
                net = nm.split(' ')[1]
                key = (h, net)
                if key not in [x[0] for x in nets]:
                    nets.append((key, [], []))
                e = [x for x in nets if x[0] == key][0]
                e[1].append(v); e[2].append(c)
            out = np.zeros_like(d)
            nl = []
            for i, ((h, net), vals, cols) in enumerate(sorted(nets, key=lambda x: (x[0][0], [y[0][1] for y in nets].index(x[0][1])))):
                out[np.isin(d, vals)] = i + 1
                nl.append((i + 1, f'{"LH" if h == 0 else "RH"} {net}', [int(np.median([c[j] for c in cols])) for j in range(3)], h))
            index.append(save(f'yeo{k}', out, a, nl, dict(
                name=f'Yeo 2011 · {k} networks (from Schaefer 400)', group='cortical', restrict='cortex', space='MNI152NLin2009cAsym',
                license='MIT', citation='Yeo BTT et al. (2011) J Neurophysiol 106:1125; Schaefer A. et al. (2018). Templates: ' + TF)))

# --------------------------------------------------------- Harvard-Oxford
d, a = load(f'{SRC}/{T}_res-01_atlas-HOCPAL_desc-th25_dseg.nii.gz')
rows = tsv(f'{SRC}/{T}_atlas-HOCPAL_dseg.tsv')
cols = golden_colors(len(rows) // 2 + 1)
labs = []
for i, r in enumerate(rows):
    nm = r['name']
    h = 0 if nm.startswith('Left') else 1
    labs.append((int(r['index']), nm, cols[i // 2] if h == 0 else [int(x * 0.85) for x in cols[i // 2]], h))
index.append(save('ho_cortical', d, a, labs, dict(name='Harvard-Oxford cortical (lateralized, 96)', group='cortical', restrict='cortex',
                                                 space='MNI152NLin2009cAsym', license='CC BY-SA 4.0',
                                                 citation='Desikan RS et al. (2006); Makris N et al. (2006); FSL Harvard-Oxford atlas, thr 25%. ' + TF)))
d, a = load(f'{SRC}/{T}_res-01_atlas-HOSPA_desc-th25_dseg.nii.gz')
rows = tsv(f'{SRC}/{T}_atlas-HOSPA_dseg.tsv')
base = {'Thalamus': [0, 118, 14], 'Caudate': [122, 186, 220], 'Putamen': [236, 13, 176], 'Pallidum': [12, 48, 255], 'Brain-Stem': [119, 159, 176],
        'Hippocampus': [220, 216, 20], 'Amygdala': [103, 255, 255], 'Accumbens': [255, 165, 0]}
labs = []
for r in rows:
    nm = r['name']
    key = [k for k in base if k.replace('-', ' ').lower() in nm.replace('-', ' ').lower()]
    if not key:
        continue  # white matter, cortex, ventricles
    h = 0 if nm.startswith('Left') else 1 if nm.startswith('Right') else 2
    c = base[key[0]]
    labs.append((int(r['index']), nm, c if h != 1 else [int(x * 0.85) for x in c], h))
index.append(save('ho_subcortical', d, a, labs, dict(name='Harvard-Oxford subcortical (15)', group='subcortical', restrict='deep',
                                                    space='MNI152NLin2009cAsym', license='CC BY-SA 4.0',
                                                    citation='Desikan RS et al. (2006); FSL Harvard-Oxford atlas, thr 25%. ' + TF)))

# ------------------------------------------------------ thalamic nuclei
d, a = load(f'{SRC}/{T}_res-01_atlas-MIAL67ThalamicNuclei_dseg.nii.gz')
rows = tsv(f'{SRC}/{T}_atlas-MIAL67ThalamicNuclei_dseg.tsv')
labs = [(int(r['index']), r['name'].replace('thal-', '').replace('-', ' '), hexrgb(r['color']) if int(r['index']) < 8 else [int(x * 0.8) for x in hexrgb(r['color'])],
         0 if '-lh-' in r['name'] else 1) for r in rows]
index.append(save('thalamic_nuclei', d, a, labs, dict(name='Thalamic nuclei (MIAL, 14)', group='subcortical', restrict='deep', space='MNI152NLin2009cAsym',
                                                     license='CC BY-SA 4.0', citation='Najdenovska E. et al. (2018) Sci Data 5:180270. ' + TF)))

# ------------------------------------------------------------ MASSP 2.0
d, a = load(f'{SRC}/{T}_res-01_atlas-MASSP20_dseg.nii.gz')
rows = tsv(f'{SRC}/{T}_res-01_atlas-MASSP20_dseg.tsv')
skip = ('ventricle', 'capsule', 'fornix')
rows = [r for r in rows if not any(s in r['name'] for s in skip)]
cols = golden_colors(len(rows))
labs = [(int(r['index']), r['name'].replace('-', ' '), cols[i], hemi_of(r['name'])) for i, r in enumerate(rows)]
index.append(save('massp', d, a, labs, dict(name='MASSP 2.0 subcortical nuclei', group='subcortical', restrict='deep', space='MNI152NLin2009cAsym',
                                           license='CC BY 4.0', citation='Bazin P-L, Alkemade A. et al. (2020, 2025) MASSP. ' + TF)))

# ------------------------------------------------------------ cerebellum
CER = f'{SRC}/cer'
d, a = load(f'{CER}/Diedrichsen_2009/atl-Anatom_space-MNISym_dseg.nii')
rows = tsv(f'{CER}/Diedrichsen_2009/atl-Anatom.tsv')
labs = [(int(r['index']), r['name'].replace('_', ' '), hexrgb(r['color']), 0 if r['name'].startswith('Left') else 1 if r['name'].startswith('Right') else 2) for r in rows]
index.append(save('cereb_lobules', d, a, labs, dict(name='Cerebellar lobules & nuclei (Diedrichsen 2009)', group='cerebellum', restrict='cerebellum',
                                                   space='MNI152NLin2009cSym', license='CC BY-SA 4.0 (as distributed with FSL)',
                                                   citation='Diedrichsen J. et al. (2009) NeuroImage 46:39; (2011) NeuroImage 54:1786. github.com/DiedrichsenLab/cerebellar_atlases')))
for k in (7, 17):
    d, a = load(f'{CER}/Buckner_2011/atl-Buckner{k}_space-MNI_dseg.nii')
    rows = tsv(f'{CER}/Buckner_2011/atl-Buckner{k}.tsv')
    labs = [(int(r['index']), f'Network {int(r["index"])}', hexrgb(r['color']), 2) for r in rows]
    index.append(save(f'buckner{k}', d, a, labs, dict(name=f'Cerebellar networks (Buckner 2011, {k})', group='cerebellum', restrict='cerebellum',
                                                     space='MNI152NLin6Asym', license='research use, cite Buckner et al. (2011)',
                                                     citation=f'Buckner RL et al. (2011) J Neurophysiol 106:2322. github.com/DiedrichsenLab/cerebellar_atlases')))

json.dump(dict(version=1, atlases=index), open(os.path.join(OUT, 'index.json'), 'w'), indent=1)

# -------------------------------------- MNI reference centroids (aparc+aseg)
d, a = load(f'{SRC}/{T}_res-01_seg-aparcaseg_dseg.nii.gz')
ctx = [1, 2, 3] + list(range(5, 36))
fs = [None] + [1000 + i for i in ctx] + [2000 + i for i in ctx] + [10, 49, 11, 50, 12, 51, 13, 52, 17, 53, 18, 54, 26, 58, 28, 60, 2, 41, 4, 5, 43, 44, 14, 15, 24, 16, 7, 46, 8, 47, 251, 252, 253, 254, 255]
assert len(fs) == 104
ref = {}
for i, f in enumerate(fs):
    if f is None:
        continue
    ijk = np.argwhere(d == f)
    if len(ijk) < 30:
        continue
    xyz = (a[:3, :3] @ ijk.T).T + a[:3, 3]
    ref[i] = [round(float(v), 3) for v in xyz.mean(0)] + [int(len(ijk))]
json.dump(dict(space='MNI152NLin2009cAsym', source='TemplateFlow seg-aparcaseg (FreeSurfer on the template)', centroids=ref), open(REF, 'w'))
print('reference centroids:', len(ref))
