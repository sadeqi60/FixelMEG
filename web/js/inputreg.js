// Every input fixelMEG accepts, per category: whether it is required, optional or
// an alternative, the formats, and which part of the pipeline uses it. The
// registry drives the hover explanations on every file control and the
// "Inputs" checklist on the Data page (with live status).
import { $, S, eng, toast, esc, kv, job, record } from './core.js';

S.inputsLoaded = S.inputsLoaded || {};

const STEP = { 1: 'Data', 2: 'Preprocess', 3: 'Evoked', 4: 'MRI', 5: 'Coreg', 6: 'Source', 7: 'Connectivity', 8: 'States', 9: 'Sleep', 10: 'Analyses', 11: 'fMRI', 12: 'Multimodal', 13: 'Report', D: 'DBS' };

/** need: 'required' | 'optional' | 'alternative'. ids: file inputs (first = the one the Load button opens). */
export const INPUTS = [
  { key: 'rec', cat: 'Recording', name: 'MEG / EEG recording', need: 'required', needFor: 'steps 1–3 and 5–10', ids: ['in-meg'], drop: 'drop-meg',
    formats: ['.fif (MEGIN/Elekta, MNE raw)', '.mat (FieldTrip, Brainstorm, matrix)', '.set + .fdt (EEGLAB)', '.edf / .bdf (EDF+, BioSemi)', '.vhdr + .eeg + .vmrk (BrainVision)'],
    purpose: 'The sensor time series with channel names and types, sampling rate, sensor geometry and digitized head points. Everything from filtering and ICA to source imaging and connectivity starts here; FIF files also bring the SSP projectors and the device→head transform used by coregistration and the forward model.',
    steps: [1, 2, 3, 5, 6, 7, 8, 9, 10], status: () => S.info ? `${S.fileName || 'loaded'} · ${S.info.n_channels ?? S.info.channels?.length} ch` : null },
  { key: 'bids', cat: 'Recording', name: 'BIDS dataset', need: 'alternative', needFor: 'instead of picking files one by one', ids: ['in-bids'], drop: 'drop-bids',
    formats: ['folder: sub-*/[ses-*]/meg|eeg|anat', '*_meg.fif, *_eeg.edf/.vhdr/.set', '*_events.tsv, *_channels.tsv', '*_T1w.nii[.gz] + .json'],
    purpose: 'Loads the recording, its events, its bad channels, the subject\'s T1w image and its anatomical landmarks together, for the subject, session and run you pick.',
    steps: [1, 3, 4, 5], status: () => S.bids ? S.bids.name : null },
  { key: 'events', cat: 'Recording', name: 'Events table', need: 'optional', needFor: 'when the trigger channel is missing', ids: ['in-events'],
    formats: ['events.tsv (onset, duration, trial_type / value)'],
    purpose: 'Defines the trials when the stimulus channel is missing or incomplete. Used to cut epochs and average evoked responses (step 3), and by ERP measures, cluster tests and decoding (step 10). Without it, events are read from the STI channel.',
    steps: [3, 10] },
  { key: 'bads', cat: 'Recording', name: 'Bad channels', need: 'optional', needFor: 'to exclude broken sensors', ids: ['in-badch'],
    formats: ['channels.tsv (BIDS: name, status = bad)', '.txt (one channel name per line)'],
    purpose: 'Marks channels as bad so they are left out of ICA, the noise covariance, the forward and inverse models and the topographies.',
    steps: [2, 3, 6], status: () => S.info?.bads?.length ? `${S.info.bads.length} bad` : null },
  { key: 'er', cat: 'Recording', name: 'Empty-room recording', need: 'optional', needFor: 'MEG source imaging of resting state', ids: ['in-er'],
    formats: ['.fif (same system, same sampling rate)'],
    purpose: 'Sensor noise recorded without a subject. Its covariance (filtered like the data, regularized like the baseline) whitens the data for MNE, dSPM, sLORETA, eLORETA and LCMV in step 6 instead of the pre-stimulus baseline — the better choice for resting-state data or short baselines.',
    steps: [6, 7, 8] },
  { key: 'elec', cat: 'Recording', name: 'Electrode positions (EEG)', need: 'optional', needFor: 'EEG with measured positions', ids: ['in-elec'],
    formats: ['electrodes.tsv (BIDS)', '.txt / .csv (name x y z)', '.elc', '.xyz'],
    purpose: 'Places the EEG electrodes on the scalp for topographies, coregistration and the 3-layer BEM EEG forward model. Without it a standard montage is used.',
    steps: [1, 5, 6] },
  { key: 'hyp', cat: 'Recording', name: 'Hypnogram', need: 'optional', needFor: 'stage-wise sleep statistics', ids: ['in-hyp'],
    formats: ['EDF+ annotations', '.txt / .csv / .tsv (one stage per epoch)'],
    purpose: 'Scored sleep stages for the Sleep step: stage statistics, the hypnogram and stage-specific spindle and slow-wave detection. Without it, events are detected over the whole recording.',
    steps: [9] },
  { key: 'group', cat: 'Recording', name: 'More subjects (group)', need: 'optional', needFor: 'group statistics', ids: ['an-gr-files'],
    formats: ['same formats as the recording'],
    purpose: 'Additional recordings processed with the same pipeline and added to the group store for the paired cluster permutation test across subjects (step 10).',
    steps: [10] },
  { key: 't1', cat: 'Anatomy', name: 'T1-weighted MRI', need: 'required', needFor: 'steps 4–8, 11, 12', ids: ['in-mri', 'in-dicom', 'in-dicom-dir'], drop: 'drop-mri',
    formats: ['.nii / .nii.gz', '.mgz', 'DICOM files or folder (uncompressed, deflate, RLE, lossless JPEG)'],
    purpose: 'Conformed to 256³ at 1 mm and segmented by brainchop into 104 regions. It then gives the head, skull and cortical surfaces, the BEM forward model, the mixed cortical/subcortical source space and every atlas used for region tables, connectivity and the 2×2 brain views.',
    steps: [4, 5, 6, 7, 8, 11, 12], status: () => S.hasMri ? 'loaded' : null },
  { key: 'trans', cat: 'Anatomy', name: 'Coregistration transform', need: 'optional', needFor: 'to skip automatic coregistration', ids: ['in-trans'],
    formats: ['-trans.fif (MNE)'],
    purpose: 'A ready-made head↔MRI transform. Step 5 then uses it instead of fitting the digitized head shape to the MRI scalp.',
    steps: [5, 6], status: () => S.transFile || null },
  { key: 'lm', cat: 'Anatomy', name: 'Anatomical landmarks', need: 'optional', needFor: 'landmark coregistration', ids: ['in-lm'],
    formats: ['BIDS *_T1w.json or *_coordsystem.json with AnatomicalLandmarkCoordinates (NAS, LPA, RPA)'],
    purpose: 'Nasion and preauricular points on the MRI. Step 5 aligns them with the digitized fiducials (“From landmarks”), a robust start for coregistration.',
    steps: [5], status: () => S.landmarks ? Object.keys(S.landmarks).join(', ') : null },
  { key: 'fs', cat: 'Anatomy', name: 'FreeSurfer subject files', need: 'optional', needFor: 'your own FreeSurfer reconstruction', ids: ['in-fs', 'in-fs-dir'],
    formats: ['surf/?h.white, ?h.pial, ?h.inflated', '?h.curv, ?h.sulc, ?h.thickness, ?h.area', '*.mgh / *.mgz per-vertex overlays', 'label/?h.*.annot, *.label'],
    purpose: 'Read in Rust with neuroformats-rs and shown in the FreeSurfer view of step 4 (2×2 lateral/medial) with curvature, thickness or atlas colours; the annotation colour table feeds a region table with mean morphometry. Not needed by the pipeline: brainchop replaces FreeSurfer.',
    steps: [4], status: () => S.fs?.items?.length ? `${S.fs.items.length} files` : null },
  { key: 'bold', cat: 'fMRI', name: 'BOLD series', need: 'required', needFor: 'steps 11 and 12', ids: ['in-bold'],
    formats: ['4D .nii / .nii.gz', 'optional _bold.json (RepetitionTime, SliceTiming)', 'optional _events.tsv'],
    purpose: 'The functional series for motion correction, smoothing, the first-level GLM and resting-state connectivity (step 11), and the fMRI-weighted MEG inverse and MEG/fMRI network comparison (step 12).',
    steps: [11, 12], status: () => S.fmri?.info ? `${S.fmri.info.name} · ${S.fmri.info.nt} vols` : null },
  { key: 'fmev', cat: 'fMRI', name: 'fMRI events', need: 'optional', needFor: 'task GLM', ids: ['in-fm-events'],
    formats: ['events.tsv (onset, duration, trial_type)'],
    purpose: 'Task timing for the GLM design matrix (one regressor per trial type convolved with the canonical HRF). Not needed for resting-state analysis.',
    steps: [11] },
  { key: 'dbspost', cat: 'DBS', name: 'Post-op CT or MRI', need: 'required', needFor: 'the DBS page', ids: ['in-dbs-post'],
    formats: ['.nii / .nii.gz / .mgz (CT in Hounsfield units)'],
    purpose: 'The image showing the implanted electrodes. It is co-registered rigidly to the pre-op T1 (with skull); the metal artefact (CT) or susceptibility void (MRI) gives the electrode trajectories, and the CT marker artefact gives the rotation of directional leads.',
    steps: ['D'], status: () => S.dbs?.post ? S.dbs.post : null },
  { key: 'dbspre', cat: 'DBS', name: 'Pre-op T1', need: 'alternative', needFor: 'instead of the session T1', ids: ['in-dbs-pre', 'in-dbs-brain'],
    formats: ['.nii / .nii.gz / .mgz', 'optional skull-stripped copy in the same space'],
    purpose: 'The planning T1. Normalisation to MNI152 uses the skull-stripped brain (from the MRI page segmentation, or a file you give); co-registration of the post-op image uses the T1 with skull.',
    steps: ['D'] },
  { key: 'session', cat: 'Session', name: 'fixelMEG session', need: 'optional', needFor: 'to reopen an analysis', ids: ['in-session'],
    formats: ['.json saved by fixelMEG'],
    purpose: 'Re-runs the saved pipeline (steps, parameters, segmentation), restores the views, pinned annotations and report choices. The original data files are asked for again.',
    steps: [13] },
];

const tipFor = (it) => ({
  tip: esc(it.purpose),
  title: `${esc(it.name)} <span class="badge ${it.need === 'required' ? 'req' : it.need === 'alternative' ? 'alt' : 'opt'}">${it.need}</span>`,
  meta: `<b>Formats</b> ${it.formats.map(esc).join(' · ')}<br><b>Used in</b> ${it.steps.map(n => `${n} ${STEP[n]}`).join(', ')}`,
});
function setTip(el, it) { const t = tipFor(it); el.dataset.tip = t.tip; el.dataset.tipTitle = t.title; el.dataset.tipMeta = t.meta; }

export function initInputRegistry() {
  // hover explanations on every file control (its label or drop zone)
  for (const it of INPUTS) {
    for (const id of it.ids) { const inp = $(id); const lab = inp?.closest('label'); if (lab) setTip(lab, it); }
    if (it.drop && $(it.drop)) setTip($(it.drop).querySelector('h3') || $(it.drop), it);
  }
  // remember what was chosen through each control (capture phase: before handlers clear the input)
  document.addEventListener('change', (e) => {
    const t = e.target; if (t.type !== 'file' || !t.files?.length) return;
    const it = INPUTS.find(x => x.ids.includes(t.id)); if (!it) return;
    S.inputsLoaded[it.key] = [...t.files].slice(0, 3).map(f => f.name).join(', ') + (t.files.length > 3 ? ` +${t.files.length - 3}` : '');
    setTimeout(renderChecklist, 400);
  }, true);
  document.addEventListener('inputs-changed', () => renderChecklist());
  $('in-er').addEventListener('change', (e) => { const f = e.target.files[0]; e.target.value = ''; if (f) loadEmptyRoom(f).catch(() => { }); });
  $('in-badch').addEventListener('change', (e) => { const f = e.target.files[0]; e.target.value = ''; if (f) loadBadChannels(f).catch(err => toast(String(err.message || err), true)); });
  $('in-lm').addEventListener('change', (e) => { const f = e.target.files[0]; e.target.value = ''; if (f) loadLandmarks(f).catch(err => toast(String(err.message || err), true)); });
  renderChecklist();
  setInterval(() => { if ($('view-data')?.classList.contains('active')) renderChecklist(); }, 3000);
}

let lastHtml = '';
export function renderChecklist() {
  const el = $('inputs-check'); if (!el) return;
  const cats = [...new Set(INPUTS.map(i => i.cat))];
  let nReq = 0, nReqOk = 0;
  const rows = cats.map(cat => {
    const items = INPUTS.filter(i => i.cat === cat).map(it => {
      const st = it.status?.() || S.inputsLoaded[it.key] || null;
      if (it.need === 'required') { nReq++; if (st) nReqOk++; }
      const t = tipFor(it);
      return `<div class="inp-row${st ? ' ok' : ''}" data-tip="${t.tip}" data-tip-title="${t.title.replace(/"/g, '&quot;')}" data-tip-meta="${t.meta.replace(/"/g, '&quot;')}">
        <span class="inp-dot" aria-label="${st ? 'loaded' : 'not loaded'}"></span>
        <div class="inp-main"><div class="inp-name">${esc(it.name)} <span class="badge ${it.need === 'required' ? 'req' : it.need === 'alternative' ? 'alt' : 'opt'}">${it.need}</span></div>
          <div class="inp-sub">${st ? `<b>${esc(st)}</b>` : esc(it.needFor)}</div>
          <div class="inp-fmt">${it.formats.slice(0, 4).map(f => `<span class="chip">${esc(f.split(' (')[0])}</span>`).join('')}${it.formats.length > 4 ? `<span class="chip dim">+${it.formats.length - 4}</span>` : ''}</div></div>
        <div class="inp-steps">${it.steps.map(n => `<i title="${STEP[n]}">${n}</i>`).join('')}</div>
        <button class="btn tiny ghost" data-open="${it.ids[0]}">${st ? 'Replace' : 'Load'}</button>
      </div>`;
    }).join('');
    return `<div class="inp-cat"><div class="inp-cat-h">${esc(cat)}</div>${items}</div>`;
  }).join('');
  const html = `<div class="inp-grid">${rows}</div>`;
  if (html !== lastHtml) {
    lastHtml = html; el.innerHTML = html;
    el.querySelectorAll('[data-open]').forEach(b => b.onclick = (e) => { e.stopPropagation(); $(b.dataset.open)?.click(); });
  }
  const n = $('inputs-note'); if (n) n.textContent = `${nReqOk} of ${nReq} required inputs loaded · hover any input for what it is used for`;
}

// ------------------------------------------------------------ new loaders
export async function loadEmptyRoom(file) {
  if (!S.info) { toast('Load the MEG recording first', true); throw new Error('no recording'); }
  const buf = new Uint8Array(await file.arrayBuffer());
  const r = await job('empty-room covariance', () => eng.json('load_empty_room', [buf], null, [buf.buffer]));
  S.emptyRoom = { name: file.name, ...r };
  S.inputsLoaded.er = `${file.name} · ${r.n_channels} ch · ${r.duration_s.toFixed(0)} s`;
  record('load_empty_room', { file: { name: file.name, size: file.size }, n_channels: r.n_channels });
  $('er-out') && ($('er-out').innerHTML = kv('channels', r.n_channels) + kv('duration', r.duration_s.toFixed(1) + ' s') + kv('segments', r.n_segments) + kv('filter', esc(r.filter)) + (r.missing.length ? kv('missing', r.missing.length) : ''));
  toast(`Empty-room noise covariance from ${r.n_channels} channels (${r.duration_s.toFixed(0)} s) will be used for source imaging`, 'ok');
  renderChecklist();
  return r;
}
export async function loadBadChannels(file) {
  if (!S.info) throw new Error('Load the recording first');
  const txt = await file.text(), lines = txt.trim().split(/\r?\n/);
  let bads;
  const hdr = lines[0].split('\t');
  if (hdr.includes('name') && hdr.includes('status')) {
    const ni = hdr.indexOf('name'), si = hdr.indexOf('status');
    bads = lines.slice(1).map(l => l.split('\t')).filter(c => (c[si] || '').trim() === 'bad').map(c => c[ni].trim());
  } else bads = lines.map(l => l.trim()).filter(l => l && !l.startsWith('#'));
  const known = new Set(S.info.channels.map(c => c.name));
  bads = bads.filter(b => known.has(b));
  await eng.call('set_bads', [JSON.stringify(bads)]);
  S.info.bads = bads; S.info.channels.forEach(c => { c.bad = bads.includes(c.name); });
  record('set_bads', { bads, source: file.name });
  S.inputsLoaded.bads = `${bads.length} from ${file.name}`;
  toast(`${bads.length} bad channel${bads.length === 1 ? '' : 's'} marked from ${file.name}`, 'ok');
  document.dispatchEvent(new CustomEvent('bads-changed'));
  renderChecklist();
}
export async function loadLandmarks(file) {
  const j = JSON.parse(await file.text());
  const lm = j.AnatomicalLandmarkCoordinates || j.anatomicalLandmarkCoordinates;
  if (!lm) throw new Error(`${file.name} has no AnatomicalLandmarkCoordinates`);
  S.landmarks = lm; $('co-lm').disabled = !S.landmarks;
  S.inputsLoaded.lm = `${Object.keys(lm).join(', ')} from ${file.name}`;
  record('load_landmarks', { file: file.name, landmarks: lm });
  toast(`Landmarks ${Object.keys(lm).join(', ')} loaded: use “From landmarks” in step 5`, 'ok');
  renderChecklist();
}
