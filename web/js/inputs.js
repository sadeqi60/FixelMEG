// Input routing: FIF / MAT / EEGLAB recordings, NIfTI / MGZ / DICOM MRI, and
// BIDS datasets (folder pick or drag-and-drop of a folder).
import * as EEG from './eeg.js';
import { $, S, eng, toast, kv, esc, job, record, resetRecipeFrom, modal, closeModal } from './core.js';
import * as A from './anat.js';

let UI = {};
export function init(ui) {
  UI = ui;
  dropzone($('drop-meg'), (items) => loadRecordingFiles(items.map(i => i.file)));
  dropzone($('drop-mri'), (items) => items.length === 1 && /\.(nii|nii\.gz|mgz|gz)$/i.test(items[0].file.name) ? loadMriFile(items[0].file) : loadDicom(items));
  dropzone($('drop-bids'), (items) => openBids(items));
  $('in-meg').addEventListener('change', (e) => e.target.files.length && loadRecordingFiles([...e.target.files]));
  $('in-mri').addEventListener('change', (e) => e.target.files[0] && loadMriFile(e.target.files[0]));
  $('in-dicom').addEventListener('change', (e) => loadDicom([...e.target.files].map(f => ({ path: f.name, file: f }))));
  $('in-dicom-dir').addEventListener('change', (e) => loadDicom([...e.target.files].map(f => ({ path: f.webkitRelativePath || f.name, file: f }))));
  $('in-bids').addEventListener('change', (e) => openBids([...e.target.files].map(f => ({ path: f.webkitRelativePath || f.name, file: f }))));
  $('in-events').addEventListener('change', (e) => e.target.files[0] && loadEventsTsv(e.target.files[0]));
  $('in-trans').addEventListener('change', async (e) => {
    const f = e.target.files[0]; if (!f) return;
    const b = new Uint8Array(await f.arrayBuffer());
    const r = await job('load trans', () => eng.json('load_trans', [b], null, [b.buffer]));
    toast(`trans loaded · median dig distance ${r.median_mm.toFixed(1)} mm`, 'ok');
    // read back the matrix through the engine's head->MRI transform
    S.transFile = f.name;
    toast('Use the coregistration step to inspect the alignment.');
  });
}

// ---------------------------------------------------------- drag & drop
async function entriesFromDrop(dt) {
  const out = [];
  const items = [...(dt.items || [])].map(i => i.webkitGetAsEntry?.()).filter(Boolean);
  if (!items.length) return [...dt.files].map(f => ({ path: f.name, file: f }));
  const walk = async (entry, prefix) => {
    if (entry.isFile) { const file = await new Promise((res, rej) => entry.file(res, rej)); out.push({ path: prefix + entry.name, file }); return; }
    const reader = entry.createReader();
    let batch;
    do {
      batch = await new Promise((res, rej) => reader.readEntries(res, rej));
      for (const e of batch) await walk(e, prefix + entry.name + '/');
    } while (batch.length);
  };
  for (const e of items) await walk(e, '');
  return out;
}
function dropzone(el, handler) {
  el.addEventListener('dragover', e => { e.preventDefault(); el.classList.add('over'); });
  el.addEventListener('dragleave', () => el.classList.remove('over'));
  el.addEventListener('drop', async e => {
    e.preventDefault(); el.classList.remove('over');
    const items = await entriesFromDrop(e.dataTransfer);
    if (items.length) handler(items);
  });
}

const fileRef = (f) => ({ name: f.name, size: f.size, modified: f.lastModified });

// ----------------------------------------------------------- recordings
const PRIMARY = ['vhdr', 'set', 'edf', 'bdf', 'fif', 'mat'];
const extOf = (f) => f.name.toLowerCase().split('.').pop();
/** Pick the main recording file among several (BrainVision and EEGLAB come in sets). */
export function loadRecordingFiles(files, opts = {}) {
  const main = PRIMARY.map(e => files.find(f => extOf(f) === e)).find(Boolean);
  if (!main) return toast('Choose a .fif, .mat, .set, .edf, .bdf or .vhdr file', true);
  return loadMegFile(main, { ...opts, companions: files.filter(f => f !== main) });
}

export async function loadMegFile(file, opts = {}) {
  const ext = extOf(file);
  const comp = opts.companions || [];
  const stem = file.name.replace(/\.[^.]+$/, '');
  const find = (...exts) => comp.find(f => exts.includes(extOf(f)) && f.name.replace(/\.[^.]+$/, '') === stem) || comp.find(f => exts.includes(extOf(f)));
  $('meg-meta').innerHTML = `<span class="note">reading ${esc(file.name)} (${(file.size / 1e6).toFixed(0)} MB)…</span>`;
  const buf = new Uint8Array(await file.arrayBuffer());
  let method, args, used = [];
  if (ext === 'fif') { method = 'load_fif'; args = [buf]; }
  else if (ext === 'mat') { method = 'load_mat'; args = [buf]; }
  else if (ext === 'edf' || ext === 'bdf') { method = 'load_edf'; args = [buf]; }
  else if (ext === 'set') {
    const fdt = find('fdt', 'dat');
    method = 'load_set'; args = [buf, fdt ? new Uint8Array(await fdt.arrayBuffer()) : null]; if (fdt) used.push(fdt);
  } else if (ext === 'vhdr') {
    const hdr = new TextDecoder('latin1').decode(buf);
    const named = (key) => (hdr.match(new RegExp('^' + key + '\\s*=\\s*(.+)$', 'mi')) || [])[1]?.trim();
    const df = named('DataFile'), mf = named('MarkerFile');
    const eeg = comp.find(f => f.name === df) || find('eeg', 'dat');
    if (!eeg) { $('meg-meta').innerHTML = `<span class="note">BrainVision needs the data file${df ? ' ' + esc(df) : ''} too: select or drop the .vhdr, .eeg and .vmrk files together.</span>`; throw toast('Select the .vhdr, .eeg and .vmrk files together', true); }
    const vm = comp.find(f => f.name === mf) || find('vmrk');
    used.push(eeg); if (vm) used.push(vm);
    method = 'load_brainvision'; args = [hdr, new Uint8Array(await eeg.arrayBuffer()), vm ? new TextDecoder('latin1').decode(await vm.arrayBuffer()) : null];
  } else throw toast(`Unsupported recording format .${ext}`, true);
  let r;
  try { r = await job(`load ${ext.toUpperCase()}`, () => eng.json(method, args, null, args.filter(a => a instanceof Uint8Array).map(a => a.buffer))); }
  catch (e) { $('meg-meta').innerHTML = `<span class="note">${esc(e.message || e)}</span>`; throw e; }
  if (!opts.keepRecipe) { S.recipe = S.recipe.filter(x => ['load_mri', 'load_dicom', 'segment', 'build_anatomy'].includes(x.op)); }
  S.eventLabels = opts.eventLabels || null;
  if (!opts.noRecord) record('load_meg', { file: fileRef(file), format: ext, companions: used.map(fileRef) });
  await UI.onRecordingLoaded(r, file.name);
  if (r.has_sensor_geometry === false && r.n_meg > 0) toast('This MAT file has no MEG sensor geometry: sensor-level analysis works, source imaging needs a FieldTrip grad structure.', true);
  return r;
}

export async function loadEventsTsv(file, opts = {}) {
  if (!S.info) return toast('Load the recording first', true);
  const txt = await file.text();
  const { events, labels } = parseEventsTsv(txt, S.info);
  const r = JSON.parse(await eng.call('set_events', [JSON.stringify(events)]));
  S.eventLabels = { ...(S.eventLabels || {}), ...labels };
  record('set_events', { events, labels, source: file.name });
  UI.renderEvents({ ...r, samples: events.map(e => e[0]), ids: events.map(e => e[1]), channel: file.name });
  if (!opts.quiet) toast(`${r.n} events loaded from ${file.name}`, 'ok');
  return r;
}
export function parseEventsTsv(txt, info) {
  const lines = txt.trim().split(/\r?\n/), hdr = lines[0].split('\t').map(h => h.trim());
  const ci = n => hdr.indexOf(n);
  const events = [], labels = {}, typeIds = {};
  for (const l of lines.slice(1)) {
    const c = l.split('\t');
    let id = +(c[ci('value')] ?? c[ci('trigger')]);
    const tt = ci('trial_type') >= 0 ? c[ci('trial_type')] : null;
    if (!isFinite(id) || ci('value') < 0) {
      if (!tt || tt === 'n/a') continue;
      id = typeIds[tt] ??= 1000 + Object.keys(typeIds).length;
    }
    // BIDS onsets (and 'sample') are relative to the start of the file; the engine uses absolute samples
    const on = +c[ci('onset')];
    const rel = isFinite(on) ? Math.round(on * info.sfreq) : +c[ci('sample')];
    if (isFinite(id) && isFinite(rel)) {
      events.push([rel + info.first_samp, id]);
      if (tt && tt !== 'n/a' && !labels[id]) labels[id] = tt;
    }
  }
  return { events, labels };
}

// ------------------------------------------------------------------ MRI
export async function loadMriFile(file, opts = {}) {
  $('mri-meta').innerHTML = `<span class="note">reading ${esc(file.name)}…</span>`;
  const buf = new Uint8Array(await file.arrayBuffer());
  const r = await job('load + conform MRI', () => eng.json('load_mri', [buf], null, [buf.buffer]));
  if (!opts.noRecord) { resetRecipeFrom(['load_mri', 'load_dicom', 'segment', 'build_anatomy', 'set_trans', 'inverse', 'connectivity']); record('load_mri', { file: fileRef(file) }); }
  S.landmarks = opts.landmarks || null;
  $('co-lm').disabled = !S.landmarks;
  await A.onMriLoaded(r, file.name);
  return r;
}

const SKIP = /\.(json|txt|tsv|csv|nii|gz|mgz|xml|html?|pdf|jpg|png|md|DS_Store)$/i;
export async function loadDicom(items, opts = {}) {
  const files = items.filter(x => !SKIP.test(x.path) && !/DICOMDIR$/i.test(x.path) && x.file.size > 132);
  if (!files.length) return toast('No DICOM files found', true);
  $('mri-meta').innerHTML = `<span class="note">reading ${files.length} DICOM files…</span>`;
  await eng.call('dicom_begin');
  const t0 = performance.now();
  let k = 0;
  // send in batches to limit message count
  for (let i = 0; i < files.length; i += 24) {
    const batch = [];
    for (const it of files.slice(i, i + 24)) batch.push([it.path, new Uint8Array(await it.file.arrayBuffer())]);
    await eng.call('dicom_add_many', [batch], null, batch.map(b => b[1].buffer));
    k += batch.length;
    $('mri-meta').innerHTML = `<span class="note">parsed ${k}/${files.length} DICOM files…</span>`;
  }
  const ser = JSON.parse(await eng.call('dicom_series'));
  if (!ser.series.length) { $('mri-meta').innerHTML = `<span class="note">No readable DICOM images. ${esc(ser.errors.slice(0, 3).join(' · '))}</span>`; return; }
  let uid = opts.series || ser.best;
  if (ser.series.length > 1 && !opts.series) uid = await pickSeries(ser);
  const r = await job('DICOM → volume', () => eng.json('dicom_finish', [uid || '']));
  r.ms = performance.now() - t0;
  if (!opts.noRecord) { resetRecipeFrom(['load_mri', 'load_dicom', 'segment', 'build_anatomy', 'set_trans', 'inverse', 'connectivity']); record('load_dicom', { n_files: files.length, series: uid, description: r.series?.description, first: files[0].path }); }
  S.landmarks = null; $('co-lm').disabled = true;
  await A.onMriLoaded(r, `DICOM · ${r.series?.description || uid?.slice(-12) || ''} (${r.series?.n_slices || files.length} slices)`);
  if (ser.errors.length) toast(`${ser.errors.length} files skipped (not DICOM images)`);
  return r;
}
function pickSeries(ser) {
  return new Promise((res) => {
    const body = modal('Choose a DICOM series', `<div class="bids-tree">${ser.series.map((s, i) => `<label><input type="radio" name="ser" value="${i}"${s.uid === ser.best ? ' checked' : ''}> ${esc(s.description || 'series')} <span class="note">${esc(s.modality)}</span><small>${s.n_slices} slices · ${s.cols}×${s.rows}</small></label>`).join('')}</div><button class="btn primary wide" id="ser-ok">Load series</button>`);
    body.querySelector('#ser-ok').onclick = () => { const i = +body.querySelector('input[name=ser]:checked').value; closeModal(); res(ser.series[i].uid); };
  });
}

// ----------------------------------------------------------------- BIDS
function entities(name) {
  const e = {}; name.replace(/(sub|ses|task|acq|run|proc|split|rec|space)-([a-zA-Z0-9]+)/g, (_, k, v) => { e[k] = v; return ''; });
  return e;
}
export function scanBids(items) {
  // normalise to dataset-relative paths
  const paths = items.map(x => x.path.replace(/\\/g, '/'));
  const descIdx = paths.findIndex(p => /(^|\/)dataset_description\.json$/.test(p));
  const root = descIdx >= 0 ? paths[descIdx].replace(/dataset_description\.json$/, '') : (paths[0].includes('/') ? paths[0].split('/')[0] + '/' : '');
  const files = items.map((x, i) => ({ ...x, rel: paths[i].startsWith(root) ? paths[i].slice(root.length) : paths[i] }));
  const by = (re) => files.filter(f => re.test(f.rel));
  const runs = [];
  for (const f of by(/(^|\/)(meg|eeg)\/[^/]+_(meg|eeg)\.(fif|mat|set|edf|bdf|vhdr)$/i)) {
    const base = f.rel.replace(/_(meg|eeg)\.(fif|mat|set|edf|bdf|vhdr)$/i, '');
    const e = entities(f.rel.split('/').pop());
    if (e.split && e.split !== '01') continue;
    const dir = f.rel.slice(0, f.rel.lastIndexOf('/') + 1);
    const baseNoSplit = base.replace(/_split-\d+/, '');
    const find = (suffix) => files.find(x => x.rel === baseNoSplit + suffix) || files.find(x => x.rel.startsWith(dir) && x.rel.endsWith(suffix) && entities(x.rel).run === e.run && entities(x.rel).task === e.task);
    const stem = f.rel.replace(/\.[^.]+$/, '');
    const companions = files.filter(x => x !== f && x.rel.startsWith(stem + '.') && /\.(eeg|vmrk|fdt|dat)$/i.test(x.rel));
    runs.push({ ...e, data: f, companions, events: find('_events.tsv'), channels: find('_channels.tsv'), electrodes: files.find(x => x.rel.startsWith(dir) && x.rel.endsWith('_electrodes.tsv')), coords: files.find(x => x.rel.startsWith(dir) && x.rel.endsWith('_coordsystem.json')), label: f.rel });
  }
  const anats = by(/(^|\/)anat\/[^/]+_T1w\.(nii|nii\.gz|mgz)$/i).map(f => ({ ...entities(f.rel.split('/').pop()), file: f, json: files.find(x => x.rel === f.rel.replace(/\.(nii|nii\.gz|mgz)$/i, '.json')) }));
  const dicoms = files.filter(f => /(^|\/)(dicom|sourcedata)\//i.test(f.rel) && /\.(dcm|ima)$/i.test(f.rel));
  const desc = descIdx >= 0 ? items[descIdx].file : null;
  return { root, runs, anats, dicoms, desc, n: files.length };
}

export async function openBids(items, preset = null) {
  const B = scanBids(items);
  if (!B.runs.length && !B.anats.length) {
    // maybe a plain DICOM folder
    if (items.some(x => /\.(dcm|ima)$/i.test(x.path) || !/\.[a-z0-9]{2,4}$/i.test(x.path))) return loadDicom(items);
    return toast('No BIDS MEG/EEG runs or T1w images found in this folder', true);
  }
  let name = 'BIDS dataset';
  if (B.desc) { try { name = JSON.parse(await B.desc.text()).Name || name; } catch (e) { } }
  S.bids = { name, items, B };
  $('bids-meta').innerHTML = kv('dataset', esc(name)) + kv('runs', B.runs.length) + kv('T1w', B.anats.length) + kv('files', B.n);
  $('drop-bids').classList.add('loaded');
  if (preset) return loadBidsSelection(preset);
  const subs = [...new Set([...B.runs.map(r => r.sub), ...B.anats.map(a => a.sub)])];
  const body = modal(`${name}`, `<p class="note">${B.runs.length} recordings · ${B.anats.length} T1w images · ${subs.length} subjects</p>
    <div class="bids-tree">${B.runs.map((r, i) => `<label><input type="radio" name="run" value="${i}"${i === 0 ? ' checked' : ''}> sub-${esc(r.sub)}${r.ses ? ' · ses-' + esc(r.ses) : ''} · ${esc(r.task || '')}${r.run ? ' · run-' + esc(r.run) : ''}
      <small>${(r.data.file.size / 1e6).toFixed(0)} MB${r.events ? ' · events' : ''}${r.channels ? ' · channels' : ''}</small></label>`).join('') || '<p class="hint">No MEG/EEG recordings.</p>'}</div>
    <div class="checks"><label><input type="checkbox" id="b-t1" checked ${B.anats.length ? '' : 'disabled'}> load the subject's T1w</label><label><input type="checkbox" id="b-ev" checked> events.tsv</label><label><input type="checkbox" id="b-bad" checked> bad channels</label><label><input type="checkbox" id="b-lm" checked> landmark coregistration</label></div>
    <button class="btn primary wide" id="b-ok">Load selection</button>`);
  body.querySelector('#b-ok').onclick = () => {
    const ri = +(body.querySelector('input[name=run]:checked')?.value ?? -1);
    const run = B.runs[ri];
    const sel = { run: run ? run.label : null, sub: run?.sub || B.anats[0]?.sub, t1: body.querySelector('#b-t1').checked, events: body.querySelector('#b-ev').checked, bads: body.querySelector('#b-bad').checked, landmarks: body.querySelector('#b-lm').checked };
    closeModal(); loadBidsSelection(sel);
  };
}

export async function loadBidsSelection(sel) {
  const B = S.bids.B;
  const run = B.runs.find(r => r.label === sel.run);
  S.recipe = [];
  if (run) {
    await loadMegFile(run.data.file, { noRecord: true, keepRecipe: true, companions: (run.companions || []).map(c => c.file) });
    record('load_bids', { dataset: S.bids.name, ...sel, subject: 'sub-' + run.sub, session: run.ses ? 'ses-' + run.ses : '', task: run.task, run: run.run ? 'run-' + run.run : '', meg: run.data.rel, size: run.data.file.size });
    if (sel.bads && run.channels) {
      const txt = await run.channels.file.text(), lines = txt.trim().split(/\r?\n/), hdr = lines[0].split('\t');
      const ni = hdr.indexOf('name'), si = hdr.indexOf('status');
      const bads = si >= 0 ? lines.slice(1).map(l => l.split('\t')).filter(c => c[si] === 'bad').map(c => c[ni]) : [];
      if (bads.length) { await eng.call('set_bads', [JSON.stringify(bads)]); S.info.bads = bads; bads.forEach(b => { const c = S.info.channels.find(x => x.name === b); if (c) c.bad = true; }); record('set_bads', { bads }); toast(`${bads.length} bad channels from channels.tsv`); }
    }
    if (sel.events && run.events) await loadEventsTsv(run.events.file, { quiet: true });
    if (run.electrodes && S.info?.n_eeg) {
      try {
        let fid = null, unit = null;
        if (run.coords) { const j = JSON.parse(await run.coords.file.text()); fid = j.AnatomicalLandmarkCoordinates || null; unit = j.EEGCoordinateUnits || null; }
        await EEG.loadElectrodes(run.electrodes.file, { fiducials: fid, unit });
      } catch (e) { console.warn('electrodes.tsv not applied', e); }
    }
    UI.setDataset(`${S.bids.name} · sub-${run.sub}${run.ses ? ' · ses-' + run.ses : ''} · ${run.task || ''}${run.run ? ' · run-' + run.run : ''}`);
  }
  if (sel.t1) {
    const an = B.anats.find(a => a.sub === sel.sub) || B.anats[0];
    if (an) {
      let lm = null;
      if (an.json && sel.landmarks) {
        try { const j = JSON.parse(await an.json.file.text()); lm = j.AnatomicalLandmarkCoordinates || null; } catch (e) { }
      }
      await loadMriFile(an.file.file, { noRecord: true, landmarks: lm });
      record('load_bids_t1', { t1: an.file.rel, landmarks: !!lm });
      if (lm) toast('BIDS anatomical landmarks found: coregister with them in step 5 once the anatomy is built.', 'ok');
    }
  }
}
