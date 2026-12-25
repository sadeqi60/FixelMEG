// Session save / restore. A session file is JSON: the recorded pipeline
// (inputs + every processing step with its parameters), UI state, figure
// zoom and annotations, linked selections, key results, and (optionally) the
// brainchop segmentation so restoring skips the slowest step. Input data files
// are referenced by name and size and re-selected on restore (they can be GBs).
import * as SLP from './sleep.js';
import * as EEG from './eeg.js';
import { $, S, eng, toast, esc, modal, closeModal, job } from './core.js';
import { bus, figures, download } from './fig.js';
import { duoState, restoreDuos } from './duo.js';
import * as APP from './app.js';
import * as A from './anat.js';
import * as IN from './inputs.js';
import * as ST from './states.js';
import * as AN from './analyses.js';
import * as FMRI from './fmri.js';
import * as MMOD from './multimodal.js';
import * as FMOD from './foundation.js';
import { loadEmptyRoom } from './inputreg.js';

let UI = {};
export function init(ui) {
  UI = ui;
  $('btn-save-session').onclick = () => saveSession();
  $('in-session').addEventListener('change', async (e) => { const f = e.target.files[0]; e.target.value = ''; if (f) openSession(JSON.parse(await f.text())); });
}

async function gzipB64(u8) {
  const cs = new Blob([u8]).stream().pipeThrough(new CompressionStream('gzip'));
  const buf = new Uint8Array(await new Response(cs).arrayBuffer());
  let s = ''; for (let i = 0; i < buf.length; i += 0x8000) s += String.fromCharCode.apply(null, buf.subarray(i, i + 0x8000));
  return btoa(s);
}
function b64(s) { const b = atob(s), u = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); return u; }

function controlState() {
  const c = {};
  document.querySelectorAll('#drawer input, #drawer select, #drawer textarea').forEach(el => {
    if (!el.id || el.type === 'file') return;
    c[el.id] = el.type === 'checkbox' ? el.checked : el.value;
  });
  c.__conditions = [...document.querySelectorAll('#cond-builder input[type=text]')].map(i => [i.dataset.id, i.value]);
  return c;
}
function applyControls(c, ids = null) {
  for (const [id, v] of Object.entries(c || {})) {
    if (id.startsWith('__') || (ids && !ids.includes(id))) continue;
    const el = document.getElementById(id); if (!el) continue;
    if (el.type === 'checkbox') el.checked = !!v; else if (el.tagName !== 'SELECT' || [...el.options].some(o => o.value === v)) el.value = v;
  }
}

export function sessionResults() {
  const r = {};
  if (S.info) r.recording = { file: S.fileName, sfreq: S.info.sfreq, duration: S.info.duration, n_channels: S.info.n_channels, bads: S.info.bads, format: S.info.format };
  if (S.ica) r.ica = { n_comp: S.ica.n_comp, explained: S.ica.explained, scores: S.ica.scores, excluded: [...S.icaEx] };
  if (S.conds?.length) r.conditions = S.conds;
  if (S.coreg) r.coregistration = { ...S.coreg, trans: S.trans };
  if (S.stc) r.source = { method: S.stc.req, peak: S.stc.peak, n_src: S.stc.n_src, active_rois: S.activeRois?.slice(0, 40) };
  if (S.conn) r.connectivity = { request: S.conn.req, labels: S.conn.labels, directed: S.conn.directed, matrix: Array.from(S.conn.matrix, v => +(+v).toPrecision(6)), graph: S.conn.graph };
  r.log = S.log;
  return r;
}

/** Figure names in session files written before the flat maps joined the 3D panels. */
const OLD_FIGURES = { 'ggseg-atlas': 'atlas-flat', 'ggseg-src': 'source-flat', 'ggseg-conn': 'network-flat', 'ggseg-band': 'band-flat' };

export async function saveSession(opts = {}) {
  const embed = opts.embedLabels ?? true;
  const ses = {
    format: 'fixelfellow-session', version: 1, created: new Date().toISOString(), app: 'FixelFellow', dataset: S.dataset,
    recipe: S.recipe,
    ui: { view: APP.currentView, theme: document.documentElement.dataset.theme, controls: controlState(), icaExclude: [...S.icaEx], drawerPinned: document.body.classList.contains('drawer-pinned'), report: S.reportSel || {}, faces: duoState() },
    figures: Object.fromEntries([...figures.values()].map(f => [f.id, f.state()])),
    linked: { time: bus.get('time'), roi: bus.get('roi'), channel: bus.get('channel'), rawTime: bus.get('rawTime') },
    results: sessionResults(),
    embedded: {},
  };
  if (embed && S.segModel && S.recipe.some(r => r.op === 'segment')) {
    try { ses.embedded.labels = { model: S.segModel, gzip_base64: await gzipB64(await eng.call('labels')) }; } catch (e) { console.warn('labels not embedded', e); }
  }
  const name = (S.dataset || 'session').replace(/[^a-z0-9]+/gi, '-').replace(/^-|-$/g, '').slice(0, 60) || 'session';
  download(`fixelfellow-${name}-${new Date().toISOString().slice(0, 10)}.json`, JSON.stringify(ses), 'application/json');
  toast(`Session saved (${S.recipe.length} steps${ses.embedded.labels ? ', segmentation embedded' : ''})`, 'ok');
  return ses;
}

/** Which input files does a session need? */
function requiredInputs(ses) {
  const req = [];
  for (const r of ses.recipe) {
    if (r.op === 'load_meg') {
      req.push({ kind: 'file', op: r, name: r.params.file.name, size: r.params.file.size, label: 'recording' });
      for (const c of r.params.companions || []) req.push({ kind: 'file', op: r, companion: true, name: c.name, size: c.size, label: 'recording (companion)' });
    }
    if (r.op === 'fmri_load') {
      req.push({ kind: 'file', op: r, name: r.params.file.name, size: r.params.file.size, label: 'fMRI BOLD series' });
      for (const c of r.params.companions || []) req.push({ kind: 'file', op: r, companion: true, name: c.name, size: c.size, label: 'fMRI sidecar / events' });
    }
    if (r.op === 'load_mri') req.push({ kind: 'file', op: r, name: r.params.file.name, size: r.params.file.size, label: 'MRI' });
    if (r.op === 'load_dicom') req.push({ kind: 'dicom', op: r, name: r.params.description || r.params.first, label: `DICOM series (${r.params.n_files} files)` });
    if (r.op === 'load_empty_room') req.push({ kind: 'file', op: r, name: r.params.file.name, size: r.params.file.size, label: 'Empty-room recording' });
    if (r.op === 'load_bids') req.push({ kind: 'bids', op: r, name: r.params.dataset, label: 'BIDS dataset folder' });
  }
  return req;
}

export function openSession(ses) {
  // 'fixelmeg' is the app's earlier name
  if (!['fixelfellow-session', 'fixelmeg-session'].includes(ses?.format)) return toast('Not a FixelFellow session file', true);
  const req = requiredInputs(ses);
  const got = new Map();
  const segEmbedded = !!ses.embedded?.labels;
  const body = modal('Restore session', `
    <p class="note">${esc(ses.dataset || 'Unnamed session')} · saved ${esc(ses.created?.slice(0, 16).replace('T', ' '))} · ${ses.recipe.length} steps${segEmbedded ? ' · segmentation embedded (brainchop is skipped)' : ''}</p>
    <div class="bids-tree" id="ses-req">${req.map((r, i) => `<label data-i="${i}"><span class="st">○</span> ${esc(r.label)}: <b>${esc(r.name)}</b>${r.size ? ` <small>${(r.size / 1e6).toFixed(1)} MB</small>` : ''}</label>`).join('') || '<p class="hint">This session has no input files.</p>'}</div>
    <div class="row">${req.some(r => r.kind === 'file') ? '<label class="btn small">Select files<input type="file" id="ses-files" multiple hidden></label>' : ''}
    ${req.some(r => r.kind !== 'file') ? '<label class="btn small">Select folder<input type="file" id="ses-dir" webkitdirectory multiple hidden></label>' : ''}</div>
    <p class="hint">Files are matched by name. Missing inputs are skipped together with the steps that need them.</p>
    <button class="btn primary wide" id="ses-go">Restore</button>`);
  const mark = () => body.querySelectorAll('#ses-req label').forEach(l => { const ok = got.has(+l.dataset.i); l.querySelector('.st').textContent = ok ? '●' : '○'; l.style.borderColor = ok ? 'var(--ok)' : ''; });
  const match = (items) => {
    req.forEach((r, i) => {
      if (r.kind === 'file') { const f = items.find(x => x.file.name === r.name && (!r.size || x.file.size === r.size)) || items.find(x => x.file.name === r.name); if (f) got.set(i, f.file); }
      else if (items.length) got.set(i, items);
    });
    mark();
  };
  body.querySelector('#ses-files')?.addEventListener('change', (e) => match([...e.target.files].map(f => ({ path: f.name, file: f }))));
  body.querySelector('#ses-dir')?.addEventListener('change', (e) => match([...e.target.files].map(f => ({ path: f.webkitRelativePath || f.name, file: f }))));
  body.querySelector('#ses-go').onclick = () => { closeModal(); restore(ses, req, got); };
}

async function restore(ses, req, got) {
  S.restoring = true;
  const t0 = performance.now();
  const inputOf = (op) => { const i = req.findIndex(r => r.op === op); return i >= 0 ? got.get(i) : null; };
  const skip = new Set();
  let haveMeg = false, haveMri = false;
  applyControls(ses.ui?.controls);
  try {
    const R = ses.recipe;
    for (let k = 0; k < R.length; k++) {
      const { op, params: p } = R[k];
      try {
        switch (op) {
          case 'load_meg': {
            const f = inputOf(R[k]); if (!f) { skip.add('meg'); break; }
            const companions = req.map((x, i) => x.op === R[k] && x.companion ? got.get(i) : null).filter(Boolean);
            await IN.loadMegFile(f, { noRecord: true, keepRecipe: true, companions }); haveMeg = true; break;
          }
          case 'evoked_difference': if (haveMeg && S.conds.length) await APP.runDifference(p.a, p.b); break;
          case 'erp': if (haveMeg && S.conds.length) await APP.runErp(p); break;
          case 'sleep_hypnogram': if (haveMeg) { const blob = new Blob([p.hypnogram.map(c => ['W', 'N1', 'N2', 'N3', 'R'][c] ?? '?').join('\n')]); await SLP.loadHypnogram(new File([blob], p.file?.name || 'hypnogram.txt'), { noRecord: true }); } break;
          case 'sleep': if (haveMeg) await SLP.runSleep(p.req); break;
          case 'sleepfm': if (haveMeg) await SLP.runSleepFm(p.req); break;
          case 'fmri_load': {
            const f = inputOf(R[k]); if (!f) { skip.add('fmri'); break; }
            const companions = req.map((x, i) => x.op === R[k] && x.companion ? got.get(i) : null).filter(Boolean);
            await FMRI.loadBold([f, ...companions], { noRecord: true }); break;
          }
          case 'fmri_events': if (S.fmri?.info) await FMRI.loadEvents(new File([['onset\tduration\ttrial_type\tmodulation', ...p.events.map(e => [e.onset, e.duration, e.trial_type, e.modulation].join('\t'))].join('\n')], p.source || 'events.tsv'), { noRecord: true }); break;
          case 'fmri_preprocess': if (S.fmri?.info) await FMRI.runPreprocess(p.req); break;
          case 'fmri_coreg': if (S.fmri?.info && haveMri) await FMRI.runCoreg(); break;
          case 'fmri_glm': if (S.fmri?.info) await FMRI.runGlm(p.req); break;
          case 'fmri_rest': if (S.fmri?.info) await FMRI.runRest(p.req); break;
          case 'mm_prior': if (S.fmri?.glm && haveMri) await MMOD.runPrior({ ...p.req }); break;
          case 'mm_prior_apply': if (S.mm?.prior) await eng.json('mm_prior_apply', [p.on]); break;
          case 'mm_compare': if (S.mm?.prior && haveMeg) await MMOD.runCompare({ ...p.req }); break;
          case 'mm_networks': if (S.fmri?.rest && haveMeg) await MMOD.runNetworks(p.req); break;
          case 'fm_model': await FMOD.loadModel(p.req); break;
          case 'fm_embed': if (S.fm?.model) await FMOD.embed(p.req); break;
          case 'fm_analyze': if (S.fm?.emb) await FMOD.analyze(p.req); break;
          case 'fm_annotate': await eng.json('fm_annotate', [JSON.stringify(p.segs), p.label || 'BAD_fm_unusual']); break;
          case 'fm_recon': await FMOD.recon(p.req); break;
          case 'tfr': if (haveMeg && S.conds.length) await AN.runTfr(p.req); break;
          case 'cluster': if (haveMeg && S.conds.length) await AN.runCluster(p.req); break;
          case 'decode': if (haveMeg && S.conds.length) await AN.runDecode(p.req); break;
          case 'set_montage': if (haveMeg) await EEG.applyMontage(p.name, p.custom, { noRecord: true }); break;
          case 'set_reference': if (haveMeg) await EEG.applyReference(p.kind, p.chans, { noRecord: true }); break;
          case 'set_modality': if (haveMeg) await EEG.setModality(p.modality, { noRecord: true }); break;
          case 'load_bids': {
            const items = inputOf(R[k]); if (!items) { skip.add('meg'); skip.add('mri'); break; }
            S.bids = null;
            await IN.openBids(items, { run: p.run, sub: p.sub, t1: false, events: false, bads: false, landmarks: p.landmarks });
            haveMeg = !!p.run; break;
          }
          case 'load_bids_t1': {
            if (!S.bids) break;
            const an = S.bids.B.anats.find(a => a.file.rel === p.t1); if (!an) break;
            let lm = null; if (an.json && p.landmarks) { try { lm = JSON.parse(await an.json.file.text()).AnatomicalLandmarkCoordinates; } catch (e) { } }
            await IN.loadMriFile(an.file.file, { noRecord: true, landmarks: lm }); haveMri = true; break;
          }
          case 'load_landmarks': S.landmarks = p.landmarks; $('co-lm').disabled = false; break;
          case 'load_empty_room': { const f = inputOf(R[k]); if (f && haveMeg) await loadEmptyRoom(f); break; }
          case 'load_freesurfer': skip.add('FreeSurfer files (load them again in step 4)'); break;
          case 'set_bads': if (haveMeg) { await eng.call('set_bads', [JSON.stringify(p.bads)]); S.info.bads = p.bads; S.info.channels.forEach(c => c.bad = p.bads.includes(c.name)); } break;
          case 'set_events': if (haveMeg) { const r = JSON.parse(await eng.call('set_events', [JSON.stringify(p.events)])); S.eventLabels = { ...(S.eventLabels || {}), ...p.labels }; APP.renderEvents({ ...r, samples: p.events.map(e => e[0]), ids: p.events.map(e => e[1]), channel: p.source }); } break;
          case 'psd': if (haveMeg) await APP.runPsd(p.types || p.type); break;
          case 'filter': if (haveMeg) await APP.runFilter(p); break;
          case 'ica_fit': if (haveMeg) await APP.runIcaFit(p.n, p.seed); break;
          case 'ica_apply': if (haveMeg && S.ica) { S.icaEx = new Set(p.exclude); await APP.runIcaApply(p.exclude); } break;
          case 'epochs': if (haveMeg) { if (ses.ui?.controls?.__conditions) for (const [id, v] of ses.ui.controls.__conditions) { const i = document.querySelector(`#cond-builder input[data-id="${id}"]`); if (i) i.value = v; } await APP.runEpochs(p); } break;
          case 'load_mri': { const f = inputOf(R[k]); if (!f) { skip.add('mri'); break; } await IN.loadMriFile(f, { noRecord: true }); haveMri = true; break; }
          case 'load_dicom': { const items = inputOf(R[k]); if (!items) { skip.add('mri'); break; } await IN.loadDicom(items, { noRecord: true, series: p.series }); haveMri = true; break; }
          case 'segment': {
            if (!haveMri) break;
            const ba = R.slice(k + 1).find(x => x.op === 'build_anatomy');
            const emb = ses.embedded?.labels && ses.embedded.labels.model === p.model ? { labels: b64(ses.embedded.labels.gzip_base64) } : null;
            await A.runSegment(p.model, p.device, ba?.params.options ?? ba?.params.spacing ?? 5, emb);
            break;
          }
          case 'build_anatomy': break; // done with segment
          case 'load_atlas': if (S.anatReady) await A.ensureAtlas('mni:' + p.id); break;
          case 'combine_atlases': if (S.anatReady) { const ia = S.atlases.findIndex(a => a.id === p.a), ib = S.atlases.findIndex(a => a.id === p.b); if (ia >= 0 && ib >= 0) { const r = JSON.parse(await eng.call('combine_atlases', [ia, ib])); if (!S.atlases.some(x => x.id === r.atlas.id)) S.atlases.push(r.atlas); A.fillAtlasSelects(); } } break;
          case 'set_trans': if (haveMri && haveMeg && S.anatReady) await A.applyTrans(p.trans, p.method); break;
          case 'inverse': if (S.anatReady && haveMeg && S.conds.length) await A.runInverse(p); break;
          case 'connectivity': if (S.anatReady && haveMeg) await A.runConnectivity(p); break;
          case 'region_psd': if (S.anatReady && haveMeg) await A.runRegionPsd(p); break;
          case 'band_map': if (S.anatReady && haveMeg) await A.runBandMap(p); break;
          case 'hmm': if (haveMeg && (p.req.data === 'sensors' || S.anatReady)) await ST.runHmm(p.req, p.opts); break;
          default: break;
        }
      } catch (e) { console.error('restore step failed', op, e); toast(`Restore: step "${op}" failed: ${e.message || e}`, true); }
    }
  } finally {
    S.restoring = false;
    S.recipe = ses.recipe.slice();
  }
  // UI state
  applyControls(ses.ui?.controls);
  if (ses.ui?.icaExclude && S.ica) { S.icaEx = new Set(ses.ui.icaExclude); document.querySelectorAll('.icacomp').forEach((d, c) => d.classList.toggle('ex', S.icaEx.has(c))); }
  if (ses.ui?.report) { S.reportSel = { ...ses.ui.report }; document.dispatchEvent(new CustomEvent('report-sel-restored')); }
  if (ses.dbs) toast('This session also holds DBS results. FixelFellow no longer has a DBS step, so they were left out; the file itself is unchanged.');
  restoreDuos(ses.ui?.faces); // before the figures: a 3D drawing is made when it is first shown
  for (const [id, st] of Object.entries(ses.figures || {})) figures.get(OLD_FIGURES[id] || id)?.restore(st);
  if (ses.linked) { for (const k of ['time', 'roi', 'channel', 'rawTime']) if (ses.linked[k] != null) bus.set(k, ses.linked[k], 'session'); }
  if (ses.ui?.theme && ses.ui.theme !== document.documentElement.dataset.theme) $('theme-toggle').click();
  if (ses.ui?.view) UI.showView(document.getElementById('view-' + ses.ui.view) ? ses.ui.view : 'explore');
  figures.forEach(f => f.redraw());
  APP.inspectHover && document.dispatchEvent(new Event('fx-annotations'));
  toast(`Session restored in ${((performance.now() - t0) / 1000).toFixed(1)} s${skip.size ? ` (skipped: ${[...skip].join(', ')} — inputs not provided)` : ''}`, skip.size ? '' : 'ok');
}
