// fixelMEG UI controller. All processing happens in the Rust/WASM engine worker.
import { EngineClient } from './rpc.js';
import * as P from './plots.js';
import { Scene3D, meshFrom, convexity, atlasColors, sourceColors, points, connectome } from './brain3d.js';
import { Slices } from './slices.js';

const $ = (id) => document.getElementById(id);
const eng = new EngineClient();
const S = { info: null, topo: [], log: [], conds: [], atlases: [], surf: {}, stc: null, conn: null, trans: null, cmap: null, evSummary: [] };

// ---------------------------------------------------------------- utilities
function toast(msg, err = false) {
  const d = document.createElement('div'); d.textContent = msg; if (err) d.className = 'err';
  $('toast').appendChild(d); setTimeout(() => d.remove(), err ? 9000 : 4500);
}
function logJob(name, ms, extra = '') {
  S.log.push({ name, ms, extra, at: new Date().toISOString() });
  $('joblog').textContent = S.log.slice(-14).map(j => `${j.name.padEnd(18)} ${fmtMs(j.ms)}`).join('\n');
  renderReport();
}
const fmtMs = (ms) => ms >= 1000 ? (ms / 1000).toFixed(2) + ' s' : ms.toFixed(0) + ' ms';
async function job(name, fn) {
  const t0 = performance.now();
  try { const r = await fn(); logJob(name, performance.now() - t0); return r; }
  catch (e) {
    console.error(e);
    const crashed = /unreachable|recursive use|null pointer/.test(String(e.message || e));
    toast(crashed ? `${name}: the engine crashed (${e.message}). Please reload the page.` : `${name}: ${e.message || e}`, true); logJob(name + ' ✗', performance.now() - t0); throw e; }
}
function busy(btn, on) { if (!btn) return; btn.disabled = on; btn.dataset.label ??= btn.textContent; btn.textContent = on ? 'working…' : btn.dataset.label; }
function markDone(view) { document.querySelector(`nav button[data-view=${view}]`)?.classList.add('done'); }
const kv = (k, v) => `<span class="kv">${k} <b>${v}</b></span>`;

// ------------------------------------------------------------------- nav
document.querySelectorAll('nav#steps button').forEach(b => b.addEventListener('click', () => {
  document.querySelectorAll('nav#steps button').forEach(x => x.classList.toggle('active', x === b));
  document.querySelectorAll('.view').forEach(v => v.classList.toggle('active', v.id === 'view-' + b.dataset.view));
  window.dispatchEvent(new Event('resize'));
  if (b.dataset.view === 'data') drawRaw();
}));

eng.ready.then(r => {
  $('st-threads').textContent = `${r.threads} threads`; $('st-threads').classList.add('on');
  $('st-gpu').textContent = r.gpu ? `WebGPU ✓` : 'WebGPU ✗ (CPU)'; $('st-gpu').classList.add(r.gpu ? 'on' : 'off');
  if (r.gpu) $('st-gpu').title = r.gpu;
  $('st-mem').textContent = crossOriginIsolated ? 'isolated ✓' : 'not isolated'; $('st-mem').classList.add(crossOriginIsolated ? 'on' : 'off');
}).catch(e => { console.error('engine start failed', e); toast('Engine failed to start: ' + e.message, true); });

// --------------------------------------------------------------- file drop
function dropzone(el, input, handler) {
  el.addEventListener('dragover', e => { e.preventDefault(); el.classList.add('over'); });
  el.addEventListener('dragleave', () => el.classList.remove('over'));
  el.addEventListener('drop', e => { e.preventDefault(); el.classList.remove('over'); if (e.dataTransfer.files[0]) handler(e.dataTransfer.files[0]); });
  input.addEventListener('change', () => input.files[0] && handler(input.files[0]));
}
dropzone($('drop-fif'), $('in-fif'), loadFif);
dropzone($('drop-mri'), $('in-mri'), loadMri);
$('in-events').addEventListener('change', () => loadEventsTsv($('in-events').files[0]));
$('in-trans').addEventListener('change', async () => {
  const b = new Uint8Array(await $('in-trans').files[0].arrayBuffer());
  const r = await job('load trans', () => eng.json('load_trans', [b], null, [b.buffer]));
  toast(`trans loaded · median dig distance ${r.median_mm.toFixed(1)} mm`);
  if (S.surf.head) showCoreg();
});

async function loadFif(file) {
  $('fif-meta').innerHTML = `<span class="note">reading ${file.name} (${(file.size / 1e6).toFixed(0)} MB)…</span>`;
  const buf = new Uint8Array(await file.arrayBuffer());
  const r = await job('load FIF', () => eng.json('load_fif', [buf], null, [buf.buffer]));
  S.info = r; S.fileName = file.name;
  const types = {}; r.channels.forEach(c => types[c.kind] = (types[c.kind] || 0) + 1);
  $('fif-meta').innerHTML = kv('file', file.name) + kv('duration', r.duration.toFixed(1) + ' s') + kv('sfreq', (+r.sfreq.toFixed(2)) + ' Hz') +
    Object.entries(types).map(([k, v]) => kv(k, v)).join('') + kv('dig points', r.n_dig) + kv('SSP', r.ssp_applied) +
    kv('bads', r.bads.length) + kv('parsed in', fmtMs(r.total_ms));
  S.topo = JSON.parse(await eng.call('topo_layout'));
  S.rawPos = 0; $('raw-pos').value = 0;
  renderEvents(r.events);
  drawRaw(); markDone('data');
  if (r.line_freq) $('f-notch').placeholder = `${r.line_freq},${2 * r.line_freq}`;
}

async function loadMri(file) {
  $('mri-meta').innerHTML = `<span class="note">reading ${file.name}…</span>`;
  const buf = new Uint8Array(await file.arrayBuffer());
  const r = await job('load + conform MRI', () => eng.json('load_mri', [buf], null, [buf.buffer]));
  $('mri-meta').innerHTML = kv('file', file.name) + kv('dims', r.dims_in.join('×')) + kv('voxel', r.pixdim.map(v => v.toFixed(2)).join('×') + ' mm') + kv('conformed in', fmtMs(r.ms));
  slices.setT1(await eng.call('t1'));
  slices.setLabels(null, null);
  toast('MRI loaded and conformed to 256³ 1 mm. Run segmentation in step 4.');
}

async function loadEventsTsv(file) {
  if (!S.info) return toast('Load the FIF first', true);
  const lines = (await file.text()).trim().split(/\r?\n/), hdr = lines[0].split('\t');
  const ci = n => hdr.indexOf(n);
  const ev = [];
  for (const l of lines.slice(1)) {
    const c = l.split('\t');
    const id = +(c[ci('value')] ?? c[ci('trigger')]);
    const s = ci('sample') >= 0 ? +c[ci('sample')] : Math.round(+c[ci('onset')] * S.info.sfreq) + S.info.first_samp;
    if (isFinite(id) && isFinite(s)) ev.push([s, id]);
  }
  const r = JSON.parse(await eng.call('set_events', [JSON.stringify(ev)]));
  renderEvents(r); toast(`${r.n} events loaded from ${file.name}`);
}

// ----------------------------------------------------------------- events
function renderEvents(ev) {
  const counts = ev.counts || [];
  $('events-table').innerHTML = counts.length ? `<table><tr><th>id</th><th>count</th></tr>${counts.map(c => `<tr><td>${c.id}</td><td class="num">${c.count}</td></tr>`).join('')}</table>`
    : '<p class="note">No events found (resting state). Connectivity will use continuous data.</p>';
  $('cond-builder').innerHTML = counts.length ? '<p class="note">Group event ids into conditions (same name = same condition; empty name = ignored):</p>' +
    counts.map(c => `<span class="cond"><b>${c.id}</b> <span class="note">×${c.count}</span><input type="text" data-id="${c.id}" value="${c.count >= 5 && c.id < 256 ? 'event ' + c.id : ''}"></span>`).join('') : '';
}
function conditions() {
  const m = new Map();
  document.querySelectorAll('#cond-builder input[type=text]').forEach(i => { const n = i.value.trim(); if (n) { if (!m.has(n)) m.set(n, []); m.get(n).push(+i.dataset.id); } });
  return [...m.entries()];
}

// --------------------------------------------------------------- raw view
const TYPE_SCALE = { mag: 1.5e-12, grad: 3e-11, eeg: 60e-6, eog: 200e-6, ecg: 1e-3, stim: 5, misc: 1 };
async function drawRaw() {
  if (!S.info) return;
  const type = $('raw-type').value, dur = +$('raw-dur').value;
  let picks = S.info.channels.map((c, i) => [c, i]).filter(([c]) => c.kind === type).map(([, i]) => i);
  if (!picks.length) { P.setup($('raw-canvas')); return; }
  const stride = Math.ceil(picks.length / 50); picks = picks.filter((_, k) => k % stride === 0);
  const start = S.rawPos = Math.min(+$('raw-pos').value * Math.max(0, S.info.duration - dur), S.info.duration - dur);
  const nout = Math.max(200, Math.min(1600, Math.floor($('raw-canvas').clientWidth)));
  const mm = await eng.call('raw_window', [new Uint32Array(picks), Math.max(0, start), dur, nout]);
  const scale = 0.5 / TYPE_SCALE[type] * Math.pow(10, +$('raw-scale').value);
  const names = picks.map(i => S.info.channels[i].name);
  const colors = picks.map(i => S.info.channels[i].bad ? '#f87171' : type === 'grad' ? '#a5b4fc' : '#7dd3fc');
  // remove per-channel offset for display
  for (let c = 0; c < picks.length; c++) {
    let s = 0; for (let o = 0; o < nout * 2; o++) s += mm[c * nout * 2 + o];
    const m = s / (nout * 2); for (let o = 0; o < nout * 2; o++) mm[c * nout * 2 + o] -= m;
  }
  P.traces($('raw-canvas'), mm, picks.length, nout, names, Math.max(0, start), dur, scale, colors);
}
['raw-type', 'raw-dur', 'raw-scale', 'raw-pos'].forEach(id => $(id).addEventListener('input', drawRaw));
$('raw-prev').onclick = () => { $('raw-pos').value = Math.max(0, +$('raw-pos').value - +$('raw-dur').value / S.info.duration); drawRaw(); };
$('raw-next').onclick = () => { $('raw-pos').value = Math.min(1, +$('raw-pos').value + +$('raw-dur').value / S.info.duration); drawRaw(); };

$('psd-run').onclick = async () => {
  if (!S.info) return;
  const type = $('psd-type').value, fmax = Math.min(S.info.sfreq / 2 - 1, 120);
  const r = await job('PSD', () => eng.json('psd', [0.5, fmax, type]));
  const nf = r.nf, ys = [];
  const mean = new Float64Array(nf);
  for (let c = 0; c < r.n_ch; c++) { const y = r.psd_db.slice(c * nf, (c + 1) * nf); ys.push(y); for (let k = 0; k < nf; k++) mean[k] += y[k] / r.n_ch; }
  P.lines($('psd-canvas'), r.freqs, [...ys, mean], { xunit: 'Hz', colors: [...ys.map(() => 'rgba(125,211,252,0.18)'), '#e879f9'], lw: 1 });
};

// ------------------------------------------------------------- preprocess
$('f-run').onclick = async () => {
  const b = $('f-run'); busy(b, true);
  try {
    const notch = $('f-notch').value.split(',').map(Number).filter(x => x > 0);
    const l = parseFloat($('f-l').value), h = parseFloat($('f-h').value);
    const r = await job('filter', () => eng.json('filter', [JSON.stringify({ l_freq: isFinite(l) && l > 0 ? l : null, h_freq: isFinite(h) && h > 0 ? h : null, notch })]));
    $('f-out').textContent = `${r.desc} · ${r.taps} taps · ${fmtMs(r.ms)}`;
    drawRaw(); markDone('pre');
  } finally { busy(b, false); }
};

S.icaEx = new Set();
$('ica-run').onclick = async () => {
  const b = $('ica-run'); busy(b, true);
  try {
    const r = await job('ICA fit', () => eng.json('ica_fit', [+$('ica-n').value, 97]));
    S.ica = r; S.icaEx = new Set(r.scores.exclude);
    $('ica-out').textContent = `${r.n_comp} components · ${r.iterations} iterations · ${fmtMs(r.fit_ms)} · auto-flagged: ${r.scores.exclude.join(', ') || 'none'}${r.has_eog ? '' : ' (no EOG channel)'}`;
    const grid = $('ica-grid'); grid.innerHTML = '';
    const mag = S.topo.find(t => t.kind === 'mag') || S.topo[0];
    for (let c = 0; c < r.n_comp; c++) {
      const d = document.createElement('div'); d.className = 'icacomp' + (S.icaEx.has(c) ? ' ex' : '');
      d.innerHTML = `<b>IC${String(c).padStart(2, '0')}</b> <span class="sc">${(100 * r.explained[c]).toFixed(1)}%</span><canvas></canvas><div class="sc">EOG ${r.scores.eog[c].toFixed(2)} · ECG ${r.scores.ecg[c].toFixed(2)}</div>`;
      d.onclick = () => { S.icaEx.has(c) ? S.icaEx.delete(c) : S.icaEx.add(c); d.classList.toggle('ex'); };
      grid.appendChild(d);
      const img = await eng.call('topomap', [mag.kind, -(c + 1), 0]);
      P.topomap(d.querySelector('canvas'), img, mag.grid, null, mag.radius, { small: true });
    }
    $('ica-apply').disabled = false;
    const nout = Math.max(200, Math.floor($('ica-canvas').clientWidth));
    const mm = await eng.call('ica_sources_window', [S.rawPos || 0, 10, nout]);
    let sd = 0; for (const v of mm) sd += v * v; sd = Math.sqrt(sd / mm.length) || 1;
    P.traces($('ica-canvas'), mm, r.n_comp, nout, [...Array(r.n_comp).keys()].map(c => 'IC' + c), S.rawPos || 0, 10, 0.18 / sd,
      [...Array(r.n_comp).keys()].map(c => S.icaEx.has(c) ? '#f87171' : '#a7f3d0'));
  } finally { busy(b, false); }
};
$('ica-apply').onclick = async () => {
  const ex = [...S.icaEx].sort((a, b) => a - b);
  const r = await job('ICA apply', () => eng.json('ica_apply', [new Uint32Array(ex)]));
  toast(`Removed ${ex.length} components in ${fmtMs(r.ms)}`); drawRaw();
};

// ----------------------------------------------------------------- epochs
const UNIT = { mag: [1e15, 'fT'], grad: [1e13, 'fT/cm'], eeg: [1e6, 'µV'] };
$('ep-run').onclick = async () => {
  if (!S.info) return toast('Load a FIF first', true);
  const b = $('ep-run'); busy(b, true);
  try {
    const req = { conditions: conditions(), tmin: +$('ep-tmin').value, tmax: +$('ep-tmax').value, baseline: [+$('ep-tmin').value, 0],
      reject_grad: +$('ep-rg').value > 0 ? +$('ep-rg').value * 1e-13 : null, reject_mag: +$('ep-rm').value > 0 ? +$('ep-rm').value * 1e-15 : null };
    const r = await job('epochs + evoked', () => eng.json('make_epochs', [JSON.stringify(req)]));
    S.conds = r.conditions;
    $('ep-out').textContent = r.conditions.map(c => `${c.name}: ${c.nave} kept / ${c.rejected} rejected`).join(' · ') + ` · noise cov: ${r.noise_cov} · ${fmtMs(r.ms)}`;
    for (const sel of [$('ev-cond'), $('src-cond')]) sel.innerHTML = r.conditions.map((c, i) => `<option value="${i}">${c.name} (n=${c.nave})</option>`).join('');
    S.evSummary = [];
    for (let i = 0; i < r.conditions.length; i++) S.evSummary.push(JSON.parse(await eng.call('evoked_summary', [i])));
    await drawEvoked(true); markDone('evoked');
  } finally { busy(b, false); }
};
async function drawEvoked(resetTime) {
  const ci = +$('ev-cond').value || 0, type = $('ev-type').value, sm = S.evSummary[ci];
  if (!sm) return;
  const data = await eng.call('evoked', [ci]);
  const idx = S.info.channels.map((c, i) => [c, i]).filter(([c]) => c.kind === type && !c.bad).map(([, i]) => i);
  const [u, unit] = UNIT[type] || [1, ''];
  const ts = [...Array(sm.nt).keys()].map(t => sm.tmin + t / sm.sfreq);
  const ys = idx.map(c => Array.from(data.subarray(c * sm.nt, (c + 1) * sm.nt), v => v * u));
  if (resetTime && sm.gfp[type]) { const g = sm.gfp[type]; let k = 0; for (let t = 0; t < g.length; t++) if (ts[t] > 0.05 && g[t] > g[k]) k = t; $('ev-time').max = sm.nt - 1; $('ev-time').value = k; }
  const ti = +$('ev-time').value;
  P.lines($('ev-canvas'), ts, ys, { xunit: 's', zero: true, vline: ts[ti], colors: ['rgba(125,211,252,0.45)'], lw: 1 });
  const lay = S.topo.find(t => t.kind === type);
  if (lay) {
    const img = await eng.call('topomap', [type, ci, ti]);
    P.topomap($('topo-canvas'), img.map(v => v * u), lay.grid, lay.pos, lay.radius, { unit: type === 'grad' ? 'fT/cm (RMS)' : unit });
    $('topo-t').textContent = `${sm.name} · t = ${(ts[ti] * 1000).toFixed(0)} ms`;
  }
}
['ev-cond', 'ev-type'].forEach(id => $(id).addEventListener('change', () => drawEvoked(true)));
$('ev-time').addEventListener('input', () => drawEvoked(false));

// -------------------------------------------------------------------- MRI
const slices = new Slices($('sl-ax'), $('sl-co'), $('sl-sa'), (l) => { $('sl-label').textContent = S.cmap ? `${S.cmap.labels?.[l] ?? l}` : ''; });
$('sl-alpha').addEventListener('input', () => { slices.alpha = +$('sl-alpha').value; slices.draw(); });
const anat3d = new Scene3D($('anat-3d'));
$('seg-run').onclick = async () => {
  const b = $('seg-run'); busy(b, true);
  try {
    const model = $('seg-model').value;
    if (model !== 'mindsnap') toast('Atlases need the 104-region DK model (mindsnap); other models give tissue maps only.', true);
    $('seg-bar').style.width = '0%';
    const t0 = performance.now();
    const r = await job('brainchop ' + model, () => eng.json('segment', [model, $('seg-dev').value], (a, n) => {
      if (n === -2) { toast(a); return; }
      $('seg-bar').style.width = `${(100 * a / n).toFixed(0)}%`;
      $('seg-out').textContent = `layer ${a}/${n} · ${fmtMs(performance.now() - t0)}`;
    }));
    S.cmap = r.colormap;
    $('seg-out').textContent = `segmented on ${r.device === 'webgpu' ? 'WebGPU (' + (r.adapter || 'GPU') + ')' : 'CPU threads'} in ${fmtMs(r.ms)}`;
    slices.setLabels(await eng.call('labels'), S.cmap);
    if (model === 'mindsnap') await buildAnatomy();
    markDone('mri');
  } finally { busy(b, false); }
};
async function buildAnatomy() {
  $('seg-bar').style.width = '0%';
  const r = await job('anatomy', () => eng.json('build_anatomy', [+$('src-spacing').value], (s, f) => { $('seg-bar').style.width = `${(100 * f).toFixed(0)}%`; $('anat-out').textContent = s; }));
  S.atlases = r.atlases;
  $('anat-out').innerHTML = kv('sources', r.n_src) + kv('pial vertices', r.pial_v.join(' + ')) + kv('BEM vertices', r.skull_v) + kv('built in', fmtMs(r.ms)) +
    '<br>' + r.timings.map(([n, t]) => `${n} ${fmtMs(t)}`).join(' · ');
  for (const sel of [$('atlas-sel'), $('cn-atlas')]) sel.innerHTML = r.atlases.map((a, i) => `<option value="${i}">${a.name}</option>`).join('');
  for (const name of ['lh', 'rh', 'head', 'skull']) {
    const [pos, nrm, idx] = await Promise.all([eng.call('surface_positions', [name]), eng.call('surface_normals', [name]), eng.call('surface_indices', [name])]);
    S.surf[name] = { pos, nrm, idx };
  }
  for (const h of ['lh', 'rh']) {
    S.surf[h].conv = convexity(S.surf[h].pos, S.surf[h].idx);
    S.surf[h].map = await eng.call('pial_to_src', [h === 'lh' ? 0 : 1]);
  }
  S.atlasCache = {};
  await showAtlas(0);
  anat3d.view('lat-l');
}
async function atlasInfo(i) {
  if (!S.atlasCache[i]) {
    const a = JSON.parse(await eng.call('atlas', [i]));
    a.vp = [await eng.call('atlas_vertex_parcels', [i, 0]), await eng.call('atlas_vertex_parcels', [i, 1])];
    a.centroids = a.centroids.map(p => p.map(x => x * 1000));
    S.atlasCache[i] = a;
  }
  return S.atlasCache[i];
}
async function showAtlas(i) {
  const a = await atlasInfo(i);
  const grp = new (await import('three')).Group();
  ['lh', 'rh'].forEach((h, k) => grp.add(meshFrom(S.surf[h].pos, S.surf[h].nrm, S.surf[h].idx, { colors: atlasColors(S.surf[h].conv, a.vp[k], a.colors) })));
  anat3d.set('cortex', grp);
}
$('atlas-sel').addEventListener('change', () => showAtlas(+$('atlas-sel').value));

// ------------------------------------------------------------------ coreg
const coreg3d = new Scene3D($('coreg-3d'));
$('co-run').onclick = async () => {
  if (!S.surf.head) return toast('Run segmentation/anatomy first', true);
  const r = await job('coregistration', () => eng.json('coregister'));
  S.trans = r.trans;
  $('co-out').textContent = `${r.n_points} digitized points · median distance ${r.median_mm.toFixed(2)} mm · RMS ${r.rms_mm.toFixed(2)} mm · ${fmtMs(r.ms)}`;
  await showCoreg(); markDone('coreg');
};
document.querySelectorAll('[data-n]').forEach(btn => btn.onclick = async () => {
  if (!S.trans) return;
  const [ax, sg] = [btn.dataset.n.slice(0, 2), btn.dataset.n[2] === '+' ? 1 : -1];
  const T = S.trans.map(r => r.slice());
  let M;
  if (ax[0] === 't') { M = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]; M['xyz'.indexOf(ax[1])][3] = sg * 0.001; }
  else {
    const a = sg * Math.PI / 180, c = Math.cos(a), s = Math.sin(a), i = 'xyz'.indexOf(ax[1]);
    M = i === 0 ? [[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]] : i === 1 ? [[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1]] : [[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]];
  }
  S.trans = M.map((r, i) => [0, 1, 2, 3].map(j => r.reduce((acc, _, k) => acc + M[i][k] * T[k][j], 0)));
  const r = JSON.parse(await eng.call('set_trans', [JSON.stringify(S.trans)]));
  $('co-out').textContent = `manual adjustment · median distance ${r.median_mm.toFixed(2)} mm`;
  showCoreg();
});
async function showCoreg() {
  const THREE = await import('three');
  const sd = JSON.parse(await eng.call('sensors_and_dig'));
  const grp = new THREE.Group();
  grp.add(meshFrom(S.surf.head.pos, S.surf.head.nrm, S.surf.head.idx, { color: 0xe8c4a8, opacity: 0.42 }));
  ['lh', 'rh'].forEach(h => grp.add(meshFrom(S.surf[h].pos, S.surf[h].nrm, S.surf[h].idx, { colors: atlasColors(S.surf[h].conv, new Uint32Array(S.surf[h].conv.length), [[200, 200, 200]], 0) })));
  grp.add(meshFrom(S.surf.skull.pos, S.surf.skull.nrm, S.surf.skull.idx, { color: 0x88ccff, opacity: 0.12 }));
  const kc = { 1: [1, 0.2, 0.3], 2: [0.2, 1, 0.4], 3: [0.95, 0.85, 0.2], 4: [0.35, 0.75, 1] };
  grp.add(points(sd.dig.map(d => Object.assign([...d.r], { color: kc[d.kind] || [1, 1, 1] })), 0xffffff, 2.2));
  grp.add(points(sd.sensors.filter(s => s.kind === 'mag').map(s => Object.assign([...s.r], { color: [0.75, 0.55, 1] })), 0xffffff, 3.2));
  coreg3d.set('all', grp); coreg3d.view('lat-l', 620);
}

// ----------------------------------------------------------------- source
const src3d = new Scene3D($('src-3d'));
$('src-run').onclick = async () => {
  if (!S.surf.lh) return toast('Build the anatomy first (step 4)', true);
  if (!S.trans) { toast('Running automatic coregistration first'); await $('co-run').onclick(); }
  const b = $('src-run'); busy(b, true);
  try {
    const req = { method: $('src-method').value, snr: +$('src-snr').value, pick_ori: $('src-ori').value, condition: +$('src-cond').value || 0 };
    const r = await job('inverse ' + req.method, () => eng.json('inverse', [JSON.stringify(req)]));
    const data = await eng.call('stc');
    let vmax = 0; for (const v of data) vmax = Math.max(vmax, Math.abs(v));
    S.stc = { ...r, data, vmax };
    $('src-out').textContent = `${r.n_src} sources · inverse ${fmtMs(r.make_inverse_ms)} · apply ${fmtMs(r.apply_ms)} · total ${fmtMs(r.ms)}`;
    $('src-peak').innerHTML = `peak <b>${r.peak.label ?? ''}</b> at ${(r.peak.t * 1000).toFixed(0)} ms, value ${P.fmt(r.peak.value)}`;
    $('src-time').max = r.nt - 1; $('src-time').value = Math.round((r.peak.t - r.tmin) / r.tstep);
    if (!S.srcMeshes) {
      const THREE = await import('three');
      const grp = new THREE.Group();
      S.srcMeshes = ['lh', 'rh'].map(h => { const c = new Float32Array(S.surf[h].conv.length * 3); const m = meshFrom(S.surf[h].pos, S.surf[h].nrm, S.surf[h].idx, { colors: c }); grp.add(m); return m; });
      src3d.set('cortex', grp); src3d.view(r.peak.pos[0] < 0 ? 'lat-l' : 'lat-r');
    }
    paintSource();
    // region time courses: top DK parcels by peak
    const tc = await eng.call('stc_parcels', [0]);
    const a = await atlasInfo(0), n = a.labels.length, nt = r.nt;
    const peaks = [...Array(n).keys()].map(l => { let m = 0; for (let t = 0; t < nt; t++) m = Math.max(m, Math.abs(tc[l * nt + t])); return [m, l]; }).sort((x, y) => y[0] - x[0]).slice(0, 6);
    const ts = [...Array(nt).keys()].map(t => r.tmin + t * r.tstep);
    S.srcTc = { ts, ys: peaks.map(([, l]) => Array.from(tc.subarray(l * nt, (l + 1) * nt))), labels: peaks.map(([, l]) => a.labels[l]), colors: peaks.map(([, l]) => P.css(a.colors[l])) };
    drawTc(); markDone('source');
  } finally { busy(b, false); }
};
function drawTc() {
  const t = S.srcTc; if (!t) return;
  P.lines($('src-tc'), t.ts, t.ys, { xunit: 's', colors: t.colors, legend: t.labels, lw: 1.6, vline: t.ts[+$('src-time').value], zero: true });
}
function paintSource() {
  const s = S.stc; if (!s || !S.srcMeshes) return;
  const t = +$('src-time').value, thr = +$('src-thr').value;
  ['lh', 'rh'].forEach((h, k) => {
    const attr = S.srcMeshes[k].geometry.getAttribute('color');
    sourceColors(attr.array, S.surf[h].conv, S.surf[h].map, s.data, s.nt, t, s.vmax, thr, s.signed);
    attr.needsUpdate = true;
  });
  src3d.dirty = true;
  $('src-tlabel').textContent = `${((s.tmin + t * s.tstep) * 1000).toFixed(0)} ms`;
}
$('src-time').addEventListener('input', () => { paintSource(); drawTc(); });
$('src-thr').addEventListener('input', paintSource);
$('src-view').addEventListener('change', () => src3d.view($('src-view').value));
$('src-play').onclick = () => {
  if (S.playing) { S.playing = false; $('src-play').textContent = '▶'; return; }
  S.playing = true; $('src-play').textContent = '⏸';
  const step = Math.max(1, Math.round(0.004 / (S.stc?.tstep || 0.001)));
  const tick = () => {
    if (!S.playing || !S.stc) return;
    let t = +$('src-time').value + step; if (t >= S.stc.nt) t = 0;
    $('src-time').value = t; paintSource(); if (t % (step * 6) === 0) drawTc();
    requestAnimationFrame(tick);
  };
  tick();
};

// ----------------------------------------------------------- connectivity
const cn3d = new Scene3D($('cn-3d'));
$('cn-run').onclick = async () => {
  if (!S.surf.lh) return toast('Build the anatomy first (step 4)', true);
  if (!S.trans) { toast('Running automatic coregistration first'); await $('co-run').onclick(); }
  const b = $('cn-run'); busy(b, true);
  try {
    const [fmin, fmax] = $('cn-band').value.split(',').map(Number);
    const req = { atlas: +$('cn-atlas').value, method: $('cn-method').value, fmin, fmax, source: $('cn-src').value, density: +$('cn-dens').value,
      tmin: 0, tmax: Math.min(S.info.duration, 300), sliding_win: $('cn-slide').checked ? 20 : null, sliding_step: 5 };
    const r = await job(`connectivity ${req.method}`, () => eng.json('connectivity', [JSON.stringify(req)]));
    S.conn = { ...r, req };
    const a = await atlasInfo(req.atlas);
    $('cn-out').textContent = `${r.n} regions · ${r.n_segments} ${r.source === 'raw' ? 'segments' : 'epochs'} · label time courses ${fmtMs(r.ms.label_ts)} · ${req.method} ${fmtMs(r.ms.connectivity)} · graph ${fmtMs(r.ms.graph)}`;
    P.matrix($('cn-mat'), r.matrix, r.n, r.colors, { directed: r.directed });
    P.chord($('cn-chord'), r.matrix, r.n, r.labels, r.colors, a.hemi, { directed: r.directed });
    const THREE = await import('three');
    const grp = new THREE.Group();
    ['lh', 'rh'].forEach(h => grp.add(meshFrom(S.surf[h].pos, S.surf[h].nrm, S.surf[h].idx, { color: 0x9fb4d8, opacity: 0.10 })));
    grp.add(connectome(a.centroids, r.matrix, r.n, r.colors, r.graph.strength, Math.max(30, Math.round(r.n * 1.2)), r.directed));
    cn3d.set('net', grp); cn3d.view('top', 560);
    const g = r.graph, order = [...Array(r.n).keys()].sort((x, y) => g.strength[y] - g.strength[x]).slice(0, 15);
    const nComm = Math.max(...g.communities) + 1;
    $('cn-graph').innerHTML = `<p>${kv('global efficiency', g.global_efficiency.toFixed(3))}${kv('char. path length', g.char_path_length.toFixed(3))}${kv('modularity Q', g.modularity.toFixed(3))}${kv('communities', nComm)}${kv('density', g.density)}</p>
      <table><tr><th>hub region</th><th>strength</th><th>betweenness</th><th>clustering</th><th>module</th></tr>${order.map(i => `<tr><td><span style="color:${P.css(r.colors[i])}">■</span> ${r.labels[i]}</td><td class="num">${g.strength[i].toFixed(2)}</td><td class="num">${g.betweenness[i].toFixed(3)}</td><td class="num">${g.clustering[i].toFixed(3)}</td><td class="num">${g.communities[i]}</td></tr>`).join('')}</table>`;
    if (r.sliding && r.sliding.times) P.lines($('cn-dyn'), r.sliding.times, [r.sliding.mean], { xunit: 's', colors: ['#38bdf8'], lw: 2 });
    else P.setup($('cn-dyn')).ctx.fillText('Enable "sliding window" with continuous data to see connectivity dynamics.', 16, 24);
    markDone('conn');
  } finally { busy(b, false); }
};

// ----------------------------------------------------------------- report
function renderReport() {
  $('rep-table').innerHTML = `<table><tr><th>step</th><th>time</th><th>at</th></tr>${S.log.map(j => `<tr><td>${j.name}</td><td class="num">${fmtMs(j.ms)}</td><td class="note">${j.at.slice(11, 19)}</td></tr>`).join('')}</table>`;
}
function download(name, data, type) {
  const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([data], { type })); a.download = name; a.click();
}
$('rep-json').onclick = () => download('fixelmeg-session.json', JSON.stringify({ file: S.fileName, log: S.log, trans: S.trans, conditions: S.conds,
  connectivity: S.conn && { method: S.conn.req, labels: S.conn.labels, matrix: Array.from(S.conn.matrix), graph: S.conn.graph } }, null, 1), 'application/json');
$('rep-csv').onclick = () => {
  if (!S.conn) return toast('Compute connectivity first', true);
  const { n, labels, matrix } = S.conn;
  download(`connectivity-${S.conn.req.method}.csv`, ',' + labels.join(',') + '\n' + labels.map((l, i) => l + ',' + Array.from(matrix.slice(i * n, (i + 1) * n)).map(v => v.toPrecision(6)).join(',')).join('\n'), 'text/csv');
};
$('rep-png').onclick = () => {
  const v = document.querySelector('.view.active .view3d');
  const sc = [anat3d, coreg3d, src3d, cn3d].find(s => s.el === v) || src3d;
  const a = document.createElement('a'); a.href = sc.png(); a.download = 'fixelmeg-3d.png'; a.click();
};
window.fixelmeg = { S, eng };
