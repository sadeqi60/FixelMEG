// FixelFellow UI controller: app shell (theme, drawer, navigation, inspector,
// notes) and the Data / Preprocessing / Evoked steps. MRI, coregistration,
// source imaging and connectivity live in anat.js. All processing happens in
// the Rust/WASM engine worker.
import * as EEG from './eeg.js';
import { $, S, eng, toast, fmtMs, kv, esc, job, busy, markDone, record, resetRecipeFrom, table, csvRows, onLog, modal, closeModal } from './core.js';
import * as P from './plots.js';
import { bus, figures, Figure, Player, hooks } from './fig.js';
import { palette } from './theme.js';
import { typeset } from './math.js';
import * as A from './anat.js';
import * as IN from './inputs.js';
import * as SES from './session.js';
import * as EX from './exporter.js';
import * as REP from './report.js';
import './pubexport.js';
import { MultiSelect } from './multisel.js';
import { initLayout } from './layout.js';
import './states.js';
import './sleep.js';
import './icalabel.js';
import './medsiglip.js';
import './analyses.js';
import './fmri.js';
import './multimodal.js';
import './foundation.js';
import * as EXP from './explorer.js';
import './freesurfer.js';
import { initTooltips } from './tooltip.js';
import { initInputRegistry } from './inputreg.js';
import * as MO from './motion.js';
import { lockupSVG, markSVG } from './brand.js';
import { initReferences } from './references.js';
import { initForms } from './forms.js';

// ================================================================ shell
const THEME_KEY = 'fx-theme';
$('logo').innerHTML = lockupSVG(40, { small: true, cls: 'logo', live: true });
$('loader-logo').innerHTML = markSVG(72, { cls: 'loader-logo', live: true });
$('theme-toggle').onclick = (e) => MO.themeSwap(e.currentTarget, () => {
  const t = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
  document.documentElement.dataset.theme = t; try { localStorage.setItem(THEME_KEY, t); } catch (e) { }
  figures.forEach(f => f.redraw());
  EXP.themeChanged();
});

// inspector: hover the button to open it, pin it to keep it open; the panels make room for it
const drawer = $('drawer');
let closeT = 0;
const openDrawer = () => { clearTimeout(closeT); document.body.classList.add('drawer-open'); };
const closeDrawer = () => { clearTimeout(closeT); closeT = setTimeout(() => { if (!drawer.matches(':hover') && !drawer.contains(document.activeElement)) document.body.classList.remove('drawer-open'); }, 380); };
const pinned = () => document.body.classList.contains('drawer-pinned');
export function pinDrawer(on, remember = true) {
  document.body.classList.toggle('drawer-pinned', on);
  $('drawer-pin').textContent = on ? 'Unpin' : 'Pin';
  if (!on) { document.activeElement?.blur?.(); document.body.classList.remove('drawer-open'); }
  if (remember) try { localStorage.setItem('fx-pin', on ? '1' : '0'); } catch (e) { }
}
drawer.addEventListener('mouseenter', openDrawer);
drawer.addEventListener('mouseleave', closeDrawer);
drawer.addEventListener('focusout', closeDrawer);
$('drawer-open').onclick = () => pinDrawer(true);
$('drawer-pin').onclick = () => pinDrawer(!pinned());
let pin0 = '1'; try { pin0 = localStorage.getItem('fx-pin') ?? '1'; } catch (e) { }
pinDrawer(pin0 !== '0' && innerWidth > 760, false);
document.querySelectorAll('.tabs button').forEach(b => b.onclick = () => showPane(b.dataset.pane));
export function showPane(p) {
  document.querySelectorAll('.tabs button').forEach(x => x.classList.toggle('on', x.dataset.pane === p));
  document.querySelectorAll('.pane').forEach(x => { const was = x.classList.contains('on'); x.classList.toggle('on', x.dataset.pane === p); if (!was && x.dataset.pane === p) MO.paneIn(x); });
}

document.addEventListener('fx-pane', (e) => { showPane(e.detail); if (!pinned()) openDrawer(); });

// navigation
export let currentView = 'explore';
MO.initRail($('steps'));
let shownOnce = false;
export function showView(v) {
  const changed = v !== currentView || !shownOnce; shownOnce = true;
  currentView = v;
  document.querySelectorAll('nav#steps button').forEach(x => x.classList.toggle('active', x.dataset.view === v));
  document.querySelectorAll('.view').forEach(x => x.classList.toggle('active', x.id === 'view-' + v));
  document.querySelectorAll('.ctl').forEach(x => x.classList.toggle('on', x.dataset.view === v));
  MO.placeRail();
  if (changed) { MO.enterView($('view-' + v)); MO.enterControls(document.querySelector(`.ctl.on[data-view=${v}]`)); }
  requestAnimationFrame(() => figures.forEach(f => { if (f.section === v) f.redraw(); }));
  EX.setExportSection(v);
  if (v !== 'explore' && innerWidth <= 1100 && pinned() && changed) pinDrawer(false, false);   // on a small window the drawer would cover the step
  if (v === 'data') document.dispatchEvent(new Event('inputs-changed'));
  if (v === 'report') REP.renderOptions();
}
document.querySelectorAll('nav#steps button').forEach(b => b.addEventListener('click', () => showView(b.dataset.view)));

const loading = (p, text) => { $('loader-bar').style.transform = `scaleX(${p})`; if (text) $('loader-sub').textContent = text; };
loading(0.35);
eng.ready.then(async r => {
  loading(0.8, 'Loading the brain');
  $('st-threads').textContent = `${r.threads} ${r.threads === 1 ? 'thread' : 'threads'}`;
  if (!crossOriginIsolated) { $('st-threads').classList.add('off'); $('st-threads').title = 'This page is not cross-origin isolated, so the engine runs on one thread.'; }
  $('st-gpu').textContent = r.gpu ? 'WebGPU' : 'No WebGPU'; $('st-gpu').title = r.gpu || 'Models run on CPU threads instead.';
  await Promise.race([EXP.refresh().catch(e => console.warn('template brain', e)), new Promise(res => setTimeout(res, 6000))]);
  loading(1);
  $('loader').classList.add('done'); setTimeout(() => $('loader').remove(), 400);
}).catch(e => { console.error('engine start failed', e); loading(1, 'The engine could not start: ' + (e.message || e)); });

export function setDataset(name) {
  S.dataset = name; $('dataset-name').textContent = name || 'No data loaded'; $('dataset').classList.toggle('on', !!name); if (name) MO.pop($('dataset'));
}

// ------------------------------------------------------------ inspector
const insHover = $('ins-hover'), insSel = $('ins-sel');
export function inspectHover(html) { if (html) insHover.innerHTML = html; }
export function inspectSelection(html) { insSel.innerHTML = html || '<p class="hint">Shift+drag on a plot to select a range.</p>'; }
function renderLinked() {
  const t = bus.get('time'), rt = bus.get('rawTime'), ch = bus.get('channel'), roi = bus.get('roi'), e = bus.get('edge');
  const roiName = roi ? A.roiName(roi) : null;
  $('ins-linked').innerHTML = [
    ['time', t != null ? `${(t * 1000).toFixed(1)} ms` : '–'],
    ['raw time', rt != null ? `${rt.toFixed(3)} s` : '–'],
    ['channel', ch || '–'],
    ['region', roiName || '–'],
    ['edge', e && S.conn ? `${S.conn.labels[e.i]} ↔ ${S.conn.labels[e.j]}` : '–'],
  ].map(([k, v]) => `<span>${k}</span><b>${esc(v)}</b>`).join('');
}
['time', 'rawTime', 'channel', 'roi', 'edge'].forEach(k => bus.on(k, renderLinked));
renderLinked();

// ---------------------------------------------------------------- notes
function renderNotes() {
  const items = [];
  figures.forEach(f => f.annos.forEach(a => items.push({ f, a })));
  $('n-notes').textContent = items.length ? items.length : '';
  $('notes-list').innerHTML = items.length ? items.map(({ f, a }, k) => `<div class="note-item" data-k="${k}"><span>${esc(a.text).replace(/\n/g, '<br>')}</span><button data-del="${k}" title="Delete">✕</button><small>${esc(f.spec.title)} · ${f.section}</small></div>`).join('')
    : '<p class="hint">No annotations yet.</p>';
  $('notes-list').querySelectorAll('.note-item').forEach(el => {
    const { f, a } = items[+el.dataset.k];
    el.querySelector('[data-del]').onclick = (e) => { e.stopPropagation(); f.removeAnno(a.id); };
    el.onclick = () => { showView(f.section); if (f.off) f.duo.set(f === f.duo.f.flat ? 'flat' : 'solid', true); f.host.scrollIntoView({ behavior: 'smooth', block: 'center' }); f.host.animate([{ boxShadow: '0 0 0 3px #FA4616' }, { boxShadow: '0 0 0 0 transparent' }], { duration: 1200 }); };
  });
}
hooks.annotationsChanged = renderNotes;

// =============================================================== DATA
const TYPE_SCALE = { mag: 1.5e-12, grad: 3e-11, eeg: 60e-6, eog: 200e-6, ecg: 1e-3, stim: 5, misc: 1, emg: 1e-4 };
S.raw = { mm: null, key: '', want: '', fetching: false };
/** Channel selection shared by raw traces, sensor layout, PSD, butterfly and topographies. */
S.chSel = new Set();
let chSeq = 0;
export function setChannelSelection(names, src) {
  S.chSel = new Set(names);
  msChans.set([...S.chSel], true);
  $('ch-sel-note').textContent = S.chSel.size ? `${S.chSel.size} selected` : '';
  bus.set('chanSel', ++chSeq, src);
}
const msTypes = new MultiSelect($('raw-types'), { placeholder: 'load a recording', onChange: () => { S.raw.key = ''; fRaw.redraw(); fSensors.redraw(); } });
const msChans = new MultiSelect($('raw-chans'), { placeholder: 'load a recording', noneLabel: 'none (all shown)', max: 3, onChange: (sel) => setChannelSelection(sel, 'picker') });
const msPsdTypes = new MultiSelect($('psd-types'), { placeholder: 'no MEG/EEG channels' });
const typeColor = (pal, t) => ({ mag: pal.trace, grad: pal.trace2, eeg: pal.mode === 'dark' ? 'rgba(80,210,140,0.6)' : 'rgba(22,128,74,0.55)' })[t] || pal.dim;

function rawPicks() {
  const types = new Set(msTypes.value);
  let picks = S.info.channels.map((c, i) => [c, i]).filter(([c]) => types.has(c.kind) && (!S.chSel.size || S.chSel.has(c.name))).map(([, i]) => i);
  const maxN = +$('raw-n').value;
  if (picks.length > maxN) { const stride = Math.ceil(picks.length / maxN); picks = picks.filter((_, k) => k % stride === 0); }
  return picks;
}
function rawWindow(f) {
  const dur = +$('raw-dur').value, D = S.info.duration;
  return f.view.x ? [f.view.x[0], f.view.x[1]] : [0, Math.min(dur, D)];
}
async function fetchRaw(f) {
  if (S.raw.fetching) { S.raw.again = true; return; }
  const [t0, t1] = rawWindow(f);
  const picks = rawPicks();
  const nout = Math.max(200, Math.min(2000, Math.floor(f.body.clientWidth || 1200)));
  const key = `${picks.join(',')}|${t0.toFixed(4)}|${t1.toFixed(4)}|${nout}`;
  if (key === S.raw.key || !picks.length) { if (!picks.length) { S.raw.mm = null; S.raw.picks = []; S.raw.key = key; f.draw(); } return; }
  S.raw.fetching = true;
  try {
    const mm = await eng.call('raw_window', [new Uint32Array(picks), Math.max(0, t0), t1 - t0, nout]);
    for (let c = 0; c < picks.length; c++) {
      let s = 0; for (let o = 0; o < nout * 2; o++) s += mm[c * nout * 2 + o];
      const m = s / (nout * 2); for (let o = 0; o < nout * 2; o++) mm[c * nout * 2 + o] -= m;
    }
    Object.assign(S.raw, { mm, key, picks, nout, t0, dur: t1 - t0, names: picks.map(i => S.info.channels[i].name), kinds: picks.map(i => S.info.channels[i].kind) });
  } finally { S.raw.fetching = false; }
  f.draw();
  if (S.raw.again) { S.raw.again = false; fetchRaw(f); }
}
function eventTimes() {
  if (!S.events || !S.info) return [];
  return S.events.samples.map((s, k) => [(s - S.info.first_samp) / S.info.sfreq, S.events.ids[k]]);
}
const fRaw = new Figure($('f-raw'), {
  id: 'raw', section: 'data', title: 'Raw recording', subtitle: 'min/max envelope, decimated in Rust · click a name to select', zoom: 'x', height: 440,
  empty: 'Load a MEG/EEG recording to browse it here.',
  ready: () => !!S.info,
  render(ctx, w, h, f, pal) {
    const [t0, t1] = rawWindow(f);
    const picks = rawPicks();
    const want = `${picks.join(',')}|${t0.toFixed(4)}|${t1.toFixed(4)}`;
    if (!S.raw.key.startsWith(want)) fetchRaw(f);
    if (!S.raw.mm) { ctx.fillStyle = pal.dim; ctx.font = `12px ${pal.font}`; ctx.fillText(S.raw.picks?.length === 0 ? 'No channels of the selected types' : 'loading…', 20, 30); return null; }
    const r = S.raw, amp = Math.pow(10, +$('raw-scale').value);
    const ch = bus.get('channel');
    const scale = r.kinds.map(k => 0.5 / (TYPE_SCALE[k] || 1) * amp);
    const colors = r.picks.map((i, c) => S.info.channels[i].bad ? pal.bad : typeColor(pal, r.kinds[c]));
    const L = P.traces(ctx, w, h, pal, { mm: r.mm, nch: r.picks.length, nout: r.nout, names: r.names, t0: r.t0, dur: r.dur, scale, colors, hi: r.names.indexOf(ch), events: eventTimes(), sel: r.names.map(n => S.chSel.has(n)) });
    L.full = { x: [0, S.info.duration] };
    return L;
  },
  hover(px, py, f) {
    const L = f.L; if (!L || !S.raw.mm) return null;
    const c = Math.floor((py - L.y) / L.dy), t = L.iX(px);
    if (c < 0 || c >= S.raw.picks.length) return null;
    const name = S.raw.names[c];
    return { html: `<b>${esc(name)}</b> ${S.info.channels[S.raw.picks[c]].bad ? '(bad)' : ''}${S.chSel.has(name) ? ' · selected' : ''}<br>t = ${t.toFixed(3)} s`, text: `${name}\nt = ${t.toFixed(3)} s`,
      anchor: { space: 'data', x: t, y: c + 0.5 }, onHover: () => { bus.set('channel', name, 'raw'); inspectHover(`<b>${esc(name)}</b> · ${S.info.channels[S.raw.picks[c]].kind}<br>t = ${t.toFixed(3)} s`); } };
  },
  click(px, py, hit, f, e) {
    if (!f.L) return;
    if (px < f.L.x && S.raw.mm) { // trace name: toggle selection
      const c = Math.floor((py - f.L.y) / f.L.dy), name = S.raw.names[c]; if (!name) return;
      const s = new Set(S.chSel); s.has(name) ? s.delete(name) : s.add(name); setChannelSelection(s, 'raw'); return;
    }
    bus.set('rawTime', f.L.iX(px), 'raw');
  },
  wheelY(fac) { $('raw-scale').value = (+$('raw-scale').value - Math.log10(fac)).toFixed(2); fRaw.redraw(); },
  select(r) { inspectSelection(r?.x ? `raw window ${r.x[0].toFixed(3)}–${r.x[1].toFixed(3)} s (${(r.x[1] - r.x[0]).toFixed(3)} s)` : null); },
  viewChanged() { const [a] = rawWindow(fRaw); bus.set('rawWin', a, 'raw'); },
  csv() {
    if (!S.raw.mm) return null;
    const r = S.raw, rows = [];
    for (let o = 0; o < r.nout; o++) rows.push([(r.t0 + r.dur * (o + 0.5) / r.nout).toFixed(5), ...r.picks.map((_, c) => r.mm[(c * r.nout + o) * 2 + 1].toExponential(5))]);
    return csvRows(['time_s', ...r.names.map(n => n + '_max')], rows);
  },
  json() { return S.raw.mm ? { t0: S.raw.t0, dur: S.raw.dur, channels: S.raw.names, selected: [...S.chSel], note: 'per-pixel min/max envelope', nout: S.raw.nout } : null; },
});
fRaw.L = null;
['raw-n', 'raw-scale'].forEach(id => $(id).addEventListener('input', () => { S.raw.key = ''; fRaw.redraw(); fSensors.redraw(); }));
$('raw-dur').addEventListener('change', () => { const [a] = rawWindow(fRaw); const d = +$('raw-dur').value; fRaw.view.x = [a, Math.min(S.info?.duration || d, a + d)]; S.raw.key = ''; fRaw.redraw(); });
bus.on('channel', () => { fRaw.redraw(); fSensors.redraw(); fButterfly.redraw(); fTopo.redraw(); fPsd.redraw(); });
bus.on('chanSel', () => { S.raw.key = ''; fRaw.redraw(); fSensors.redraw(); fButterfly.redraw(); fTopo.redraw(); fPsd.redraw(); fGfp.redraw(); fSeries.redraw(); });
bus.on('rawTime', (t) => { fRaw.markers.t = { x: t }; fRaw.drawOverlay(); fIca.markers.t = { x: t }; fIca.drawOverlay(); });
const plRaw = new Player($('pl-raw'), {
  get: () => S.info ? rawWindow(fRaw)[0] : null,
  set: (v) => { const d = +$('raw-dur').value, D = S.info.duration; const a = Math.max(0, Math.min(v, D - d)); fRaw.view.x = [a, a + Math.min(d, D)]; fRaw.redraw(); fIca.view.x = fRaw.view.x; fIca.redraw(); },
  range: () => S.info ? [0, Math.max(0, S.info.duration - +$('raw-dur').value)] : null,
  rate: 1, speed: 1, speeds: [0.25, 0.5, 1, 2, 4, 8], loop: false,
  label: (v) => `${v.toFixed(1)} s`,
});

// sensor layout: click to select sensors, Shift+drag a box, Ctrl/⌘+click to add
const layType = document.createElement('select'); layType.title = 'sensor type shown';
const selTools = document.createElement('span'); selTools.className = 'seltools';
selTools.innerHTML = '<button class="btn small" data-s="all">all</button><button class="btn small" data-s="none">none</button><button class="btn small" data-s="inv">invert</button><button class="btn small" data-s="lbl" title="sensor names">abc</button>';
function layout() { return S.topo.find(t => t.kind === layType.value) || S.topo[0]; }
const layNames = (lay, i) => String(lay.names[i]).split(/[ ,/]+/);
function sensorNames(lay, idx) { return idx.flatMap(i => layNames(lay, i)).filter(n => S.info.channels.some(c => c.name === n)); }
let showLabels = false;
function sensorSel(lay) { const sel = new Set(); if (S.chSel.size) lay.names.forEach((nm, i) => { if (String(nm).split(/[ ,/]+/).some(x => S.chSel.has(x))) sel.add(i); }); return sel; }
const fSensors = new Figure($('f-sensors'), {
  id: 'sensors', section: 'data', title: 'Sensor layout', subtitle: 'click / Shift+drag to select', zoom: 'px',
  empty: 'Sensor positions appear after loading a recording with sensor geometry.',
  ready: () => !!S.topo?.length,
  render(ctx, w, h, f, pal) {
    const lay = layout();
    const n = 2, grid = new Float32Array(n * n).fill(NaN);
    const sel = new Set(); lay.names.forEach((nm, i) => { if (String(nm).split(/[ ,/]+/).some(x => S.chSel.has(x))) sel.add(i); });
    const L = P.topomap(ctx, w, h, pal, { grid, n, pos: lay.pos, names: lay.names, radius: lay.radius, small: false, hi: bus.get('channel'), unit: '', sel, big: true, labelsOn: showLabels, noBar: true });
    ctx.fillStyle = pal.dim; ctx.font = `${11 * P.K(pal)}px ${pal.font}`; ctx.textAlign = 'left';
    ctx.fillText(`${lay.pos.length} ${lay.kind} locations${sel.size || !pal.print ? ` · ${sel.size} selected` : ''}`, 10 * P.K(pal), h - 8 * P.K(pal));
    L.lay = lay;
    return L;
  },
  hover(px, py, f) {
    const L = f.L; if (!L) return null;
    let best = -1, bd = 14;
    L.sens.forEach((s, i) => { const d = Math.hypot(s[0] - px, s[1] - py); if (d < bd) { bd = d; best = i; } });
    if (best < 0) return null;
    const names = layNames(L.lay, best);
    return { html: `<b>${esc(names.join(' · '))}</b>${names.some(n => S.chSel.has(n)) ? '<br>selected' : ''}`, text: names.join(' / '), anchor: { space: 'px', x: L.sens[best][0], y: L.sens[best][1] }, best, onHover: () => bus.set('channel', names[0], 'sensors') };
  },
  click(px, py, hit, f, e) {
    if (!hit || hit.best == null) return;
    const names = sensorNames(f.L.lay, [hit.best]), s = new Set(S.chSel);
    const on = names.every(n => s.has(n));
    if (!(e?.ctrlKey || e?.metaKey) && !on && s.size && !e?.shiftKey) { /* plain click on an unselected sensor adds it too */ }
    names.forEach(n => on ? s.delete(n) : s.add(n));
    setChannelSelection(s, 'sensors');
  },
  select(r, f) {
    if (!r?.px || !f.L) return;
    const [a, b] = r.px, x0 = Math.min(a[0], b[0]), x1 = Math.max(a[0], b[0]), y0 = Math.min(a[1], b[1]), y1 = Math.max(a[1], b[1]);
    const idx = f.L.sens.map((s, i) => [s, i]).filter(([s]) => s[0] >= x0 && s[0] <= x1 && s[1] >= y0 && s[1] <= y1).map(([, i]) => i);
    if (idx.length) setChannelSelection(new Set([...S.chSel, ...sensorNames(f.L.lay, idx)]), 'sensors');
    setTimeout(() => f.clearSelection(), 0);
  },
  csv() { const lay = layout(); return csvRows(['names', 'x', 'y', 'selected'], lay.pos.map((p, i) => [lay.names[i], p[0], p[1], layNames(lay, i).some(n => S.chSel.has(n)) ? 1 : 0])); },
  json() { return { type: layout()?.kind, selected: [...S.chSel] }; },
});
fSensors.extra.append(layType, selTools);
layType.onchange = () => fSensors.redraw();
selTools.onclick = (e) => {
  const a = e.target.closest('[data-s]')?.dataset.s; if (!a || !S.topo?.length) return;
  const lay = layout(), all = sensorNames(lay, lay.names.map((_, i) => i));
  if (a === 'lbl') { showLabels = !showLabels; e.target.classList.toggle('on', showLabels); fSensors.redraw(); return; }
  setChannelSelection(a === 'all' ? new Set([...S.chSel, ...all]) : a === 'none' ? new Set() : new Set([...S.chSel].filter(n => !all.includes(n)).concat(all.filter(n => !S.chSel.has(n)))), 'sensors');
};

// PSD: every good channel of the chosen types; the selection is drawn on top
const fPsd = new Figure($('f-psd'), {
  id: 'psd', section: 'data', title: 'Power spectral density', subtitle: 'Welch · selected channels and mean', zoom: 'xy',
  empty: 'Compute the spectrum in the Inspector.',
  ready: () => !!S.psd,
  render(ctx, w, h, f, pal) {
    const r = S.psd, ch = bus.get('channel'), show = $('psd-show').value, sc = $('psd-scale').value;
    const conv = (y) => sc === 'db' ? y : sc === 'log' ? Array.from(y, v => v / 10) : Array.from(y, v => Math.pow(10, v / 10));
    const ys = [], colors = [], legend = [], lws = [], shade = [];
    const selIdx = r.names.map((n, i) => S.chSel.has(n) ? i : -1).filter(i => i >= 0);
    for (const t of r.types) {
      const idx = r.names.map((n, i) => r.kinds[i] === t ? i : -1).filter(i => i >= 0);
      const base = typeColor(pal, t);
      if (show === 'all') idx.forEach(i => { ys.push(conv(r.ys[i])); colors.push(base); legend.push(null); lws.push(0.6); shade.push(null); });
      const use = show === 'sel' && selIdx.some(i => r.kinds[i] === t) ? idx.filter(i => S.chSel.has(r.names[i])) : idx;
      if (show === 'sel') use.forEach(i => { if (S.chSel.has(r.names[i])) { ys.push(conv(r.ys[i])); colors.push(base); legend.push(null); lws.push(0.9); shade.push(null); } });
      const mean = new Float64Array(r.freqs.length), sd = new Float64Array(r.freqs.length);
      use.forEach(i => r.ys[i].forEach((v, k) => mean[k] += v / use.length));
      use.forEach(i => r.ys[i].forEach((v, k) => sd[k] += (v - mean[k]) ** 2 / Math.max(1, use.length - 1)));
      for (let k = 0; k < sd.length; k++) sd[k] = Math.sqrt(sd[k]);
      ys.push(conv(mean)); colors.push(t === 'grad' ? pal.acc : t === 'mag' ? pal.acc2 : pal.series[2]); lws.push(2);
      legend.push(`${t} mean (${use.length}${show === 'sel' && use.length < idx.length ? ' selected' : ''})`);
      shade.push(show === 'mean' ? [conv(mean.map((m, k) => m - sd[k])), conv(mean.map((m, k) => m + sd[k]))] : null);
    }
    f._ys = ys;
    const hi = ch ? r.names.indexOf(ch) : -1;
    if (hi >= 0) { ys.push(conv(r.ys[hi])); colors.push(pal.acc); legend.push(ch); lws.push(1.6); shade.push(null); }
    return P.lines(ctx, w, h, pal, { xs: r.freqs, ys, colors, lws, legend, shade, view: f.view, xlabel: 'frequency (Hz)', ylabel: sc === 'db' ? 'power (dB)' : sc === 'log' ? 'log10 power' : 'power' });
  },
  hover(px, py, f) {
    const L = f.L, r = S.psd; if (!L || px < L.x) return null;
    const fq = L.iX(px); let k = 0; while (k < r.freqs.length - 1 && r.freqs[k] < fq) k++;
    const sc = $('psd-scale').value, yv = L.iY(py), cv = (v) => sc === 'db' ? v : sc === 'log' ? v / 10 : Math.pow(10, v / 10);
    let best = -1, bd = Infinity;
    r.ys.forEach((y, c) => { const d = Math.abs(cv(y[k]) - yv); if (d < bd) { bd = d; best = c; } });
    const nm = r.names[best];
    return { html: `<b>${r.freqs[k].toFixed(2)} Hz</b><br>${esc(nm)} (${r.kinds[best]}): ${r.ys[best][k].toFixed(1)} dB`, text: `${nm} · ${r.freqs[k].toFixed(1)} Hz · ${r.ys[best][k].toFixed(1)} dB`,
      anchor: { space: 'data', x: r.freqs[k], y: cv(r.ys[best][k]) }, onHover: () => bus.set('channel', nm, 'psd') };
  },
  click(px, py, hit, f, e) { const nm = bus.get('channel'); if (!nm || !(e?.ctrlKey || e?.metaKey || e?.shiftKey)) return; const s = new Set(S.chSel); s.has(nm) ? s.delete(nm) : s.add(nm); setChannelSelection(s, 'psd'); },
  select(r) {
    if (!r?.x || !S.psd) return inspectSelection(null);
    const p = S.psd, use = p.names.map((n, i) => (!S.chSel.size || S.chSel.has(n)) ? i : -1).filter(i => i >= 0);
    let sum = 0, n = 0, pk = -Infinity, pf = 0;
    p.freqs.forEach((fq, k) => { if (fq >= r.x[0] && fq <= r.x[1]) { const m = use.reduce((a, i) => a + p.ys[i][k], 0) / use.length; sum += m; n++; if (m > pk) { pk = m; pf = fq; } } });
    inspectSelection(`band ${r.x[0].toFixed(1)}–${r.x[1].toFixed(1)} Hz · ${use.length} channels<br>mean ${(sum / Math.max(n, 1)).toFixed(1)} dB · peak ${pk.toFixed(1)} dB at ${pf.toFixed(1)} Hz`);
  },
  csv() { const p = S.psd; return csvRows(['freq_hz', ...p.names.map((n, i) => `${n} (${p.kinds[i]})`)], p.freqs.map((f, k) => [f, ...p.ys.map(y => y[k].toFixed(3))])); },
  json() { return { types: S.psd.types, freqs: S.psd.freqs, unit: 'dB re 1 unit²/Hz', channels: S.psd.names, selected: [...S.chSel] }; },
});
['psd-show', 'psd-scale'].forEach(id => $(id).addEventListener('change', () => { fPsd.view = { x: null, y: null }; fPsd.redraw(); }));
export async function runPsd(types = msPsdTypes.value) {
  if (!S.info) return;
  if (typeof types === 'string') types = [types];
  if (!types.length) return toast('Choose at least one channel type for the PSD', true);
  const fmax = Math.min(S.info.sfreq / 2 - 1, 120);
  const out = { freqs: null, ys: [], names: [], kinds: [], types: [], label: S.filterDesc || 'raw' };
  for (const type of types) {
    const r = await job('PSD ' + type, () => eng.json('psd', [0.5, fmax, type]));
    const nf = r.nf;
    out.freqs = r.freqs; out.types.push(type);
    for (let c = 0; c < r.n_ch; c++) { out.ys.push(r.psd_db.slice(c * nf, (c + 1) * nf)); out.names.push(r.names?.[c] ?? `${type}${c}`); out.kinds.push(type); }
    const mean = new Float64Array(nf); for (let c = 0; c < r.n_ch; c++) for (let k = 0; k < nf; k++) mean[k] += r.psd_db[c * nf + k] / r.n_ch;
    S.psdHist = (S.psdHist || []).filter(x => x.label !== out.label || x.type !== type).concat([{ label: out.label, type, freqs: r.freqs, mean }]).slice(-6);
  }
  S.psd = out; S.psd.type = types[0];
  record('psd', { type: types[0], types });
  fPsd.view = { x: null, y: null }; fPsd.redraw(); fPsd2.redraw();
}
$('psd-run').onclick = async () => { const b = $('psd-run'); busy(b, true); try { await runPsd(); } catch (e) { } finally { busy(b, false); } };

export function renderEvents(ev) {
  S.events = ev && ev.samples ? { samples: ev.samples, ids: ev.ids } : S.events;
  const counts = ev?.counts || [];
  $('events-note').textContent = ev?.channel ? `from ${ev.channel}` : '';
  $('events-table').innerHTML = counts.length ? table(['event id', 'label', 'count'], counts.map(c => [c.id, esc(S.eventLabels?.[c.id] || ''), c.count]), { num: [0, 2] })
    : '<p class="hint">No events found (resting state). Connectivity will use continuous data.</p>';
  $('cond-builder').innerHTML = counts.length ? counts.map(c => {
    const lbl = S.eventLabels?.[c.id];
    const def = lbl ? lbl : (c.count >= 5 && c.id < 256 ? 'event ' + c.id : '');
    return `<span class="cond"><b>${c.id}</b><span class="note">×${c.count}</span><input type="text" data-id="${c.id}" value="${esc(def)}" placeholder="ignore"></span>`;
  }).join('') + '<p class="hint">Same name = same condition; empty = ignored.</p>' : '<p class="hint">No events in this recording.</p>';
  fRaw.redraw();
}
function conditions() {
  const m = new Map();
  document.querySelectorAll('#cond-builder input[type=text]').forEach(i => { const n = i.value.trim(); if (n) { if (!m.has(n)) m.set(n, []); m.get(n).push(+i.dataset.id); } });
  return [...m.entries()];
}

/** Called by inputs.js after a recording is loaded into the engine. */
export async function onRecordingLoaded(r, name) {
  S.info = r; S.fileName = name; S.events = null; S.psd = null; S.psdHist = []; S.ica = null; S.conds = []; S.evSummary = []; S.evData = [];
  S.filterDesc = '';
  const types = {}; r.channels.forEach(c => types[c.kind] = (types[c.kind] || 0) + 1);
  $('meg-meta').innerHTML = kv('file', esc(name)) + kv('format', r.format || 'FIF') + kv('duration', r.duration.toFixed(1) + ' s') + kv('sfreq', (+r.sfreq.toFixed(2)) + ' Hz') +
    Object.entries(types).map(([k, v]) => kv(k, v)).join('') + kv('dig', r.n_dig) + (r.ssp_applied ? kv('SSP', r.ssp_applied) : '') + kv('bads', r.bads.length) +
    (r.has_sensor_geometry === false && r.n_meg > 0 ? kv('MEG geometry', 'none') : '') + kv('parsed', fmtMs(r.total_ms || 0)) +
    (r.notes?.length ? `<div class="note">${r.notes.map(esc).join(' · ')}</div>` : '');
  $('drop-meg').classList.add('loaded');
  S.topo = JSON.parse(await eng.call('topo_layout'));
  const firstType = ['mag', 'grad', 'eeg', 'misc'].find(t => types[t]);
  const kinds = Object.keys(types).sort((a, b) => ['mag', 'grad', 'eeg', 'eog', 'ecg', 'emg', 'misc', 'stim'].indexOf(a) - ['mag', 'grad', 'eeg', 'eog', 'ecg', 'emg', 'misc', 'stim'].indexOf(b));
  msTypes.setOptions(kinds.map(k => ({ value: k, label: `${k} (${types[k]})` })), false); if (firstType) msTypes.set([firstType], true);
  msChans.setOptions(r.channels.map(c => ({ value: c.name, label: c.name + (c.bad ? ' (bad)' : ''), group: c.kind })), false);
  S.chSel = new Set(); $('ch-sel-note').textContent = '';
  layType.innerHTML = S.topo.map(t => `<option value="${t.kind}">${t.kind}</option>`).join('');
  if (!S.topo.find(t => t.kind === $('ev-type').value) && S.topo[0]) $('ev-type').value = S.topo[0].kind;
  const dataKinds = ['mag', 'grad', 'eeg'].filter(t => types[t]);
  msPsdTypes.setOptions(dataKinds.map(k => ({ value: k, label: k })), false); msPsdTypes.set(dataKinds, true);
  $('psd-run').disabled = !dataKinds.length;
  fRaw.view = { x: null, y: null }; S.raw.key = ''; S.raw.mm = null;
  renderEvents(r.events);
  EEG.onRecording({ ...r, restoring: S.restoring });
  figures.forEach(f => f.redraw());
  markDone('data');
  if (r.line_freq) $('f-notch').placeholder = `${r.line_freq},${2 * r.line_freq}`;
  setDataset(name);
  renderHistory();
}

// ========================================================= PREPROCESS
function renderHistory() {
  const rows = S.recipe.filter(r => ['load_meg', 'load_bids', 'filter', 'ica_fit', 'ica_apply', 'set_bads', 'set_events', 'set_montage', 'set_reference', 'set_modality'].includes(r.op))
    .map(r => [r.op.replace('_', ' '), esc(describeOp(r)), r.at.slice(11, 19)]);
  $('pre-history').innerHTML = rows.length ? table(['step', 'details', 'at'], rows) : '<p class="hint">No processing yet.</p>';
}
function describeOp(r) {
  const p = r.params || {};
  switch (r.op) {
    case 'load_meg': return (p.file?.name || '') + (p.companions?.length ? ' + ' + p.companions.map(c => c.name).join(', ') : '');
    case 'set_montage': return p.name === 'custom' ? `custom (${p.custom?.names?.length || 0} electrodes)` : p.name;
    case 'set_reference': return p.kind === 'average' ? 'average' : p.chans.join(', ');
    case 'set_modality': return p.modality;
    case 'load_bids': return `${p.subject}${p.session ? ' / ' + p.session : ''} · ${p.run || ''}`;
    case 'filter': return `${p.l_freq ?? 'DC'}–${p.h_freq ?? 'Nyq'} Hz${p.notch?.length ? ' · notch ' + p.notch.join(',') : ''}`;
    case 'ica_fit': return `${p.n} components (seed ${p.seed})`;
    case 'ica_apply': return `removed ${p.exclude.join(', ') || 'none'}`;
    case 'set_bads': return p.bads.join(', ');
    case 'set_events': return `${p.events.length} events`;
    default: return JSON.stringify(p).slice(0, 80);
  }
}
onLog(() => { renderHistory(); });

export async function runFilter(p) {
  const r = await job('filter', () => eng.json('filter', [JSON.stringify(p)]));
  S.filterDesc = r.desc;
  $('f-out').textContent = `${r.desc} · ${r.taps} taps · ${fmtMs(r.ms)}`;
  record('filter', p);
  S.raw.key = ''; fRaw.redraw(); markDone('pre'); renderHistory();
  if (S.psd) await runPsd(S.psd.types);
}
$('f-run').onclick = async () => {
  const b = $('f-run'); busy(b, true);
  try {
    const notch = $('f-notch').value.split(',').map(Number).filter(x => x > 0);
    const l = parseFloat($('f-l').value), h = parseFloat($('f-h').value);
    await runFilter({ l_freq: isFinite(l) && l > 0 ? l : null, h_freq: isFinite(h) && h > 0 ? h : null, notch });
  } finally { busy(b, false); }
};

const fPsd2 = new Figure($('f-psd2'), {
  id: 'psd-compare', section: 'pre', title: 'Spectrum before / after', subtitle: 'mean PSD per processing state', zoom: 'xy',
  empty: 'Compute the PSD (Data step) before and after filtering to compare.',
  ready: () => (S.psdHist || []).length > 0,
  render(ctx, w, h, f, pal) {
    const H = S.psdHist; const xs = H[H.length - 1].freqs;
    return P.lines(ctx, w, h, pal, { xs, ys: H.map(x => x.mean), legend: H.map(x => `${x.type} · ${x.label}`), lw: 1.8, view: f.view, xlabel: 'frequency (Hz)', ylabel: 'power (dB)' });
  },
  hover(px, py, f) { const L = f.L; if (!L) return null; const H = S.psdHist, xs = H[H.length - 1].freqs; const fq = L.iX(px); let k = 0; while (k < xs.length - 1 && xs[k] < fq) k++; return { html: `<b>${xs[k].toFixed(2)} Hz</b><br>` + H.map(x => `${esc(x.label)}: ${x.mean[k]?.toFixed(1)} dB`).join('<br>'), anchor: { space: 'data', x: xs[k], y: H[H.length - 1].mean[k] } }; },
  csv() { const H = S.psdHist, xs = H[H.length - 1].freqs; return csvRows(['freq_hz', ...H.map(x => x.label)], xs.map((f, k) => [f, ...H.map(x => x.mean[k]?.toFixed(3))])); },
});

const fIca = new Figure($('f-ica'), {
  id: 'ica-sources', section: 'pre', title: 'ICA source time courses', subtitle: 'red = marked for removal', zoom: 'x', height: 440,
  empty: 'Fit ICA in the Inspector.',
  ready: () => !!S.ica,
  render(ctx, w, h, f, pal) {
    const [t0, t1] = f.view.x || rawWindow(fRaw);
    const key = `${t0.toFixed(3)}|${t1.toFixed(3)}|${Math.floor(w)}`;
    if (S.icaWin?.key !== key && !S.icaWin?.loading) {
      S.icaWin = { ...(S.icaWin || {}), loading: true };
      const nout = Math.max(200, Math.floor(w));
      eng.call('ica_sources_window', [t0, t1 - t0, nout]).then(mm => {
        let sd = 0; for (const v of mm) sd += v * v; sd = Math.sqrt(sd / mm.length) || 1;
        S.icaWin = { key, mm, nout, t0, dur: t1 - t0, sd, loading: false }; f.draw();
      }).catch(() => { S.icaWin.loading = false; });
    }
    const W = S.icaWin; if (!W?.mm) return null;
    const n = S.ica.n_comp, hi = S.icaHi ?? -1;
    const L = P.traces(ctx, w, h, pal, { mm: W.mm, nch: n, nout: W.nout, names: [...Array(n).keys()].map(c => 'IC' + String(c).padStart(2, '0')), t0: W.t0, dur: W.dur, scale: 0.18 / W.sd,
      colors: [...Array(n).keys()].map(c => S.icaEx.has(c) ? pal.bad : pal.trace), hi });
    L.full = { x: [0, S.info.duration] };
    return L;
  },
  hover(px, py, f) {
    const L = f.L; if (!L) return null;
    const c = Math.floor((py - L.y) / L.dy); if (c < 0 || c >= S.ica.n_comp) return null;
    return { html: `<b>IC${String(c).padStart(2, '0')}</b> · ${(100 * S.ica.explained[c]).toFixed(1)}% var<br>EOG r=${S.ica.scores.eog[c].toFixed(2)} · ECG r=${S.ica.scores.ecg[c].toFixed(2)}${S.icaEx.has(c) ? '<br><b>marked for removal</b>' : ''}`,
      text: `IC${c}: EOG ${S.ica.scores.eog[c].toFixed(2)}, ECG ${S.ica.scores.ecg[c].toFixed(2)}`, anchor: { space: 'data', x: L.iX(px), y: c + 0.5 },
      onHover: () => { if (S.icaHi !== c) { S.icaHi = c; document.querySelectorAll('.icacomp').forEach((d, k) => d.classList.toggle('hl', k === c)); } } };
  },
  click(px, py, hit, f) { const c = Math.floor((py - f.L.y) / f.L.dy); if (c >= 0 && c < S.ica.n_comp) toggleIc(c); },
  viewChanged(f) { if (f.view.x) { fRaw.view.x = f.view.x; fRaw.redraw(); } },
  csv() { const W = S.icaWin; if (!W?.mm) return null; const n = S.ica.n_comp, rows = []; for (let o = 0; o < W.nout; o++) rows.push([(W.t0 + W.dur * (o + 0.5) / W.nout).toFixed(5), ...[...Array(n).keys()].map(c => W.mm[(c * W.nout + o) * 2 + 1].toExponential(4))]); return csvRows(['time_s', ...[...Array(n).keys()].map(c => 'IC' + c)], rows); },
  json() { return { n_comp: S.ica.n_comp, explained: S.ica.explained, scores: S.ica.scores, exclude: [...S.icaEx] }; },
});
function toggleIc(c) {
  S.icaEx.has(c) ? S.icaEx.delete(c) : S.icaEx.add(c);
  document.querySelectorAll('.icacomp')[c]?.classList.toggle('ex', S.icaEx.has(c));
  fIca.redraw();
}
export async function runIcaFit(n, seed) {
  const r = await job('ICA fit', () => eng.json('ica_fit', [n, seed]));
  S.ica = r; S.icaEx = new Set(r.scores.exclude); S.icaWin = null;
  $('ica-out').textContent = `${r.n_comp} components · ${r.iterations} iterations · ${fmtMs(r.fit_ms)} · auto-flagged: ${r.scores.exclude.join(', ') || 'none'}${r.has_eog ? '' : ' (no EOG channel)'}`;
  resetRecipeFrom(['ica_fit', 'ica_apply']); record('ica_fit', { n, seed });
  const grid = $('ica-grid'); grid.innerHTML = '';
  // scalp maps on the sensor type the ICA was fitted on
  const st = await eng.json('icalabel_status').catch(() => ({}));
  const lay = S.topo.find(t => t.kind === (st.auto === 'iclabel' ? 'eeg' : 'mag')) || S.topo[0];
  S.icaTopos = [];
  window.dispatchEvent(new Event('fx-ica-fitted'));
  for (let c = 0; c < r.n_comp; c++) {
    const d = document.createElement('div'); d.className = 'icacomp' + (S.icaEx.has(c) ? ' ex' : '');
    d.innerHTML = `<b>IC${String(c).padStart(2, '0')}</b> <span class="sc">${(100 * r.explained[c]).toFixed(1)}%</span><canvas></canvas><div class="sc cor"><span>EOG ${r.scores.eog[c].toFixed(2)}</span><span>ECG ${r.scores.ecg[c].toFixed(2)}</span></div>`;
    d.onclick = () => toggleIc(c);
    d.onmouseenter = () => { S.icaHi = c; fIca.redraw(); };
    grid.appendChild(d);
    if (lay) {
      const img = await eng.call('topomap', [lay.kind, -(c + 1), 0]);
      S.icaTopos.push(img);
      const cv = d.querySelector('canvas'), dpr = devicePixelRatio || 1;
      const cs = cv.clientWidth || 120;   // the step can be hidden while ICA runs from a script or a session
      cv.width = cv.height = cs * dpr;
      const ctx = cv.getContext('2d'); ctx.scale(dpr, dpr);
      P.topomap(ctx, cs, cs, palette(), { grid: img, n: lay.grid, radius: lay.radius, small: true });
    }
  }
  $('ica-apply').disabled = false;
  fIca.redraw();
}
window.addEventListener('fx-ica-ex', () => { document.querySelectorAll('.icacomp').forEach((d, k) => d.classList.toggle('ex', S.icaEx?.has(k))); fIca.redraw(); });
$('ica-run').onclick = async () => { const b = $('ica-run'); busy(b, true); try { await runIcaFit(+$('ica-n').value, +$('ica-seed').value); } finally { busy(b, false); } };
export async function runIcaApply(ex) {
  const r = await job('ICA apply', () => eng.json('ica_apply', [new Uint32Array(ex)]));
  record('ica_apply', { exclude: ex });
  toast(`Removed ${ex.length} components in ${fmtMs(r.ms)}`, 'ok'); S.raw.key = ''; fRaw.redraw(); renderHistory();
}
$('ica-apply').onclick = () => runIcaApply([...S.icaEx].sort((a, b) => a - b));

// ============================================================= EVOKED
const UNIT = { mag: [1e15, 'fT'], grad: [1e13, 'fT/cm'], eeg: [1e6, 'µV'] };
const evCond = () => +$('ev-cond').value || 0;
const evType = () => $('ev-type').value;
function evTimes(sm) { return [...Array(sm.nt).keys()].map(t => sm.tmin + t / sm.sfreq); }
function evIdx(sm, t) { return Math.max(0, Math.min(sm.nt - 1, Math.round((t - sm.tmin) * sm.sfreq))); }

export async function runEpochs(req) {
  const r = await job('epochs + evoked', () => eng.json('make_epochs', [JSON.stringify(req)]));
  S.conds = r.conditions; S.epochReq = req;
  $('ep-out').textContent = r.conditions.map(c => `${c.name}: ${c.nave} kept / ${c.rejected} rejected`).join(' · ') + ` · noise cov: ${r.noise_cov} · ${fmtMs(r.ms)}`;
  fillCondSelects(r.conditions);
  S.evSummary = []; S.evData = [];
  for (let i = 0; i < r.conditions.length; i++) { S.evSummary.push(JSON.parse(await eng.call('evoked_summary', [i]))); S.evData.push(await eng.call('evoked', [i])); }
  resetRecipeFrom(['epochs']); record('epochs', req);
  $('cond-table').innerHTML = table(['condition', 'event ids', 'kept', 'rejected'], r.conditions.map((c, i) => [esc(c.name), (req.conditions[i]?.[1] || []).join(', '), c.nave, c.rejected]), { num: [2, 3] });
  setPeakTime();
  S.topoSeries = null;
  $('pl-evoked').classList.add('on');
  [fButterfly, fTopo, fGfp, fSeries].forEach(f => { f.view = { x: null, y: null }; f.redraw(); });
  markDone('evoked');
}
$('ep-run').onclick = async () => {
  if (!S.info) return toast('Load a recording first', true);
  const b = $('ep-run'); busy(b, true);
  try {
    const req = { conditions: conditions(), tmin: +$('ep-tmin').value, tmax: +$('ep-tmax').value, baseline: [+$('ep-tmin').value, 0],
      reject_grad: +$('ep-rg').value > 0 ? +$('ep-rg').value * 1e-13 : null, reject_mag: +$('ep-rm').value > 0 ? +$('ep-rm').value * 1e-15 : null,
      reject_eeg: +$('ep-re').value > 0 ? +$('ep-re').value * 1e-6 : null };
    if (!req.conditions.length) throw new Error('name at least one condition');
    await runEpochs(req);
  } finally { busy(b, false); }
};
function fillCondSelects(conds) {
  for (const sel of [$('ev-cond'), $('src-cond'), $('diff-a'), $('diff-b')]) sel.innerHTML = conds.map((c, i) => `<option value="${i}">${esc(c.name)} (n=${c.nave})</option>`).join('');
  if (conds.length > 1) $('diff-b').value = '1';
  $('erp-table').innerHTML = '';
  document.dispatchEvent(new CustomEvent('fx-conds', { detail: conds }));
}
export async function runErp(req) {
  const r = await job('ERP measures', () => eng.json('erp_measures', [JSON.stringify(req)]));
  const sc = r.kind === 'eeg' ? [1e6, 'µV'] : r.kind === 'grad' ? [1e13, 'fT/cm'] : [1e15, 'fT'];
  const isArea = r.measure === 'area50', isMean = r.measure === 'mean';
  const rows = r.channels.map(c => [esc(c.name), (c.value * sc[0] * (isArea ? 1e3 : 1)).toFixed(2), c.latency == null ? '–' : (1000 * c.latency).toFixed(1)]);
  const order = rows.map((_, i) => i).sort((a, b) => Math.abs(r.channels[b].value) - Math.abs(r.channels[a].value));
  $('erp-table').innerHTML = `<p class="note">${esc(r.condition)} · ${esc($('erp-measure').selectedOptions[0]?.text || r.measure)} · ${(1000 * r.tmin).toFixed(0)}–${(1000 * r.tmax).toFixed(0)} ms</p>` +
    table(['channel', isArea ? `area (${sc[1]}·ms)` : sc[1], isMean ? '' : 'latency (ms)'], order.map(i => rows[i]), { num: [1, 2] });
  $('erp-note').textContent = `${r.channels.length} ${r.kind} channels measured`;
  S.erp = r; record('erp', req);
  return r;
}
$('erp-run').onclick = () => {
  if (!S.conds.length) return toast('Make epochs first', true);
  runErp({ condition: +$('ev-cond').value, kind: $('ev-type').value, tmin: +$('erp-tmin').value, tmax: +$('erp-tmax').value, measure: $('erp-measure').value }).catch(() => { });
};
export async function runDifference(a, b) {
  const r = await job('difference wave', () => eng.json('evoked_difference', [a, b]));
  S.conds.push({ name: r.name, nave: r.nave, rejected: 0, n_times: r.n_times, tmin: r.tmin });
  S.evSummary.push(JSON.parse(await eng.call('evoked_summary', [r.index]))); S.evData.push(await eng.call('evoked', [r.index]));
  fillCondSelects(S.conds);
  $('ev-cond').value = String(r.index);
  record('evoked_difference', { a, b });
  $('cond-table').innerHTML = table(['condition', 'event ids', 'kept', 'rejected'], S.conds.map((c, i) => [esc(c.name), (S.epochReq?.conditions[i]?.[1] || []).join(', '), c.nave, c.rejected]), { num: [2, 3] });
  [fButterfly, fTopo, fGfp, fSeries].forEach(f => f.redraw());
  toast(`Added ${r.name} (effective n=${r.nave})`, 'ok');
  return r;
}
$('diff-run').onclick = () => { const a = +$('diff-a').value, b = +$('diff-b').value; if (a === b) return toast('Pick two different conditions', true); runDifference(a, b).catch(() => { }); };
function setPeakTime() {
  const sm = S.evSummary[evCond()]; if (!sm) return;
  const g = sm.gfp[evType()] || Object.values(sm.gfp)[0]; if (!g) return;
  const ts = evTimes(sm); let k = 0; for (let t = 0; t < g.length; t++) if (ts[t] > 0.05 && g[t] > g[k]) k = t;
  bus.set('time', ts[k], 'auto');
}
['ev-cond', 'ev-type'].forEach(id => $(id).addEventListener('change', () => { S.topoSeries = null; [fButterfly, fTopo, fGfp, fSeries].forEach(f => f.redraw()); }));

function evLines(sm) {
  const type = evType(), data = S.evData[evCond()];
  const idx = S.info.channels.map((c, i) => [c, i]).filter(([c]) => c.kind === type && !c.bad).map(([, i]) => i);
  const [u, unit] = UNIT[type] || [1, ''];
  return { idx, unit, u, ys: idx.map(c => Array.from(data.subarray(c * sm.nt, (c + 1) * sm.nt), v => v * u)), names: idx.map(c => S.info.channels[c].name) };
}
const fButterfly = new Figure($('f-butterfly'), {
  id: 'butterfly', section: 'evoked', title: 'Evoked response', subtitle: 'butterfly + GFP', zoom: 'xy', height: 330,
  empty: 'Make epochs in the Inspector to see evoked responses.',
  ready: () => S.evSummary.length > 0,
  render(ctx, w, h, f, pal) {
    const sm = S.evSummary[evCond()], E = evLines(sm), ts = evTimes(sm);
    const g = sm.gfp[evType()]?.map(v => v * E.u);
    const hi = E.names.indexOf(bus.get('channel'));
    f._E = E;
    // selected channels drawn on top in series colors, the rest stay as a pale butterfly
    const selC = E.names.map((n, i) => S.chSel.has(n) ? i : -1).filter(i => i >= 0);
    const order = selC.length ? E.ys.map((_, i) => i).filter(i => !S.chSel.has(E.names[i])).concat(selC) : null;
    const ys = order ? order.map(i => E.ys[i]) : E.ys;
    const colors = order ? order.map((i, k) => k < order.length - selC.length ? pal.trace : pal.series[(k - order.length + selC.length) % pal.series.length]) : [pal.trace];
    const lws = order ? order.map((i, k) => k < order.length - selC.length ? 0.7 : 1.6) : null;
    const legend = order && selC.length <= 8 ? order.map((i, k) => k < order.length - selC.length ? null : E.names[i]) : null;
    const hiN = order ? order.indexOf(hi) : hi;
    return P.lines(ctx, w, h, pal, { xs: ts, ys, colors, lws, legend, lw: 0.9, view: f.view, xlabel: 'time (s)', ylabel: `${evType()} (${E.unit})`, zero: true,
      fill: g ? { y: g, color: 'rgba(250,70,22,0.30)', base: 0 } : null, hi: hiN >= 0 ? hiN : null, bands: [{ x0: sm.tmin, x1: 0, color: pal.mode === 'dark' ? 'rgba(255,255,255,0.03)' : 'rgba(0,0,0,0.025)' }] });
  },
  hover(px, py, f) {
    const L = f.L, E = f._E; if (!L || !E || px < L.x) return null;
    const sm = S.evSummary[evCond()], t = L.iX(px), k = evIdx(sm, t), yv = L.iY(py);
    let best = -1, bd = Infinity; E.ys.forEach((y, c) => { const d = Math.abs(y[k] - yv); if (d < bd) { bd = d; best = c; } });
    const near = best >= 0 && Math.abs(L.Y(E.ys[best][k]) - py) < 12;
    return { html: `<b>${(t * 1000).toFixed(1)} ms</b>${near ? `<br>${esc(E.names[best])}: ${P.fmt(E.ys[best][k])} ${E.unit}` : ''}<br>GFP ${P.fmt((sm.gfp[evType()]?.[k] || 0) * E.u)} ${E.unit}`,
      text: near ? `${E.names[best]} · ${(t * 1000).toFixed(0)} ms\n${P.fmt(E.ys[best][k])} ${E.unit}` : `${(t * 1000).toFixed(0)} ms`,
      anchor: near ? { space: 'data', x: evTimes(sm)[k], y: E.ys[best][k] } : { space: 'data', x: t, y: yv },
      onHover: () => { bus.set('hoverTime', t, 'butterfly'); if (near) bus.set('channel', E.names[best], 'butterfly'); } };
  },
  leave() { bus.set('hoverTime', null); },
  click(px, py, hit, f) { if (f.L) bus.set('time', f.L.iX(px), 'butterfly'); },
  select(r) {
    if (!r?.x) return inspectSelection(null);
    const sm = S.evSummary[evCond()], g = sm.gfp[evType()], ts = evTimes(sm), u = (UNIT[evType()] || [1])[0];
    let pk = 0, pt = 0, sum = 0, n = 0;
    ts.forEach((t, k) => { if (t >= r.x[0] && t <= r.x[1]) { sum += g[k]; n++; if (g[k] > pk) { pk = g[k]; pt = t; } } });
    inspectSelection(`window ${(r.x[0] * 1000).toFixed(0)}–${(r.x[1] * 1000).toFixed(0)} ms<br>GFP peak ${P.fmt(pk * u)} at ${(pt * 1000).toFixed(0)} ms · mean ${P.fmt(sum / Math.max(1, n) * u)}`);
    bus.set('time', pt, 'select');
  },
  csv() { const sm = S.evSummary[evCond()], E = evLines(sm), ts = evTimes(sm); return csvRows(['time_s', ...E.names], ts.map((t, k) => [t.toFixed(5), ...E.ys.map(y => y[k].toPrecision(5))])); },
  json() { const sm = S.evSummary[evCond()]; return { condition: sm.name, nave: sm.nave, tmin: sm.tmin, sfreq: sm.sfreq, type: evType(), unit: (UNIT[evType()] || [1, ''])[1], gfp: sm.gfp }; },
});

let topoBusy = false, topoAgain = false;
async function loadTopo() {
  if (topoBusy) { topoAgain = true; return; }
  const sm = S.evSummary[evCond()]; if (!sm) return;
  const type = evType(), lay = S.topo.find(t => t.kind === type); if (!lay) return;
  const t = bus.get('hoverTime') ?? bus.get('time') ?? 0, ti = evIdx(sm, t);
  const key = `${evCond()}|${type}|${ti}`;
  if (S.topoCur?.key === key) return;
  topoBusy = true;
  try {
    const img = await eng.call('topomap', [type, evCond(), ti]);
    const u = (UNIT[type] || [1])[0];
    S.topoCur = { key, img: img.map(v => v * u), lay, t: evTimes(sm)[ti], unit: type === 'grad' ? 'fT/cm (RMS)' : (UNIT[type] || [1, ''])[1] };
    fTopo.draw();
  } finally { topoBusy = false; }
  if (topoAgain) { topoAgain = false; loadTopo(); }
}
const fTopo = new Figure($('f-topo'), {
  id: 'topomap', section: 'evoked', title: 'Topography', subtitle: '', zoom: 'px', height: 330,
  empty: 'Topographies follow the evoked time cursor.',
  ready: () => S.evSummary.length > 0 && S.topo.some(t => t.kind === evType()),
  render(ctx, w, h, f, pal) {
    loadTopo();
    const c = S.topoCur; if (!c) return null;
    f.host.querySelector('.fig-title small').textContent = `${S.evSummary[evCond()]?.name || ''} · ${(c.t * 1000).toFixed(0)} ms${bus.get('hoverTime') != null ? ' (hover)' : ''}`;
    const L = P.topomap(ctx, w, h, pal, { grid: c.img, n: c.lay.grid, pos: c.lay.pos, names: c.lay.names, radius: c.lay.radius, unit: c.unit, hi: bus.get('channel'), sel: sensorSel(c.lay) });
    L.lay = c.lay; return L;
  },
  hover(px, py, f) {
    const L = f.L; if (!L) return null;
    let best = -1, bd = 12; L.sens.forEach((s, i) => { const d = Math.hypot(s[0] - px, s[1] - py); if (d < bd) { bd = d; best = i; } });
    if (best < 0) return null;
    const names = String(L.lay.names[best]).split(/[ ,/]+/);
    return { html: `<b>${esc(names.join(' · '))}</b><br><span class="dim">click to select</span>`, text: names[0], anchor: { space: 'px', x: L.sens[best][0], y: L.sens[best][1] }, best, onHover: () => bus.set('channel', names[0], 'topo') };
  },
  click(px, py, hit, f) {
    if (hit?.best == null || !f.L) return;
    const names = sensorNames(f.L.lay, [hit.best]), s = new Set(S.chSel), on = names.every(n => s.has(n));
    names.forEach(n => on ? s.delete(n) : s.add(n)); setChannelSelection(s, 'topo');
  },
  csv() { const c = S.topoCur; if (!c) return null; const n = c.lay.grid, rows = []; for (let r = 0; r < n; r++) rows.push([...c.img.slice(r * n, (r + 1) * n)].map(v => isFinite(v) ? v.toPrecision(5) : '')); return csvRows([...Array(n).keys()].map(i => 'col' + i), rows); },
  json() { const c = S.topoCur; return c ? { time_s: c.t, unit: c.unit, grid_n: c.lay.grid, note: 'row 0 = posterior' } : null; },
});

// topomap series at GFP peaks
async function loadSeries() {
  const sm = S.evSummary[evCond()], type = evType(), lay = S.topo.find(t => t.kind === type);
  if (!sm || !lay) return;
  const key = `${evCond()}|${type}`;
  if (S.topoSeries?.key === key || S.topoSeries?.loading) return;
  S.topoSeries = { key, loading: true };
  const g = sm.gfp[type] || [], ts = evTimes(sm);
  const peaks = [];
  for (let k = 2; k < g.length - 2; k++) if (ts[k] > 0 && g[k] >= g[k - 1] && g[k] >= g[k + 1] && g[k] >= g[k - 2] && g[k] >= g[k + 2]) peaks.push([g[k], k]);
  peaks.sort((a, b) => b[0] - a[0]);
  let ks = peaks.slice(0, 6).map(p => p[1]).sort((a, b) => a - b);
  if (ks.length < 4) ks = [...Array(6).keys()].map(i => Math.round((i + 0.5) / 6 * (sm.nt - 1)));
  const u = (UNIT[type] || [1])[0];
  const imgs = [];
  for (const k of ks) imgs.push((await eng.call('topomap', [type, evCond(), k])).map(v => v * u));
  let vmax = 0; for (const im of imgs) for (const v of im) if (isFinite(v)) vmax = Math.max(vmax, Math.abs(v));
  S.topoSeries = { key, ks, ts: ks.map(k => ts[k]), imgs, lay, vmax, unit: (UNIT[type] || [1, ''])[1] };
  fSeries.draw();
}
const fSeries = new Figure($('f-toposeries'), {
  id: 'topo-series', section: 'evoked', title: 'Topographic sequence', subtitle: 'at global-field-power peaks, shared scale · click to jump', zoom: 'px', height: 190,
  empty: '',
  ready: () => S.evSummary.length > 0 && S.topo.some(t => t.kind === evType()),
  render(ctx, w, h, f, pal) {
    loadSeries();
    const s = S.topoSeries; if (!s?.imgs) return null;
    const n = s.imgs.length, cw = w / n, items = [];
    s.imgs.forEach((im, i) => {
      ctx.save(); ctx.translate(i * cw, 0);
      P.topomap(ctx, cw, h - 22, pal, { grid: im, n: s.lay.grid, radius: s.lay.radius, small: true, vmax: s.vmax });
      ctx.fillStyle = pal.fg; ctx.font = `600 11px ${pal.font}`; ctx.textAlign = 'center'; ctx.fillText(`${(s.ts[i] * 1000).toFixed(0)} ms`, cw / 2, h - 6);
      ctx.restore(); items.push(i * cw);
    });
    ctx.fillStyle = pal.dim; ctx.font = `10px ${pal.font}`; ctx.textAlign = 'right'; ctx.fillText(`±${P.fmt(s.vmax)} ${s.unit}`, w - 6, 12);
    return { kind: 'series', cw, n };
  },
  hover(px, py, f) { const s = S.topoSeries, L = f.L; if (!L || !s?.ts) return null; const i = Math.min(L.n - 1, Math.floor(px / L.cw)); return { html: `<b>${(s.ts[i] * 1000).toFixed(0)} ms</b>`, text: `${(s.ts[i] * 1000).toFixed(0)} ms`, anchor: { space: 'px', x: (i + 0.5) * L.cw, y: 20 } }; },
  click(px, py, hit, f) { const s = S.topoSeries; if (!s?.ts || !f.L) return; bus.set('time', s.ts[Math.min(f.L.n - 1, Math.floor(px / f.L.cw))], 'series'); },
  csv() { const s = S.topoSeries; return s?.ts ? csvRows(['time_s'], s.ts.map(t => [t])) : null; },
});

const fGfp = new Figure($('f-gfp'), {
  id: 'gfp', section: 'evoked', title: 'Global field power', subtitle: 'all conditions', zoom: 'x',
  empty: '',
  ready: () => S.evSummary.length > 0,
  render(ctx, w, h, f, pal) {
    const type = evType(), u = (UNIT[type] || [1])[0];
    const sm0 = S.evSummary[0], ts = evTimes(sm0);
    const ys = S.evSummary.map(sm => (sm.gfp[type] || []).map(v => v * u));
    return P.lines(ctx, w, h, pal, { xs: ts, ys, legend: S.evSummary.map(s => `${s.name} (n=${s.nave})`), lw: 1.8, view: f.view, xlabel: 'time (s)', ylabel: `GFP (${(UNIT[type] || [1, ''])[1]})`, hi: evCond() });
  },
  hover(px, py, f) { const L = f.L; if (!L) return null; const t = L.iX(px), sm = S.evSummary[0], k = evIdx(sm, t), u = (UNIT[evType()] || [1])[0]; return { html: `<b>${(t * 1000).toFixed(1)} ms</b><br>` + S.evSummary.map(s => `${esc(s.name)}: ${P.fmt((s.gfp[evType()]?.[k] || 0) * u)}`).join('<br>'), anchor: { space: 'data', x: t, y: (S.evSummary[evCond()].gfp[evType()]?.[k] || 0) * u }, onHover: () => bus.set('hoverTime', t, 'gfp') }; },
  leave() { bus.set('hoverTime', null); },
  click(px, py, hit, f) { if (f.L) bus.set('time', f.L.iX(px), 'gfp'); },
  csv() { const type = evType(), ts = evTimes(S.evSummary[0]); return csvRows(['time_s', ...S.evSummary.map(s => s.name)], ts.map((t, k) => [t.toFixed(5), ...S.evSummary.map(s => s.gfp[type]?.[k])])); },
});

bus.on('time', (t) => {
  for (const f of [fButterfly, fGfp]) { f.markers.t = t == null ? null : { x: t }; f.drawOverlay(); }
  S.topoCur = null; fTopo.redraw(); plEv.sync();
});
bus.on('hoverTime', (t) => {
  for (const f of [fButterfly, fGfp]) { f.markers.hover = t == null ? null : { x: t }; f.drawOverlay(); }
  fTopo.redraw();
});
const plEv = new Player($('pl-evoked'), {
  get: () => bus.get('time'),
  set: (v) => bus.set('time', v, 'player'),
  range: () => { const sm = S.evSummary[evCond()]; return sm ? [sm.tmin, sm.tmin + (sm.nt - 1) / sm.sfreq] : null; },
  rate: 1, speed: 0.1, speeds: [0.02, 0.05, 0.1, 0.25, 0.5, 1],
  label: (v) => `${(v * 1000).toFixed(0)} ms`,
});

// ============================================================ report log
function renderLogTable() {
  $('rep-table').innerHTML = table(['step', 'time', 'at'], S.log.map(j => [esc(j.name), fmtMs(j.ms), j.at.slice(11, 19)]), { num: [1] });
}
onLog(renderLogTable);

// ============================================================ wiring
export const sections = {
  fRaw, fSensors, fPsd, fPsd2, fIca, fButterfly, fTopo, fSeries, fGfp, plEv, plRaw, conditions, evTimes, evIdx, evCond, evType, UNIT,
};
A.init({ showView, inspectHover, inspectSelection });
IN.init({ onRecordingLoaded, renderEvents, setDataset });
initTooltips();
initInputRegistry();
EEG.init({
  refreshSensors: async () => {
    const cur = layType.value;
    layType.innerHTML = S.topo.map(t => `<option value="${t.kind}">${t.kind}</option>`).join('');
    if (S.topo.find(t => t.kind === cur)) layType.value = cur;
    if (!S.topo.find(t => t.kind === $('ev-type').value) && S.topo[0]) $('ev-type').value = S.topo[0].kind;
    figures.forEach(f => f.redraw());
  },
  refreshData: async () => { S.raw.key = ''; S.psd = null; figures.forEach(f => f.redraw()); renderHistory(); },
});
SES.init({ showView, onRecordingLoaded });
EX.init({ showView });
REP.init({});
$('btn-report').onclick = () => { showView('report'); REP.build(); };
$('btn-clear').onclick = () => {
  const body = modal('Clear everything?', `<p class="note">This closes the loaded files and removes every result and note. Save the session first if you want to reopen it.</p>
    <div class="row"><button class="btn primary" id="clear-go">Clear</button><button class="btn" id="clear-no">Keep working</button></div>`);
  body.querySelector('#clear-go').onclick = () => location.reload();
  body.querySelector('#clear-no').onclick = closeModal;
};
// files can be picked from the brain view; the Data step then shows what was loaded
document.querySelectorAll('[data-pick]').forEach(b => b.onclick = () => $(b.dataset.pick).click());
for (const id of ['in-meg', 'in-mri', 'in-dicom', 'in-bids']) $(id).addEventListener('change', (e) => { if (e.target.files.length && currentView === 'explore') showView('data'); }, true);
$('steps').addEventListener('keydown', (e) => {
  const d = { ArrowDown: 1, ArrowUp: -1 }[e.key]; if (!d) return;
  const all = [...$('steps').querySelectorAll('button')], k = all.indexOf(document.activeElement); if (k < 0) return;
  e.preventDefault(); all[(k + d + all.length) % all.length].focus();
});
$('modal-x').onclick = closeModal;
$('modal').addEventListener('click', (e) => { if (e.target === $('modal')) closeModal(); });

// typeset formulas once KaTeX has loaded
const tryTypeset = () => window.katex ? typeset(document) : setTimeout(tryTypeset, 60);
tryTypeset();
initLayout();
initForms();
initReferences();
showView('explore');
window.fixelfellow = window.fixelmeg = { S, eng, bus, figures };
