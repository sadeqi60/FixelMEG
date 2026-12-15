// Analyses: Morlet time-frequency power and ITC, spatio-temporal cluster
// permutation tests, time-resolved decoding (MVPA) and group statistics.
// Every computation runs in Rust (fxcore tfr.rs, stats.rs, decode.rs,
// session_analysis.rs); results are validated against MNE-Python and
// scikit-learn (validation/val_analyses.py).
import { $, S, eng, toast, fmtMs, kv, esc, job, busy, markDone, record, table, csvRows } from './core.js';
import * as P from './plots.js';
import { bus, Figure } from './fig.js';
import * as APP from './app.js';
import * as IN from './inputs.js';
import * as EEG from './eeg.js';

const AN = { tf: null, cl: null, dc: null, gr: null, group: [] };
S.analyses = AN;

// ------------------------------------------------------------ controls
document.addEventListener('fx-conds', (e) => {
  const conds = e.detail || [];
  document.querySelectorAll('select.an-cond').forEach((sel, k) => {
    const prev = sel.value;
    const none = sel.dataset.none ? `<option value="">${esc(sel.dataset.none)}</option>` : '';
    sel.innerHTML = none + conds.map((c, i) => `<option value="${i}">${esc(c.name)} (n=${c.nave})</option>`).join('');
    if ([...sel.options].some(o => o.value === prev)) sel.value = prev;
  });
  if (conds.length > 1) { $('an-cl-b').value = '1'; $('an-dc-b').value = '1'; }
  if (!$('an-gr-a').value && conds[0]) $('an-gr-a').value = conds[0].name;
  if (!$('an-gr-b').value && conds[1]) $('an-gr-b').value = conds[1].name;
});

const num = (id) => { const v = $(id).value; return v === '' ? null : +v; };
const timeFmt = (v) => `${(v * 1000).toFixed(0)}`;

async function runBtn(id, fn) {
  const b = $(id); busy(b, true);
  try { await fn(); } catch (e) { if (!String(e?.message || e).includes('engine')) toast(String(e.message || e), true); } finally { busy(b, false); }
}

// ------------------------------------------------------- time-frequency
export async function runTfr(req) {
  const r = await job('time-frequency', () => eng.json('tfr', [JSON.stringify(req)]));
  AN.tf = r; AN.tfReq = req;
  record('tfr', { req });
  $('an-tf-out').innerHTML = kv('condition', esc(r.condition)) + kv('epochs', r.n_epochs) + kv('channels', r.n_chan) + kv('time', fmtMs(r.ms));
  markDone('ana'); fTf.view = { x: null, y: null }; fItc.view = { x: null, y: null }; fTf.redraw(); fItc.redraw();
  return r;
}
$('an-tf-run').onclick = () => runBtn('an-tf-run', () => runTfr({
  condition: +$('an-tf-cond').value || 0, kind: $('an-tf-kind').value, fmin: +$('an-tf-fmin').value, fmax: +$('an-tf-fmax').value,
  n_freqs: +$('an-tf-nf').value, n_cycles: +$('an-tf-cyc').value, baseline: $('an-tf-mode').value === 'none' ? null : [+$('an-tf-b0').value, +$('an-tf-b1').value], mode: $('an-tf-mode').value,
}));

const tfUnit = { logratio: 'log10 ratio', percent: 'relative change', ratio: 'ratio', zscore: 'z', mean: 'Δ power', none: 'power' };
function tfMap(key) {
  const r = AN.tf, nf = r.freqs.length, nt = r.times.length, src = r[key];
  return r.times.map((_, j) => Array.from({ length: nf }, (_, f) => src[f * nt + j]));
}
const fTf = new Figure($('f-an-tf'), {
  id: 'ana-tf', section: 'ana', title: 'Time-frequency power', subtitle: 'Morlet wavelets, mean over channels', zoom: 'xy',
  empty: 'Make epochs (step 3), then compute time-frequency from the controls.',
  ready: () => !!AN.tf,
  render(ctx, w, h, f, pal) {
    const r = AN.tf;
    const signed = ['logratio', 'percent', 'zscore', 'mean'].includes(r.mode);
    const L = P.heatmap(ctx, w, h, pal, { xs: r.times, ys: r.freqs.map((_, i) => i), Z: tfMap('power'), view: f.view, xlabel: 'time (ms)', ylabel: 'frequency (Hz)', unit: tfUnit[r.mode] || '', xfmt: timeFmt, yfmt: fLabel(r.freqs), signed, cmap: signed ? 'ufdiv' : 'magma' });
    return L;
  },
  hover(px, py, f) { return tfHover(px, py, f, 'power'); },
  csv() { return tfCsv('power'); },
});
const fItc = new Figure($('f-an-itc'), {
  id: 'ana-itc', section: 'ana', title: 'Inter-trial coherence', subtitle: 'phase locking across trials (0–1)', zoom: 'xy',
  ready: () => !!AN.tf,
  render(ctx, w, h, f, pal) {
    const r = AN.tf;
    const L = P.heatmap(ctx, w, h, pal, { xs: r.times, ys: r.freqs.map((_, i) => i), Z: tfMap('itc'), view: f.view, xlabel: 'time (ms)', ylabel: 'frequency (Hz)', unit: 'ITC', xfmt: timeFmt, yfmt: fLabel(r.freqs), lo: 0, hi: Math.max(0.05, ...r.itc), cmap: 'viridis' });
    return L;
  },
  hover(px, py, f) { return tfHover(px, py, f, 'itc'); },
  csv() { return tfCsv('itc'); },
});
// log-spaced frequencies are drawn on an index axis, labelled in Hz
const fLabel = (freqs) => (v) => { const i = Math.round(v); if (Math.abs(v - i) > 0.01 || i < 0 || i >= freqs.length) return ''; const f = freqs[i]; return f < 10 ? f.toFixed(1) : f.toFixed(0); };
function tfHover(px, py, f, key) {
  const L = f.L, r = AN.tf; if (!L || !r) return null;
  const t = L.iX(px), fi = Math.round(L.iY(py)), nt = r.times.length;
  const j = r.times.findIndex(v => v >= t); if (j < 0 || fi < 0 || fi >= r.freqs.length) return null;
  return { html: `${(r.times[j] * 1000).toFixed(0)} ms · ${r.freqs[fi].toFixed(1)} Hz<br><b>${P.fmt(r[key][fi * nt + j])}</b>`, text: '', anchor: { space: 'px', x: px, y: py } };
}
function tfCsv(key) {
  const r = AN.tf; if (!r) return null; const nt = r.times.length;
  return csvRows(['freq_hz', ...r.times.map(t => t.toFixed(4))], r.freqs.map((fq, i) => [fq.toFixed(3), ...r[key].slice(i * nt, (i + 1) * nt)]));
}

// --------------------------------------------------------- cluster test
export async function runCluster(req) {
  const r = await job('cluster permutation test', () => eng.json('cluster_test', [JSON.stringify(req)]));
  AN.cl = r; AN.clReq = req;
  record('cluster', { req });
  const sig = r.clusters.filter(c => c.p < 0.05).length;
  $('an-cl-out').innerHTML = kv('test', esc(r.test)) + kv('threshold', fx(r.threshold, 3)) + kv('clusters', `${r.clusters.length} (${sig} with p < 0.05)`) + kv('permutations', `${r.n_perm}${r.exact ? ' (exact)' : ''}`) + kv('time', fmtMs(r.ms));
  markDone('ana'); fCl.view = { x: null, y: null }; fCl.redraw(); fCt.redraw(); renderTable();
  return r;
}
$('an-cl-run').onclick = () => runBtn('an-cl-run', () => runCluster({
  cond_a: +$('an-cl-a').value || 0, cond_b: $('an-cl-b').value === '' ? null : +$('an-cl-b').value, kind: $('an-cl-kind').value,
  tmin: +$('an-cl-t0').value, tmax: +$('an-cl-t1').value, n_perm: +$('an-cl-np').value || 1000, threshold: num('an-cl-thr'), tail: 0,
}));

function statMap(r) {
  // heatmap columns = time, rows = channel
  const nc = r.n_chan;
  return Array.from({ length: r.n_times }, (_, t) => r.stat.slice(t * nc, (t + 1) * nc));
}
function drawMask(ctx, L, r, xs, pal) {
  const nc = r.n_chan, dx = xs.length > 1 ? xs[1] - xs[0] : 1;
  ctx.save(); ctx.beginPath(); ctx.rect(L.x, L.y, L.w, L.h); ctx.clip();
  ctx.fillStyle = pal.dark === false ? 'rgba(255,255,255,0.55)' : 'rgba(255,255,255,0.55)';
  // grey out everything outside significant clusters
  for (let t = 0; t < r.n_times; t++) for (let c = 0; c < nc; c++) {
    if (r.mask[t * nc + c] > 0) continue;
    const xa = L.X(xs[t] - dx / 2), xb = L.X(xs[t] + dx / 2), ya = L.Y(c + 0.5), yb = L.Y(c - 0.5);
    ctx.fillStyle = 'rgba(128,128,128,0.55)'; ctx.fillRect(xa, ya, xb - xa + 0.6, yb - ya + 0.6);
  }
  ctx.restore();
}
const fCl = new Figure($('f-an-cl'), {
  id: 'ana-cluster', section: 'ana', title: 'Cluster statistic', subtitle: 'channels × time · non-significant points greyed', zoom: 'xy',
  empty: 'Run a cluster permutation test from the controls.',
  ready: () => !!AN.cl,
  render(ctx, w, h, f, pal) {
    const r = AN.cl, xs = Array.from({ length: r.n_times }, (_, t) => r.tmin + t * r.tstep);
    const signed = r.test.startsWith('t');
    const L = P.heatmap(ctx, w, h, pal, { xs, ys: r.channels.map((_, i) => i), Z: statMap(r), view: f.view, xlabel: 'time (ms)', ylabel: 'channel', yfmt: (v) => { const i = Math.round(v); return Math.abs(v - i) < 0.01 && r.channels[i] ? r.channels[i] : ''; }, unit: signed ? 't' : 'F', xfmt: timeFmt, signed, cmap: signed ? 'ufdiv' : 'magma' });
    if (L) drawMask(ctx, L, r, xs, pal);
    return L;
  },
  hover(px, py, f) {
    const L = f.L, r = AN.cl; if (!L || !r) return null;
    const t = Math.round((L.iX(px) - r.tmin) / r.tstep), c = Math.round(L.iY(py));
    if (t < 0 || t >= r.n_times || c < 0 || c >= r.n_chan) return null;
    const m = r.mask[t * r.n_chan + c];
    return { html: `${esc(r.channels[c])} · ${((r.tmin + t * r.tstep) * 1000).toFixed(0)} ms<br><b>${r.test[0]} = ${fx(r.stat[t * r.n_chan + c], 2)}</b>${m ? `<br>cluster ${Math.abs(m)} (p = ${fx(r.clusters[Math.abs(m) - 1].p, 4)})` : ''}`, text: '', anchor: { space: 'px', x: px, y: py }, onHover: () => bus.set('channel', r.channels[c], 'cluster') };
  },
  csv() { const r = AN.cl; if (!r) return null; return csvRows(['time_s', ...r.channels], statMap(r).map((row, t) => [(r.tmin + t * r.tstep).toFixed(4), ...row])); },
  json() { const r = AN.cl; return r && { test: r.test, threshold: r.threshold, clusters: r.clusters, n_perm: r.n_perm, exact: r.exact }; },
});
const fCt = new Figure($('f-an-ct'), {
  id: 'ana-cltopo', section: 'ana', title: 'Cluster topography', subtitle: 'mean statistic over the strongest cluster', zoom: false,
  ready: () => !!AN.cl?.topo && !!S.topo?.length,
  render(ctx, w, h, f, pal) {
    const r = AN.cl, lay = S.topo.find(t => t.kind === r.kind) || S.topo[0];
    const c0 = r.clusters[0];
    const L = P.topomap(ctx, w, h, pal, { grid: r.topo, n: lay.grid, pos: lay.pos, names: lay.names, radius: lay.radius, unit: r.test[0], sel: c0 ? new Set(c0.channels) : null });
    return L;
  },
});

// ------------------------------------------------------------- decoding
export async function runDecode(req) {
  const r = await job('decoding', () => eng.json('decode', [JSON.stringify(req)]));
  AN.dc = r; AN.dcReq = req;
  record('decode', { req });
  $('an-dc-out').innerHTML = kv('classes', esc(r.label)) + kv('trials', `${r.n_a} + ${r.n_b}`) + kv('features', r.n_chan) + kv('peak AUC', `${r.peak.auc.toFixed(3)} at ${(r.peak.t * 1000).toFixed(0)} ms`) + kv('time', fmtMs(r.ms));
  markDone('ana'); fDec.view = { x: null, y: null }; fDec.redraw();
  return r;
}
$('an-dc-run').onclick = () => runBtn('an-dc-run', () => runDecode({ cond_a: +$('an-dc-a').value || 0, cond_b: +$('an-dc-b').value || 0, kind: $('an-dc-kind').value, n_splits: +$('an-dc-k').value || 5 }));

const fDec = new Figure($('f-an-dec'), {
  id: 'ana-decoding', section: 'ana', title: 'Decoding over time', subtitle: 'shrinkage LDA, stratified k-fold, ROC AUC (± SD over folds)', zoom: 'xy',
  empty: 'Decode two conditions from the controls.',
  ready: () => !!AN.dc,
  render(ctx, w, h, f, pal) {
    const r = AN.dc, xs = r.auc.map((_, i) => r.tmin + i * r.tstep);
    const chance = xs.map(() => 0.5);
    return P.lines(ctx, w, h, pal, { xs, ys: [r.auc, chance], colors: [pal.acc, pal.dim], legend: [r.label, 'chance'], shade: [[r.auc.map((v, i) => v - r.sd[i]), r.auc.map((v, i) => v + r.sd[i])]], view: f.view, xlabel: 'time (ms)', ylabel: 'AUC', xfmt: timeFmt });
  },
  csv() { const r = AN.dc; return r && csvRows(['time_s', 'auc', 'sd'], r.auc.map((v, i) => [(r.tmin + i * r.tstep).toFixed(4), v, r.sd[i]])); },
});

// ---------------------------------------------------------------- group
function renderGroupList() {
  const g = AN.group;
  $('an-gr-list').innerHTML = g.length ? g.map((s, i) => `<div class="kv"><span>${esc(s.name)}</span><b>${s.conditions.map(c => esc(c.name)).join(', ')}${s.decoding ? ' · decoding' : ''} <a href="#" data-rm="${i}" title="remove">✕</a></b></div>`).join('') : '<span class="note">No subjects yet: add the current recording, or batch-process more recordings.</span>';
}
$('an-gr-list').addEventListener('click', async (e) => {
  const i = e.target.closest('[data-rm]')?.dataset.rm; if (i == null) return; e.preventDefault();
  AN.group = JSON.parse(await eng.call('group_remove', [+i])); renderGroupList();
});
export async function groupAdd(name) {
  if (!S.conds?.length) throw new Error('make epochs first');
  AN.group = await job('add to group', () => eng.json('group_add', [name]));
  renderGroupList();
}
$('an-gr-add').onclick = () => runBtn('an-gr-add', () => groupAdd($('an-gr-name').value.trim() || (S.fileName || 'subject').replace(/\.[^.]+$/, '')));

const BATCH_OPS = new Set(['set_montage', 'set_reference', 'set_modality', 'filter', 'epochs', 'decode']);
/** Run this session's sensor-level steps on more recordings and add each to the group. */
export async function batchGroup(files) {
  const groups = new Map();
  for (const f of files) { const stem = f.name.replace(/\.[^.]+$/, ''); if (!groups.has(stem)) groups.set(stem, []); groups.get(stem).push(f); }
  const steps = (S.recipe || []).filter(r => BATCH_OPS.has(r.op));
  if (!steps.some(s => s.op === 'epochs')) throw new Error('make epochs on one recording first: its steps are replayed on the others');
  const recipe = S.recipe.slice();
  let k = 0;
  for (const [stem, fs] of groups) {
    if (!fs.some(f => /\.(fif|edf|bdf|vhdr|set|mat)$/i.test(f.name))) continue;
    k++; $('an-gr-out').textContent = `processing ${stem} (${k}/${groups.size})…`;
    S.restoring = true;
    try {
      await IN.loadRecordingFiles(fs, { noRecord: true, keepRecipe: true });
      for (const { op, params: p } of steps) {
        if (op === 'set_montage') await EEG.applyMontage(p.name, p.custom, { noRecord: true });
        else if (op === 'set_reference') await EEG.applyReference(p.kind, p.chans, { noRecord: true });
        else if (op === 'set_modality') await EEG.setModality(p.modality, { noRecord: true });
        else if (op === 'filter') await APP.runFilter(p);
        else if (op === 'epochs') await APP.runEpochs(p);
        else if (op === 'decode') await runDecode(p.req);
      }
      AN.group = await eng.json('group_add', [stem]);
    } catch (e) { toast(`${stem}: ${e.message || e}`, true); }
    finally { S.restoring = false; }
    renderGroupList();
  }
  S.recipe = recipe;
  $('an-gr-out').textContent = `${AN.group.length} subjects in the group`;
}
$('an-gr-files').addEventListener('change', (e) => { const fs = [...e.target.files]; e.target.value = ''; if (fs.length) runBtn('an-gr-run', () => batchGroup(fs)); });

export async function runGroup(req) {
  const r = await job('group statistics', () => eng.json('group_analyze', [JSON.stringify(req)]));
  AN.gr = r; AN.grReq = req;
  const sig = r.clusters.filter(c => c.p < 0.05).length;
  $('an-gr-out').innerHTML = kv('subjects', r.n_subjects) + kv('contrast', esc(r.cond_a + (r.cond_b ? ' − ' + r.cond_b : ' vs 0'))) + kv('clusters', `${r.clusters.length} (${sig} with p < 0.05)`) + kv('permutations', `${r.n_perm}${r.exact ? ' (exact)' : ''}`) + kv('time', fmtMs(r.ms));
  markDone('ana'); fGr.view = { x: null, y: null }; fGr.redraw(); fGd.redraw(); renderTable();
  return r;
}
$('an-gr-run').onclick = () => runBtn('an-gr-run', () => runGroup({ cond_a: $('an-gr-a').value.trim(), cond_b: $('an-gr-b').value.trim(), kind: $('an-gr-kind').value, tmin: +$('an-gr-t0').value, tmax: +$('an-gr-t1').value, n_perm: +$('an-gr-np').value || 1024 }));

const fGr = new Figure($('f-an-gr'), {
  id: 'ana-group', section: 'ana', title: 'Group: grand average', subtitle: 'global field power; shaded: significant clusters of the paired test', zoom: 'xy',
  empty: 'Add two or more subjects to the group, then run group statistics.',
  ready: () => !!AN.gr,
  render(ctx, w, h, f, pal) {
    const r = AN.gr, xs = r.gfp_a.map((_, i) => r.tmin + i / r.sfreq);
    const sc = r.kind === 'eeg' ? 1e6 : r.kind === 'grad' ? 1e13 : 1e15, unit = r.kind === 'eeg' ? 'µV' : r.kind === 'grad' ? 'fT/cm' : 'fT';
    const ys = [r.gfp_a.map(v => v * sc)], legend = [r.cond_a], colors = [pal.series[0]];
    if (r.gfp_b) { ys.push(r.gfp_b.map(v => v * sc)); legend.push(r.cond_b); colors.push(pal.series[1]); }
    const bands = r.clusters.filter(c => c.p < 0.05).map(c => ({ x0: c.t0, x1: c.t1, color: 'rgba(250,70,22,0.14)' }));
    return P.lines(ctx, w, h, pal, { xs, ys, colors, legend, bands, view: f.view, xlabel: 'time (ms)', ylabel: `GFP (${unit})`, xfmt: timeFmt });
  },
  csv() { const r = AN.gr; return r && csvRows(['time_s', `gfp_${r.cond_a}`, ...(r.gfp_b ? [`gfp_${r.cond_b}`] : [])], r.gfp_a.map((v, i) => [(r.tmin + i / r.sfreq).toFixed(4), v, ...(r.gfp_b ? [r.gfp_b[i]] : [])])); },
  json() { const r = AN.gr; return r && { n_subjects: r.n_subjects, contrast: [r.cond_a, r.cond_b], clusters: r.clusters, threshold: r.threshold }; },
});
const fGd = new Figure($('f-an-gd'), {
  id: 'ana-groupdec', section: 'ana', title: 'Group decoding', subtitle: 'mean AUC ± SEM across subjects; shaded: AUC > 0.5 (cluster test)', zoom: 'xy',
  empty: 'Run decoding on each subject before adding it to the group (batch mode does this).',
  ready: () => !!AN.gr?.decoding,
  render(ctx, w, h, f, pal) {
    const d = AN.gr.decoding, xs = d.mean.map((_, i) => d.tmin + i * d.tstep);
    const bands = d.clusters.filter(c => c.p < 0.05).map(c => ({ x0: c.t0, x1: c.t1, color: 'rgba(250,70,22,0.14)' }));
    return P.lines(ctx, w, h, pal, { xs, ys: [d.mean, xs.map(() => 0.5)], colors: [pal.acc, pal.dim], legend: [`${d.label} · n=${d.n}`, 'chance'], shade: [[d.mean.map((v, i) => v - d.sem[i]), d.mean.map((v, i) => v + d.sem[i])]], bands, view: f.view, xlabel: 'time (ms)', ylabel: 'AUC', xfmt: timeFmt });
  },
  csv() { const d = AN.gr?.decoding; return d && csvRows(['time_s', 'mean_auc', 'sem'], d.mean.map((v, i) => [(d.tmin + i * d.tstep).toFixed(4), v, d.sem[i]])); },
});

// ---------------------------------------------------------------- table
const fx = (v, d) => (v == null || !isFinite(v) ? '–' : v.toFixed(d));
function renderTable() {
  const rows = [];
  const add = (title, r) => {
    if (!r) return;
    rows.push([`<b>${title}</b>`, `${r.clusters.length} clusters`, '', `thr ${fx(r.threshold, 2)}`]);
    r.clusters.slice(0, 12).forEach((c, i) => rows.push([`#${i + 1}`, `${(c.t0 * 1000).toFixed(0)}–${(c.t1 * 1000).toFixed(0)}`, c.channels.length, `<span style="color:${c.p < 0.05 ? 'var(--ok)' : 'inherit'};font-weight:${c.p < 0.05 ? 600 : 400}">${fx(c.p, 3)}</span>`]));
  };
  add('Cluster test', AN.cl);
  add('Group', AN.gr);
  if (AN.gr?.decoding?.clusters.length) {
    rows.push(['<b>Group decoding</b>', '', '', '']);
    AN.gr.decoding.clusters.forEach((c, i) => rows.push([`#${i + 1}`, `${(c.t0 * 1000).toFixed(0)}–${(c.t1 * 1000).toFixed(0)}`, '', fx(c.p, 3)]));
  }
  $('an-table').innerHTML = rows.length ? table(['', 'ms', 'ch', 'p'], rows) : '';
  $('an-note').textContent = AN.gr ? `${AN.gr.n_subjects} subjects` : '';
}

renderGroupList();
export const figs = { fTf, fItc, fDec, fCl, fCt, fGr, fGd };
export function results() { return { tfr: AN.tf && { req: AN.tfReq, freqs: AN.tf.freqs }, cluster: AN.cl && { req: AN.clReq, clusters: AN.cl.clusters, threshold: AN.cl.threshold }, decoding: AN.dc && { label: AN.dc.label, peak: AN.dc.peak }, group: AN.gr && { n: AN.gr.n_subjects, clusters: AN.gr.clusters, decoding: AN.gr.decoding && { label: AN.gr.decoding.label, clusters: AN.gr.decoding.clusters } } }; }
