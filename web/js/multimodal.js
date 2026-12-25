// Multimodal MEG + fMRI: fMRI-informed source priors (fMRI-weighted minimum
// norm) and MEG-vs-fMRI network comparison. Numerics in Rust
// (fxcore session_multimodal.rs; inverse.rs InverseParams::weights), validated
// against MNE-Python and scipy (validation/val_multimodal.py).
import { $, S, eng, toast, fmtMs, kv, esc, job, busy, markDone, record, table, csvRows } from './core.js';
import * as P from './plots.js';
import { Figure } from './fig.js';
import { flatFigure, ensureAtlas, atlasInfo, flatFor, solidOf } from './anat.js';
import { pair } from './duo.js';
import { css } from './theme.js';

const MM = { prior: null, cmp: null, net: null, atlas: null };
S.mm = MM;

// ------------------------------------------------------------- controls
function fillMaps() {
  const sel = $('mm-map'), src = $('fm-map'); if (!sel || !src) return;
  const cur = sel.value;
  const opts = [...src.options].filter(o => o.value);
  sel.innerHTML = opts.length ? opts.map(o => `<option value="${esc(o.value)}">${esc(o.textContent)}</option>`).join('') : '<option value="">(fit a GLM in step 11)</option>';
  if ([...sel.options].some(o => o.value === cur)) sel.value = cur;
}
$('mm-map').addEventListener('focus', fillMaps);
$('mm-map').addEventListener('pointerdown', fillMaps);
document.querySelector('nav#steps button[data-view=mm]')?.addEventListener('click', () => { fillMaps(); redraw(); });

async function runBtn(id, fn) {
  const b = $(id); busy(b, true);
  try { await fn(); } catch (e) { if (!String(e?.message || e).includes('engine')) toast(String(e.message || e), true); } finally { busy(b, false); }
}
async function prepAtlas(v) {
  const i = await ensureAtlas(v);
  await atlasInfo(i); try { await flatFor(i); } catch (e) { }
  return i;
}

// ---------------------------------------------------------------- prior
export async function runPrior(req) {
  fillMaps();
  if (req.atlasValue != null) { req.atlas = await prepAtlas(req.atlasValue); delete req.atlasValue; } else await prepAtlas(req.atlas);
  const r = await job('fMRI prior', () => eng.json('mm_prior', [JSON.stringify(req)]));
  MM.prior = r; MM.priorReq = req; MM.atlas = req.atlas;
  record('mm_prior', { req });
  $('mm-prior-out').innerHTML = kv('map', esc(r.map)) + kv('active sources', `${r.n_active} of ${r.n_src} (${r.n_in_fov} inside the fMRI field of view)`) +
    kv('weights', `1 where ${r.two_sided ? '|z|' : 'z'} ≥ ${r.thr}, ${r.off} elsewhere`) + kv('source estimates', r.applied ? 'use the prior' : 'unchanged (prior not applied)') + kv('time', fmtMs(r.ms));
  markDone('mm'); redraw();
  return r;
}
$('mm-prior-run').onclick = () => runBtn('mm-prior-run', () => runPrior({
  map: $('mm-map').value, thr: +$('mm-thr').value, off: +$('mm-off').value, radius_mm: +$('mm-rad').value, two_sided: $('mm-two').checked,
  atlasValue: $('mm-atlas').value || '0', apply: $('mm-apply').checked,
}));
$('mm-apply').addEventListener('change', async () => {
  if (!MM.prior) return;
  try { await eng.json('mm_prior_apply', [$('mm-apply').checked]); MM.prior.applied = $('mm-apply').checked; record('mm_prior_apply', { on: $('mm-apply').checked }); toast($('mm-apply').checked ? 'Minimum-norm source estimates now use the fMRI prior.' : 'fMRI prior switched off for source estimates.'); }
  catch (e) { toast(String(e.message || e), true); }
});

// -------------------------------------------------------------- compare
export async function runCompare(req) {
  if (MM.atlas == null) throw new Error('make the fMRI prior first');
  req.atlas = MM.atlas;
  const r = await job('source estimates without / with the fMRI prior', () => eng.json('mm_compare', [JSON.stringify(req)]));
  MM.cmp = r; MM.cmpReq = req;
  record('mm_compare', { req });
  $('mm-cmp-out').innerHTML = kv('peak time', `${(r.peak_t * 1000).toFixed(0)} ms`) +
    kv('power in fMRI-active sources', `${pct(r.fraction_in_active[0])} → ${pct(r.fraction_in_active[1])}`) +
    kv('peak moved', `${r.peak_shift_mm.toFixed(1)} mm`) + kv('time', fmtMs(r.ms));
  markDone('mm'); redraw();
  return r;
}
const pct = (v) => `${(100 * v).toFixed(1)}%`;
$('mm-cmp-run').onclick = () => runBtn('mm-cmp-run', () => runCompare({ method: $('mm-method').value, snr: +$('mm-snr').value, condition: +$('mm-cond').value || 0 }));

// ------------------------------------------------------------- networks
export async function runNetworks(req) {
  const r = await job('MEG vs fMRI networks', () => eng.json('mm_networks', [JSON.stringify(req)]));
  MM.net = r; MM.netReq = req;
  record('mm_networks', { req });
  // percentile ranks so both modalities share one color scale
  const n = r.n, rank = (M) => { const v = []; for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) v.push([M[i * n + j], i, j]); v.sort((a, b) => a[0] - b[0]); const R = new Float32Array(n * n); v.forEach(([, i, j], k) => { const q = v.length > 1 ? k / (v.length - 1) : 0.5; R[i * n + j] = q; R[j * n + i] = q; }); return R; };
  const ra = rank(r.meg), rb = rank(r.fmri), C = new Float32Array(n * n);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) C[i * n + j] = i < j ? ra[i * n + j] : i > j ? rb[i * n + j] : NaN;
  MM.netCombined = C;
  $('mm-net-out').innerHTML = kv('regions', `${n} shared (${esc(r.atlas_name)})`) + kv('edge correlation', `r = ${r.pearson.toFixed(3)}, ρ = ${r.spearman.toFixed(3)}`) + kv('Mantel test', `p = ${fmtP(r.mantel_p)} (${r.n_perm} permutations)`) + kv('time', fmtMs(r.ms));
  markDone('mm'); redraw();
  return r;
}
const fmtP = (p) => p < 1e-3 ? p.toExponential(1) : p.toFixed(3);
$('mm-net-run').onclick = () => runBtn('mm-net-run', () => runNetworks({ n_perm: +$('mm-np').value || 5000, seed: 1 }));

// --------------------------------------------------------------- figures
const flatData = (values, label, vmax, signed = false) => {
  const i = MM.atlas; if (i == null || !S.flat[i] || !S.atlasCache[i]) return null;
  return { atlas: i, views: S.flat[i].views, colors: S.atlasCache[i].colors, mode: 'value', values, signed, vmax, thr: 0, unit: '', valueLabel: label };
};
const flatReady = () => MM.atlas != null && S.flat[MM.atlas]?.views?.length > 0;
const fPrior = flatFigure($('f-mm-prior'), {
  id: 'mm-prior', section: 'mm', title: 'fMRI prior on cortex', subtitle: 'share of each region’s sources that pass the fMRI threshold',
  empty: 'Fit an fMRI GLM and register it to the T1 (step 11), then make the fMRI prior.',
  ready: () => !!MM.prior?.regions && flatReady(),
  data: () => MM.prior?.regions ? flatData(Float32Array.from(MM.prior.regions.fraction_active), 'active fraction', Math.max(0.05, ...MM.prior.regions.fraction_active)) : null,
});
const normd = (v) => { const m = Math.max(...v, 1e-30); return Float32Array.from(v, x => x / m); };
const fPlain = flatFigure($('f-mm-plain'), {
  id: 'mm-plain', section: 'mm', title: 'MEG estimate, no prior', subtitle: 'regional amplitude at the peak time, relative to its maximum',
  empty: 'Compare source estimates to see the maps without and with the fMRI prior.',
  ready: () => !!MM.cmp && flatReady(),
  data: () => MM.cmp ? flatData(normd(MM.cmp.regions.plain), `${MM.cmp.method} (relative)`, 1) : null,
});
const fWt = flatFigure($('f-mm-wt'), {
  id: 'mm-weighted', section: 'mm', title: 'MEG estimate, fMRI prior', subtitle: 'same time and method, fMRI-weighted source covariance',
  ready: () => !!MM.cmp && flatReady(),
  data: () => MM.cmp ? flatData(normd(MM.cmp.regions.weighted), `${MM.cmp.method} + fMRI (relative)`, 1) : null,
});
for (const [k, f] of [['prior', fPrior], ['plain', fPlain], ['wt', fWt]]) pair('mm-' + k, { solid: () => solidOf($(`f-mm-${k}-3d`), f), flat: f, face: 'flat' });
const tms = (r) => Array.from({ length: r.nt }, (_, i) => r.tmin + i * r.tstep);
const fTc = new Figure($('f-mm-tc'), {
  id: 'mm-tc', section: 'mm', title: 'Time courses', subtitle: 'mean amplitude in fMRI-active sources and elsewhere, each scaled to its peak', zoom: 'x',
  ready: () => !!MM.cmp,
  render(ctx, w, h, f, pal) {
    const r = MM.cmp, xs = tms(r), sc = (v) => { const m = Math.max(...v, 1e-30); return v.map(x => x / m); };
    return P.lines(ctx, w, h, pal, { xs, ys: [sc(r.active_tc[0]), sc(r.active_tc[1]), sc(r.rest_tc[0]), sc(r.rest_tc[1])], colors: [pal.acc2, pal.acc, pal.dim, pal.dim], dash: [[5, 4], null, [5, 4], null], lws: [1.6, 2, 1, 1.4],
      legend: ['active, no prior', 'active, fMRI prior', 'elsewhere, no prior', 'elsewhere, fMRI prior'], view: f.view, xlabel: 'time (ms)', ylabel: 'relative amplitude', xfmt: (v) => (v * 1000).toFixed(0), zero: true });
  },
  csv() { const r = MM.cmp; if (!r) return null; return csvRows(['time_s', 'active_plain', 'active_prior', 'rest_plain', 'rest_prior'], tms(r).map((t, i) => [t.toFixed(4), r.active_tc[0][i], r.active_tc[1][i], r.rest_tc[0][i], r.rest_tc[1][i]])); },
});
const fMat = new Figure($('f-mm-mat'), {
  id: 'mm-matrix', section: 'mm', title: 'MEG ⟍ fMRI connectivity', subtitle: 'upper triangle MEG, lower triangle fMRI (percentile ranks)', zoom: 'px',
  empty: 'Run MEG connectivity (step 7) and fMRI region connectivity (step 11) on the same atlas, then compare networks.',
  ready: () => !!MM.net,
  render(ctx, w, h, f, pal) {
    const r = MM.net;
    return P.matrix(ctx, w, h, pal, { M: MM.netCombined, n: r.n, labels: r.labels, colors: r.colors, view: f.view, cmap: 'viridis', caption: `${r.n} regions · upper MEG, lower fMRI` });
  },
  hover(px, py, f) {
    const L = f.L, r = MM.net; if (!L || !r) return null;
    const n = r.n, s = L.w, j = Math.floor((px - L.x) / s * (L.c1 - L.c0)) + L.c0, i = Math.floor((py - L.y) / s * (L.r1 - L.r0)) + L.r0;
    if (i < 0 || j < 0 || i >= n || j >= n || i === j) return null;
    return { html: `${esc(r.labels[i])} ↔ ${esc(r.labels[j])}<br>MEG <b>${P.fmt(r.meg[i * n + j])}</b> · fMRI <b>${P.fmt(r.fmri[i * n + j])}</b>`, text: '', anchor: { space: 'px', x: px, y: py } };
  },
  csv() { const r = MM.net; if (!r) return null; const n = r.n, rows = []; for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) rows.push([r.labels[i], r.labels[j], r.meg[i * n + j], r.fmri[i * n + j]]); return csvRows(['region_a', 'region_b', 'meg', 'fmri'], rows); },
});
function edges() {
  const r = MM.net, n = r.n, x = [], y = [], ij = [];
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) { x.push(r.fmri[i * n + j]); y.push(r.meg[i * n + j]); ij.push([i, j]); }
  return { x, y, ij };
}
const range = (v) => { let lo = Infinity, hi = -Infinity; for (const a of v) if (isFinite(a)) { lo = Math.min(lo, a); hi = Math.max(hi, a); } const p = (hi - lo) * 0.06 || 1; return [lo - p, hi + p]; };
const fSc = new Figure($('f-mm-sc'), {
  id: 'mm-scatter', section: 'mm', title: 'Edge strengths', subtitle: 'each dot is one region pair', zoom: 'xy',
  ready: () => !!MM.net,
  render(ctx, w, h, f, pal) {
    const r = MM.net, e = edges(), k = P.K(pal);
    const xr = f.view?.x || range(e.x), yr = f.view?.y || range(e.y);
    const L = { x: 58 * k, y: 10 * k, w: w - 70 * k, h: h - 56 * k, xr, yr, yw: 40 * k };
    const X = v => L.x + L.w * (v - xr[0]) / (xr[1] - xr[0]), Y = v => L.y + L.h - L.h * (v - yr[0]) / (yr[1] - yr[0]);
    Object.assign(L, { X, Y, iX: px => xr[0] + (px - L.x) / L.w * (xr[1] - xr[0]), iY: py => yr[0] + (L.y + L.h - py) / L.h * (yr[1] - yr[0]), full: { x: range(e.x), y: range(e.y) } });
    P.axes(ctx, L, pal, { xlabel: 'fMRI connectivity', ylabel: 'MEG connectivity' });
    ctx.save(); ctx.beginPath(); ctx.rect(L.x, L.y, L.w, L.h); ctx.clip();
    ctx.fillStyle = pal.acc2; ctx.globalAlpha = Math.max(0.2, Math.min(0.8, 300 / e.x.length));
    for (let q = 0; q < e.x.length; q++) { ctx.beginPath(); ctx.arc(X(e.x[q]), Y(e.y[q]), 2.2 * k, 0, 7); ctx.fill(); }
    // least-squares line
    const n = e.x.length, mx = e.x.reduce((a, b) => a + b, 0) / n, my = e.y.reduce((a, b) => a + b, 0) / n;
    let sxy = 0, sxx = 0; for (let q = 0; q < n; q++) { sxy += (e.x[q] - mx) * (e.y[q] - my); sxx += (e.x[q] - mx) ** 2; }
    const b = sxy / (sxx || 1), a = my - b * mx;
    ctx.globalAlpha = 1; ctx.strokeStyle = pal.acc; ctx.lineWidth = 2 * k; ctx.beginPath(); ctx.moveTo(X(xr[0]), Y(a + b * xr[0])); ctx.lineTo(X(xr[1]), Y(a + b * xr[1])); ctx.stroke();
    ctx.restore();
    ctx.fillStyle = pal.fg; ctx.font = `${11 * k}px ${pal.font || 'sans-serif'}`; ctx.textAlign = 'left'; ctx.textBaseline = 'top';
    ctx.fillText(`r = ${r.pearson.toFixed(3)} · ρ = ${r.spearman.toFixed(3)} · Mantel p = ${fmtP(r.mantel_p)}`, L.x + 6 * k, L.y + 4 * k);
    L.e = e;
    return L;
  },
  hover(px, py, f) {
    const L = f.L, r = MM.net; if (!L?.e) return null;
    let best = -1, bd = 64;
    for (let q = 0; q < L.e.x.length; q++) { const d = (L.X(L.e.x[q]) - px) ** 2 + (L.Y(L.e.y[q]) - py) ** 2; if (d < bd) { bd = d; best = q; } }
    if (best < 0) return null;
    const [i, j] = L.e.ij[best];
    return { html: `${esc(r.labels[i])} ↔ ${esc(r.labels[j])}<br>fMRI <b>${P.fmt(L.e.x[best])}</b> · MEG <b>${P.fmt(L.e.y[best])}</b>`, text: '', anchor: { space: 'px', x: px, y: py } };
  },
  csv() { if (!MM.net) return null; const e = edges(), r = MM.net; return csvRows(['region_a', 'region_b', 'fmri', 'meg'], e.ij.map(([i, j], q) => [r.labels[i], r.labels[j], e.x[q], e.y[q]])); },
});
const fNull = new Figure($('f-mm-null'), {
  id: 'mm-null', section: 'mm', title: 'Mantel null distribution', subtitle: 'edge correlation after shuffling region labels', zoom: 'x',
  ready: () => !!MM.net,
  render(ctx, w, h, f, pal) {
    const r = MM.net, hb = r.null_hist, nb = hb.counts.length;
    const xs = Array.from({ length: nb }, (_, i) => hb.lo + (i + 0.5) * hb.width);
    const L = P.lines(ctx, w, h, pal, { xs, ys: [hb.counts], colors: [pal.dim], fill: { y: hb.counts, color: pal.dim, base: 0 }, view: f.view, xlabel: 'r under the null', ylabel: 'permutations' });
    const x = L.X(r.pearson);
    ctx.save(); ctx.strokeStyle = pal.acc; ctx.lineWidth = 2 * P.K(pal); ctx.beginPath(); ctx.moveTo(x, L.y); ctx.lineTo(x, L.y + L.h); ctx.stroke();
    ctx.fillStyle = pal.acc; ctx.font = `${10.5 * P.K(pal)}px ${pal.font || 'sans-serif'}`; ctx.textAlign = x > L.x + L.w * 0.7 ? 'right' : 'left'; ctx.textBaseline = 'top';
    ctx.fillText(` observed r = ${r.pearson.toFixed(3)} `, x, L.y + 2); ctx.restore();
    return L;
  },
  csv() { const r = MM.net; if (!r) return null; const hb = r.null_hist; return csvRows(['r_bin_center', 'count'], hb.counts.map((c, i) => [(hb.lo + (i + 0.5) * hb.width).toFixed(4), c])); },
});

function renderTable() {
  const rows = [];
  const p = MM.prior, c = MM.cmp, n = MM.net;
  if (p) rows.push(['fMRI map', esc(p.map)], ['active sources', `${p.n_active} / ${p.n_src}`]);
  if (c) {
    rows.push(['method', `${esc(c.method)} · ${esc(c.condition)}`], ['peak time', `${(c.peak_t * 1000).toFixed(0)} ms`]);
    rows.push(['power in active sources', `${pct(c.fraction_in_active[0])} → ${pct(c.fraction_in_active[1])}`]);
    rows.push(['spatial r with fMRI', `${c.corr_with_fmri[0].toFixed(3)} → ${c.corr_with_fmri[1].toFixed(3)}`]);
    rows.push(['peak region', `${esc(c.peak_label[0] || '–')} → ${esc(c.peak_label[1] || '–')}`], ['peak moved', `${c.peak_shift_mm.toFixed(1)} mm`]);
  }
  if (n) {
    rows.push(['shared regions', `${n.n} (${n.n_edges} edges)`], ['edge r / ρ', `${n.pearson.toFixed(3)} / ${n.spearman.toFixed(3)}`], ['Mantel p', fmtP(n.mantel_p)]);
    const order = n.region_r.map((v, i) => [v, i]).filter(x => isFinite(x[0])).sort((a, b) => b[0] - a[0]);
    if (order.length) {
      rows.push(['<b>most similar regions</b>', '']);
      order.slice(0, 4).forEach(([v, i]) => rows.push([`<span class="sw" style="background:${css(n.colors[i])}"></span>${esc(n.labels[i])}`, v.toFixed(2)]));
    }
  }
  $('mm-table').innerHTML = rows.length ? table(['', ''], rows) : '';
  $('mm-note').textContent = p ? (p.applied ? 'prior applied to source estimates' : 'prior not applied') : '';
}

function redraw() { [fPrior, fPlain, fWt, fTc, fMat, fSc, fNull].forEach(f => f.redraw()); renderTable(); }
export const figs = { fPrior, fPlain, fWt, fTc, fMat, fSc, fNull };
export function results() {
  const p = MM.prior, c = MM.cmp, n = MM.net; if (!p && !n) return null;
  return { prior: p && { map: p.map, thr: p.thr, off: p.off, n_active: p.n_active, n_src: p.n_src }, compare: c && { method: c.method, fraction_in_active: c.fraction_in_active, corr_with_fmri: c.corr_with_fmri, peak_shift_mm: c.peak_shift_mm },
    networks: n && { n: n.n, pearson: n.pearson, spearman: n.spearman, mantel_p: n.mantel_p, n_perm: n.n_perm } };
}
