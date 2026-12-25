// Brain states: TDE-HMM / AE-HMM on parcel or sensor time courses (fxcore::hmm,
// fitted on WebGPU or CPU threads in the engine worker). Figures: state time
// courses, transition matrix, state power maps (flat or 3D cortex, or topomap), coherence
// networks, summary statistics and state spectra.
import { $, S, eng, toast, fmtMs, kv, esc, job, busy, markDone, record, table, csvRows } from './core.js';
import * as P from './plots.js';
import { bus, Figure } from './fig.js';
import { palette, css } from './theme.js';
import { flatFigure, ensureAtlas, flatFor, atlasInfo, runCoreg, solidOf } from './anat.js';
import { pair } from './duo.js';

const H = { r: null, gamma: null, lay: null };
S.hmm = null;
const stateCol = (k, pal = palette()) => pal.series[k % pal.series.length];
const cur = () => { const k = bus.get('hmmState'); return k == null ? 0 : k; };
const setState = (k, src) => bus.set('hmmState', k, src);
const hexRgb = (hx) => [parseInt(hx.slice(1, 3), 16), parseInt(hx.slice(3, 5), 16), parseInt(hx.slice(5, 7), 16)];

// ------------------------------------------------------------- controls
$('hmm-data').addEventListener('change', () => {
  const sens = $('hmm-data').value === 'sensors';
  $('hmm-atlas').hidden = sens; $('hmm-sensor').hidden = !sens; $('hmm-orth').closest('label').style.display = sens ? 'none' : '';
});
$('hmm-mode').addEventListener('change', () => { $('hmm-emb').disabled = $('hmm-pca').disabled = $('hmm-mode').value === 'ae'; });

function request() {
  return {
    data: $('hmm-data').value, atlas: +$('hmm-atlas').value || 0, sensor: $('hmm-sensor').value, mode: $('hmm-mode').value,
    tmin: +$('hmm-tmin').value, tmax: +$('hmm-tmax').value, fmin: +$('hmm-fmin').value, fmax: +$('hmm-fmax').value, fs: +$('hmm-fs').value,
    n_emb: +$('hmm-emb').value, n_pca: +$('hmm-pca').value, orth: $('hmm-orth').checked, inverse: 'MNE', snr: 3,
    spec_fmin: Math.max(0.5, +$('hmm-fmin').value), spec_fmax: +$('hmm-fmax').value,
  };
}
function fitOptions() {
  return { k: +$('hmm-k').value, n_init: +$('hmm-ninit').value, max_iter: +$('hmm-iter').value, seed: +$('hmm-seed').value, learn_means: $('hmm-mode').value === 'ae' };
}

export async function runHmm(req = request(), opts = fitOptions(), device = $('hmm-dev').value) {
  if (!S.info) throw new Error('load a recording first');
  if (req.data === 'parcels') {
    if (!S.surf.lh) throw new Error('parcel HMMs need the anatomy (step 4); or choose “sensors”');
    if (!S.trans) { toast('Running automatic coregistration first'); await runCoreg(); }
    const sel = $('hmm-atlas'); if (sel.value.startsWith('mni:')) { sel.value = String(await ensureAtlas(sel.value)); req.atlas = +sel.value; }
  }
  const bar = $('hmm-bar'), out = $('hmm-out');
  bar.style.width = '0%'; out.textContent = 'preparing data…';
  const meta = await job('HMM data (TDE-PCA)', () => eng.json('hmm_prepare', [JSON.stringify(req)]));
  out.textContent = `${meta.n_channels} ${req.data === 'parcels' ? 'parcels' : 'channels'} · ${meta.t} samples at ${meta.fs.toFixed(0)} Hz · ${meta.d} dims${req.mode === 'tde' ? ` (PCA keeps ${(100 * meta.explained).toFixed(0)} %)` : ''} · fitting…`;
  const r = await job(`HMM fit (K=${opts.k})`, () => eng.json('hmm_fit', [JSON.stringify(opts), device], (m, f) => {
    if (f === -2) { toast(m); return; }
    if (typeof f === 'number' && f >= 0) bar.style.width = `${Math.round(100 * f)}%`;
    if (typeof m === 'string') out.textContent = m;
  }));
  bar.style.width = '100%';
  H.gamma = await eng.call('hmm_gamma');
  H.r = r; H.req = req; H.opts = opts; S.hmm = { req, opts, k: r.k };
  if (req.data === 'parcels') { await atlasInfo(req.atlas); await flatFor(req.atlas); H.atlasIdx = labelIndex(req.atlas, r.channels); }
  else {
    H.lay = (await eng.json('topo_layout')).find(l => l.kind === req.sensor);
    H.topos = []; for (let k = 0; k < r.k; k++) H.topos.push(await eng.call('hmm_topo', [k]));
  }
  record('hmm', { req, opts });
  out.innerHTML = `${kv('fit', `${r.n_iter} EM iterations · ${fmtMs(r.ms.fit)}`)}${kv('device', esc(r.device))}${kv('log-likelihood', r.loglik.toFixed(1))}`;
  $('hmm-note').textContent = `${r.k} states · ${r.duration.toFixed(0)} s`;
  markDone('hmm');
  setState(0, 'fit');
  renderTable(); redrawAll();
  return r;
}
function labelIndex(atlas, names) {
  const a = S.atlasCache[atlas]; const m = new Map(a.labels.map((l, i) => [l, i]));
  return names.map(n => m.get(n) ?? -1);
}
$('hmm-run').onclick = async () => { const b = $('hmm-run'); busy(b, true); try { await runHmm(); } catch (e) { toast(String(e.message || e), true); } finally { busy(b, false); } };

// ------------------------------------------------------------- table
function renderTable() {
  const r = H.r, st = r.stats, pal = palette();
  const rows = [...Array(r.k).keys()].map(k => [`<span class="swatch" style="background:${stateCol(k, pal)}"></span>S${k + 1}`,
    (100 * st.fractional_occupancy[k]).toFixed(1), (1000 * st.mean_lifetime[k]).toFixed(0), st.mean_interval[k].toFixed(2), st.switching_rate[k].toFixed(2), st.n_visits[k]]);
  $('hmm-table').innerHTML = table(['', 'FO %', 'life ms', 'gap s', 'rate/s', 'visits'], rows, { num: [1, 2, 3, 4, 5] });
  $('hmm-table').querySelectorAll('tbody tr').forEach((tr, k) => { tr.onmouseenter = () => setState(k, 'table'); tr.classList.toggle('hl', k === cur()); });
}
bus.on('hmmState', (k) => { $('hmm-table')?.querySelectorAll('tbody tr').forEach((tr, i) => tr.classList.toggle('hl', i === k)); redrawAll(); });

// ------------------------------------------------------------- figures
const stateSel = document.createElement('select');
stateSel.title = 'state'; stateSel.addEventListener('change', () => setState(+stateSel.value, 'sel'));
bus.on('hmmState', (k) => { if (H.r) { if (stateSel.options.length !== H.r.k) stateSel.innerHTML = [...Array(H.r.k).keys()].map(i => `<option value="${i}">state ${i + 1}</option>`).join(''); stateSel.value = String(k); } });

const fTc = new Figure($('f-hmm-tc'), {
  id: 'hmm-tc', section: 'hmm', title: 'State time courses', subtitle: 'posterior state probabilities · wheel to zoom, click a state', zoom: 'x',
  empty: 'Fit a brain-state model in the Inspector.',
  ready: () => !!H.r,
  render(ctx, w, h, f, pal) {
    const r = H.r, g = H.gamma, K = r.k, T = r.t;
    const xs0 = [r.t0, r.t0 + T / r.fs];
    const L = P.lines(ctx, w, h, pal, { xs: xs0, ys: [[0, 1]], colors: ['rgba(0,0,0,0)'], view: f.view, ylim: [0, 1], xlabel: 'time (s)', ylabel: 'P(state)' });
    if (!L) return null;
    const [a, b] = L.xr, i0 = Math.max(0, Math.floor((a - r.t0) * r.fs)), i1 = Math.min(T, Math.ceil((b - r.t0) * r.fs));
    const npx = Math.max(2, Math.round(L.w)), step = Math.max(1, (i1 - i0) / npx);
    ctx.save(); ctx.beginPath(); ctx.rect(L.x, L.y, L.w, L.h); ctx.clip();
    const base = new Float64Array(npx + 1);
    for (let k = 0; k < K; k++) {
      ctx.beginPath();
      const top = new Float64Array(npx + 1);
      for (let p = 0; p <= npx; p++) {
        const t = Math.min(T - 1, Math.floor(i0 + p * step));
        top[p] = base[p] + g[t * K + k];
      }
      for (let p = 0; p <= npx; p++) { const x = L.x + p * L.w / npx; p ? ctx.lineTo(x, L.Y(top[p])) : ctx.moveTo(x, L.Y(top[p])); }
      for (let p = npx; p >= 0; p--) ctx.lineTo(L.x + p * L.w / npx, L.Y(base[p]));
      ctx.closePath(); ctx.fillStyle = stateCol(k, pal); ctx.globalAlpha = k === cur() ? 0.95 : 0.55; ctx.fill();
      base.set(top);
    }
    ctx.restore(); ctx.globalAlpha = 1;
    L.step = step; L.i0 = i0; L.npx = npx;
    return L;
  },
  hover(px, py, f) {
    const L = f.L; if (!L || !H.r) return null;
    const r = H.r, t = Math.min(r.t - 1, Math.max(0, Math.round((L.iX(px) - r.t0) * r.fs))), K = r.k, g = H.gamma;
    let acc = 0, hit = 0; const y = L.iY(py);
    for (let k = 0; k < K; k++) { acc += g[t * K + k]; if (y <= acc) { hit = k; break; } }
    const pal = palette();
    return { html: `<b>${(r.t0 + t / r.fs).toFixed(2)} s</b><br>` + [...Array(K).keys()].map(k => `<span class="sw" style="background:${stateCol(k, pal)}"></span>state ${k + 1}: ${g[t * K + k].toFixed(2)}`).join('<br>'),
      text: `state ${hit + 1}`, anchor: { space: 'data', x: L.iX(px), y }, onHover: () => {}, hit };
  },
  click(px, py, hit) { if (hit?.hit != null) setState(hit.hit, 'tc'); },
  csv() {
    const r = H.r; if (!r) return null; const K = r.k, rows = [];
    for (let t = 0; t < r.t; t++) rows.push([(r.t0 + t / r.fs).toFixed(4), ...Array.from(H.gamma.subarray(t * K, t * K + K), v => v.toFixed(5))]);
    return csvRows(['time_s', ...[...Array(K).keys()].map(k => `state${k + 1}`)], rows);
  },
  json() { return H.r && { k: H.r.k, fs: H.r.fs, t0: H.r.t0, trans: H.r.trans, stats: H.r.stats, request: H.req, options: H.opts }; },
});

const fTrans = new Figure($('f-hmm-trans'), {
  id: 'hmm-trans', section: 'hmm', title: 'Transitions', subtitle: 'P(next | current), off-diagonal', zoom: null,
  ready: () => !!H.r,
  render(ctx, w, h, f, pal) {
    const r = H.r, K = r.k;
    return P.matrix(ctx, w, h, pal, { n: K, M: Float32Array.from(r.trans), labels: [...Array(K).keys()].map(k => `S${k + 1}`), colors: [...Array(K).keys()].map(k => hexRgb(stateCol(k, pal))), roi: cur(), caption: 'rows: from · columns: to' });
  },
  hover(px, py, f) {
    const L = f.L, r = H.r; if (!L || !r) return null;
    const j = Math.floor((px - L.x) / L.w * r.k), i = Math.floor((py - L.y) / L.h * r.k);
    if (i < 0 || j < 0 || i >= r.k || j >= r.k) return null;
    return { html: `state ${i + 1} → state ${j + 1}: <b>${r.trans[i * r.k + j].toFixed(4)}</b>`, text: `${i + 1}→${j + 1}`, anchor: { space: 'px', x: px, y: py }, onHover: () => setState(i, 'tr') };
  },
  csv() { const r = H.r; return r && csvRows(['from', ...[...Array(r.k).keys()].map(k => `to_${k + 1}`)], [...Array(r.k).keys()].map(i => [i + 1, ...r.trans.slice(i * r.k, (i + 1) * r.k)])); },
});

// state power: deviation from the mean over states (osl-dynamic convention)
function powerDev(k) {
  const r = H.r, C = r.channels.length, mu = new Float64Array(C);
  r.power.forEach(p => p.forEach((v, c) => (mu[c] += v / r.k)));
  return r.power[k].map((v, c) => v - mu[c]);
}
const fPow = flatFigure($('f-hmm-pow'), {
  id: 'hmm-power', section: 'hmm', title: 'State power map', subtitle: 'band power relative to the mean over states',
  empty: 'Fit a model to see each state’s power map (cortex for region models, topomap for sensor models).',
  ready: () => !!H.r && (H.r.data === 'sensors' ? !!H.topos : S.flat[H.req.atlas]?.views?.length > 0),
  data: () => {
    const r = H.r; if (!r || r.data !== 'parcels') return null;
    const a = S.atlasCache[H.req.atlas]; if (!a) return null;
    const dev = powerDev(cur()), vals = new Float32Array(a.labels.length).fill(NaN);
    H.atlasIdx.forEach((p, c) => { if (p >= 0) vals[p] = dev[c]; });
    return { atlas: H.req.atlas, views: S.flat[H.req.atlas].views, colors: a.colors, mode: 'value', values: vals, signed: true, valueLabel: `state ${cur() + 1} power − mean`, unit: '' };
  },
});
// sensor mode reuses the figure with a topomap renderer
{
  const flatRender = fPow.spec.render;
  fPow.spec.render = (ctx, w, h, f, pal) => {
    if (H.r?.data === 'sensors' && H.topos && H.lay) return P.topomap(ctx, w, h, pal, { grid: H.topos[cur()], n: H.lay.grid, pos: H.lay.pos, names: H.lay.names, radius: H.lay.radius, unit: '' });
    return flatRender(ctx, w, h, f, pal);
  };
  fPow.extra.appendChild(stateSel);
  // the state picker sits in the title bar of the drawing on show
  pair('state-power', { solid: () => solidOf($('f-hmm-pow-3d'), fPow), flat: fPow, face: 'flat', can: () => H.r?.data !== 'sensors' });
  document.addEventListener('fx-face', (e) => { if (e.detail.key === 'state-power') e.detail.fig.extra.appendChild(stateSel); });
}

const fCoh = new Figure($('f-hmm-coh'), {
  id: 'hmm-coh', section: 'hmm', title: 'State coherence', subtitle: 'band-averaged coherence − mean over states', zoom: 'xy',
  empty: 'Coherence networks are computed for parcel models.',
  ready: () => !!H.r && H.r.coh?.[0]?.length > 0,
  render(ctx, w, h, f, pal) {
    const r = H.r, C = r.channels.length, k = cur(), M = new Float32Array(C * C);
    for (let i = 0; i < C * C; i++) { let m = 0; for (let j = 0; j < r.k; j++) m += r.coh[j][i] / r.k; M[i] = r.coh[k][i] - m; }
    return P.matrix(ctx, w, h, pal, { n: C, M, labels: r.channels, colors: r.colors, view: f.view, cmap: 'ufdiv' in P.cmaps ? 'ufdiv' : undefined });
  },
  hover(px, py, f) {
    const L = f.L, r = H.r; if (!L || !r) return null; const C = r.channels.length;
    const j = L.c0 + Math.floor((px - L.x) / L.w * (L.c1 - L.c0)), i = L.r0 + Math.floor((py - L.y) / L.h * (L.r1 - L.r0));
    if (i < 0 || j < 0 || i >= C || j >= C) return null;
    return { html: `${esc(r.channels[i])} ↔ ${esc(r.channels[j])}<br>coherence <b>${r.coh[cur()][i * C + j].toFixed(3)}</b>`, text: `${r.channels[i]}–${r.channels[j]}`, anchor: { space: 'px', x: px, y: py } };
  },
  csv() { const r = H.r; if (!r?.coh?.[0]?.length) return null; const C = r.channels.length, k = cur(); return csvRows(['', ...r.channels], r.channels.map((n, i) => [n, ...r.coh[k].slice(i * C, (i + 1) * C)])); },
});

const STATS = [['fractional_occupancy', 'fractional occupancy', 1], ['mean_lifetime', 'mean lifetime (ms)', 1000], ['mean_interval', 'mean interval (s)', 1], ['switching_rate', 'switching rate (/s)', 1]];
const fStats = new Figure($('f-hmm-stats'), {
  id: 'hmm-stats', section: 'hmm', title: 'Summary statistics', subtitle: 'per state', zoom: null,
  ready: () => !!H.r,
  render(ctx, w, h, f, pal) {
    const r = H.r, K = r.k, k = P.K(pal), rowH = h / STATS.length, L = { kind: 'stats', rows: [] };
    STATS.forEach(([key, label, sc], si) => {
      const vals = r.stats[key].map(v => v * sc), vmax = Math.max(...vals, 1e-12);
      const y0 = si * rowH, top = y0 + 18 * k, bh = rowH - 30 * k, left = 30 * k, bw = (w - left - 10 * k) / K;
      ctx.fillStyle = pal.fg; ctx.font = `${11 * k}px ${pal.font}`; ctx.textAlign = 'left'; ctx.textBaseline = 'top'; ctx.fillText(label, left, y0 + 3 * k);
      ctx.strokeStyle = pal.axis; ctx.beginPath(); ctx.moveTo(left, top + bh); ctx.lineTo(w - 10 * k, top + bh); ctx.stroke();
      vals.forEach((v, j) => {
        const hh = Math.max(1, bh * v / vmax), x = left + j * bw + bw * 0.15;
        ctx.fillStyle = stateCol(j, pal); ctx.globalAlpha = j === cur() ? 1 : 0.7;
        ctx.beginPath(); ctx.roundRect(x, top + bh - hh, bw * 0.7, hh, 2); ctx.fill(); ctx.globalAlpha = 1;
      });
      ctx.fillStyle = pal.dim; ctx.textAlign = 'right'; ctx.textBaseline = 'middle'; ctx.font = `${9.5 * k}px ${pal.font}`;
      ctx.fillText(P.fmt(vmax), left - 4 * k, top + 4 * k);
      L.rows.push({ top, bh, left, bw, key, sc });
    });
    return L;
  },
  hover(px, py, f) {
    const L = f.L, r = H.r; if (!L || !r) return null;
    const row = L.rows.find(q => py >= q.top - 18 && py <= q.top + q.bh); if (!row) return null;
    const j = Math.floor((px - row.left) / row.bw); if (j < 0 || j >= r.k) return null;
    return { html: `state ${j + 1}: <b>${P.fmt(r.stats[row.key][j] * row.sc)}</b>`, text: `S${j + 1}`, anchor: { space: 'px', x: px, y: py }, onHover: () => setState(j, 'stats') };
  },
  csv() { const r = H.r; return r && csvRows(['state', ...STATS.map(s => s[1])], [...Array(r.k).keys()].map(j => [j + 1, ...STATS.map(([key, , sc]) => r.stats[key][j] * sc)])); },
});

const fPsd = new Figure($('f-hmm-psd'), {
  id: 'hmm-psd', section: 'hmm', title: 'State spectra', subtitle: 'state-weighted multitaper PSD, mean over channels', zoom: 'xy',
  ready: () => !!H.r,
  render(ctx, w, h, f, pal) {
    const r = H.r;
    return P.lines(ctx, w, h, pal, { xs: r.freqs, ys: r.psd_mean.map(p => p.map(v => 10 * Math.log10(Math.max(v, 1e-30)))), colors: [...Array(r.k).keys()].map(k => stateCol(k, pal)),
      lws: [...Array(r.k).keys()].map(k => k === cur() ? 2.6 : 1.3), legend: [...Array(r.k).keys()].map(k => `state ${k + 1}`), view: f.view, xlabel: 'frequency (Hz)', ylabel: 'power (dB, standardized)' });
  },
  csv() { const r = H.r; return r && csvRows(['freq_hz', ...[...Array(r.k).keys()].map(k => `state${k + 1}`)], r.freqs.map((fq, i) => [fq, ...r.psd_mean.map(p => p[i])])); },
});

function redrawAll() { [fTc, fTrans, fPow, fCoh, fStats, fPsd].forEach(f => f.redraw()); }
export const figs = { fTc, fTrans, fPow, fCoh, fStats, fPsd };
export function hmmResult() { return H.r; }
