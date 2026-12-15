// MRI / brainchop, coregistration, source imaging and connectivity steps.
import { $, S, eng, toast, fmtMs, kv, esc, job, busy, markDone, record, resetRecipeFrom, table, csvRows } from './core.js';
import * as P from './plots.js';
import { bus, Figure, Player } from './fig.js';
import { palette, css } from './theme.js';
import { Scene3D, meshFrom, convexity, atlasColors, sourceColors, points, connectome } from './brain3d.js';
import { Slices } from './slices.js';
import { SvgCtx } from './svgctx.js';
import { drawGgseg, ggsegHit } from './ggseg.js';

let UI = {};
export function init(ui) { UI = ui; }
export function themeChanged() { }

// ----------------------------------------------------------- helpers
export async function atlasInfo(i) {
  if (!S.atlasCache[i]) {
    const a = JSON.parse(await eng.call('atlas', [i]));
    a.vp = [await eng.call('atlas_vertex_parcels', [i, 0]), await eng.call('atlas_vertex_parcels', [i, 1])];
    a.centroids = a.centroids.map(p => p.map(x => x * 1000));
    S.atlasCache[i] = a;
  }
  return S.atlasCache[i];
}
export async function ggsegFor(i) {
  if (!S.ggseg[i]) S.ggseg[i] = JSON.parse(await eng.call('ggseg', [i]));
  return S.ggseg[i];
}
export function roiName(roi) {
  const a = S.atlasCache[roi?.atlas]; if (!a) return null;
  return a.labels[roi.p] ?? null;
}
const hemiOf = (a, p) => (a.hemi[p] ? 'R' : 'L');
const roiOf = (atlas) => { const r = bus.get('roi'); return r && r.atlas === atlas ? r.p : -1; };

/** A Figure wrapping a three.js scene with picking + projected annotations. */
function fig3d(el, spec) {
  let scene = null;
  const f = new Figure(el, {
    ...spec, zoom: null,
    custom(body, fig) { const d = document.createElement('div'); d.className = 'view3d'; body.prepend(d); scene = new Scene3D(d); fig.scene = scene; scene.onRender(() => fig.annos.length && fig.drawOverlay()); },
    render() { return null; },
    project3d: (p) => scene.project(p),
    toSVG(pal, w, h, fig) {
      const c = scene.canvas(), ctx = new SvgCtx(w, h);
      if (pal.bg) { ctx.fillStyle = pal.mode === 'dark' ? '#0d1530' : '#ffffff'; ctx.fillRect(0, 0, w, h); }
      ctx.drawImage(c, 0, 0, w, h); fig.drawAnnosCtx(ctx, null, pal); return ctx.toString();
    },
    toPNG(scale, pal, fig) {
      const [w, h] = fig.size(), src = scene.canvas(), c = document.createElement('canvas'); c.width = w * scale; c.height = h * scale;
      const ctx = c.getContext('2d'); ctx.fillStyle = pal.mode === 'dark' ? '#0d1530' : '#ffffff'; ctx.fillRect(0, 0, c.width, c.height);
      ctx.drawImage(src, 0, 0, c.width, c.height); ctx.setTransform(scale, 0, 0, scale, 0, 0); fig.drawAnnosCtx(ctx, null, pal); return c.toDataURL('image/png');
    },
  });
  // throttle ray-casting while hovering
  const hov = spec.hover;
  if (hov) {
    let last = 0, pend = null;
    f.spec.hover = (px, py, fig) => {
      const now = performance.now();
      if (now - last < 70) { clearTimeout(pend); pend = setTimeout(() => fig.hover([px, py]), 80); return fig._lastHit || null; }
      last = now; fig._lastHit = hov(px, py, fig); return fig._lastHit;
    };
  }
  return f;
}

// ================================================================ MRI
const slices = new Slices(null, null, null, null);
const fSlices = new Figure($('f-slices'), {
  id: 'slices', section: 'mri', title: 'MRI slices', subtitle: 'conformed 256³ · click to navigate', zoom: null, height: 330,
  empty: 'Load a T1 MRI (NIfTI, MGZ or DICOM) in the Data step.',
  ready: () => !!S.hasMri,
  custom(body) {
    const d = document.createElement('div'); d.className = 'slices';
    d.innerHTML = '<canvas data-k="ax"></canvas><canvas data-k="co"></canvas><canvas data-k="sa"></canvas>';
    body.prepend(d);
    const cv = d.querySelectorAll('canvas');
    slices.attach(cv[0], cv[1], cv[2], (l, v) => { $('slices-pick') && ($('slices-pick').textContent = ''); UI.inspectHover?.(`voxel ${v.join(', ')}${l ? ` · label ${l} ${esc(S.cmap?.labels?.[l] ?? '')}` : ''}`); });
  },
  render() { slices.draw(); return null; },
  hover(px, py, fig) {
    const cv = [...fig.body.querySelectorAll('.slices canvas')].find(c => { const r = c.getBoundingClientRect(), b = fig.body.getBoundingClientRect(); return px >= r.left - b.left && px <= r.right - b.left && py >= r.top - b.top && py <= r.bottom - b.top; });
    if (!cv) return null;
    const r = cv.getBoundingClientRect(), b = fig.body.getBoundingClientRect();
    const sx = Math.floor((px - (r.left - b.left)) / r.width * 256), sy = Math.floor((py - (r.top - b.top)) / r.height * 256);
    const v = slices.px(cv.dataset.k, sx, sy), idx = v[0] + 256 * (v[1] + 256 * v[2]);
    const g = slices.t1?.[idx], l = slices.lab?.[idx];
    const name = l && S.cmap?.labels ? S.cmap.labels[l] : '';
    return { html: `voxel <b>${v.join(', ')}</b><br>T1 ${g ?? '–'}${name ? `<br>${esc(name)}` : ''}`, text: name || `voxel ${v.join(',')}`, anchor: { space: 'px', x: px, y: py } };
  },
  toSVG(pal, w, h, fig) {
    const ctx = new SvgCtx(w, h); ctx.fillStyle = '#ffffff'; if (pal.bg) ctx.fillRect(0, 0, w, h);
    const cvs = fig.body.querySelectorAll('.slices canvas'), s = Math.min((w - 24) / 3, h - 16);
    cvs.forEach((c, i) => { ctx.save(); ctx.imageSmoothingEnabled = false; ctx.drawImage(c, 8 + i * (s + 4), (h - s) / 2, s, s); ctx.restore(); });
    fig.drawAnnosCtx(ctx, null, pal); return ctx.toString();
  },
});
$('sl-alpha').addEventListener('input', () => { slices.alpha = +$('sl-alpha').value; slices.draw(); });

export async function onMriLoaded(r, label) {
  S.hasMri = true;
  $('mri-meta').innerHTML = kv('source', esc(label)) + kv('format', r.format || '') + kv('dims', r.dims_in.join('×')) + kv('voxel', r.pixdim.map(v => (+v).toFixed(2)).join('×') + ' mm') +
    (r.series?.description ? kv('series', esc(r.series.description)) : '') + kv('conformed', fmtMs(r.ms));
  $('drop-mri').classList.add('loaded');
  slices.setT1(await eng.call('t1'));
  slices.setLabels(null, null);
  S.anatReady = false; S.atlasCache = {}; S.ggseg = {}; S.surf = {}; S.srcMeshes = null; S.stc = null; S.conn = null;
  fSlices.redraw();
  toast('MRI loaded and conformed to 256³ at 1 mm. Run segmentation in step 4.', 'ok');
}

const fAnat = fig3d($('f-anat3d'), {
  id: 'anat3d', section: 'mri', title: 'Cortex & atlas', subtitle: 'hover a region to link', height: 330,
  empty: 'Segment the MRI and build the anatomy (controls panel).',
  ready: () => !!S.anatReady,
  hover(px, py, fig) {
    const a = S.atlasCache[S.curAtlas]; if (!a || !S.anatMeshes) return null;
    const hit = fig.scene.pick(px, py, S.anatMeshes); if (!hit) return null;
    const h = S.anatMeshes.indexOf(hit.object), p = a.vp[h][hit.vertex];
    return { html: `<span class="sw" style="background:${css(a.colors[p])}"></span><b>${esc(a.labels[p])}</b>`, text: a.labels[p], anchor: { space: '3d', p: hit.point }, onHover: () => bus.set('roi', { atlas: S.curAtlas, p }, 'anat3d') };
  },
});

$('seg-run').onclick = async () => {
  const b = $('seg-run'); busy(b, true);
  try { await runSegment($('seg-model').value, $('seg-dev').value, +$('src-spacing').value); } finally { busy(b, false); }
};
export async function runSegment(model, dev, spacing, embedded = null) {
  if (!S.hasMri) throw new Error('load an MRI first');
  if (model !== 'mindsnap') toast('Atlases need the 104-region DK model (mindsnap); other models give tissue maps only.');
  $('seg-bar').style.width = '0%';
  const t0 = performance.now();
  let r;
  if (embedded) {
    r = await job('restore segmentation', () => eng.json('restore_labels', [embedded.labels, model]));
    r.colormap = JSON.parse(await (await fetch(`models/${model}.colormap.json`)).text());
  } else {
    r = await job('brainchop ' + model, () => eng.json('segment', [model, dev], (a, n) => {
      if (n === -2) { toast(a); return; }
      $('seg-bar').style.width = `${(100 * a / n).toFixed(0)}%`;
      $('seg-out').textContent = `layer ${a}/${n} · ${fmtMs(performance.now() - t0)}`;
    }));
  }
  S.cmap = r.colormap; S.segModel = model;
  $('seg-out').textContent = embedded ? 'segmentation restored from session file' : `segmented on ${r.device === 'webgpu' ? 'WebGPU (' + (r.adapter || 'GPU') + ')' : 'CPU threads'} in ${fmtMs(r.ms)}`;
  slices.setLabels(await eng.call('labels'), S.cmap);
  resetRecipeFrom(['segment', 'build_anatomy']);
  record('segment', { model, device: dev });
  if (model === 'mindsnap') await buildAnatomy(spacing);
  markDone('mri');
}
async function buildAnatomy(spacing) {
  $('seg-bar').style.width = '0%';
  const r = await job('anatomy', () => eng.json('build_anatomy', [spacing], (s, f) => { $('seg-bar').style.width = `${(100 * f).toFixed(0)}%`; $('seg-out').textContent = s; }));
  record('build_anatomy', { spacing });
  S.atlases = r.atlases; S.anatInfo = r;
  $('seg-out').innerHTML = kv('sources', r.n_src) + kv('pial vertices', r.pial_v.join(' + ')) + kv('BEM vertices', r.skull_v) + kv('built in', fmtMs(r.ms));
  const opts = r.atlases.map((a, i) => `<option value="${i}">${esc(a.name)} (${a.n})</option>`).join('');
  for (const sel of [$('atlas-sel'), $('cn-atlas'), $('src-atlas')]) sel.innerHTML = opts;
  for (const name of ['lh', 'rh', 'head', 'skull']) {
    const [pos, nrm, idx] = await Promise.all([eng.call('surface_positions', [name]), eng.call('surface_normals', [name]), eng.call('surface_indices', [name])]);
    S.surf[name] = { pos, nrm, idx };
  }
  for (const h of ['lh', 'rh']) {
    S.surf[h].conv = convexity(S.surf[h].pos, S.surf[h].idx);
    S.surf[h].map = await eng.call('pial_to_src', [h === 'lh' ? 0 : 1]);
  }
  S.atlasCache = {}; S.ggseg = {}; S.srcMeshes = null;
  S.anatReady = true;
  await showAtlas(0);
  fAnat.scene.view('lat-l');
}
async function showAtlas(i) {
  S.curAtlas = i;
  const a = await atlasInfo(i);
  const THREE = await import('three');
  const grp = new THREE.Group();
  S.anatMeshes = ['lh', 'rh'].map((h, k) => { const m = meshFrom(S.surf[h].pos, S.surf[h].nrm, S.surf[h].idx, { colors: atlasColors(S.surf[h].conv, a.vp[k], a.colors) }); grp.add(m); return m; });
  fAnat.scene.set('cortex', grp);
  fAnat.redraw();
  renderAtlasTable(a, i);
  await ggsegFor(i);
  fGgAtlas.redraw();
}
function paintAnatHighlight() {
  const a = S.atlasCache[S.curAtlas]; if (!a || !S.anatMeshes) return;
  const hi = roiOf(S.curAtlas);
  ['lh', 'rh'].forEach((h, k) => { const attr = S.anatMeshes[k].geometry.getAttribute('color'); atlasColors(S.surf[h].conv, a.vp[k], a.colors, 0.85, hi, attr.array); attr.needsUpdate = true; });
  fAnat.scene.dirty = true;
}
$('atlas-sel').addEventListener('change', () => showAtlas(+$('atlas-sel').value));

function renderAtlasTable(a, i) {
  const n = a.labels.length;
  $('atlas-note').textContent = `${a.name} · ${n} regions`;
  $('atlas-table').innerHTML = table(['region', 'hemi', 'centroid (mm)'], a.labels.map((l, p) => [`<span class="swatch" style="background:${css(a.colors[p])}"></span>${esc(l)}`, hemiOf(a, p), a.centroids[p].map(x => x.toFixed(0)).join(', ')]), { rowAttr: (k) => `data-p="${k}"` });
  bindRoiRows($('atlas-table'), i);
}
function bindRoiRows(el, atlas, onClick) {
  el.querySelectorAll('tbody tr[data-p]').forEach(tr => {
    tr.onmouseenter = () => bus.set('roi', { atlas, p: +tr.dataset.p }, 'table');
    if (onClick) tr.onclick = () => onClick(+tr.dataset.p);
  });
}
function highlightRows(el, atlas) {
  const p = roiOf(atlas);
  el.querySelectorAll('tbody tr[data-p]').forEach(tr => tr.classList.toggle('hl', +tr.dataset.p === p));
  const row = el.querySelector('tr.hl');
  if (row && bus._src !== 'table') { const sc = el; const top = row.offsetTop - sc.clientHeight / 2; if (row.offsetTop < sc.scrollTop + 30 || row.offsetTop > sc.scrollTop + sc.clientHeight - 30) sc.scrollTo({ top, behavior: 'smooth' }); }
}

function ggFigure(el, o) {
  return new Figure(el, {
    zoom: 'px', height: 360, ...o,
    render(ctx, w, h, f, pal) {
      const d = o.data(); if (!d) return null;
      return drawGgseg(ctx, w, h, pal, d);
    },
    hover(px, py, f) {
      const d = o.data(); if (!d || !f.L) return null;
      const hit = ggsegHit(f.L, px, py); if (hit === -1) return null;
      const a = S.atlasCache[d.atlas], p = hit.p;
      const val = d.values ? d.values[p] : null;
      return { html: `<span class="sw" style="background:${css(a.colors[p])}"></span><b>${esc(a.labels[p])}</b>${val != null ? `<br>${d.valueLabel || 'value'}: ${P.fmt(val)} ${d.unit || ''}` : ''}`,
        text: `${a.labels[p]}${val != null ? `\n${P.fmt(val)} ${d.unit || ''}` : ''}`, anchor: { space: 'px', x: px, y: py }, onHover: () => bus.set('roi', { atlas: d.atlas, p }, o.id) };
    },
    click(px, py, hit) { o.click?.(hit); },
    csv() { const d = o.data(); if (!d) return null; const a = S.atlasCache[d.atlas]; return csvRows(['region', 'hemi', d.valueLabel || 'value'], a.labels.map((l, p) => [l, hemiOf(a, p), d.values ? d.values[p] : ''])); },
    json() { const d = o.data(); if (!d) return null; const a = S.atlasCache[d.atlas]; return { atlas: a.name, labels: a.labels, values: d.values ? Array.from(d.values) : null, views: S.ggseg[d.atlas]?.views.map(v => v.id) }; },
  });
}
const fGgAtlas = ggFigure($('f-ggseg-atlas'), {
  id: 'ggseg-atlas', section: 'mri', title: 'Atlas map', subtitle: 'ggseg-style lateral / medial views of this subject',
  empty: 'Atlas maps appear after the anatomy is built.',
  ready: () => S.anatReady && !!S.ggseg[S.curAtlas],
  data: () => S.ggseg[S.curAtlas] && S.atlasCache[S.curAtlas] ? { atlas: S.curAtlas, views: S.ggseg[S.curAtlas].views, colors: S.atlasCache[S.curAtlas].colors, mode: 'atlas', hi: roiOf(S.curAtlas) } : null,
});

// ============================================================== COREG
const fCoreg = fig3d($('f-coreg3d'), {
  id: 'coreg3d', section: 'coreg', title: 'Head, sensors & digitization', subtitle: 'MRI frame', height: 560,
  empty: 'Build the anatomy, then coregister.',
  ready: () => !!S.trans && !!S.surf.head,
  hover(px, py, fig) { const hit = fig.scene.pick(px, py); return hit ? { html: `x ${hit.point[0].toFixed(1)}, y ${hit.point[1].toFixed(1)}, z ${hit.point[2].toFixed(1)} mm`, text: 'point', anchor: { space: '3d', p: hit.point } } : null; },
});
function coregTable(r, method) {
  S.coreg = { ...S.coreg, ...r, method };
  const c = S.coreg;
  $('coreg-table').innerHTML = table(['quantity', 'value'], [
    ['method', esc(c.method)], ['digitized points', c.n_points ?? '–'], ['inliers (< 10 mm)', c.n_inliers ?? '–'],
    ['median distance', c.median_mm != null ? c.median_mm.toFixed(2) + ' mm' : '–'], ['RMS (inliers)', c.rms_mm != null ? c.rms_mm.toFixed(2) + ' mm' : '–'],
    ['fiducial error', c.fiducial_error_mm ? c.fiducial_error_mm.map(x => x.toFixed(1)).join(' / ') + ' mm (LPA/NAS/RPA)' : '–'],
  ], { num: [1] });
}
export async function runCoreg() {
  if (!S.surf.head) throw new Error('run segmentation/anatomy first');
  const r = await job('coregistration', () => eng.json('coregister'));
  S.trans = r.trans;
  $('co-out').textContent = `${r.n_points} points · median ${r.median_mm.toFixed(2)} mm · RMS ${r.rms_mm.toFixed(2)} mm · ${fmtMs(r.ms)}`;
  coregTable(r, 'ICP on head shape'); record('set_trans', { trans: S.trans, method: 'ICP on head shape' });
  await showCoreg(); markDone('coreg');
}
$('co-run').onclick = async () => { const b = $('co-run'); busy(b, true); try { await runCoreg(); } finally { busy(b, false); } };
export async function runLandmarks() {
  if (!S.landmarks) throw new Error('no BIDS landmarks');
  const r = await job('landmark coregistration', () => eng.json('trans_from_landmarks', [JSON.stringify(S.landmarks)]));
  S.trans = r.trans;
  $('co-out').textContent = `fiducial errors ${r.fiducial_error_mm.map(x => x.toFixed(1)).join(' / ')} mm · ${S.surf.head ? `median head-shape distance ${(+r.median_mm).toFixed(2)} mm` : 'head-shape check available once the anatomy is built'}`;
  coregTable({ ...r, n_points: S.info?.n_dig }, 'BIDS anatomical landmarks'); record('set_trans', { trans: S.trans, method: 'BIDS anatomical landmarks' });
  if (S.surf.head) await showCoreg();
  markDone('coreg');
}
$('co-lm').onclick = async () => { const b = $('co-lm'); busy(b, true); try { await runLandmarks(); } finally { busy(b, false); } };
export async function applyTrans(m, method = 'manual') {
  S.trans = m;
  const r = JSON.parse(await eng.call('set_trans', [JSON.stringify(m)]));
  coregTable({ median_mm: r.median_mm }, method);
  record('set_trans', { trans: m, method });
  if (S.surf.head) await showCoreg();
  markDone('coreg');
  return r;
}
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
  const nt = M.map((r, i) => [0, 1, 2, 3].map(j => r.reduce((acc, _, k) => acc + M[i][k] * T[k][j], 0)));
  const r = await applyTrans(nt, 'manual adjustment');
  $('co-out').textContent = `manual adjustment · median distance ${r.median_mm.toFixed(2)} mm`;
});
export async function showCoreg() {
  const THREE = await import('three');
  const sd = JSON.parse(await eng.call('sensors_and_dig'));
  const grp = new THREE.Group();
  grp.add(meshFrom(S.surf.head.pos, S.surf.head.nrm, S.surf.head.idx, { color: 0xe8c4a8, opacity: 0.42 }));
  ['lh', 'rh'].forEach(h => grp.add(meshFrom(S.surf[h].pos, S.surf[h].nrm, S.surf[h].idx, { colors: atlasColors(S.surf[h].conv, new Uint32Array(S.surf[h].conv.length), [[200, 200, 200]], 0) })));
  grp.add(meshFrom(S.surf.skull.pos, S.surf.skull.nrm, S.surf.skull.idx, { color: 0x88ccff, opacity: 0.12 }));
  const kc = { 1: [0.98, 0.27, 0.09], 2: [0.2, 1, 0.4], 3: [0.95, 0.85, 0.2], 4: [0.31, 0.48, 1] };
  grp.add(points(sd.dig.map(d => Object.assign([...d.r], { color: kc[d.kind] || [1, 1, 1] })), 0xffffff, 2.2));
  grp.add(points(sd.sensors.filter(s => s.kind === 'mag' || s.kind === 'grad').map(s => Object.assign([...s.r], { color: [0.0, 0.13, 0.65] })), 0xffffff, 3.2));
  fCoreg.scene.set('all', grp); fCoreg.scene.view('lat-l', 520); fCoreg.redraw();
}

// ============================================================= SOURCE
const fSrc = fig3d($('f-src3d'), {
  id: 'src3d', section: 'source', title: 'Cortical source estimate', subtitle: '', height: 560,
  empty: 'Compute a source estimate from the controls panel.',
  ready: () => !!S.stc,
  hover(px, py, fig) {
    const s = S.stc; if (!s || !S.srcMeshes) return null;
    const hit = fig.scene.pick(px, py, S.srcMeshes); if (!hit) return null;
    const k = S.srcMeshes.indexOf(hit.object), h = k ? 'rh' : 'lh';
    const src = S.surf[h].map[hit.vertex], t = curT(), v = s.data[src * s.nt + t];
    const a = S.atlasCache[srcAtlas()], p = a ? a.vp[k][hit.vertex] : -1;
    return { html: `${p >= 0 ? `<span class="sw" style="background:${css(a.colors[p])}"></span><b>${esc(a.labels[p])}</b><br>` : ''}source ${src} · ${P.fmt(v)}<br>${(s.time(t) * 1000).toFixed(0)} ms`,
      text: `${p >= 0 ? a.labels[p] + '\n' : ''}${P.fmt(v)} @ ${(s.time(t) * 1000).toFixed(0)} ms`, anchor: { space: '3d', p: hit.point }, onHover: () => p >= 0 && bus.set('roi', { atlas: srcAtlas(), p }, 'src3d') };
  },
});
const srcAtlas = () => +$('src-atlas').value || 0;
const curT = () => { const s = S.stc; if (!s) return 0; const t = bus.get('time') ?? s.tmin; return Math.max(0, Math.min(s.nt - 1, Math.round((t - s.tmin) / s.tstep))); };

export async function runInverse(req) {
  if (!S.surf.lh) throw new Error('build the anatomy first (step 4)');
  if (!S.trans) { toast('Running automatic coregistration first'); await runCoreg(); }
  const r = await job('inverse ' + req.method, () => eng.json('inverse', [JSON.stringify(req)]));
  const data = await eng.call('stc');
  let vmax = 0; for (const v of data) vmax = Math.max(vmax, Math.abs(v));
  S.stc = { ...r, data, vmax, req, time: (k) => r.tmin + k * r.tstep };
  S.srcParcels = {};
  record('inverse', req);
  $('src-out').textContent = `${r.n_src} sources · inverse ${fmtMs(r.make_inverse_ms)} · apply ${fmtMs(r.apply_ms)} · total ${fmtMs(r.ms)}`;
  fSrc.host.querySelector('.fig-title small').textContent = `${req.method} · ${S.conds[req.condition]?.name || ''} · peak ${r.peak.label ?? ''} at ${(r.peak.t * 1000).toFixed(0)} ms`;
  if (!S.srcMeshes) {
    const THREE = await import('three');
    const grp = new THREE.Group();
    S.srcMeshes = ['lh', 'rh'].map(h => { const c = new Float32Array(S.surf[h].conv.length * 3); const m = meshFrom(S.surf[h].pos, S.surf[h].nrm, S.surf[h].idx, { colors: c }); grp.add(m); return m; });
    fSrc.scene.set('cortex', grp); fSrc.scene.view(r.peak.pos[0] < 0 ? 'lat-l' : 'lat-r');
  }
  bus.set('time', r.peak.t, 'inverse');
  await loadParcels(srcAtlas());
  $('pl-source').classList.add('on');
  paintSource(); fSrcTc.redraw(); fSrc.redraw(); fGgSrc.redraw(); renderRoiTable();
  markDone('source');
}
$('src-run').onclick = async () => {
  const b = $('src-run'); busy(b, true);
  try { await runInverse({ method: $('src-method').value, snr: +$('src-snr').value, pick_ori: $('src-ori').value, condition: +$('src-cond').value || 0 }); }
  finally { busy(b, false); }
};
async function loadParcels(i) {
  if (!S.stc) return;
  await atlasInfo(i); await ggsegFor(i);
  if (!S.srcParcels[i]) {
    const tc = await eng.call('stc_parcels', [i]);
    const n = S.atlasCache[i].labels.length, nt = S.stc.nt;
    const peak = new Float32Array(n), lat = new Float32Array(n);
    for (let l = 0; l < n; l++) { let m = 0, k = 0; for (let t = 0; t < nt; t++) { const v = Math.abs(tc[l * nt + t]); if (v > m) { m = v; k = t; } } peak[l] = m; lat[l] = S.stc.time(k); }
    let vmax = 0; for (const v of tc) vmax = Math.max(vmax, Math.abs(v));
    S.srcParcels[i] = { tc, n, nt, peak, lat, vmax };
  }
}
$('src-atlas').addEventListener('change', async () => { await loadParcels(srcAtlas()); fSrcTc.redraw(); fGgSrc.redraw(); renderRoiTable(); });
function paintSource() {
  const s = S.stc; if (!s || !S.srcMeshes) return;
  const t = curT(), thr = +$('src-thr').value, a = S.atlasCache[srcAtlas()], hi = roiOf(srcAtlas());
  ['lh', 'rh'].forEach((h, k) => {
    const attr = S.srcMeshes[k].geometry.getAttribute('color');
    sourceColors(attr.array, S.surf[h].conv, S.surf[h].map, s.data, s.nt, t, s.vmax, thr, s.signed, a ? a.vp[k] : null, hi);
    attr.needsUpdate = true;
  });
  fSrc.scene.dirty = true;
}
$('src-thr').addEventListener('input', () => { paintSource(); fGgSrc.redraw(); renderRoiTable(); });
$('src-view').addEventListener('change', () => fSrc.scene.view($('src-view').value));

const fSrcTc = new Figure($('f-srctc'), {
  id: 'src-tc', section: 'source', title: 'Region time courses', subtitle: 'strongest regions + linked region', zoom: 'xy', height: 560,
  empty: '',
  ready: () => !!S.stc && !!S.srcParcels?.[srcAtlas()],
  render(ctx, w, h, f, pal) {
    const P0 = S.srcParcels[srcAtlas()], a = S.atlasCache[srcAtlas()], nt = P0.nt;
    const order = [...Array(P0.n).keys()].sort((x, y) => P0.peak[y] - P0.peak[x]).slice(0, 6);
    const roi = roiOf(srcAtlas());
    if (roi >= 0 && !order.includes(roi)) order.push(roi);
    f._order = order;
    const ts = [...Array(nt).keys()].map(t => S.stc.time(t));
    return P.lines(ctx, w, h, pal, { xs: ts, ys: order.map(l => Array.from(P0.tc.subarray(l * nt, (l + 1) * nt))), colors: order.map(l => css(a.colors[l])), legend: order.map(l => a.labels[l]),
      lw: 1.7, view: f.view, xlabel: 'time (s)', ylabel: S.stc.req.method, zero: true, hi: roi >= 0 ? order.indexOf(roi) : null });
  },
  hover(px, py, f) {
    const L = f.L, P0 = S.srcParcels[srcAtlas()], a = S.atlasCache[srcAtlas()]; if (!L || px < L.x) return null;
    const t = L.iX(px), k = Math.max(0, Math.min(P0.nt - 1, Math.round((t - S.stc.tmin) / S.stc.tstep))), yv = L.iY(py);
    let best = -1, bd = Infinity; f._order.forEach(l => { const d = Math.abs(P0.tc[l * P0.nt + k] - yv); if (d < bd) { bd = d; best = l; } });
    const v = P0.tc[best * P0.nt + k];
    return { html: `<span class="sw" style="background:${css(a.colors[best])}"></span><b>${esc(a.labels[best])}</b><br>${(t * 1000).toFixed(0)} ms · ${P.fmt(v)}`, text: `${a.labels[best]}\n${P.fmt(v)} @ ${(t * 1000).toFixed(0)} ms`,
      anchor: { space: 'data', x: S.stc.time(k), y: v }, onHover: () => { bus.set('roi', { atlas: srcAtlas(), p: best }, 'srctc'); bus.set('hoverTime', t, 'srctc'); } };
  },
  leave() { bus.set('hoverTime', null); },
  click(px, py, hit, f) { if (f.L) bus.set('time', f.L.iX(px), 'srctc'); },
  csv() { const P0 = S.srcParcels[srcAtlas()], a = S.atlasCache[srcAtlas()]; return csvRows(['time_s', ...a.labels], [...Array(P0.nt).keys()].map(t => [S.stc.time(t).toFixed(5), ...a.labels.map((_, l) => P0.tc[l * P0.nt + t].toPrecision(5))])); },
  json() { const s = S.stc; return { method: s.req.method, condition: S.conds[s.req.condition]?.name, peak: s.peak, n_src: s.n_src, tmin: s.tmin, tstep: s.tstep, atlas: S.atlasCache[srcAtlas()].name }; },
});
function parcelValuesAt() {
  const P0 = S.srcParcels?.[srcAtlas()]; if (!P0) return null;
  const k = curT(), v = new Float32Array(P0.n);
  for (let l = 0; l < P0.n; l++) v[l] = P0.tc[l * P0.nt + k];
  return v;
}
const fGgSrc = ggFigure($('f-ggseg-src'), {
  id: 'ggseg-src', section: 'source', title: 'Regional activity map', subtitle: 'ggseg-style · follows the time cursor',
  empty: '',
  ready: () => !!S.stc && !!S.srcParcels?.[srcAtlas()] && !!S.ggseg[srcAtlas()],
  data: () => {
    const i = srcAtlas(), P0 = S.srcParcels?.[i]; if (!P0 || !S.ggseg[i]) return null;
    return { atlas: i, views: S.ggseg[i].views, colors: S.atlasCache[i].colors, mode: 'value', values: parcelValuesAt(), signed: S.stc.signed, vmax: P0.vmax, thr: +$('src-thr').value, hi: roiOf(i), unit: S.stc.req.method, valueLabel: `${S.stc.req.method} @ ${(S.stc.time(curT()) * 1000).toFixed(0)} ms` };
  },
  click(hit) { if (hit?.anchor) { /* roi already linked on hover */ } },
});
function renderRoiTable() {
  const i = srcAtlas(), P0 = S.srcParcels?.[i], a = S.atlasCache[i]; if (!P0 || !a) return;
  const v = parcelValuesAt(), thr = +$('src-thr').value;
  const rows = [...Array(P0.n).keys()].filter(l => Math.abs(v[l]) >= thr * P0.vmax).sort((x, y) => Math.abs(v[y]) - Math.abs(v[x]));
  S.activeRois = rows.map(l => ({ p: l, label: a.labels[l], hemi: hemiOf(a, l), value: v[l], peak: P0.peak[l], latency: P0.lat[l] }));
  $('roi-note').textContent = `${rows.length} of ${P0.n} above ${(thr * 100).toFixed(0)}% · ${(S.stc.time(curT()) * 1000).toFixed(0)} ms`;
  $('roi-table').innerHTML = rows.length ? table(['#', 'region', 'hemi', 'value', 'peak', 'latency', ''], rows.map((l, k) => [k + 1, `<span class="swatch" style="background:${css(a.colors[l])}"></span>${esc(a.labels[l])}`, hemiOf(a, l),
    P.fmt(v[l]), P.fmt(P0.peak[l]), `${(P0.lat[l] * 1000).toFixed(0)} ms`, `<div class="bar" style="width:${(60 * Math.abs(v[l]) / P0.vmax).toFixed(0)}px"></div>`]), { num: [0, 3, 4, 5], rowAttr: (k) => `data-p="${rows[k]}"` })
    : '<p class="hint">No region above threshold at this time. Lower the threshold or move the time cursor.</p>';
  bindRoiRows($('roi-table'), i, (p) => bus.set('time', P0.lat[p], 'roitable'));
  highlightRows($('roi-table'), i);
}
const plSrc = new Player($('pl-source'), {
  get: () => bus.get('time'),
  set: (v) => bus.set('time', v, 'player'),
  range: () => S.stc ? [S.stc.tmin, S.stc.time(S.stc.nt - 1)] : null,
  rate: 1, speed: 0.1, speeds: [0.02, 0.05, 0.1, 0.25, 0.5, 1],
  label: (v) => `${(v * 1000).toFixed(0)} ms`,
});
let srcRaf = 0;
bus.on('time', (t) => {
  fSrcTc.markers.t = t == null ? null : { x: t }; fSrcTc.drawOverlay(); plSrc.sync();
  if (!srcRaf) srcRaf = requestAnimationFrame(() => { srcRaf = 0; paintSource(); fGgSrc.redraw(); renderRoiTable(); });
});
bus.on('hoverTime', (t) => { fSrcTc.markers.hover = t == null ? null : { x: t }; fSrcTc.drawOverlay(); });

// ======================================================= CONNECTIVITY
const cnMatrix = () => {
  const c = S.conn; if (!c) return null;
  if (c.win != null && c.sliding?.matrices?.[c.win]) return c.sliding.matrices[c.win];
  return c.matrix;
};
const fMat = new Figure($('f-matrix'), {
  id: 'conn-matrix', section: 'conn', title: 'Connectivity matrix', subtitle: '', zoom: 'xy',
  empty: 'Compute connectivity from the controls panel.',
  ready: () => !!S.conn,
  render(ctx, w, h, f, pal) {
    const c = S.conn, e = bus.get('edge');
    const vy = f.view.y ? [Math.min(...f.view.y), Math.max(...f.view.y)] : null;
    const L = P.matrix(ctx, w, h, pal, { M: cnMatrix(), n: c.n, colors: c.colors, labels: c.labels, directed: c.directed, view: { x: f.view.x, y: vy }, hi: e, roi: roiOf(c.req.atlas) });
    // expose a data mapping (columns on x, rows on y) for zoom
    L.xr = [L.c0, L.c1]; L.yr = [L.r1, L.r0];
    L.X = v => L.x + L.w * (v - L.xr[0]) / (L.xr[1] - L.xr[0]); L.Y = v => L.y + L.h - L.h * (v - L.yr[0]) / (L.yr[1] - L.yr[0]);
    L.iX = px => L.xr[0] + (px - L.x) / L.w * (L.xr[1] - L.xr[0]); L.iY = py => L.yr[0] + (L.y + L.h - py) / L.h * (L.yr[1] - L.yr[0]);
    L.full = { x: [0, c.n], y: [c.n, 0] };
    return L;
  },
  zoomBoth: true,
  hover(px, py, f) {
    const L = f.L, c = S.conn; if (!L || px < L.x || py < L.y || px > L.x + L.w || py > L.y + L.h) return null;
    const j = Math.floor(L.iX(px)), i = Math.floor(L.iY(py)); if (i < 0 || j < 0 || i >= c.n || j >= c.n) return null;
    const v = cnMatrix()[i * c.n + j];
    return { html: `<b>${esc(c.labels[i])}</b> ${c.directed ? '←' : '↔'} <b>${esc(c.labels[j])}</b><br>${c.req.method}: ${P.fmt(v)}`, text: `${c.labels[i]} ${c.directed ? '←' : '↔'} ${c.labels[j]}\n${P.fmt(v)}`,
      anchor: { space: 'data', x: j + 0.5, y: i + 0.5 }, onHover: () => bus.set('edge', { i, j }, 'matrix') };
  },
  click(px, py, hit, f) { const L = f.L; if (!L) return; const i = Math.floor(L.iY(py)); if (i >= 0 && i < S.conn.n) bus.set('roi', { atlas: S.conn.req.atlas, p: i }, 'matrix'); },
  leave() { bus.set('edge', null); },
  csv() { const c = S.conn, M = cnMatrix(); return csvRows(['', ...c.labels], c.labels.map((l, i) => [l, ...Array.from(M.slice(i * c.n, (i + 1) * c.n), v => (+v).toPrecision(6))])); },
  json() { const c = S.conn; return { method: c.req, labels: c.labels, directed: c.directed, matrix: Array.from(cnMatrix()), window: c.win ?? null }; },
});
const fChord = new Figure($('f-chord'), {
  id: 'conn-chord', section: 'conn', title: 'Chord diagram', subtitle: 'strongest edges', zoom: 'px',
  empty: '',
  ready: () => !!S.conn && !!S.atlasCache[S.conn.req.atlas],
  render(ctx, w, h, f, pal) {
    const c = S.conn, a = S.atlasCache[c.req.atlas];
    return P.chord(ctx, w, h, pal, { M: cnMatrix(), n: c.n, labels: c.labels, colors: c.colors, hemi: a.hemi, directed: c.directed, hi: bus.get('edge'), roi: roiOf(c.req.atlas) });
  },
  hover(px, py, f) {
    const L = f.L, c = S.conn; if (!L) return null;
    let best = -1, bd = 9; L.nodes.forEach((p, i) => { const d = Math.hypot(p[0] - px, p[1] - py); if (d < bd) { bd = d; best = i; } });
    if (best >= 0) return { html: `<span class="sw" style="background:${css(c.colors[best])}"></span><b>${esc(c.labels[best])}</b><br>strength ${P.fmt(c.graph.strength[best])}`, text: c.labels[best], anchor: { space: 'px', x: L.nodes[best][0], y: L.nodes[best][1] }, onHover: () => bus.set('roi', { atlas: c.req.atlas, p: best }, 'chord') };
    // nearest edge (sampled quadratic curve)
    let be = null, bde = 5;
    for (const e of L.edges) for (let s = 0; s <= 16; s++) { const u = s / 16, x = (1 - u) * (1 - u) * e.x1 + 2 * u * (1 - u) * L.cx + u * u * e.x2, y = (1 - u) * (1 - u) * e.y1 + 2 * u * (1 - u) * L.cy + u * u * e.y2; const d = Math.hypot(x - px, y - py); if (d < bde) { bde = d; be = e; } }
    if (be) return { html: `<b>${esc(c.labels[be.i])}</b> ${c.directed ? '←' : '↔'} <b>${esc(c.labels[be.j])}</b><br>${P.fmt(be.v)}`, text: `${c.labels[be.i]} ↔ ${c.labels[be.j]}\n${P.fmt(be.v)}`, anchor: { space: 'px', x: px, y: py }, onHover: () => bus.set('edge', { i: be.i, j: be.j }, 'chord') };
    return null;
  },
  leave() { bus.set('edge', null); },
  csv() { const L = fChord.L, c = S.conn; return L ? csvRows(['source', 'target', 'value'], L.edges.map(e => [c.labels[e.i], c.labels[e.j], e.v])) : null; },
});
const fCn3d = fig3d($('f-cn3d'), {
  id: 'conn-3d', section: 'conn', title: '3D connectome', subtitle: 'node size = strength',
  empty: '',
  ready: () => !!S.conn,
  hover(px, py, fig) {
    const c = S.conn; if (!c || !S.cnNodes) return null;
    const hit = fig.scene.pick(px, py, [S.cnNodes]); if (!hit || hit.instanceId == null) return null;
    const i = hit.instanceId;
    return { html: `<span class="sw" style="background:${css(c.colors[i])}"></span><b>${esc(c.labels[i])}</b><br>strength ${P.fmt(c.graph.strength[i])}`, text: c.labels[i], anchor: { space: '3d', p: hit.point }, onHover: () => bus.set('roi', { atlas: c.req.atlas, p: i }, 'cn3d') };
  },
});
async function drawConnectome() {
  const c = S.conn; if (!c) return;
  const THREE = await import('three');
  const a = await atlasInfo(c.req.atlas);
  const grp = new THREE.Group();
  ['lh', 'rh'].forEach(h => grp.add(meshFrom(S.surf[h].pos, S.surf[h].nrm, S.surf[h].idx, { color: palette().mode === 'dark' ? 0x9fb4d8 : 0x7d8fb8, opacity: 0.10 })));
  const net = connectome(a.centroids, cnMatrix(), c.n, c.colors, c.graph.strength, Math.max(30, Math.round(c.n * 1.2)), c.directed, roiOf(c.req.atlas));
  S.cnNodes = net.children.find(x => x.userData.nodes);
  grp.add(net);
  fCn3d.scene.set('net', grp);
}
const metricSel = document.createElement('select');
metricSel.innerHTML = '<option value="strength">strength</option><option value="betweenness">betweenness</option><option value="clustering">clustering</option><option value="communities">modules</option>';
const fGgConn = ggFigure($('f-ggseg-conn'), {
  id: 'ggseg-conn', section: 'conn', title: 'Network map', subtitle: 'ggseg-style · node metric',
  empty: '',
  ready: () => !!S.conn && !!S.ggseg[S.conn.req.atlas],
  data: () => {
    const c = S.conn; if (!c || !S.ggseg[c.req.atlas]) return null;
    const m = metricSel.value, vals = c.graph[m];
    if (m === 'communities') {
      const pal = palette().series.map(hx => [parseInt(hx.slice(1, 3), 16), parseInt(hx.slice(3, 5), 16), parseInt(hx.slice(5, 7), 16)]);
      return { atlas: c.req.atlas, views: S.ggseg[c.req.atlas].views, colors: vals.map(k => pal[k % pal.length]), mode: 'atlas', hi: roiOf(c.req.atlas), values: Float32Array.from(vals), valueLabel: 'module' };
    }
    return { atlas: c.req.atlas, views: S.ggseg[c.req.atlas].views, colors: c.colors, mode: 'value', values: Float32Array.from(vals), signed: false, hi: roiOf(c.req.atlas), valueLabel: m };
  },
});
metricSel.addEventListener('change', () => fGgConn.redraw());
fGgConn.extra.appendChild(metricSel);

const fDyn = new Figure($('f-dyn'), {
  id: 'conn-dynamics', section: 'conn', title: 'Connectivity dynamics', subtitle: 'mean coupling per sliding window · click or play', zoom: 'x',
  empty: 'Enable sliding windows with continuous data to see dynamics.',
  ready: () => !!S.conn?.sliding?.times,
  render(ctx, w, h, f, pal) {
    const s = S.conn.sliding;
    return P.lines(ctx, w, h, pal, { xs: s.times, ys: [s.mean], colors: [pal.acc2], lw: 2, view: f.view, xlabel: 'time (s)', ylabel: `mean ${S.conn.req.method}`,
      fill: { y: s.mean, color: 'rgba(0,33,165,0.25)', base: Math.min(...s.mean) } });
  },
  hover(px, py, f) { const L = f.L, s = S.conn.sliding; if (!L) return null; const t = L.iX(px); let k = 0, bd = Infinity; s.times.forEach((x, i) => { if (Math.abs(x - t) < bd) { bd = Math.abs(x - t); k = i; } }); return { html: `<b>window ${k + 1}</b> · ${s.times[k].toFixed(1)} s<br>mean ${P.fmt(s.mean[k])}`, text: `${s.times[k].toFixed(0)} s: ${P.fmt(s.mean[k])}`, anchor: { space: 'data', x: s.times[k], y: s.mean[k] } }; },
  click(px, py, hit, f) { const s = S.conn.sliding; const t = f.L.iX(px); let k = 0, bd = Infinity; s.times.forEach((x, i) => { if (Math.abs(x - t) < bd) { bd = Math.abs(x - t); k = i; } }); setWindow(k); },
  csv() { const s = S.conn.sliding; return csvRows(['time_s', 'mean'], s.times.map((t, k) => [t, s.mean[k]])); },
});
function setWindow(k) {
  const c = S.conn; if (!c?.sliding?.times) return;
  c.win = k; fDyn.markers.w = { x: c.sliding.times[k] }; fDyn.drawOverlay();
  fMat.redraw(); fChord.redraw(); drawConnectome();
  bus.set('rawTime', c.sliding.times[k], 'dyn');
  plConn.sync();
}
const plConn = new Player($('pl-conn'), {
  get: () => S.conn?.win ?? 0,
  set: (v) => { const k = Math.max(0, Math.min(S.conn.sliding.times.length - 1, Math.floor(v))); if (k !== S.conn.win) setWindow(k); else S.conn._v = v; },
  range: () => S.conn?.sliding?.times ? [0, S.conn.sliding.times.length - 1 + 0.999] : null,
  rate: 2, speed: 1, speeds: [0.25, 0.5, 1, 2, 4],
  label: (v) => S.conn?.sliding?.times ? `window ${Math.floor(v) + 1}/${S.conn.sliding.times.length}` : '–',
  quantize: (v) => v,
});
// keep fractional playback progress for window stepping
plConn.o.get = () => S.conn?._v ?? S.conn?.win ?? 0;
const origSet = plConn.o.set; plConn.o.set = (v) => { S.conn._v = v; origSet(v); };

const fStrength = new Figure($('f-strength'), {
  id: 'conn-strength', section: 'conn', title: 'Hub strength', subtitle: 'top 15 nodes', zoom: null,
  empty: '',
  ready: () => !!S.conn,
  render(ctx, w, h, f, pal) {
    const c = S.conn, g = c.graph, order = [...Array(c.n).keys()].sort((x, y) => g.strength[y] - g.strength[x]).slice(0, 15);
    f._order = order;
    const roi = roiOf(c.req.atlas);
    return P.bars(ctx, w, h, pal, { labels: order.map(i => c.labels[i]), values: order.map(i => g.strength[i]), colors: order.map(i => css(c.colors[i])), xlabel: 'node strength', hi: order.indexOf(roi) });
  },
  hover(px, py, f) { const L = f.L, c = S.conn; if (!L) return null; const k = Math.floor((py - L.y) / L.bh); if (k < 0 || k >= f._order.length) return null; const i = f._order[k]; return { html: `<b>${esc(c.labels[i])}</b><br>strength ${P.fmt(c.graph.strength[i])}`, text: c.labels[i], anchor: { space: 'px', x: Math.min(px, L.X(c.graph.strength[i])), y: L.y + (k + 0.5) * L.bh }, onHover: () => bus.set('roi', { atlas: c.req.atlas, p: i }, 'strength') }; },
  csv() { const c = S.conn; return csvRows(['region', 'strength', 'betweenness', 'clustering', 'module'], c.labels.map((l, i) => [l, c.graph.strength[i], c.graph.betweenness[i], c.graph.clustering[i], c.graph.communities[i]])); },
});

export async function runConnectivity(req) {
  if (!S.surf.lh) throw new Error('build the anatomy first (step 4)');
  if (!S.trans) { toast('Running automatic coregistration first'); await runCoreg(); }
  const r = await job(`connectivity ${req.method}`, () => eng.json('connectivity', [JSON.stringify(req)]));
  S.conn = { ...r, req, win: null };
  record('connectivity', req);
  await atlasInfo(req.atlas); await ggsegFor(req.atlas);
  $('cn-out').textContent = `${r.n} regions · ${r.n_segments} ${r.source === 'raw' ? 'segments' : 'epochs'} · label time courses ${fmtMs(r.ms.label_ts)} · ${req.method} ${fmtMs(r.ms.connectivity)} · graph ${fmtMs(r.ms.graph)}`;
  fMat.host.querySelector('.fig-title small').textContent = `${req.method} · ${req.fmin}–${req.fmax} Hz · ${S.atlasCache[req.atlas].name}`;
  await drawConnectome(); fCn3d.scene.view('top', 400);
  const g = r.graph, order = [...Array(r.n).keys()].sort((x, y) => g.strength[y] - g.strength[x]).slice(0, 15);
  const nComm = Math.max(...g.communities) + 1;
  $('cn-graph').innerHTML = `<p>${kv('global efficiency', g.global_efficiency.toFixed(3))}${kv('char. path length', g.char_path_length.toFixed(3))}${kv('modularity Q', g.modularity.toFixed(3))}${kv('modules', nComm)}${kv('density', g.density)}</p>` +
    table(['hub region', 'strength', 'betweenness', 'clustering', 'module'], order.map(i => [`<span class="swatch" style="background:${css(r.colors[i])}"></span>${esc(r.labels[i])}`, g.strength[i].toFixed(2), g.betweenness[i].toFixed(3), g.clustering[i].toFixed(3), g.communities[i]]), { num: [1, 2, 3, 4], rowAttr: (k) => `data-p="${order[k]}"` });
  bindRoiRows($('cn-graph'), req.atlas);
  $('pl-conn').classList.toggle('on', !!r.sliding?.times);
  [fMat, fChord, fCn3d, fGgConn, fDyn, fStrength].forEach(f => { f.view = { x: null, y: null }; f.redraw(); });
  markDone('conn');
}
$('cn-run').onclick = async () => {
  const b = $('cn-run'); busy(b, true);
  try {
    const [fmin, fmax] = $('cn-band').value.split(',').map(Number);
    await runConnectivity({ atlas: +$('cn-atlas').value, method: $('cn-method').value, fmin, fmax, source: $('cn-src').value, density: +$('cn-dens').value,
      tmin: 0, tmax: Math.min(S.info.duration, 300), sliding_win: $('cn-slide').checked ? 20 : null, sliding_step: 5 });
  } finally { busy(b, false); }
};

// ---------------------------------------------------- linked highlighting
let roiRaf = 0;
bus.on('roi', (r, src) => {
  bus._src = src;
  if (roiRaf) return;
  roiRaf = requestAnimationFrame(() => {
    roiRaf = 0;
    paintAnatHighlight(); fGgAtlas.redraw(); highlightRows($('atlas-table'), S.curAtlas);
    if (S.stc) { paintSource(); fSrcTc.redraw(); fGgSrc.redraw(); highlightRows($('roi-table'), srcAtlas()); }
    if (S.conn) { fMat.redraw(); fChord.redraw(); fGgConn.redraw(); fStrength.redraw(); highlightRows($('cn-graph'), S.conn.req.atlas); drawConnectome(); }
  });
});
bus.on('edge', () => { if (S.conn) { fMat.redraw(); fChord.redraw(); } });

export const figs = { fSlices, fAnat, fGgAtlas, fCoreg, fSrc, fSrcTc, fGgSrc, fMat, fChord, fCn3d, fGgConn, fDyn, fStrength };
export { showAtlas, slices, srcAtlas, curT, parcelValuesAt };
