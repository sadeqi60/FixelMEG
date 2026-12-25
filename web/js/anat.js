// MRI / brainchop, coregistration, source imaging and connectivity steps.
import { $, S, eng, toast, fmtMs, kv, esc, job, busy, markDone, record, resetRecipeFrom, table, csvRows } from './core.js';
import * as P from './plots.js';
import { bus, Figure, Player } from './fig.js';
import { palette, css, cmaps } from './theme.js';
import { Scene3D, meshFrom, convexity, atlasColors, sourceColors, parcelColors, points, connectome, glyphs, label3d, sceneMesh } from './brain3d.js';
import { hooks, download } from './fig.js';
import { MriViewer, vox2tkr } from './viewer.js';
import { SvgCtx } from './svgctx.js';
import { drawFlat, flatHit, flatScale } from './flatmap.js';
import { MultiSelect } from './multisel.js';
import { pair } from './duo.js';

let UI = {};
export function init(ui) { UI = ui; }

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
export async function flatFor(i) {
  if (!S.flat[i]) S.flat[i] = JSON.parse(await eng.call('flat_map', [i]));
  return S.flat[i];
}
export function roiName(roi) {
  const a = S.atlasCache[roi?.atlas]; if (!a) return null;
  return a.labels[roi.p] ?? null;
}
const hemiOf = (a, p) => (a.hemi[p] ? 'R' : 'L');
const roiOf = (atlas) => { const r = bus.get('roi'); return r && r.atlas === atlas ? r.p : -1; };

/**
 * A Figure wrapping a three.js scene with picking + projected annotations.
 * spec.quad: the figure shows a brain and offers the 2x2 layout (left/right ×
 * lateral/medial), which is the default on screen and always used in the report.
 */
export const fig3dList = [];
export function fig3d(el, spec) {
  let scene = null;
  const f = new Figure(el, {
    ...spec, zoom: null, meshes: true,
    custom(body, fig) { const d = document.createElement('div'); d.className = 'view3d'; body.prepend(d); scene = new Scene3D(d); fig.scene = scene; scene.onRender(() => fig.annos.length && fig.drawOverlay()); if (spec.quad) scene.setQuad(spec.quadDefault ?? true); },
    render() { return null; },
    project3d: (p, a) => scene.project(p, a?.vp),
    saveState: () => ({ quad: scene.quad }),
    restoreState: (st) => { if (spec.quad && st.quad != null) setQuad(st.quad); },
    // exports re-render the scene at the requested pixel size (no upscaling of the screen image)
    toSVG(pal, w, h, fig) {
      const c = scene.renderAt(w * 3, h * 3, pal.dim || '#555'), ctx = new SvgCtx(w, h);
      if (pal.bg) { ctx.fillStyle = pal.paper; ctx.fillRect(0, 0, w, h); }
      ctx.drawImage(c, 0, 0, w, h); fig.drawAnnosCtx(ctx, null, pal); return ctx.toString();
    },
    toPNG(scale, pal, fig) {
      const [w, h] = fig.size(), c = document.createElement('canvas'); c.width = Math.round(w * scale); c.height = Math.round(h * scale);
      const ctx = c.getContext('2d');
      if (!pal.transparent) { ctx.fillStyle = pal.paper3d || (pal.paper); ctx.fillRect(0, 0, c.width, c.height); }
      ctx.drawImage(scene.renderAt(c.width, c.height, pal.dim || '#555'), 0, 0, c.width, c.height); ctx.setTransform(scale, 0, 0, scale, 0, 0); fig.drawAnnosCtx(ctx, null, pal); return c.toDataURL('image/png');
    },
  });
  f.spec.quad = !!spec.quad;
  fig3dList.push(f);
  const setQuad = (on) => { scene.setQuad(on); f.host.querySelector('.quad-tog')?.classList.toggle('on', scene.quad); f.redraw(); };
  f.setQuad = setQuad;
  if (spec.quad) {
    const b = document.createElement('button'); b.className = 'tool quad-tog' + (scene.quad ? ' on' : '');
    b.title = '2×2 views: left and right hemisphere, lateral and medial (click for the free 3D view)';
    b.innerHTML = '<svg class="ic" viewBox="0 0 24 24"><rect x="3.5" y="3.5" width="7" height="7" rx="1.5"/><rect x="13.5" y="3.5" width="7" height="7" rx="1.5"/><rect x="3.5" y="13.5" width="7" height="7" rx="1.5"/><rect x="13.5" y="13.5" width="7" height="7" rx="1.5"/></svg>';
    b.onclick = (e) => { e.stopPropagation(); setQuad(!scene.quad); };
    f.extra.prepend(b);
  }
  // throttle ray-casting while hovering
  const hov = spec.hover;
  if (hov) {
    let last = 0, pend = null;
    f.spec.hover = (px, py, fig) => {
      const now = performance.now();
      if (now - last < 70) { clearTimeout(pend); pend = setTimeout(() => fig.hover([px, py]), 80); return fig._lastHit || null; }
      last = now; fig._lastHit = withVp(hov(px, py, fig), fig); return fig._lastHit;
    };
    // clicks always ray-cast afresh (the throttled hover may hold a stale hit)
    const clk = spec.click;
    if (clk) f.spec.click = (px, py, hit, fig, e) => clk(px, py, withVp(hov(px, py, fig), fig), fig, e);
  }
  return f;
}
// 3D mesh export of any brain view (visible meshes, world coordinates in mm, vertex colors) through neuroformats-rs
hooks.mesh = async (fig, fmt) => {
  if (!fig.scene) return;
  const m = sceneMesh(fig.scene);
  if (!m.idx.length) return toast('Nothing to export in this view yet', true);
  const txt = await job(`mesh export (${fmt})`, () => eng.call('export_mesh', [fmt, m.pos, m.idx, fmt === 'obj' ? null : m.col]));
  download(`fixelfellow-${fig.id}.${fmt}`, txt, fmt === 'gltf' ? 'model/gltf+json' : 'text/plain');
  toast(`${(m.pos.length / 3).toLocaleString()} vertices exported as ${fmt.toUpperCase()} (neuroformats-rs)`, 'ok');
};
/** In the 2x2 layout, tie a 3D anchor to the quadrant it was picked in. */
function withVp(hit, fig) {
  if (hit?.anchor?.space === '3d' && fig.scene.quad && fig.scene._lastVp != null) hit.anchor = { ...hit.anchor, vp: fig.scene._lastVp };
  return hit;
}

// ================================================================ MRI
// Brainchop-style viewer: 3 slice views + 3D head, interactive colors / slices.
let viewer = null;
/** Move the MRI viewer crosshair to a conformed voxel (i, j, k). */
export function gotoVoxel(v) { if (viewer) viewer.pick(v); }
const fSlices = new Figure($('f-slices'), {
  id: 'slices', section: 'mri', title: 'MRI viewer', subtitle: 'click/drag: navigate · wheel: slice · Ctrl+wheel: zoom · right-drag: window · Alt-drag: pan · double-click: enlarge', zoom: null, height: 560,
  empty: 'Load a T1 MRI (NIfTI, MGZ or DICOM) in the Data step.',
  ready: () => !!S.hasMri,
  custom(body) {
    const d = document.createElement('div'); d.className = 'mv-host'; body.prepend(d);
    viewer = new MriViewer(d, {
      onPick: (v, l) => { UI.inspectHover?.(`voxel ${v.join(', ')}${l ? ` · ${esc(viewer.ov?.names?.[l] ?? 'label ' + l)}` : ''}`); highlightLabelRow(l); },
      windowChanged: (w) => { $('mv-lo').value = w[0]; $('mv-hi').value = w[1]; },
      overlayChanged: () => renderLabelTable(),
    });
    viewer.init3d();
  },
  render() { viewer?.draw(); return null; },
  toPNG(scale, pal) { return viewer.composite(scale, { bg: '#000' }).toDataURL('image/png'); },
  toSVG(pal, w, h) {
    const c = viewer.composite(3, { bg: '#000' }), ctx = new SvgCtx(w, h);
    ctx.drawImage(c, 0, 0, w, h); return ctx.toString();
  },
  csv() { const v = viewer?.cur; return v ? csvRows(['i', 'j', 'k', 'label', 'name'], [[...v, viewer.labelAt(v), viewer.ov?.names?.[viewer.labelAt(v)] || '']]) : null; },
  json() { return viewer ? { crosshair_voxel: viewer.cur, crosshair_mm: vox2tkr(viewer.cur), window: viewer.win, colormap: viewer.cmap, overlay: viewer.ov?.title, opacity: viewer.alpha, hidden: [...viewer.hidden] } : null; },
});
fSlices.mv = () => viewer;

// viewer controls (controls panel, MRI step)
const mvOn = (id, ev, f) => $(id)?.addEventListener(ev, f);
mvOn('sl-alpha', 'input', () => viewer.set({ alpha: +$('sl-alpha').value }));
mvOn('mv-cmap', 'change', () => viewer.set({ cmap: $('mv-cmap').value }));
mvOn('mv-lo', 'change', () => viewer.set({ win: [+$('mv-lo').value, +$('mv-hi').value] }));
mvOn('mv-hi', 'change', () => viewer.set({ win: [+$('mv-lo').value, +$('mv-hi').value] }));
mvOn('mv-outline', 'change', () => viewer.set({ outline: $('mv-outline').checked }));
mvOn('mv-smooth', 'change', () => viewer.set({ smooth: $('mv-smooth').checked }));
mvOn('mv-cross', 'change', () => viewer.set({ showCross: $('mv-cross').checked }));
mvOn('mv-ov', 'change', () => setOverlay($('mv-ov').value));
mvOn('mv-headop', 'input', () => viewer.set3d({ headOpacity: +$('mv-headop').value }));
document.querySelectorAll('[data-mvl]').forEach(b => b.addEventListener('click', () => { viewer.setLayout(b.dataset.mvl); document.querySelectorAll('[data-mvl]').forEach(x => x.classList.toggle('on', x === b)); }));
document.querySelectorAll('[data-mv3]').forEach(c => c.addEventListener('change', () => viewer.set3d({ [c.dataset.mv3]: c.checked })));
mvOn('mv-reset', 'click', () => { viewer.resetView(); viewer.scene?.view('oblique', 430); });
mvOn('mv-hd', 'change', () => [viewer.scene, fAnat.scene, fCoreg.scene, fSrc.scene, fCn3d?.scene].forEach(sc => sc?.setHD($('mv-hd').checked ? 2 : 1)));
mvOn('mv-view3d', 'change', () => viewer.scene?.view($('mv-view3d').value, 430));

/** Overlay choices: brainchop segmentation, or any atlas with a subject label volume. */
function overlayOptions() {
  const o = [['none', 'none'], ['seg', `brainchop segmentation${S.segModel ? ' (' + S.segModel + ')' : ''}`]];
  (S.atlases || []).forEach((a, i) => { if (a.has_volume_map ?? ['dk', 'aseg_deep'].includes(a.id) ?? false) o.push([`atlas:${i}`, a.name]); });
  return o;
}
export function refreshOverlayOptions(keep = true) {
  const sel = $('mv-ov'); if (!sel) return;
  const cur = sel.value;
  sel.innerHTML = overlayOptions().map(([v, l]) => `<option value="${v}">${esc(l)}</option>`).join('');
  if (keep && [...sel.options].some(o => o.value === cur)) sel.value = cur; else sel.value = S.cmap ? 'seg' : 'none';
}
export async function setOverlay(v) {
  if (!viewer) return;
  if (v === 'none' || (v === 'seg' && !S.labelVol)) { viewer.setOverlay(null); return; }
  if (v === 'seg') {
    const cm = S.cmap, n = cm.R.length;
    viewer.setOverlay({ vol: S.labelVol, colors: [...Array(n).keys()].map(l => [cm.R[l], cm.G[l], cm.B[l]]), names: cm.labels || [], title: 'brainchop segmentation' });
  } else {
    const i = +v.split(':')[1], a = await atlasInfo(i);
    const vol = await eng.call('atlas_volume', [i]);
    viewer.setOverlay({ vol, colors: [[0, 0, 0], ...a.colors], names: ['', ...a.labels], title: a.name });
  }
  if ($('mv-ov').value !== v) $('mv-ov').value = v;
}

// label table: visibility + color per label (like brainchop's label panel)
function renderLabelTable() {
  const el = $('mv-labels'); if (!el || !viewer) return;
  const ov = viewer.ov;
  if (!ov) { el.innerHTML = '<p class="hint">No overlay.</p>'; $('mv-lab-note').textContent = ''; return; }
  const present = viewer.labelsPresent();
  const q = ($('mv-lab-q')?.value || '').toLowerCase();
  $('mv-lab-note').textContent = `${ov.title} · ${present.length} labels`;
  const hx = (c) => '#' + c.map(x => (x | 0).toString(16).padStart(2, '0')).join('');
  el.innerHTML = `<table class="tbl compact"><thead><tr><th></th><th>color</th><th>label</th><th class="num">#</th></tr></thead><tbody>${present.filter(l => !q || String(ov.names?.[l] || l).toLowerCase().includes(q)).map(l =>
    `<tr data-l="${l}"><td><input type="checkbox" ${viewer.hidden.has(l) ? '' : 'checked'}></td><td><input type="color" value="${hx(viewer.colorOf(l))}"></td><td>${esc(ov.names?.[l] || 'label ' + l)}</td><td class="num">${l}</td></tr>`).join('')}</tbody></table>`;
  el.querySelectorAll('tr[data-l]').forEach(tr => {
    const l = +tr.dataset.l;
    tr.querySelector('input[type=checkbox]').onchange = (e) => { const h = new Set(viewer.hidden); e.target.checked ? h.delete(l) : h.add(l); viewer.setHidden(h); };
    tr.querySelector('input[type=color]').oninput = (e) => { const x = e.target.value; viewer.setLabelColor(l, [1, 3, 5].map(k => parseInt(x.slice(k, k + 2), 16))); };
    tr.querySelector('td:nth-child(3)').onclick = () => gotoLabel(l);
  });
}
function highlightLabelRow(l) {
  const el = $('mv-labels'); if (!el) return;
  el.querySelectorAll('tr.hl').forEach(t => t.classList.remove('hl'));
  const tr = el.querySelector(`tr[data-l="${l}"]`); if (tr) { tr.classList.add('hl'); if (tr.offsetTop < el.scrollTop || tr.offsetTop > el.scrollTop + el.clientHeight - 20) el.scrollTo({ top: tr.offsetTop - el.clientHeight / 2 }); }
}
/** Move the crosshair to the centroid of a label. */
function gotoLabel(l) {
  const vol = viewer?.ov?.vol; if (!vol) return;
  let n = 0, si = 0, sj = 0, sk = 0;
  for (let x = 0; x < vol.length; x += 2) if (vol[x] === l) { n++; si += x % 256; sj += ((x / 256) | 0) % 256; sk += (x / 65536) | 0; }
  if (!n) return;
  let v = [si / n, sj / n, sk / n].map(Math.round);
  if (vol[v[0] + 256 * (v[1] + 256 * v[2])] !== l) { // centroid outside (e.g. curved structures): nearest voxel of the label
    let bd = Infinity, best = v;
    for (let x = 0; x < vol.length; x += 2) if (vol[x] === l) { const p = [x % 256, ((x / 256) | 0) % 256, (x / 65536) | 0], d = (p[0] - v[0]) ** 2 + (p[1] - v[1]) ** 2 + (p[2] - v[2]) ** 2; if (d < bd) { bd = d; best = p; } }
    v = best;
  }
  viewer.pick(v);
}
mvOn('mv-lab-q', 'input', () => renderLabelTable());
mvOn('mv-lab-all', 'click', () => { viewer.setHidden([]); renderLabelTable(); });
mvOn('mv-lab-none', 'click', () => { viewer.setHidden(viewer.labelsPresent()); renderLabelTable(); });
mvOn('mv-lab-inv', 'click', () => { const p = viewer.labelsPresent(); viewer.setHidden(p.filter(l => !viewer.hidden.has(l))); renderLabelTable(); });
mvOn('mv-lab-reset', 'click', () => { viewer.colorOverride = new Map(); viewer.draw(); viewer.recolor3d(); renderLabelTable(); });

export async function onMriLoaded(r, label) {
  S.hasMri = true;
  $('mri-meta').innerHTML = kv('source', esc(label)) + kv('format', r.format || '') + kv('dims', r.dims_in.join('×')) + kv('voxel', r.pixdim.map(v => (+v).toFixed(2)).join('×') + ' mm') +
    (r.series?.description ? kv('series', esc(r.series.description)) : '') + kv('conformed', fmtMs(r.ms));
  $('drop-mri').classList.add('loaded');
  S.labelVol = null;
  fSlices.draw();
  viewer.setT1(await eng.call('t1'));
  viewer.setOverlay(null);
  $('mv-lo').value = viewer.win[0]; $('mv-hi').value = viewer.win[1];
  S.anatReady = false; S.atlasCache = {}; S.flat = {}; S.surf = {}; S.srcMeshes = null; S.stc = null; S.conn = null;
  window.dispatchEvent(new Event('fx-mri-loaded'));
  // head surface is not available before the anatomy: show the slice planes only
  viewer.setSurfaces({});
  fSlices.redraw();
  toast('MRI loaded and conformed to 256³ at 1 mm. Run segmentation in step 4.', 'ok');
}

const fAnat = fig3d($('f-anat3d'), {
  id: 'anat3d', quad: true, section: 'mri', title: 'Cortex & atlas', subtitle: 'hover a region to link', height: 330,
  empty: 'Segment the MRI and build the anatomy in the Inspector.',
  ready: () => !!S.anatReady,
  hover(px, py, fig) {
    const a = S.atlasCache[S.curAtlas]; if (!a || !S.anatMeshes) return null;
    const hit = fig.scene.pick(px, py, S.anatMeshes); if (!hit) return null;
    const h = S.anatMeshes.indexOf(hit.object), p = a.vp[h][hit.vertex];
    return { html: `<span class="sw" style="background:${css(a.colors[p])}"></span><b>${esc(a.labels[p])}</b>`, text: a.labels[p], anchor: { space: '3d', p: hit.point }, onHover: () => bus.set('roi', { atlas: S.curAtlas, p }, 'anat3d') };
  },
});

const fDeep = fig3d($('f-deep'), {
  id: 'deep3d', quad: true, section: 'mri', title: 'Subcortical & cerebellar structures', subtitle: '', height: 420,
  empty: 'Deep structures appear after the anatomy is built.',
  ready: () => !!S.anatReady && !!S.surf.deep?.length,
  hover(px, py, fig) {
    if (!S.deepMeshes) return null;
    const hit = fig.scene.pick(px, py, S.deepMeshes); if (!hit) return null;
    const u = hit.object.userData, a = S.atlasCache[S.curAtlas], p = u.par?.[hit.vertex] ?? -1;
    const name = p >= 0 && a ? a.labels[p] : u.name;
    return { html: `<b>${esc(name)}</b>${p >= 0 ? `<br><span class="dim">${esc(u.name)}</span>` : ''}`, text: name, anchor: { space: '3d', p: hit.point }, onHover: () => p >= 0 && bus.set('roi', { atlas: S.curAtlas, p }, 'deep3d') };
  },
  click(px, py, hit) { if (hit?.anchor?.p) viewer?.goto(hit.anchor.p); },
});
fDeep.extra.innerHTML = '<label class="check small"><input id="deep-src" type="checkbox" checked> volume sources</label><select id="deep-view"><option value="lat-l">left</option><option value="lat-r">right</option><option value="front">front</option><option value="back">back</option><option value="top">top</option><option value="bottom">bottom</option></select>';
$('deep-src').onchange = () => drawDeep(S.curAtlas);
$('deep-view').onchange = () => fDeep.scene.view($('deep-view').value, 300);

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
  S.labelVol = await eng.call('labels');
  refreshOverlayOptions(false); await setOverlay('seg');
  resetRecipeFrom(['segment', 'build_anatomy']);
  record('segment', { model, device: dev });
  if (model === 'mindsnap') await buildAnatomy(typeof spacing === 'object' ? spacing.spacing : spacing, typeof spacing === 'object' ? spacing : null);
  markDone('mri');
}
/** Anatomy options from the controls (source spacing, deep sources, mesh quality). */
export function anatomyOptions(spacing) {
  const q = $('an-mesh')?.value || 'standard';
  return { spacing: +spacing, vol_spacing: $('an-deep')?.checked === false ? 0 : +spacing, mesh_mm: { draft: 2.0, standard: 1.2, hd: 0.8, ultra: 0 }[q] ?? 1.2, deep_meshes: true, quality: q };
}
async function buildAnatomy(spacing, opts = null) {
  $('seg-bar').style.width = '0%';
  const o = opts || anatomyOptions(spacing);
  const r = await job('anatomy', () => eng.json('build_anatomy', [JSON.stringify(o)], (s, f) => { $('seg-bar').style.width = `${(100 * f).toFixed(0)}%`; $('seg-out').textContent = s; }));
  record('build_anatomy', { spacing: o.spacing, options: o });
  S.atlases = r.atlases.map(a => ({ ...a, has_volume_map: ['dk', 'aseg_deep'].includes(a.id) })); S.anatInfo = r; S.anatOpts = o;
  S.mni = null;
  $('seg-out').innerHTML = kv('sources', r.n_vol ? `${r.n_surf} cortical + ${r.n_vol} subcortical/cerebellar` : r.n_src) + kv('pial vertices', r.pial_v.join(' + ')) +
    kv('deep structures', r.deep_meshes.length) + kv('BEM vertices', r.skull_v) + kv('built in', fmtMs(r.ms));
  fillAtlasSelects();
  for (const name of ['lh', 'rh', 'head', 'skull', 'head-hd']) {
    const [pos, nrm, idx] = await Promise.all([eng.call('surface_positions', [name]), eng.call('surface_normals', [name]), eng.call('surface_indices', [name])]);
    S.surf[name] = { pos, nrm, idx };
  }
  S.surf.deep = [];
  for (const d of r.deep_meshes) {
    const nm = 'deep' + d.label;
    const [pos, nrm, idx] = await Promise.all([eng.call('surface_positions', [nm]), eng.call('surface_normals', [nm]), eng.call('surface_indices', [nm])]);
    S.surf.deep.push({ label: d.label, name: d.name, color: d.color, pos, nrm, idx });
  }
  for (const h of ['lh', 'rh']) {
    S.surf[h].conv = convexity(S.surf[h].pos, S.surf[h].idx);
    S.surf[h].map = await eng.call('pial_to_src', [h === 'lh' ? 0 : 1]);
  }
  S.volSrc = r.n_vol ? JSON.parse(await eng.call('vol_sources')) : null;
  S.atlasCache = {}; S.flat = {}; S.srcMeshes = null;
  S.anatReady = true;
  viewer.setSurfaces({ head: S.surf['head-hd'], lh: S.surf.lh, rh: S.surf.rh, deep: S.surf.deep, deepColors: Object.fromEntries(S.surf.deep.map(d => [d.label, d.color])) });
  refreshOverlayOptions();
  await showAtlas(0);
  fAnat.scene.view('lat-l');
}
/** Atlas pickers, grouped: subject atlases, MNI atlases (loaded on demand) by type. */
export function fillAtlasSelects() {
  queueMicrotask(() => document.dispatchEvent(new Event('fx-atlases')));
  const groups = { cortical: 'Cortical', subcortical: 'Subcortical', cerebellum: 'Cerebellum', 'whole-brain': 'Cortex + deep structures' };
  const loaded = new Set((S.atlases || []).map(a => a.id));
  let html = '';
  for (const [g, label] of Object.entries(groups)) {
    const items = (S.atlases || []).map((a, i) => [a, i]).filter(([a]) => (a.kind || 'cortical') === g);
    const mni = (S.mniIndex || []).filter(m => (m.group === g || (g === 'subcortical' && m.group === 'subcortical')) && !loaded.has(m.id));
    if (!items.length && !mni.length) continue;
    html += `<optgroup label="${label}">` + items.map(([a, i]) => `<option value="${i}">${esc(a.name)} · ${a.n}</option>`).join('') +
      mni.map(m => `<option value="mni:${m.id}">${esc(m.name)} · ${m.labels.length} (MNI, load)</option>`).join('') + '</optgroup>';
  }
  for (const sel of [$('atlas-sel'), $('cn-atlas'), $('src-atlas'), $('sp-atlas'), $('hmm-atlas'), $('mm-atlas')]) {
    if (!sel) continue;
    const cur = sel.value; sel.innerHTML = html;
    if ([...sel.options].some(o => o.value === cur)) sel.value = cur;
  }
}
/** Resolve a picker value to an atlas index, loading an MNI atlas when needed. */
export async function ensureAtlas(v) {
  if (!String(v).startsWith('mni:')) return +v;
  const id = v.slice(4), meta = S.mniIndex.find(m => m.id === id);
  const buf = new Uint8Array(await (await fetch(`atlases/${meta.file}`)).arrayBuffer());
  const r = await job(`atlas ${meta.name}`, () => eng.json('load_mni_atlas', [buf, JSON.stringify(meta)]));
  if (!S.atlases.some(a => a.id === r.atlas.id)) S.atlases.push({ ...r.atlas, has_volume_map: true });
  if (r.registration) { S.mni = r.registration; showRegistration(); }
  record('load_atlas', { id });
  fillAtlasSelects(); refreshOverlayOptions();
  return r.index;
}
function showRegistration() {
  const g = S.mni; if (!g || !$('mni-reg')) return;
  $('mni-reg').innerHTML = kv('MNI registration', `affine + RBF warp, ${g.n_inliers}/${g.n_pairs} landmarks`) + kv('fit RMS', `${g.rms_warp_mm.toFixed(1)} mm (affine ${g.rms_affine_mm.toFixed(1)} mm)`) + kv('leave-one-out', `${g.loo_warp_mm.toFixed(1)} mm`);
}
/** Load web/atlases/index.json once. */
export async function loadAtlasIndex() {
  if (S.mniIndex) return S.mniIndex;
  try { S.mniIndex = (await (await fetch('atlases/index.json')).json()).atlases; } catch { S.mniIndex = []; }
  return S.mniIndex;
}
loadAtlasIndex();
async function showAtlas(i, fromUser = false) {
  S.curAtlas = i;
  const a = await atlasInfo(i);
  const THREE = await import('three');
  const grp = new THREE.Group();
  S.anatMeshes = ['lh', 'rh'].map((h, k) => { const m = meshFrom(S.surf[h].pos, S.surf[h].nrm, S.surf[h].idx, { colors: atlasColors(S.surf[h].conv, a.vp[k], a.colors) }); grp.add(m); return m; });
  fAnat.scene.set('cortex', grp);
  fAnat.host.querySelector('.fig-title small').textContent = `${a.name}${a.citation ? ' · ' + a.citation.split('.')[0] : ''}`;
  fAnat.redraw();
  renderAtlasTable(a, i);
  await flatFor(i);
  fFlatAtlas.redraw();
  await drawDeep(i);
  // atlases with a subject label volume also drive the slice viewer overlay
  if (fromUser && a.has_volume_map && $('mv-ov').value !== 'none') await setOverlay(`atlas:${i}`);
}
/** Deep structures: translucent cortex, subcortical/cerebellar meshes colored by the atlas, volume sources. */
async function drawDeep(i) {
  if (!S.surf.deep) return;
  const a = await atlasInfo(i), THREE = await import('three');
  const grp = new THREE.Group();
  ['lh', 'rh'].forEach(h => { const m = meshFrom(S.surf[h].pos, S.surf[h].nrm, S.surf[h].idx, { color: 0xc8ccd8, opacity: 0.13, shininess: 40 }); m.renderOrder = 5; grp.add(m); });
  const volMap = a.has_volume_map && a.kind !== 'cortical' ? await eng.call('atlas_volume', [i]) : null;
  S.deepMeshes = [];
  for (const d of S.surf.deep) {
    const n = d.pos.length / 3, col = new Float32Array(n * 3), par = new Int32Array(n).fill(-1);
    for (let v = 0; v < n; v++) {
      let c = d.color;
      if (volMap) {
        for (const depth of [1.5, 3, 0]) {
          const x = d.pos[v * 3] - depth * d.nrm[v * 3], y = d.pos[v * 3 + 1] - depth * d.nrm[v * 3 + 1], z = d.pos[v * 3 + 2] - depth * d.nrm[v * 3 + 2];
          const ii = Math.round(128 - x), jj = Math.round(128 - z), kk = Math.round(y + 128);
          if (ii < 0 || jj < 0 || kk < 0 || ii > 255 || jj > 255 || kk > 255) continue;
          const l = volMap[ii + 256 * (jj + 256 * kk)]; if (l) { par[v] = l - 1; c = a.colors[l - 1]; break; }
        }
        if (par[v] < 0) c = [150, 150, 150];
      }
      col[v * 3] = c[0] / 255; col[v * 3 + 1] = c[1] / 255; col[v * 3 + 2] = c[2] / 255;
    }
    const m = meshFrom(d.pos, d.nrm, d.idx, { colors: col, shininess: 36 });
    m.userData = { label: d.label, name: d.name, par }; grp.add(m); S.deepMeshes.push(m);
  }
  if (S.volSrc && $('deep-src')?.checked !== false) {
    const rr = S.volSrc.rr, vp = a.vol_parcel || [], pts = [];
    for (let s = 0; s < rr.length / 3; s++) { const p = vp[s] ?? -1; pts.push(Object.assign([rr[s * 3], rr[s * 3 + 1], rr[s * 3 + 2]], { color: (p >= 0 ? a.colors[p] : [235, 235, 245]).map(x => x / 255) })); }
    grp.add(points(pts, 0xffffff, 1.1));
  }
  if (!fDeep.scene.groups.deep) fDeep.scene.view('lat-l', 300);
  fDeep.scene.set('deep', grp);
  fDeep.host.querySelector('.fig-title small').textContent = volMap ? `colored by ${a.name}` : 'brainchop structures';
  fDeep.redraw();
}
function paintAnatHighlight() {
  const a = S.atlasCache[S.curAtlas]; if (!a || !S.anatMeshes) return;
  const hi = roiOf(S.curAtlas);
  ['lh', 'rh'].forEach((h, k) => { const attr = S.anatMeshes[k].geometry.getAttribute('color'); atlasColors(S.surf[h].conv, a.vp[k], a.colors, 0.85, hi, attr.array); attr.needsUpdate = true; });
  fAnat.scene.dirty = true;
}
$('atlas-sel').addEventListener('change', async () => {
  const sel = $('atlas-sel');
  try { const i = await ensureAtlas(sel.value); sel.value = String(i); await showAtlas(i, true); }
  catch (e) { toast(String(e.message || e), true); }
});
$('atlas-combine')?.addEventListener('click', async () => {
  const i = +$('atlas-sel').value, a = S.atlases[i];
  if (!a || a.kind !== 'cortical') return toast('Pick a cortical atlas first', true);
  const deep = S.atlases.findIndex(x => x.id === ($('atlas-deep')?.value || 'aseg_deep'));
  const j = deep >= 0 ? deep : await ensureAtlas('mni:' + $('atlas-deep').value);
  const r = await job('combine atlases', () => eng.json('combine_atlases', [i, j]));
  if (!S.atlases.some(x => x.id === r.atlas.id)) S.atlases.push(r.atlas);
  record('combine_atlases', { a: a.id, b: S.atlases[j].id });
  fillAtlasSelects(); $('atlas-sel').value = String(r.index); await showAtlas(r.index, true);
});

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

export function flatFigure(el, o) {
  return new Figure(el, {
    zoom: 'px', height: 360, ...o,
    render(ctx, w, h, f, pal) {
      const d = o.data(); if (!d) return null;
      return drawFlat(ctx, w, h, pal, d);
    },
    hover(px, py, f) {
      const d = o.data(); if (!d || !f.L) return null;
      const hit = flatHit(f.L, px, py); if (hit === -1) return null;
      const a = S.atlasCache[d.atlas], p = hit.p;
      const val = d.values ? d.values[p] : null;
      return { html: `<span class="sw" style="background:${css(a.colors[p])}"></span><b>${esc(a.labels[p])}</b>${val != null ? `<br>${d.valueLabel || 'value'}: ${P.fmt(val)} ${d.unit || ''}` : ''}`,
        text: `${a.labels[p]}${val != null ? `\n${P.fmt(val)} ${d.unit || ''}` : ''}`, anchor: { space: 'px', x: px, y: py }, onHover: () => bus.set('roi', { atlas: d.atlas, p }, o.id) };
    },
    click(px, py, hit) { o.click?.(hit); },
    csv() { const d = o.data(); if (!d) return null; const a = S.atlasCache[d.atlas]; return csvRows(['region', 'hemi', d.valueLabel || 'value'], a.labels.map((l, p) => [l, hemiOf(a, p), d.values ? d.values[p] : ''])); },
    json() { const d = o.data(); if (!d) return null; const a = S.atlasCache[d.atlas]; return { atlas: a.name, labels: a.labels, values: d.values ? Array.from(d.values) : null, views: S.flat[d.atlas]?.views.map(v => v.id) }; },
  });
}
const fFlatAtlas = flatFigure($('f-atlas-flat'), {
  id: 'atlas-flat', section: 'mri', title: 'Cortex & atlas', subtitle: 'lateral and medial views of this subject',
  empty: 'The flat map needs a cortical atlas and the anatomy built. Deep and cerebellar atlases are drawn in the panel beside this one.',
  ready: () => S.anatReady && S.flat[S.curAtlas]?.views?.length > 0,
  data: () => S.flat[S.curAtlas] && S.atlasCache[S.curAtlas] ? { atlas: S.curAtlas, views: S.flat[S.curAtlas].views, colors: S.atlasCache[S.curAtlas].colors, mode: 'atlas', hi: roiOf(S.curAtlas) } : null,
});
pair('atlas', { solid: fAnat, flat: fFlatAtlas });

/**
 * The same region values as a flat map, painted on the subject's 3D cortex. Built on first use by `pair`.
 * `flat` is the flat figure, whose data() supplies atlas, values and scale.
 */
export function solidOf(host, flat) {
  const sp = flat.spec; let meshes = null, surf = null;
  const sub = (t) => { f.host.querySelector('.fig-title small').textContent = t; };
  const f = fig3d(host, {
    id: `${sp.id}-3d`, quad: true, section: sp.section, title: sp.title, subtitle: sp.subtitle || '', empty: sp.empty || '',
    ready: () => sp.ready() && !!S.surf.lh && !!sp.data(),
    hover(px, py, fig) {
      const d = sp.data(); if (!meshes || !d) return null;
      const hit = fig.scene.pick(px, py, meshes); if (!hit) return null;
      const a = S.atlasCache[d.atlas], p = a.vp[meshes.indexOf(hit.object)][hit.vertex]; if (!(p < a.labels.length)) return null;
      const v = d.values?.[p];
      return { html: `<span class="sw" style="background:${css(a.colors[p])}"></span><b>${esc(a.labels[p])}</b>${v != null ? `<br>${d.valueLabel || 'value'}: ${P.fmt(v)} ${d.unit || ''}` : ''}`, text: `${a.labels[p]}${v != null ? `\n${P.fmt(v)} ${d.unit || ''}` : ''}`,
        anchor: { space: '3d', p: hit.point }, onHover: () => bus.set('roi', { atlas: d.atlas, p }, sp.id) };
    },
    csv: () => sp.csv(), json: () => sp.json(),
  });
  f.spec.render = () => {
    const d = sp.data(), a = d && S.atlasCache[d.atlas]; if (!a || !S.surf.lh) return null;
    if (surf !== S.surf.lh) {
      surf = S.surf.lh; const grp = f.scene.group();
      meshes = ['lh', 'rh'].map(h => { const m = meshFrom(S.surf[h].pos, S.surf[h].nrm, S.surf[h].idx, { colors: new Float32Array(S.surf[h].conv.length * 3) }); grp.add(m); return m; });
      f.scene.set('cortex', grp); f.scene.view('lat-l');
    }
    const { color, vmax } = flatScale(d);
    const cols = a.labels.map((_, p) => color(d.values?.[p]));
    meshes.forEach((m, k) => { const at = m.geometry.getAttribute('color'); parcelColors(at.array, S.surf[k ? 'rh' : 'lh'].conv, a.vp[k], cols, d.hi ?? -1); at.needsUpdate = true; });
    sub(`${d.valueLabel || 'value'}, ${d.signed ? '±' : 'up to '}${P.fmt(vmax)} ${d.unit || ''}`.trim());
    f.scene.dirty = true;
    return null;
  };
  return f;
}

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
  const o = { head: $('co-head')?.checked ?? true, brain: $('co-brain')?.checked ?? true, sens: $('co-sens')?.checked ?? true, dig: $('co-dig')?.checked ?? true, skull: $('co-skull')?.checked ?? false, labels: $('co-labels')?.checked ?? true, op: +($('co-op')?.value ?? 0.35) };
  const grp = new THREE.Group();
  const head = S.surf['head-hd'] || S.surf.head;
  if (o.head) { const m = meshFrom(head.pos, head.nrm, head.idx, { color: 0xf0c9ae, opacity: o.op, shininess: 26, side: THREE.DoubleSide }); m.renderOrder = 8; grp.add(m); }
  if (o.brain) ['lh', 'rh'].forEach(h => grp.add(meshFrom(S.surf[h].pos, S.surf[h].nrm, S.surf[h].idx, { colors: atlasColors(S.surf[h].conv, new Uint32Array(S.surf[h].conv.length), [[214, 208, 200]], 0), shininess: 24 })));
  if (o.skull) grp.add(meshFrom(S.surf.skull.pos, S.surf.skull.nrm, S.surf.skull.idx, { color: 0x88ccff, opacity: 0.14 }));
  if (o.dig) {
    const kc = { 1: [0.98, 0.27, 0.09], 2: [0.15, 0.85, 0.45], 3: [0.95, 0.8, 0.15], 4: [0.31, 0.48, 1] };
    const hsp = sd.dig.filter(d => d.kind !== 1);
    grp.add(points(hsp.map(d => Object.assign([...d.r], { color: kc[d.kind] || [1, 1, 1] })), 0xffffff, 1.8));
    const fid = sd.dig.filter(d => d.kind === 1);
    grp.add(points(fid.map(d => Object.assign([...d.r], { color: kc[1] })), 0xffffff, 4.2));
    if (o.labels) fid.forEach((d, i) => grp.add(label3d(['LPA', 'NAS', 'RPA'][i] || 'fid', d.r, { dz: 12, size: 8, color: '#FA4616' })));
  }
  if (o.sens) {
    // one glyph per sensor location (gradiometer pairs share a location): magnetometer-blue, gradiometer-grey
    const seen = new Map();
    for (const s of sd.sensors) { const key = s.r.map(x => x.toFixed(1)).join(','); if (!seen.has(key) || s.kind === 'mag') seen.set(key, s); }
    const ss = [...seen.values()];
    grp.add(glyphs(ss.map(s => s.r), ss.map(s => s.n), ss.map(s => s.kind === 'mag' ? [0.3, 0.37, 0.47] : [0.62, 0.64, 0.68]), 5.2, 1.6));
  }
  fCoreg.scene.set('all', grp);
  if (!fCoreg._viewed) { fCoreg.scene.view('lat-l', 560); fCoreg._viewed = true; }
  fCoreg.redraw();
}
['co-head', 'co-brain', 'co-sens', 'co-dig', 'co-skull', 'co-labels', 'co-op'].forEach(id => $(id)?.addEventListener(id === 'co-op' ? 'input' : 'change', () => S.trans && S.surf.head && showCoreg()));
$('co-view')?.addEventListener('change', () => fCoreg.scene.view($('co-view').value, 560));

// ============================================================= SOURCE
const fSrc = fig3d($('f-src3d'), {
  id: 'src3d', quad: true, section: 'source', title: 'Cortical source estimate', subtitle: '', height: 560,
  empty: 'Compute a source estimate in the Inspector.',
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
  $('src-out').textContent = `${r.n_src} sources · inverse ${fmtMs(r.make_inverse_ms)} · apply ${fmtMs(r.apply_ms)} · total ${fmtMs(r.ms)}${r.fmri_prior ? ' · fMRI prior applied (step 12)' : ''}`;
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
  paintSource(); fSrcTc.redraw(); fSrc.redraw(); fFlatSrc.redraw(); renderRoiTable();
  markDone('source');
}
$('src-run').onclick = async () => {
  const b = $('src-run'); busy(b, true);
  const req = { method: $('src-method').value, snr: +$('src-snr').value, pick_ori: $('src-ori').value, condition: +$('src-cond').value || 0, mixed: !!S.volSrc && ($('src-mixed').checked || S.atlases[srcAtlas()]?.kind !== 'cortical') };
  if (req.method === 'dics') Object.assign(req, { dics_fmin: +$('src-dics-fmin').value, dics_fmax: +$('src-dics-fmax').value, dics_active: [+$('src-dics-a0').value, +$('src-dics-a1').value], dics_baseline: [+$('src-dics-b0').value, +$('src-dics-b1').value] });
  try { await runInverse(req); }
  finally { busy(b, false); }
};
$('src-method').addEventListener('change', () => document.querySelectorAll('.dics-only').forEach(l => l.hidden = $('src-method').value !== 'dics'));
async function loadParcels(i) {
  if (!S.stc) return;
  await atlasInfo(i); await flatFor(i);
  if (!S.srcParcels[i]) {
    const tc = await eng.call('stc_parcels', [i]);
    const n = S.atlasCache[i].labels.length, nt = S.stc.nt;
    const peak = new Float32Array(n), lat = new Float32Array(n);
    for (let l = 0; l < n; l++) { let m = 0, k = 0; for (let t = 0; t < nt; t++) { const v = Math.abs(tc[l * nt + t]); if (v > m) { m = v; k = t; } } peak[l] = m; lat[l] = S.stc.time(k); }
    let vmax = 0; for (const v of tc) vmax = Math.max(vmax, Math.abs(v));
    S.srcParcels[i] = { tc, n, nt, peak, lat, vmax };
  }
}
$('src-atlas').addEventListener('change', async () => { const sel = $('src-atlas'); if (sel.value.startsWith('mni:')) sel.value = String(await ensureAtlas(sel.value)); await loadParcels(srcAtlas()); fSrcTc.redraw(); fFlatSrc.redraw(); renderRoiTable(); });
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
$('src-thr').addEventListener('input', () => { paintSource(); fFlatSrc.redraw(); renderRoiTable(); });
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
const fFlatSrc = flatFigure($('f-src-flat'), {
  id: 'source-flat', section: 'source', title: 'Cortical source estimate', subtitle: 'mean of each region at the time cursor',
  empty: 'The flat map needs a source estimate and a cortical atlas.',
  ready: () => !!S.stc && !!S.srcParcels?.[srcAtlas()] && S.flat[srcAtlas()]?.views?.length > 0,
  data: () => {
    const i = srcAtlas(), P0 = S.srcParcels?.[i]; if (!P0 || !S.flat[i]) return null;
    return { atlas: i, views: S.flat[i].views, colors: S.atlasCache[i].colors, mode: 'value', values: parcelValuesAt(), signed: S.stc.signed, vmax: P0.vmax, thr: +$('src-thr').value, hi: roiOf(i), unit: S.stc.req.method, valueLabel: `${S.stc.req.method} @ ${(S.stc.time(curT()) * 1000).toFixed(0)} ms` };
  },
  click(hit) { if (hit?.anchor) { /* roi already linked on hover */ } },
});
pair('source', { solid: fSrc, flat: fFlatSrc });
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
  if (!srcRaf) srcRaf = requestAnimationFrame(() => { srcRaf = 0; paintSource(); fFlatSrc.redraw(); renderRoiTable(); });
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
  empty: 'Compute connectivity in the Inspector.',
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
  id: 'conn-3d', section: 'conn', title: 'Connectome', subtitle: 'node size = strength',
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
  ['lh', 'rh'].forEach(h => grp.add(meshFrom(S.surf[h].pos, S.surf[h].nrm, S.surf[h].idx, { color: palette().mode === 'dark' ? 0xb8d4ff : 0x8fa3bf, opacity: 0.10 })));
  const net = connectome(a.centroids, cnMatrix(), c.n, c.colors, c.graph.strength, Math.max(30, Math.round(c.n * 1.2)), c.directed, roiOf(c.req.atlas));
  S.cnNodes = net.children.find(x => x.userData.nodes);
  grp.add(net);
  fCn3d.scene.set('net', grp);
}
const metricSel = document.createElement('select');
metricSel.innerHTML = '<option value="strength">strength</option><option value="betweenness">betweenness</option><option value="clustering">clustering</option><option value="communities">modules</option>';
const fFlatConn = flatFigure($('f-conn-flat'), {
  id: 'network-flat', section: 'conn', title: 'Connectome', subtitle: 'node metric of each region',
  empty: 'The flat map needs a network on a cortical atlas. Deep and cerebellar networks are drawn in 3D.',
  ready: () => !!S.conn && S.flat[S.conn.req.atlas]?.views?.length > 0,
  data: () => {
    const c = S.conn; if (!c || !S.flat[c.req.atlas]) return null;
    const m = metricSel.value, vals = c.graph[m];
    if (m === 'communities') {
      const pal = palette().series.map(hx => [parseInt(hx.slice(1, 3), 16), parseInt(hx.slice(3, 5), 16), parseInt(hx.slice(5, 7), 16)]);
      return { atlas: c.req.atlas, views: S.flat[c.req.atlas].views, colors: vals.map(k => pal[k % pal.length]), mode: 'atlas', hi: roiOf(c.req.atlas), values: Float32Array.from(vals), valueLabel: 'module' };
    }
    return { atlas: c.req.atlas, views: S.flat[c.req.atlas].views, colors: c.colors, mode: 'value', values: Float32Array.from(vals), signed: false, hi: roiOf(c.req.atlas), valueLabel: m };
  },
});
metricSel.addEventListener('change', () => fFlatConn.redraw());
fFlatConn.extra.appendChild(metricSel);
pair('network', { solid: fCn3d, flat: fFlatConn });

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
  const r = await job(`connectivity ${req.method} ${req.fmin}–${req.fmax} Hz`, () => eng.json('connectivity', [JSON.stringify(req)]));
  record('connectivity', req);
  const res = { ...r, req };
  S.connResults = (S.connResults || []).filter(x => !(x.req.method === req.method && x.req.fmin === req.fmin && x.req.fmax === req.fmax && x.req.atlas === req.atlas)).concat([res]);
  resSel.innerHTML = S.connResults.map((x, i) => `<option value="${i}">${esc(connLabel(x.req))}</option>`).join('');
  resSel.style.display = S.connResults.length > 1 ? '' : 'none';
  resSel.value = String(S.connResults.length - 1);
  S.conn = { ...res, win: null };
  await renderConn(r, req);
  markDone('conn');
}
async function renderConn(r, req) {
  await atlasInfo(req.atlas); await flatFor(req.atlas);
  $('cn-out').textContent = `${r.n} regions · ${r.n_segments} ${r.source === 'raw' ? 'segments' : 'epochs'} · label time courses ${fmtMs(r.ms.label_ts)} · ${req.method} ${fmtMs(r.ms.connectivity)} · graph ${fmtMs(r.ms.graph)}${S.connResults.length > 1 ? ` · ${S.connResults.length} results` : ''}`;
  fMat.host.querySelector('.fig-title small').textContent = `${connLabel(req)} · ${S.atlasCache[req.atlas].name}`;
  await drawConnectome(); fCn3d.scene.view('top', 400);
  const g = r.graph, order = [...Array(r.n).keys()].sort((x, y) => g.strength[y] - g.strength[x]).slice(0, 15);
  const nComm = Math.max(...g.communities) + 1;
  $('cn-graph').innerHTML = `<p>${kv('global efficiency', g.global_efficiency.toFixed(3))}${kv('char. path length', g.char_path_length.toFixed(3))}${kv('modularity Q', g.modularity.toFixed(3))}${kv('modules', nComm)}${kv('density', g.density)}</p>` +
    table(['hub region', 'strength', 'betweenness', 'clustering', 'module'], order.map(i => [`<span class="swatch" style="background:${css(r.colors[i])}"></span>${esc(r.labels[i])}`, g.strength[i].toFixed(2), g.betweenness[i].toFixed(3), g.clustering[i].toFixed(3), g.communities[i]]), { num: [1, 2, 3, 4], rowAttr: (k) => `data-p="${order[k]}"` });
  bindRoiRows($('cn-graph'), req.atlas);
  $('pl-conn').classList.toggle('on', !!r.sliding?.times);
  [fMat, fChord, fCn3d, fFlatConn, fDyn, fStrength].forEach(f => { f.view = { x: null, y: null }; f.redraw(); });
}
const CN_METHODS = [['wpli', 'wPLI', 'phase'], ['wpli2_debiased', 'debiased wPLI²', 'phase'], ['pli', 'PLI', 'phase'], ['plv', 'PLV', 'phase'], ['coh', 'coherence', 'coherence'], ['imcoh', 'imaginary coherence', 'coherence'],
  ['aec_orth', 'orthogonalized AEC', 'amplitude'], ['aec', 'AEC', 'amplitude'], ['corr', 'correlation', 'amplitude'], ['pdc', 'PDC', 'directed'], ['dtf', 'DTF', 'directed'], ['granger', 'Granger', 'directed']];
const CN_BANDS = [['1,4', 'δ 1–4 Hz'], ['4,8', 'θ 4–8 Hz'], ['8,13', 'α 8–13 Hz'], ['13,30', 'β 13–30 Hz'], ['30,45', 'γ 30–45 Hz']];
const msMethods = new MultiSelect($('cn-methods'), { options: CN_METHODS.map(([v, l, g]) => ({ value: v, label: l, group: g })), selected: ['wpli'], max: 2 });
const msBands = new MultiSelect($('cn-bands'), { options: CN_BANDS.map(([v, l]) => ({ value: v, label: l })), selected: ['8,13'], max: 3 });
S.connResults = [];
const resSel = document.createElement('select'); resSel.title = 'result shown'; resSel.style.display = 'none';
fMat.extra.appendChild(resSel);
resSel.onchange = () => showConnResult(+resSel.value);
function connLabel(q) { return `${CN_METHODS.find(m => m[0] === q.method)?.[1] || q.method} · ${q.fmin}–${q.fmax} Hz`; }
async function showConnResult(k) {
  const r = S.connResults[k]; if (!r) return;
  S.conn = { ...r, win: null };
  await renderConn(r, r.req);
}
$('cn-run').onclick = async () => {
  const b = $('cn-run'); busy(b, true);
  try {
    const sel = $('cn-atlas'); if (sel.value.startsWith('mni:')) sel.value = String(await ensureAtlas(sel.value));
    const methods = msMethods.value, bands = msBands.value;
    if (!methods.length || !bands.length) throw new Error('choose at least one method and one band');
    S.connResults = [];
    for (const m of methods) for (const bd of bands) {
      const [fmin, fmax] = bd.split(',').map(Number);
      await runConnectivity({ atlas: +sel.value, method: m, fmin, fmax, source: $('cn-src').value, density: +$('cn-dens').value,
        tmin: 0, tmax: Math.min(S.info.duration, 300), sliding_win: $('cn-slide').checked ? 20 : null, sliding_step: 5 });
    }
  } catch (e) { toast(String(e.message || e), true); } finally { busy(b, false); }
};

// ============================================================ SPECTRA
// Region PSDs (Welch on label time courses), source band-power maps, single-source PSDs.
S.spec = null; S.bandMap = null; S.srcPsd = [];
const msRegions = new MultiSelect($('sp-regions'), { placeholder: 'compute spectra first', noneLabel: 'all (mean ± SD)', max: 3, onChange: () => { fRpsd.redraw(); highlightSpecRows(); } });
const specAtlas = () => +$('sp-atlas').value || 0;
const BANDS = [['δ', 1, 4], ['θ', 4, 8], ['α', 8, 13], ['β', 13, 30], ['γ', 30, 45]];
function specReq(extra = {}) {
  return { atlas: specAtlas(), source: $('sp-src').value, fmin: +$('sp-fmin').value, fmax: +$('sp-fmax').value, seg_len: +$('sp-seg').value,
    inverse: S.stc?.req?.method && S.stc.req.method !== 'lcmv' ? S.stc.req.method : 'dSPM', snr: 1, flip: true, tmin: 0, tmax: Math.min(S.info?.duration || 300, 300), ...extra };
}
export async function runRegionPsd(req = null) {
  if (!S.surf.lh) throw new Error('build the anatomy first (step 4)');
  if (!S.trans) { toast('Running automatic coregistration first'); await runCoreg(); }
  const sel = $('sp-atlas'); if (sel.value.startsWith('mni:')) sel.value = String(await ensureAtlas(sel.value));
  req = req || specReq();
  const r = await job('region spectra', () => eng.json('region_psd', [JSON.stringify(req)]));
  record('region_psd', req);
  const nf = r.nf;
  r.rows = [...Array(r.n).keys()].map(l => Float64Array.from(r.psd.slice(l * nf, (l + 1) * nf)));
  r.total = r.band_power.map(b => b.reduce((a, x) => a + x, 0));
  S.spec = { ...r, req };
  await atlasInfo(req.atlas); await flatFor(req.atlas);
  msRegions.setOptions(r.labels.map((l, i) => ({ value: i, label: l, color: css(r.colors[i]), group: r.counts[i] ? undefined : 'no sources' })), true);
  $('sp-out').textContent = `${r.n} regions · ${r.n_segments} segments of ${(r.seg_times / r.sfreq).toFixed(1)} s · ${r.mixed ? 'mixed source space · ' : ''}${fmtMs(r.ms.total)}`;
  renderSpecTable(); fRpsd.view = { x: null, y: null }; fRpsd.redraw(); fFlatBand.redraw(); bandFaces.settle();
}
$('sp-run').onclick = async () => { const b = $('sp-run'); busy(b, true); try { await runRegionPsd(); } catch (e) { toast(String(e.message || e), true); } finally { busy(b, false); } };
function specConv(v) { const sc = $('sp-scale').value; return sc === 'db' ? 10 * Math.log10(Math.max(v, 1e-30)) : sc === 'log' ? Math.log10(Math.max(v, 1e-30)) : v; }
const specYLabel = () => { const u = S.spec?.unit || ''; const sc = $('sp-scale').value; return sc === 'db' ? `power (dB, ${u})` : sc === 'log' ? `log10 power (${u})` : `power (${u})`; };
const fRpsd = new Figure($('f-rpsd'), {
  id: 'region-psd', section: 'source', title: 'Region power spectra', subtitle: 'Welch · selected regions, or all regions with mean ± SD', zoom: 'xy', height: 420,
  empty: 'Compute region spectra in the Inspector.',
  ready: () => !!S.spec,
  render(ctx, w, h, f, pal) {
    const r = S.spec, sel = msRegions.value.filter(i => r.counts[i]);
    const ys = [], colors = [], legend = [], lws = [], shade = [];
    const roi = roiOf(r.req.atlas);
    if (!sel.length) {
      const use = [...Array(r.n).keys()].filter(i => r.counts[i]);
      use.forEach(i => { ys.push(Array.from(r.rows[i], specConv)); colors.push(css(r.colors[i], 0.35)); legend.push(null); lws.push(0.7); shade.push(null); });
      const m = new Float64Array(r.nf), sd = new Float64Array(r.nf);
      use.forEach(i => r.rows[i].forEach((v, k) => (m[k] += specConv(v) / use.length)));
      use.forEach(i => r.rows[i].forEach((v, k) => (sd[k] += (specConv(v) - m[k]) ** 2 / Math.max(1, use.length - 1))));
      ys.push(Array.from(m)); colors.push(pal.fg); legend.push(`mean of ${use.length} regions ± SD`); lws.push(2.2);
      shade.push([Array.from(m, (v, k) => v - Math.sqrt(sd[k])), Array.from(m, (v, k) => v + Math.sqrt(sd[k]))]);
    } else sel.forEach(i => { ys.push(Array.from(r.rows[i], specConv)); colors.push(css(r.colors[i])); legend.push(r.labels[i]); lws.push(1.8); shade.push(null); });
    if (roi >= 0 && r.rows[roi] && !sel.includes(roi)) { ys.push(Array.from(r.rows[roi], specConv)); colors.push(pal.acc); legend.push(r.labels[roi]); lws.push(2.2); shade.push(null); }
    f._ys = ys; f._ids = sel.length ? sel.concat(roi >= 0 && !sel.includes(roi) ? [roi] : []) : [...Array(r.n).keys()].filter(i => r.counts[i]).concat([-1], roi >= 0 ? [roi] : []);
    const bands = BANDS.map(([n, a, b], k) => ({ x0: a, x1: b, color: k % 2 ? (pal.mode === 'dark' ? 'rgba(255,255,255,0.035)' : 'rgba(0,0,0,0.03)') : 'rgba(0,0,0,0)' }));
    return P.lines(ctx, w, h, pal, { xs: r.freqs, ys, colors, lws, legend, shade, view: f.view, xlabel: 'frequency (Hz)', ylabel: specYLabel(), bands, logx: false });
  },
  hover(px, py, f) {
    const L = f.L, r = S.spec; if (!L || px < L.x) return null;
    const fq = L.iX(px); let k = 0; while (k < r.freqs.length - 1 && r.freqs[k] < fq) k++;
    const yv = L.iY(py); let best = -1, bd = Infinity;
    f._ys.forEach((y, c) => { const d = Math.abs(y[k] - yv); if (d < bd && f._ids[c] >= 0) { bd = d; best = c; } });
    const id = f._ids[best]; if (id == null || id < 0) return null;
    return { html: `<span class="sw" style="background:${css(r.colors[id])}"></span><b>${esc(r.labels[id])}</b><br>${r.freqs[k].toFixed(2)} Hz · ${P.fmt(f._ys[best][k])}`, text: `${r.labels[id]}\n${r.freqs[k].toFixed(1)} Hz`,
      anchor: { space: 'data', x: r.freqs[k], y: f._ys[best][k] }, id, onHover: () => bus.set('roi', { atlas: r.req.atlas, p: id }, 'rpsd') };
  },
  click(px, py, hit) { if (hit?.id == null) return; const s = new Set(msRegions.value); s.has(hit.id) ? s.delete(hit.id) : s.add(hit.id); msRegions.set([...s]); },
  select(rg) {
    if (!rg?.x || !S.spec) return UI.inspectSelection?.(null);
    const r = S.spec, use = (msRegions.value.length ? msRegions.value : [...Array(r.n).keys()]).filter(i => r.counts[i]);
    const df = r.freqs[1] - r.freqs[0];
    const pw = use.map(i => r.rows[i].reduce((a, v, k) => a + (r.freqs[k] >= rg.x[0] && r.freqs[k] <= rg.x[1] ? v * df : 0), 0));
    const top = use.map((i, k) => [pw[k], i]).sort((a, b) => b[0] - a[0]).slice(0, 5);
    UI.inspectSelection?.(`band ${rg.x[0].toFixed(1)}–${rg.x[1].toFixed(1)} Hz · ${use.length} regions<br>strongest: ${top.map(([v, i]) => `${esc(r.labels[i])} (${P.fmt(v)})`).join(', ')}`);
  },
  csv() { const r = S.spec; return csvRows(['freq_hz', ...r.labels], r.freqs.map((fq, k) => [fq, ...r.rows.map(y => y[k].toExponential(5))])); },
  json() { const r = S.spec; return { atlas: S.atlasCache[r.req.atlas]?.name, method: r.method, unit: r.unit, request: r.req, n_segments: r.n_segments, peak_alpha_hz: r.peak_alpha, band_power: r.band_power, labels: r.labels }; },
});
$('sp-scale').addEventListener('change', () => { fRpsd.view = { x: null, y: null }; fRpsd.redraw(); });
function renderSpecTable() {
  const r = S.spec; if (!r) return;
  $('sp-note').textContent = `${S.atlasCache[r.req.atlas]?.name || ''} · relative band power (%)`;
  const rows = [...Array(r.n).keys()].filter(i => r.counts[i]);
  $('sp-table').innerHTML = table(['region', ...BANDS.map(b => b[0]), 'α peak'], rows.map(i => [`<span class="swatch" style="background:${css(r.colors[i])}"></span>${esc(r.labels[i])}`,
    ...r.band_power[i].map(v => (100 * v / (r.total[i] || 1)).toFixed(1)), r.peak_alpha[i] != null ? r.peak_alpha[i].toFixed(1) + ' Hz' : '–']), { num: [1, 2, 3, 4, 5, 6], rowAttr: (k) => `data-p="${rows[k]}"` });
  bindRoiRows($('sp-table'), r.req.atlas, (p) => { const s = new Set(msRegions.value); s.has(p) ? s.delete(p) : s.add(p); msRegions.set([...s]); });
  highlightSpecRows();
}
function highlightSpecRows() { const s = new Set(msRegions.value); $('sp-table').querySelectorAll('tr[data-p]').forEach(tr => tr.classList.toggle('on', s.has(+tr.dataset.p))); }
const bandIdx = () => BANDS.findIndex(b => `${b[1]},${b[2]}` === $('sp-band').value);
const fFlatBand = flatFigure($('f-band-flat'), {
  id: 'band-flat', section: 'source', title: 'Band power', subtitle: 'mean of each region in the chosen band',
  empty: 'Compute region spectra in the Inspector to see band power on the flat map.',
  ready: () => !!S.spec && !!S.flat[S.spec.req.atlas] && (S.flat[S.spec.req.atlas].views?.length > 0),
  data: () => {
    const r = S.spec; if (!r) return null; const b = Math.max(0, bandIdx()), rel = $('sp-rel').value === 'rel';
    const values = Float32Array.from(r.band_power.map((v, i) => rel ? v[b] / (r.total[i] || 1) * 100 : v[b]));
    return { atlas: r.req.atlas, views: S.flat[r.req.atlas].views, colors: S.atlasCache[r.req.atlas].colors, mode: 'value', values, cmap: 'magma', hi: roiOf(r.req.atlas), unit: rel ? '%' : r.unit, valueLabel: `${BANDS[b][0]} ${rel ? 'relative' : ''} power` };
  },
});

// source band-power map (cortex + volume sources) and source PSDs
const fBandmap = fig3d($('f-bandmap'), {
  id: 'band-map', quad: true, section: 'source', title: 'Band power', subtitle: 'click a point for its spectrum', height: 420,
  empty: 'Compute a source band-power map in the Inspector to see it in 3D.',
  ready: () => !!S.bandMap,
  hover(px, py, fig) {
    const b = S.bandMap; if (!b || !S.bandMeshes) return null;
    const hit = fig.scene.pick(px, py, S.bandMeshes); if (!hit) return null;
    const k = S.bandMeshes.indexOf(hit.object);
    const src = hit.instanceId != null ? S.volSrc.n_surf + hit.instanceId : S.surf[k ? 'rh' : 'lh'].map[hit.vertex];
    const v = b.vals[src];
    return { html: `source ${src}${src >= (S.volSrc?.n_surf ?? Infinity) ? ' (volume)' : ''}<br>${P.fmt(v)} ${b.unit}`, text: `${P.fmt(v)} ${b.unit}`, anchor: { space: '3d', p: hit.point }, src };
  },
  click(px, py, hit) { if (hit?.src != null) addSourcePsd(hit.src); },
});
const bandFaces = pair('band', { solid: fBandmap, flat: fFlatBand });
const fSrcPsd = new Figure($('f-srcpsd'), {
  id: 'source-psd', section: 'source', title: 'Source spectra', subtitle: 'click sources on the band-power map (up to 8)', zoom: 'xy', height: 300,
  empty: 'Click a source on the band-power map to see its spectrum.',
  ready: () => S.srcPsd.length > 0,
  render(ctx, w, h, f, pal) {
    const xs = S.srcPsd[0].freqs;
    return P.lines(ctx, w, h, pal, { xs, ys: S.srcPsd.map(s => s.psd.map(specConv)), colors: S.srcPsd.map((_, i) => pal.series[i % pal.series.length]), lw: 1.8,
      legend: S.srcPsd.map(s => `#${s.src}${s.volume ? ' (vol)' : ''} · ${s.pos.map(x => x.toFixed(0)).join(', ')} mm`), view: f.view, xlabel: 'frequency (Hz)', ylabel: specYLabel() });
  },
  csv() { return csvRows(['freq_hz', ...S.srcPsd.map(s => 'src' + s.src)], S.srcPsd[0].freqs.map((fq, k) => [fq, ...S.srcPsd.map(s => s.psd[k])])); },
});
fSrcPsd.extra.innerHTML = '<button class="btn small" id="sp-clear">clear</button>';
fBandmap.extra.innerHTML = '<label class="check small"><input id="sp-xray" type="checkbox" checked> see-through cortex (deep sources)</label><select id="bm-view"><option value="lat-l">left</option><option value="lat-r">right</option><option value="top">top</option><option value="bottom">bottom</option><option value="front">front</option><option value="back">back</option></select>';
$('bm-view').onchange = () => fBandmap.scene.view($('bm-view').value);
$('sp-xray').onchange = () => { if (S.bandMap) { const op = S.bandMap.mixed && $('sp-xray').checked ? 0.4 : 1; S.bandMeshes.slice(0, 2).forEach(m => { m.material.opacity = op; m.material.transparent = op < 1; m.material.depthWrite = op >= 1; m.material.needsUpdate = true; }); fBandmap.scene.dirty = true; } };
$('sp-clear').onclick = () => { S.srcPsd = []; fSrcPsd.redraw(); };
async function addSourcePsd(src) {
  const req = S.bandMap?.req || specReq();
  const r = JSON.parse(await eng.call('source_psd', [src, JSON.stringify(req)]));
  S.srcPsd = S.srcPsd.filter(x => x.src !== src).concat([r]).slice(-8);
  fSrcPsd.view = { x: null, y: null }; fSrcPsd.redraw();
}
export async function runBandMap(req = null) {
  if (!S.surf.lh) throw new Error('build the anatomy first (step 4)');
  if (!S.trans) { toast('Running automatic coregistration first'); await runCoreg(); }
  const [lo, hi] = $('sp-band').value.split(',').map(Number);
  req = req || specReq({ band: [lo, hi], total: [1, 45], mixed: !!S.volSrc });
  const r = await job('source band power', () => eng.json('source_band_power', [JSON.stringify(req)]));
  record('band_map', req);
  const rel = $('sp-rel').value === 'rel';
  const vals = rel ? Float32Array.from(r.relative, v => v * 100) : Float32Array.from(r.power);
  let vmax = 0; for (let s = 0; s < vals.length; s++) vmax = Math.max(vmax, vals[s]);
  S.bandMap = { ...r, req, vals, vmax, unit: rel ? '% of 1–45 Hz' : (req.inverse === 'MNE' ? 'A²m²' : 'a.u.') };
  const THREE = await import('three');
  const grp = new THREE.Group();
  S.bandMeshes = ['lh', 'rh'].map(h => {
    const n = S.surf[h].conv.length, c = new Float32Array(n * 3), map = S.surf[h].map, conv = S.surf[h].conv;
    for (let v = 0; v < n; v++) { const t = vals[map[v]] / (vmax || 1), g = 0.6 - 0.28 * conv[v], col = cmaps.magma(0.08 + 0.92 * t), w = 0.45 + 0.55 * t; for (let d = 0; d < 3; d++) c[v * 3 + d] = (1 - w) * g + w * col[d] / 255; }
    const xr = r.mixed && $('sp-xray')?.checked !== false;
    const m = meshFrom(S.surf[h].pos, S.surf[h].nrm, S.surf[h].idx, { colors: c, opacity: xr ? 0.4 : 1 }); grp.add(m); return m;
  });
  if (r.mixed && S.volSrc) {
    const rr = S.volSrc.rr, pts = [];
    for (let s = 0; s < rr.length / 3; s++) { const t = vals[S.volSrc.n_surf + s] / (vmax || 1); pts.push(Object.assign([rr[s * 3], rr[s * 3 + 1], rr[s * 3 + 2]], { color: cmaps.magma(0.08 + 0.92 * t).map(x => x / 255) })); }
    const im = points(pts, 0xffffff, 2.1); grp.add(im); S.bandMeshes.push(im);
  }
  fBandmap.scene.set('band', grp);
  if (!fBandmap._viewed) { fBandmap.scene.view('lat-l'); fBandmap._viewed = true; }
  fBandmap.host.querySelector('.fig-title small').textContent = `${$('sp-band').selectedOptions[0].textContent} · ${rel ? 'relative' : 'absolute'} · ${req.inverse} · max ${P.fmt(vmax)} ${S.bandMap.unit} · ${fmtMs(r.ms)}`;
  fBandmap.redraw(); fFlatBand.redraw(); bandFaces.settle();
}
$('sp-map').onclick = async () => { const b = $('sp-map'); busy(b, true); try { await runBandMap(); } catch (e) { toast(String(e.message || e), true); } finally { busy(b, false); } };
['sp-band', 'sp-rel'].forEach(id => $(id).addEventListener('change', () => { fFlatBand.redraw(); }));
$('sp-atlas').addEventListener('change', async () => { const sel = $('sp-atlas'); if (sel.value.startsWith('mni:')) sel.value = String(await ensureAtlas(sel.value)); });

// ---------------------------------------------------- linked highlighting
let roiRaf = 0;
bus.on('roi', (r, src) => {
  bus._src = src;
  if (roiRaf) return;
  roiRaf = requestAnimationFrame(() => {
    roiRaf = 0;
    paintAnatHighlight(); fFlatAtlas.redraw(); highlightRows($('atlas-table'), S.curAtlas);
    if (S.stc) { paintSource(); fSrcTc.redraw(); fFlatSrc.redraw(); highlightRows($('roi-table'), srcAtlas()); }
    if (S.conn) { fMat.redraw(); fChord.redraw(); fFlatConn.redraw(); fStrength.redraw(); highlightRows($('cn-graph'), S.conn.req.atlas); drawConnectome(); }
    if (S.spec) { fRpsd.redraw(); fFlatBand.redraw(); highlightRows($('sp-table'), S.spec.req.atlas); }
  });
});
bus.on('edge', () => { if (S.conn) { fMat.redraw(); fChord.redraw(); } });

export const figs = { fRpsd, fFlatBand, fBandmap, fSrcPsd, fSlices, fAnat, fDeep, fFlatAtlas, fCoreg, fSrc, fSrcTc, fFlatSrc, fMat, fChord, fCn3d, fFlatConn, fDyn, fStrength };
export { showAtlas, srcAtlas, curT, parcelValuesAt, buildAnatomy };
export const mriViewer = () => viewer;
