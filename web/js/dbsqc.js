// Registration QC inspector for the DBS Studio (FixeLead's QC inspector, extended): post-op -> pre-op
// co-registration and pre-op -> MNI normalisation on a common 1 mm grid. Compare modes: wipe, checkerboard,
// edge contours, red-cyan, blend and flicker; template vs patient structure outlines, lead overlay, warp
// magnitude, caliper; per-slice NCC and edge distance; scorecard with the engine's metrics (session_dbs_qc.rs).
import { $, eng, esc, toast, job } from './core.js';
import { download } from './fig.js';

export const qcBadge = (s) => s ? `<span class="qc-badge ${s}">${s === 'pass' ? '✓ pass' : s === 'check' ? '! check' : '✕ fail'}</span>` : '';

/** Minimal NIfTI-1 reader (gzip or raw): {dims, affine (4x4 rows), data}. */
export async function loadNifti(bytes) {
  let b = bytes;
  if (b[0] === 0x1f && b[1] === 0x8b) b = new Uint8Array(await new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());
  const dv = new DataView(b.buffer, b.byteOffset, b.byteLength), le = dv.getInt32(0, true) === 348;
  const i16 = (o) => dv.getInt16(o, le), f32 = (o) => dv.getFloat32(o, le);
  const dims = [i16(42), i16(44), i16(46)], dt = i16(70), off = Math.round(f32(108)), n = dims[0] * dims[1] * dims[2];
  const slope = f32(112) || 1, inter = f32(116) || 0;
  const affine = [0, 1, 2].map(r => [0, 1, 2, 3].map(c => f32(280 + r * 16 + c * 4))).concat([[0, 0, 0, 1]]);
  let data;
  if (dt === 2 && slope === 1 && inter === 0) data = b.slice(off, off + n);
  else {
    const rd = { 2: [1, (o) => dv.getUint8(o)], 4: [2, (o) => dv.getInt16(o, le)], 512: [2, (o) => dv.getUint16(o, le)], 8: [4, (o) => dv.getInt32(o, le)], 16: [4, (o) => dv.getFloat32(o, le)], 64: [8, (o) => dv.getFloat64(o, le)] }[dt];
    if (!rd) throw new Error(`NIfTI datatype ${dt} not supported`);
    const raw = new Float32Array(n); let lo = Infinity, hi = -Infinity;
    for (let i = 0; i < n; i++) { const v = rd[1](off + i * rd[0]) * slope + inter; raw[i] = v; if (v < lo) lo = v; if (v > hi) hi = v; }
    data = new Uint8Array(n); const s = 255 / ((hi - lo) || 1); for (let i = 0; i < n; i++) data[i] = (raw[i] - lo) * s;
  }
  return { dims, affine, data };
}

const MODES = [
  ['wipev', 'Wipe ↔', 'Split wipe: reference left, moving right of the line (drag on the image)'],
  ['wipeh', 'Wipe ↕', 'Split wipe: reference above, moving below the line'],
  ['checker', 'Checker', 'Checkerboard of alternating reference and moving tiles'],
  ['edges', 'Edges', 'Edge contours: cyan reference, orange moving, white where they agree'],
  ['redcyan', 'Red-cyan', 'Reference in cyan, moving in red: aligned anatomy turns grey'],
  ['blend', 'Blend', 'Cross-fade between reference and moving'],
  ['flicker', 'Flicker', 'Alternate the two images twice a second'],
];
const PLANES = [['ax', 'Axial', 2], ['cor', 'Coronal', 1], ['sag', 'Sagittal', 0]];
const SIDE_HEX = { left: '#4f9bff', right: '#ff6a3d' };

let Q = null; // inspector state

/** Open the inspector. opts: {domain, D, atlas(), onMetrics(domain, q), canCt}. */
export async function openQC(opts) {
  closeQC();
  Q = { opts, domain: opts.domain, src: 'mri', mode: 'wipev', param: { wipev: 0.5, wipeh: 0.5, checker: 8, edges: 45, blend: 0.5 }, zoom: 1, contrast: 1, bright: 0,
    show: { cross: true, atlas: true, leads: true, warp: false, caliper: false }, max: null, cal: {}, flick: 0, timer: null, center: null };
  const el = document.createElement('div'); el.className = 'qc-modal'; el.id = 'qc-modal';
  el.innerHTML = `<div class="qc-shell glass">
    <header class="qc-top">
      <div class="qc-title"><b id="qc-title">Registration QC</b><small id="qc-sub"></small></div>
      <div class="seg-btns" id="qc-dom"><button class="btn small" data-d="coreg">Co-registration</button><button class="btn small" data-d="norm">Normalisation</button></div>
      <div class="seg-btns" id="qc-src" title="Which image is warped to MNI"><button class="btn small" data-s="mri">pre-op T1</button><button class="btn small" data-s="ct">post-op</button></div>
      <span id="qc-status"></span><span class="grow"></span>
      <button class="btn small ghost" id="qc-png" title="Save the three panes and the scorecard as a PNG">PNG</button>
      <button class="btn small ghost" id="qc-remeasure" title="Measure again (after Mini-WarpDrive or a new engine)">Re-measure</button>
      <button class="ex-x" id="qc-close" title="Close (Esc)">×</button>
    </header>
    <div class="qc-tools">
      <div class="seg-btns" id="qc-modes">${MODES.map(([k, l, t]) => `<button class="btn small" data-m="${k}" title="${t}">${l}</button>`).join('')}</div>
      <label class="qc-sl" id="qc-param-l"><span id="qc-param-n">position</span><input type="range" id="qc-param"><b id="qc-param-v"></b></label>
      <label class="qc-sl"><span>zoom</span><input type="range" id="qc-zoom" min="1" max="3.2" step="0.1" value="1"><b id="qc-zoom-v">1.0×</b></label>
      <label class="qc-sl"><span>contrast</span><input type="range" id="qc-con" min="0.5" max="2.5" step="0.05" value="1"><b id="qc-con-v">1.00</b></label>
      <div class="ex-chips" id="qc-show">${[['cross', 'Crosshair'], ['atlas', 'Structure outlines'], ['leads', 'Leads'], ['warp', 'Warp map'], ['caliper', 'Caliper']].map(([k, l]) => `<button data-k="${k}">${l}</button>`).join('')}</div>
    </div>
    <div class="qc-main">
      <div class="qc-panes" id="qc-panes">${PLANES.map(([k, n]) => `
        <div class="qc-pane" data-p="${k}">
          <div class="qc-ph"><b>${n}</b><span class="qc-pm" id="qc-pm-${k}"></span><button class="qc-maxb" data-max="${k}" title="Maximise">⤢</button></div>
          <div class="qc-cv"><canvas id="qc-c-${k}"></canvas><span class="qc-lr l"></span><span class="qc-lr r"></span></div>
          <input type="range" class="qc-scrub" id="qc-s-${k}" min="0" max="1" value="0"><span class="qc-sv" id="qc-sv-${k}"></span>
        </div>`).join('')}</div>
      <aside class="qc-score" id="qc-score"><p class="hint">Measuring on a 1 mm grid…</p></aside>
    </div>
    <footer class="qc-foot" id="qc-foot"></footer>
  </div>`;
  document.body.appendChild(el);
  requestAnimationFrame(() => el.classList.add('on'));
  wire();
  await measure();
}
export function closeQC() {
  if (!Q) return;
  clearInterval(Q.timer); document.removeEventListener('keydown', Q.onKey);
  $('qc-modal')?.remove(); Q = null;
}

async function measure() {
  const { D, onMetrics } = Q.opts, dom = Q.domain;
  syncHeader();
  $('qc-score').innerHTML = '<p class="hint">Measuring on a 1 mm grid…</p>';
  try {
    const q = await job(`${dom === 'norm' ? 'Normalisation' : 'Co-registration'} QC (1 mm)`, () => eng.json('dbs_qc', [dom, Q.src, true]));
    if (!Q || Q.domain !== dom) return;
    const get = async (n) => { try { return await eng.call('dbs_qc_volume', [n]); } catch (_) { return null; } };
    const [ref, mov, warp, refLab, movLab] = await Promise.all(['ref', 'mov', 'warp', 'ref_lab', 'mov_lab'].map(get));
    Q.q = q; Q.v = { ref, mov, warp, refLab, movLab }; Q.g = q.grid;
    const [nx, ny, nz] = q.grid.shape;
    Q.idx = Q.center ? toIdx(Q.center) : defaultCenter(D, dom) ?? [nx >> 1, ny >> 1, nz >> 1];
    Q.idx = Q.idx.map((v, a) => Math.max(0, Math.min(q.grid.shape[a] - 1, v)));
    Q.edgeCache = {};
    if (dom === 'norm' || Q.src === 'mri') onMetrics?.(dom, q);
    syncHeader(); renderScore(); drawAll();
  } catch (e) { $('qc-score').innerHTML = `<p class="hint">QC failed: ${esc(e.message || e)}</p>`; }
}
/** Start at the leads (or the subcortical box), not the middle of the head. */
function defaultCenter(D, dom) {
  const tips = (D.leads || []).map(l => dom === 'norm' ? l.tip.mni : l.tip.preop).filter(Boolean);
  if (tips.length) return toIdx(tips.reduce((a, p) => [a[0] + p[0] / tips.length, a[1] + p[1] / tips.length, a[2] + p[2] / tips.length], [0, 0, 0]));
  return dom === 'norm' ? toIdx([0, -14, -4]) : null;
}
const toIdx = (p) => [0, 1, 2].map(a => Math.round((p[a] - Q.g.origin[a]) / Q.g.sp));
const toWorld = (ijk) => [0, 1, 2].map(a => Q.g.origin[a] + ijk[a] * Q.g.sp);

// ---------------------------------------------------------------- slices and modes
function slice(vol, plane, idx) {
  const [nx, ny, nz] = Q.g.shape;
  if (!vol) return null;
  let w, h, out;
  if (plane === 'ax') { w = nx; h = ny; out = new Uint8Array(w * h); const k = idx[2]; for (let v = 0; v < h; v++) { const j = ny - 1 - v; for (let u = 0; u < w; u++) out[v * w + u] = vol[u + nx * (j + ny * k)]; } }
  else if (plane === 'cor') { w = nx; h = nz; out = new Uint8Array(w * h); const j = idx[1]; for (let v = 0; v < h; v++) { const k = nz - 1 - v; for (let u = 0; u < w; u++) out[v * w + u] = vol[u + nx * (j + ny * k)]; } }
  else { w = ny; h = nz; out = new Uint8Array(w * h); const i = idx[0]; for (let v = 0; v < h; v++) { const k = nz - 1 - v; for (let u = 0; u < w; u++) out[v * w + u] = vol[i + nx * (u + ny * k)]; } }
  return { w, h, d: out };
}
/** image (u, v) of a world point in a plane, and its distance from the slice (mm). */
function project(plane, p) {
  const [nx, ny, nz] = Q.g.shape, f = [0, 1, 2].map(a => (p[a] - Q.g.origin[a]) / Q.g.sp);
  if (plane === 'ax') return [f[0], ny - 1 - f[1], Math.abs(f[2] - Q.idx[2]) * Q.g.sp];
  if (plane === 'cor') return [f[0], nz - 1 - f[2], Math.abs(f[1] - Q.idx[1]) * Q.g.sp];
  return [f[1], nz - 1 - f[2], Math.abs(f[0] - Q.idx[0]) * Q.g.sp];
}
function unproject(plane, u, v) {
  const [, ny, nz] = Q.g.shape, i = [...Q.idx];
  if (plane === 'ax') { i[0] = u; i[1] = ny - 1 - v; } else if (plane === 'cor') { i[0] = u; i[2] = nz - 1 - v; } else { i[1] = u; i[2] = nz - 1 - v; }
  return i.map((x, a) => Math.max(0, Math.min(Q.g.shape[a] - 1, Math.round(x))));
}
function sobel(s) {
  const { w, h, d } = s, m = new Float32Array(w * h);
  for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
    const o = y * w + x;
    const gx = -d[o - w - 1] - 2 * d[o - 1] - d[o + w - 1] + d[o - w + 1] + 2 * d[o + 1] + d[o + w + 1];
    const gy = -d[o - w - 1] - 2 * d[o - w] - d[o - w + 1] + d[o + w - 1] + 2 * d[o + w] + d[o + w + 1];
    m[o] = Math.hypot(gx, gy) / 4;
  }
  return m;
}
const edgeMask = (mag, thr) => { const e = new Uint8Array(mag.length); for (let i = 0; i < mag.length; i++) e[i] = mag[i] > thr ? 1 : 0; return e; };
/** 3-4 chamfer distance to the nearest set pixel (in pixels). */
function chamfer(e, w, h) {
  const INF = 1e9, d = new Float32Array(w * h);
  for (let i = 0; i < d.length; i++) d[i] = e[i] ? 0 : INF;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const o = y * w + x; let v = d[o]; if (x > 0) v = Math.min(v, d[o - 1] + 3); if (y > 0) { v = Math.min(v, d[o - w] + 3); if (x > 0) v = Math.min(v, d[o - w - 1] + 4); if (x < w - 1) v = Math.min(v, d[o - w + 1] + 4); } d[o] = v; }
  for (let y = h - 1; y >= 0; y--) for (let x = w - 1; x >= 0; x--) { const o = y * w + x; let v = d[o]; if (x < w - 1) v = Math.min(v, d[o + 1] + 3); if (y < h - 1) { v = Math.min(v, d[o + w] + 3); if (x < w - 1) v = Math.min(v, d[o + w + 1] + 4); if (x > 0) v = Math.min(v, d[o + w - 1] + 4); } d[o] = v; }
  for (let i = 0; i < d.length; i++) d[i] /= 3;
  return d;
}
function sliceMetrics(a, b) {
  let n = 0, sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0;
  for (let i = 0; i < a.d.length; i++) { const x = a.d[i], y = b.d[i]; if (x < 12 && y < 12) continue; n++; sa += x; sb += y; saa += x * x; sbb += y * y; sab += x * y; }
  const ncc = n > 50 ? (sab - sa * sb / n) / Math.sqrt(Math.max(1e-9, (saa - sa * sa / n) * (sbb - sb * sb / n))) : NaN;
  const thr = Q.param.edges, ea = edgeMask(sobel(a), thr), eb = edgeMask(sobel(b), thr), dt = chamfer(ea, a.w, a.h);
  let s = 0, m = 0; for (let i = 0; i < eb.length; i++) if (eb[i]) { s += dt[i]; m++; }
  return { ncc, edge: m > 20 ? s / m * Q.g.sp : NaN, ea, eb };
}
const HEAT = (t) => { // inferno-like
  const c = [[0, 0, 4], [87, 16, 110], [188, 55, 84], [249, 142, 9], [252, 255, 164]], x = Math.max(0, Math.min(1, t)) * 4, i = Math.min(3, Math.floor(x)), f = x - i;
  return c[i].map((v, k) => v + (c[i + 1][k] - v) * f);
};
function compose(plane) {
  const A = slice(Q.v.ref, plane, Q.idx), B = slice(Q.v.mov, plane, Q.idx);
  if (!A || !B) return null;
  const { w, h } = A, img = new ImageData(w, h), px = img.data, con = Q.contrast;
  const tone = (v) => Math.max(0, Math.min(255, (v - 128) * con + 128 + Q.bright));
  const met = sliceMetrics(A, B);
  const mode = Q.mode, p = Q.param[mode];
  const both = mode === 'edges' ? chamfer(met.ea, w, h) : null;
  const W = Q.show.warp && Q.v.warp ? slice(Q.v.warp, plane, Q.idx) : null;
  for (let v = 0; v < h; v++) for (let u = 0; u < w; u++) {
    const o = v * w + u, a = tone(A.d[o]), b = tone(B.d[o]);
    let r, g, bl;
    if (mode === 'wipev' || mode === 'wipeh') { const t = mode === 'wipev' ? u < p * w : v < p * h; r = g = bl = t ? a : b; }
    else if (mode === 'checker') { const c = Math.max(4, Math.round(Math.max(w, h) / p)); r = g = bl = ((Math.floor(u / c) + Math.floor(v / c)) & 1) ? b : a; }
    else if (mode === 'redcyan') { r = b; g = a; bl = a; }
    else if (mode === 'blend') { r = g = bl = a * (1 - p) + b * p; }
    else if (mode === 'flicker') { r = g = bl = Q.flick ? b : a; }
    else { // edges on a dimmed reference
      r = g = bl = a * 0.42;
      if (met.eb[o]) { if (both[o] <= 1.01) { r = g = bl = 255; } else { r = 255; g = 150; bl = 40; } }
      else if (met.ea[o]) { r = 40; g = 220; bl = 255; }
    }
    if (W) { const t = W.d[o] / 255; if (t > 0.02) { const c = HEAT(t), al = 0.55 * Math.min(1, t * 2.5); r = r * (1 - al) + c[0] * al; g = g * (1 - al) + c[1] * al; bl = bl * (1 - al) + c[2] * al; } }
    const q = o * 4; px[q] = r; px[q + 1] = g; px[q + 2] = bl; px[q + 3] = 255;
  }
  // structure outlines: template labels (cyan) vs the patient's segmentation through the warp (orange)
  if (Q.show.atlas && Q.v.refLab && Q.v.movLab) {
    const RL = slice(Q.v.refLab, plane, Q.idx), ML = slice(Q.v.movLab, plane, Q.idx);
    const edge = (L, o, u, v) => L.d[o] && ((u > 0 && L.d[o - 1] !== L.d[o]) || (u < w - 1 && L.d[o + 1] !== L.d[o]) || (v > 0 && L.d[o - w] !== L.d[o]) || (v < h - 1 && L.d[o + w] !== L.d[o]));
    for (let v = 0; v < h; v++) for (let u = 0; u < w; u++) {
      const o = v * w + u, q = o * 4;
      if (edge(ML, o, u, v)) { px[q] = 255; px[q + 1] = 170; px[q + 2] = 60; }
      if (edge(RL, o, u, v)) { px[q] = 90; px[q + 1] = 230; px[q + 2] = 255; }
    }
  }
  return { img, w, h, met };
}
function drawPane(plane) {
  const cv = $('qc-c-' + plane); if (!cv || !Q.v) return;
  const host = cv.parentElement, W = host.clientWidth, H = host.clientHeight, dpr = devicePixelRatio || 1;
  cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); cv.style.width = W + 'px'; cv.style.height = H + 'px';
  const ctx = cv.getContext('2d'); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = '#03060f'; ctx.fillRect(0, 0, W, H);
  const C = compose(plane); if (!C) return;
  const off = document.createElement('canvas'); off.width = C.w; off.height = C.h; off.getContext('2d').putImageData(C.img, 0, 0);
  // fit, then zoom around the crosshair
  const s0 = Math.min(W / C.w, H / C.h), s = s0 * Q.zoom;
  const [cu, cv0] = project(plane, toWorld(Q.idx));
  let ox = W / 2 - (Q.zoom > 1 ? cu : C.w / 2) * s, oy = H / 2 - (Q.zoom > 1 ? cv0 : C.h / 2) * s;
  if (Q.zoom > 1) { ox = Math.min(0, Math.max(W - C.w * s, ox)); oy = Math.min(0, Math.max(H - C.h * s, oy)); }
  ctx.imageSmoothingEnabled = true; ctx.drawImage(off, ox, oy, C.w * s, C.h * s);
  Q.view = Q.view || {}; Q.view[plane] = { ox, oy, s, w: C.w, h: C.h };
  const P = (u, v) => [ox + (u + 0.5) * s, oy + (v + 0.5) * s];
  // wipe line
  if (Q.mode === 'wipev' || Q.mode === 'wipeh') {
    ctx.strokeStyle = 'rgba(255,210,74,.9)'; ctx.lineWidth = 1.5; ctx.beginPath();
    if (Q.mode === 'wipev') { const x = ox + Q.param.wipev * C.w * s; ctx.moveTo(x, oy); ctx.lineTo(x, oy + C.h * s); } else { const y = oy + Q.param.wipeh * C.h * s; ctx.moveTo(ox, y); ctx.lineTo(ox + C.w * s, y); }
    ctx.stroke();
  }
  if (Q.show.cross) {
    const [x, y] = P(cu, cv0);
    ctx.strokeStyle = 'rgba(120,200,255,.55)'; ctx.lineWidth = 1; ctx.setLineDash([4, 4]); ctx.beginPath();
    ctx.moveTo(x, oy); ctx.lineTo(x, oy + C.h * s); ctx.moveTo(ox, y); ctx.lineTo(ox + C.w * s, y); ctx.stroke(); ctx.setLineDash([]);
  }
  if (Q.show.leads) drawLeads(ctx, plane, P, s);
  // caliper
  const cal = Q.cal[plane];
  if (cal?.a) {
    const [x1, y1] = P(...cal.a), b = cal.b || cal.hover;
    ctx.fillStyle = '#ffd24a'; ctx.beginPath(); ctx.arc(x1, y1, 3, 0, 7); ctx.fill();
    if (b) {
      const [x2, y2] = P(...b), d = Math.hypot(b[0] - cal.a[0], b[1] - cal.a[1]) * Q.g.sp;
      ctx.strokeStyle = '#ffd24a'; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
      ctx.beginPath(); ctx.arc(x2, y2, 3, 0, 7); ctx.fill();
      ctx.font = '600 12px system-ui'; ctx.fillStyle = '#fff'; ctx.strokeStyle = 'rgba(0,0,0,.7)'; ctx.lineWidth = 3;
      const t = `${d.toFixed(1)} mm`; ctx.strokeText(t, (x1 + x2) / 2 + 6, (y1 + y2) / 2 - 6); ctx.fillText(t, (x1 + x2) / 2 + 6, (y1 + y2) / 2 - 6);
    }
  }
  // orientation labels and slice position
  const host2 = cv.parentElement;
  host2.querySelector('.qc-lr.l').textContent = plane === 'sag' ? 'P' : 'L'; host2.querySelector('.qc-lr.r').textContent = plane === 'sag' ? 'A' : 'R';
  const wpos = toWorld(Q.idx), a = PLANES.find(x => x[0] === plane)[2];
  $('qc-sv-' + plane).textContent = `${'xyz'[a]} = ${wpos[a].toFixed(0)} mm`;
  const sc = $('qc-s-' + plane); sc.max = Q.g.shape[a] - 1; sc.value = Q.idx[a];
  $('qc-pm-' + plane).innerHTML = `NCC <b>${isFinite(C.met.ncc) ? C.met.ncc.toFixed(3) : '–'}</b> · edge Δ <b>${isFinite(C.met.edge) ? C.met.edge.toFixed(2) + ' mm' : '–'}</b>`;
}
function drawLeads(ctx, plane, P, s) {
  const D = Q.opts.D, sp = Q.domain === 'norm' ? 'mni' : 'preop';
  for (const l of D.leads || []) {
    const tip = l.tip[sp], ent = l.entry[sp]; if (!tip || !ent) continue;
    const a = project(plane, tip), b = project(plane, ent), col = SIDE_HEX[l.side];
    const [x1, y1] = P(a[0], a[1]), [x2, y2] = P(b[0], b[1]);
    ctx.strokeStyle = col; ctx.globalAlpha = 0.6; ctx.lineWidth = 1.5; ctx.setLineDash([5, 3]); ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke(); ctx.setLineDash([]); ctx.globalAlpha = 1;
    for (const c of l.contacts) {
      const p = c[sp]; if (!p) continue;
      const [u, v, dz] = project(plane, p); if (dz > 4) continue;
      const [x, y] = P(u, v), r = Math.max(2, 0.65 * s / Q.g.sp * 1.2);
      ctx.fillStyle = col; ctx.globalAlpha = 1 - dz / 5; ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.fill(); ctx.globalAlpha = 1;
      ctx.strokeStyle = '#fff'; ctx.lineWidth = 0.8; ctx.stroke();
    }
  }
}
function drawAll() {
  if (!Q?.v) return;
  for (const [p] of PLANES) drawPane(p);
}

// ---------------------------------------------------------------- scorecard
function spark(prof, step, color) {
  const n = prof.length, W = 120, H = 34, mn = Math.min(...prof), mx = Math.max(...prof), k = (n - 1) / 2;
  const pts = prof.map((v, i) => `${(i / (n - 1) * W).toFixed(1)},${(H - 3 - (v - mn) / ((mx - mn) || 1) * (H - 8)).toFixed(1)}`).join(' ');
  const best = prof.indexOf(mx);
  return `<svg viewBox="0 0 ${W} ${H}" class="qc-spark"><line x1="${W / 2}" y1="0" x2="${W / 2}" y2="${H}" class="z"/><polyline points="${pts}" style="stroke:${color}"/><circle cx="${(best / (n - 1) * W).toFixed(1)}" cy="${(H - 3 - (mx - mn) / ((mx - mn) || 1) * (H - 8)).toFixed(1)}" r="2.5" style="fill:${color}"/><text x="2" y="${H - 1}">−${(k * step).toFixed(0)}</text><text x="${W - 2}" y="${H - 1}" text-anchor="end">+${(k * step).toFixed(0)} mm</text></svg>`;
}
const kvr = (k, v, tip = '') => `<div class="ex-kv"${tip ? ` title="${esc(tip)}"` : ''}><span>${k}</span><b>${v}</b></div>`;
function renderScore() {
  const q = Q.q, norm = Q.domain === 'norm';
  const R = norm ? q.residual_subcortex : q.residual;
  const rows = norm ? [
    kvr('NMI (whole brain)', q.nmi.toFixed(3)), kvr('NCC whole / subcortical', `${q.ncc.toFixed(3)} / ${q.ncc_subcortex.toFixed(3)}`, 'Subcortical box |x| ≤ 32, y −45…25, z −30…22 mm'),
    kvr('residual shift (subcortex)', `${R.magnitude_mm.toFixed(2)} mm`, 'Translation that would still raise NMI; near 0 when the registration is at the optimum'),
    kvr('residual (whole brain)', `${q.residual.magnitude_mm.toFixed(2)} mm`),
    kvr('edge distance (mean / HD95)', `${q.edges.mean_mm.toFixed(2)} / ${q.edges.hd95_mm.toFixed(2)} mm`, 'Template vs patient edges: shown, not graded (different brains)'),
    q.brain_dice != null ? kvr('brain-mask Dice', q.brain_dice.toFixed(3)) : '',
    kvr('Jacobian median [p1, p99]', `${q.jacobian.median.toFixed(2)} [${q.jacobian.p1.toFixed(2)}, ${q.jacobian.p99.toFixed(2)}]`),
    kvr('folding (det J ≤ 0)', `${q.jacobian.folding_pct.toFixed(3)}%`),
    kvr('warp beyond affine', `mean ${q.warp_mean_mm.toFixed(1)} · max ${q.warp_max_mm.toFixed(1)} mm`),
  ] : [
    kvr('NMI header → registered', `${q.nmi_header.toFixed(3)} → <span class="${q.nmi > q.nmi_header ? 'up' : 'down'}">${q.nmi.toFixed(3)}</span>`),
    kvr('NCC', q.ncc.toFixed(3)),
    kvr('residual shift', `${R.magnitude_mm.toFixed(2)} mm`, 'Translation that would still raise NMI; near 0 when the registration is at the optimum'),
    kvr('edge distance (mean / HD95)', `${q.edges.mean_mm.toFixed(2)} / ${q.edges.hd95_mm.toFixed(2)} mm`, q.src === 'ct' ? 'CT and T1 edges mark different boundaries: shown, not graded' : ''),
    kvr('edges within 2 mm', `${q.edges.within_2mm_pct.toFixed(0)}%`),
    kvr('rotation (x, y, z)', q.rotation_deg.map(v => v.toFixed(1)).join(', ') + '°'),
    kvr('translation', q.translation_mm.map(v => v.toFixed(1)).join(', ') + ' mm'),
    kvr('model', q.nonlinear ? 'nonlinear' : 'rigid'),
  ];
  const dice = norm && q.dice?.length ? `<h4>Deep structures <small>Dice · centroid Δ</small></h4><table class="qc-dice">${q.dice.map(d => `<tr><td>${esc(d.name)}</td><td><i style="width:${(d.dice * 60).toFixed(0)}px;background:${d.dice >= 0.7 ? '#34d399' : d.dice >= 0.6 ? '#fbbf24' : '#f87171'}"></i>${d.dice.toFixed(3)}</td><td>${d.centroid_mm.toFixed(1)} mm</td></tr>`).join('')}<tr class="mean"><td>mean</td><td>${q.dice_mean.toFixed(3)}</td><td></td></tr></table>`
    : norm ? '<p class="hint">Load the patient aseg (or segment the T1 on the MRI page) for per-structure Dice against the template.</p>' : '';
  $('qc-score').innerHTML = `<div class="qc-stat ${q.status}">${qcBadge(q.status)}<span>${esc(q.mov_name)} → ${esc(q.ref_name)} · ${esc(q.method || '')}${q.refined ? ' + Mini-WarpDrive' : ''}</span></div>
    ${rows.join('')}
    <h4>Residual NMI profile <small>x · y · z</small></h4><div class="qc-sparks">${R.profiles.map((p, a) => spark(p, R.step_mm, ['#f87171', '#34d399', '#60a5fa'][a])).join('')}</div>
    <p class="hint">Peak at 0 = no translation would improve the match. Estimated shift ${R.shift_mm.map(v => v.toFixed(2)).join(', ')} mm.</p>
    ${dice}
    <p class="hint">Grades: ${norm ? 'subcortical residual ≤ 1.5 / 3 mm, folding ≤ 0.05 / 0.5 %, subcortical NCC ≥ 0.85 / 0.75, Dice ≥ 0.70 / 0.60' : 'residual ≤ 1 / 2 mm, NMI must improve on the header alignment' + (q.src === 'ct' ? '' : ', edge distance ≤ 1.2 / 2 mm')} (pass / check). Measured in ${(q.ms / 1000).toFixed(1)} s on a ${q.grid.sp} mm grid.</p>`;
  $('qc-foot').innerHTML = `<span><i class="sw" style="background:#28dcff"></i>reference: ${esc(q.ref_name)}</span><span><i class="sw" style="background:#ff9628"></i>moving: ${esc(q.mov_name)}</span>${Q.v.refLab ? '<span><i class="sw" style="background:#5ae6ff"></i>template structures</span><span><i class="sw" style="background:#ffaa3c"></i>patient structures (warped)</span>' : ''}${Q.show.warp && Q.v.warp ? `<span class="qc-heat"></span><span>warp 0 → ${q.warp_max_mm.toFixed(1)} mm</span>` : ''}<span class="grow"></span><span>click: move crosshair · wheel: scroll slices${Q.show.caliper ? ' · caliper: click two points' : ''}</span>`;
}
function syncHeader() {
  const can = Q.opts.canCt;
  $('qc-title').textContent = Q.domain === 'norm' ? 'Normalisation QC' : 'Co-registration QC';
  $('qc-sub').textContent = Q.domain === 'norm' ? (Q.src === 'ct' ? 'post-op image through co-registration + normalisation vs MNI152 template' : 'pre-op T1 warped to MNI152 vs the template') : 'post-op image resampled into the pre-op T1';
  document.querySelectorAll('#qc-dom [data-d]').forEach(b => { b.classList.toggle('on', b.dataset.d === Q.domain); b.disabled = b.dataset.d === 'coreg' ? !Q.opts.D.coreg : !Q.opts.D.norm; });
  $('qc-src').style.display = Q.domain === 'norm' ? '' : 'none';
  document.querySelectorAll('#qc-src [data-s]').forEach(b => { b.classList.toggle('on', b.dataset.s === Q.src); if (b.dataset.s === 'ct') b.disabled = !can; });
  $('qc-status').innerHTML = Q.q ? qcBadge(Q.q.status) : '';
  document.querySelectorAll('#qc-modes [data-m]').forEach(b => b.classList.toggle('on', b.dataset.m === Q.mode));
  document.querySelectorAll('#qc-show [data-k]').forEach(b => { const k = b.dataset.k; b.classList.toggle('on', Q.show[k]); if (k === 'warp') b.disabled = Q.domain !== 'norm'; if (k === 'atlas') b.disabled = Q.domain !== 'norm'; });
  syncParam();
}
function syncParam() {
  const m = Q.mode, el = $('qc-param'), lab = $('qc-param-l');
  const cfg = { wipev: ['position', 0, 1, 0.01], wipeh: ['position', 0, 1, 0.01], checker: ['tiles', 3, 14, 1], edges: ['edge threshold', 15, 110, 1], blend: ['moving', 0, 1, 0.01] }[m];
  lab.style.visibility = cfg ? '' : 'hidden';
  if (!cfg) return;
  $('qc-param-n').textContent = cfg[0]; el.min = cfg[1]; el.max = cfg[2]; el.step = cfg[3]; el.value = Q.param[m];
  $('qc-param-v').textContent = cfg[3] < 1 ? (+Q.param[m]).toFixed(2) : Q.param[m];
}

// ---------------------------------------------------------------- interaction
function wire() {
  $('qc-close').onclick = closeQC;
  $('qc-modal').addEventListener('pointerdown', (e) => { if (e.target.id === 'qc-modal') closeQC(); });
  Q.onKey = (e) => { if (e.key === 'Escape') { if (Q.max) toggleMax(Q.max); else closeQC(); } };
  document.addEventListener('keydown', Q.onKey);
  document.querySelectorAll('#qc-dom [data-d]').forEach(b => b.onclick = () => { if (Q.domain === b.dataset.d) return; Q.domain = b.dataset.d; Q.src = 'mri'; Q.center = null; Q.v = null; Q.q = null; measure(); });
  document.querySelectorAll('#qc-src [data-s]').forEach(b => b.onclick = () => { if (Q.src === b.dataset.s) return; Q.src = b.dataset.s; Q.center = toWorld(Q.idx); measure(); });
  document.querySelectorAll('#qc-modes [data-m]').forEach(b => b.onclick = () => {
    Q.mode = b.dataset.m; clearInterval(Q.timer);
    if (Q.mode === 'flicker') Q.timer = setInterval(() => { Q.flick ^= 1; drawAll(); }, 500);
    syncHeader(); drawAll();
  });
  $('qc-param').oninput = (e) => { Q.param[Q.mode] = +e.target.value; syncParam(); drawAll(); };
  $('qc-zoom').oninput = (e) => { Q.zoom = +e.target.value; $('qc-zoom-v').textContent = Q.zoom.toFixed(1) + '×'; drawAll(); };
  $('qc-con').oninput = (e) => { Q.contrast = +e.target.value; $('qc-con-v').textContent = Q.contrast.toFixed(2); drawAll(); };
  document.querySelectorAll('#qc-show [data-k]').forEach(b => b.onclick = () => { const k = b.dataset.k; Q.show[k] = !Q.show[k]; if (k === 'caliper') Q.cal = {}; syncHeader(); if (Q.q) renderScore(); drawAll(); });
  $('qc-remeasure').onclick = () => { Q.center = Q.v ? toWorld(Q.idx) : null; measure(); };
  $('qc-png').onclick = exportPng;
  document.querySelectorAll('[data-max]').forEach(b => b.onclick = () => toggleMax(b.dataset.max));
  for (const [p, , a] of PLANES) {
    const cv = $('qc-c-' + p), sc = $('qc-s-' + p);
    sc.oninput = () => { Q.idx[a] = +sc.value; drawAll(); };
    const uv = (e) => { const V = Q.view?.[p]; if (!V) return null; const r = cv.getBoundingClientRect(); return [(e.clientX - r.left - V.ox) / V.s - 0.5, (e.clientY - r.top - V.oy) / V.s - 0.5]; };
    let drag = false;
    cv.addEventListener('pointerdown', (e) => {
      const q = uv(e); if (!q) return;
      if (Q.show.caliper) { const c = Q.cal[p]; if (!c || c.b) Q.cal[p] = { a: q }; else c.b = q; drawPane(p); return; }
      if (Q.mode === 'wipev' || Q.mode === 'wipeh') { drag = true; cv.setPointerCapture(e.pointerId); setWipe(p, q); return; }
      Q.idx = unproject(p, q[0], q[1]); drawAll();
    });
    cv.addEventListener('pointermove', (e) => {
      const q = uv(e); if (!q) return;
      if (drag) { setWipe(p, q); return; }
      if (Q.show.caliper && Q.cal[p]?.a && !Q.cal[p].b) { Q.cal[p].hover = q; drawPane(p); }
    });
    cv.addEventListener('pointerup', (e) => { if (drag) { drag = false; } else if (!Q.show.caliper && (Q.mode === 'wipev' || Q.mode === 'wipeh') && e.detail === 2) { const q = uv(e); if (q) { Q.idx = unproject(p, q[0], q[1]); drawAll(); } } });
    cv.addEventListener('dblclick', (e) => { const q = uv(e); if (q) { Q.idx = unproject(p, q[0], q[1]); drawAll(); } });
    cv.addEventListener('wheel', (e) => { e.preventDefault(); Q.idx[a] = Math.max(0, Math.min(Q.g.shape[a] - 1, Q.idx[a] + (e.deltaY > 0 ? -1 : 1))); drawAll(); }, { passive: false });
  }
  new ResizeObserver(() => drawAll()).observe($('qc-panes'));
}
function setWipe(p, q) {
  const V = Q.view[p];
  if (Q.mode === 'wipev') Q.param.wipev = Math.max(0, Math.min(1, (q[0] + 0.5) / V.w)); else Q.param.wipeh = Math.max(0, Math.min(1, (q[1] + 0.5) / V.h));
  syncParam(); drawAll();
}
function toggleMax(p) {
  Q.max = Q.max === p ? null : p;
  $('qc-panes').classList.toggle('maxed', !!Q.max);
  document.querySelectorAll('.qc-pane').forEach(el => el.classList.toggle('big', el.dataset.p === Q.max));
  requestAnimationFrame(drawAll);
}
function exportPng() {
  if (!Q?.q) return;
  const cvs = PLANES.map(([p]) => $('qc-c-' + p)), w = cvs.reduce((a, c) => a + c.width, 0), h = Math.max(...cvs.map(c => c.height));
  const head = 70, out = document.createElement('canvas'); out.width = w; out.height = h + head;
  const g = out.getContext('2d'); g.fillStyle = '#03060f'; g.fillRect(0, 0, out.width, out.height);
  let x = 0; for (const c of cvs) { g.drawImage(c, x, head); x += c.width; }
  const q = Q.q, R = Q.domain === 'norm' ? q.residual_subcortex : q.residual;
  g.fillStyle = '#e8eefc'; g.font = `600 ${Math.round(18 * devicePixelRatio)}px system-ui`;
  g.fillText(`${Q.domain === 'norm' ? 'Normalisation' : 'Co-registration'} QC · ${q.mov_name} → ${q.ref_name} · ${q.method} · ${q.status.toUpperCase()}`, 14, 28 * devicePixelRatio / 1.2);
  g.font = `${Math.round(13 * devicePixelRatio)}px system-ui`; g.fillStyle = '#9fb0d6';
  const m = Q.domain === 'norm' ? `NCC sub ${q.ncc_subcortex.toFixed(3)} · residual ${R.magnitude_mm.toFixed(2)} mm · folding ${q.jacobian.folding_pct.toFixed(3)}%${q.dice_mean != null ? ` · Dice ${q.dice_mean.toFixed(3)}` : ''} · mode ${Q.mode}`
    : `NMI ${q.nmi_header.toFixed(3)} → ${q.nmi.toFixed(3)} · residual ${R.magnitude_mm.toFixed(2)} mm · edges ${q.edges.mean_mm.toFixed(2)} mm · mode ${Q.mode}`;
  g.fillText(m, 14, 54 * devicePixelRatio / 1.2);
  out.toBlob(b => download(`fixelmeg-dbs-qc-${Q.domain}.png`, b, 'image/png'));
  toast('QC panes saved as PNG', 'ok');
}
