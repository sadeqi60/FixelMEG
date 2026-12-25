// Flat cortical maps: lateral and medial views of both hemispheres, computed
// in Rust from the subject's own surfaces (crates/fxcore/src/flatmap.rs) and
// filled with atlas colors or any per-ROI value.
import { cmaps, css } from './theme.js';
import { colorbar, fmt } from './plots.js';

const ORDER = ['lh-lateral', 'rh-lateral', 'lh-medial', 'rh-medial'];
const NAMES = { 'lh-lateral': 'Left · lateral', 'rh-lateral': 'Right · lateral', 'lh-medial': 'Left · medial', 'rh-medial': 'Right · medial' };

function inLoops(loops, x, y) {
  let inside = false;
  for (const l of loops) {
    for (let i = 0, j = l.length - 2; i < l.length; j = i, i += 2) {
      const xi = l[i], yi = l[i + 1], xj = l[j], yj = l[j + 1];
      if ((yi > y) !== (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi) inside = !inside;
    }
  }
  return inside;
}

function trace(ctx, loops, ox, oy, s) {
  ctx.beginPath();
  for (const l of loops) {
    // smooth closed loop with quadratic curves through edge midpoints
    const n = l.length / 2;
    if (n < 3) continue;
    const P = (k) => [ox + l[(2 * ((k + n) % n))] * s, oy + l[(2 * ((k + n) % n)) + 1] * s];
    const m0 = P(0), m1 = P(1);
    ctx.moveTo((m0[0] + m1[0]) / 2, (m0[1] + m1[1]) / 2);
    for (let k = 1; k <= n; k++) {
      const a = P(k), b = P(k + 1);
      ctx.quadraticCurveTo(a[0], a[1], (a[0] + b[0]) / 2, (a[1] + b[1]) / 2);
    }
    ctx.closePath();
  }
}

/** Color scale of a value map: its maximum, its color map, and value -> [r, g, b] (null below threshold). */
export function flatScale(d) {
  let vmax = d.vmax || 0;
  if (d.values && !vmax) for (const v of d.values) if (isFinite(v)) vmax = Math.max(vmax, Math.abs(v));
  vmax = vmax || 1;
  const cmap = cmaps[d.cmap || (d.signed ? 'ufdiv' : 'ufheat')];
  const color = (v) => { const a = Math.abs(v) / vmax; return v == null || !isFinite(v) || a < (d.thr || 0) ? null : d.signed ? cmap(0.5 + 0.5 * v / vmax) : cmap(0.12 + 0.88 * a); };
  return { vmax, cmap, color };
}

/**
 * d: { views, labels, colors, values (Float array per parcel or null), signed, vmax, thr,
 *      hi (parcel), mode: 'atlas'|'value', unit, cmap }
 */
export function drawFlat(ctx, w, h, pal, d) {
  const views = ORDER.map(id => d.views.find(v => v.id === id)).filter(Boolean);
  if (!views.length) return null;
  const cbh = d.mode === 'value' ? 36 : 6;
  const gap = 18; let colW = (w - gap * 3) / 2;
  const rows = [[views[0], views[1]], [views[2], views[3]]];
  const rowH = rows.map(r => Math.max(...r.filter(Boolean).map(v => v.h)));
  const maxW = Math.max(...views.map(v => v.w));
  const s = Math.min(colW / maxW, (h - cbh - gap * 2 - 28) / (rowH[0] + rowH[1]));
  colW = Math.min(colW, maxW * s + 28); // the pair stays together on a wide panel
  const left = (w - gap - 2 * colW) / 2;
  const items = [];
  const neutral = pal.neutral;
  const edge = pal.mode === 'dark' ? 'rgba(15,15,16,0.9)' : 'rgba(255,255,255,0.95)';
  const { vmax, cmap, color } = flatScale(d);
  // centred in the panel, the color bar stays at the bottom
  let y = 14 + Math.max(0, (h - cbh - gap - 28 - 14 - (rowH[0] + rowH[1]) * s) / 2);
  rows.forEach((r, ri) => {
    r.forEach((v, ci) => {
      if (!v) return;
      const ox = left + ci * (colW + gap) + (colW - v.w * s) / 2, oy = y + 14 + (rowH[ri] - v.h) * s / 2;
      ctx.fillStyle = pal.dim; ctx.font = `500 11px ${pal.font}`; ctx.textAlign = 'center'; ctx.textBaseline = 'alphabetic';
      ctx.fillText(NAMES[v.id], ox + v.w * s / 2, y + 8);
      // silhouette
      ctx.fillStyle = neutral; trace(ctx, v.silhouette, ox, oy, s); ctx.fill('evenodd');
      for (const r of v.regions) {
        let col;
        if (d.mode === 'value' && d.values) { const c = color(d.values[r.p]); col = c ? css(c) : neutral; }
        else { const c = d.colors[r.p] || [180, 180, 180]; col = typeof c === 'string' ? c : css(c); }
        ctx.fillStyle = col; trace(ctx, r.loops, ox, oy, s); ctx.fill('evenodd');
        ctx.strokeStyle = edge; ctx.lineWidth = 0.7; ctx.stroke();
      }
      for (const p of new Set([d.hi2, d.hi])) {
        const r = p >= 0 && v.regions.find(x => x.p === p);
        if (r) { ctx.strokeStyle = pal.acc; ctx.lineWidth = p === d.hi ? 2.4 : 1.4; trace(ctx, r.loops, ox, oy, s); ctx.stroke(); }
      }
      items.push({ v, ox, oy, s });
    });
    y += rowH[ri] * s + gap + 14;
  });
  if (d.mode === 'value') {
    if (d.signed) colorbar(ctx, w / 2 - 90, h - 26, 180, 8, cmap, -vmax, vmax, d.unit || '', pal);
    else colorbar(ctx, w / 2 - 90, h - 26, 180, 8, (t) => cmap(0.12 + 0.88 * t), 0, vmax, d.unit || '', pal);
  }
  return { kind: 'flat', items, vmax };
}

/** Parcel under a figure-space point, or -1. */
export function flatHit(L, x, y) {
  if (!L) return -1;
  for (const it of L.items) {
    const lx = (x - it.ox) / it.s, ly = (y - it.oy) / it.s;
    if (lx < 0 || ly < 0 || lx > it.v.w || ly > it.v.h) continue;
    for (const r of it.v.regions) if (inLoops(r.loops, lx, ly)) return { p: r.p, view: it.v.id };
  }
  return -1;
}

export { fmt };
