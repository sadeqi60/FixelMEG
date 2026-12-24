// Figure renderers. Each draws into any Canvas2D-like context (a real canvas
// on screen, an SvgCtx for vector export) and returns a layout object that the
// figure framework uses for zoom, hover and annotations. All numbers come from
// the Rust engine; these functions only draw.
import { cmaps, css } from './theme.js';
export { cmaps, css };

export function fmt(v) {
  const a = Math.abs(v);
  if (!isFinite(v)) return '–';
  if (a === 0) return '0';
  if (a >= 1e4 || a < 1e-3) return v.toExponential(1).replace('e+', 'e');
  return (+v.toPrecision(3)).toString();
}

/** "Nice" tick values covering [a, b]. */
export function ticks(a, b, n = 6) {
  if (!(b > a)) return [a];
  const span = b - a, step0 = span / Math.max(1, n);
  const mag = Math.pow(10, Math.floor(Math.log10(step0)));
  const err = step0 / mag;
  const step = (err >= 7.5 ? 10 : err >= 3.5 ? 5 : err >= 1.5 ? 2 : 1) * mag;
  const out = [];
  for (let v = Math.ceil(a / step) * step; v <= b + step * 1e-9; v += step) out.push(Math.abs(v) < step * 1e-9 ? 0 : v);
  return out;
}

/** Font / spacing scale: 1 on screen; publication exports set pal.fscale so
 * that the 11 px label size becomes the requested point size. */
export const K = (pal) => pal.fscale || 1;
const LW = (pal) => pal.lwscale || 1;
function font(pal, size, weight = '') { return `${weight ? weight + ' ' : ''}${+(size * K(pal)).toFixed(2)}px ${pal.font}`; }
/** Width of the widest y tick label for a range (for automatic margins). */
function yTickWidth(ctx, pal, yr, h, f = fmt) {
  ctx.save(); ctx.font = font(pal, 10.5);
  let m = 0; for (const v of ticks(yr[0], yr[1], Math.max(2, Math.round(h / 55)))) m = Math.max(m, ctx.measureText(f(v)).width);
  ctx.restore(); return m;
}

/** Axes frame with grid and tick labels. L = {x, y, w, h, xr, yr} (yr optional). */
export function axes(ctx, L, pal, o = {}) {
  const X = v => L.x + L.w * (v - L.xr[0]) / (L.xr[1] - L.xr[0]);
  const k = K(pal);
  ctx.save();
  ctx.lineWidth = 0.8 * LW(pal); ctx.font = font(pal, 10.5); ctx.fillStyle = pal.dim; ctx.strokeStyle = pal.grid;
  ctx.textAlign = 'center'; ctx.textBaseline = 'top';
  for (const v of ticks(L.xr[0], L.xr[1], o.nx || Math.max(3, Math.round(L.w / (90 * k))))) {
    const x = X(v); if (x < L.x - 0.5 || x > L.x + L.w + 0.5) continue;
    if (!pal.nogrid) { ctx.beginPath(); ctx.moveTo(x, L.y); ctx.lineTo(x, L.y + L.h); ctx.stroke(); }
    if (pal.ticks) { ctx.save(); ctx.strokeStyle = pal.axis; ctx.beginPath(); ctx.moveTo(x, L.y + L.h); ctx.lineTo(x, L.y + L.h + 3 * k); ctx.stroke(); ctx.restore(); }
    ctx.fillText(o.xfmt ? o.xfmt(v) : fmt(v), x, L.y + L.h + 5 * k);
  }
  if (L.yr && !o.noy) {
    const Y = v => L.y + L.h - L.h * (v - L.yr[0]) / (L.yr[1] - L.yr[0]);
    ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
    for (const v of ticks(L.yr[0], L.yr[1], o.ny || Math.max(2, Math.round(L.h / (55 * k))))) {
      const y = Y(v); if (y < L.y - 0.5 || y > L.y + L.h + 0.5) continue;
      if (!pal.nogrid) { ctx.beginPath(); ctx.moveTo(L.x, y); ctx.lineTo(L.x + L.w, y); ctx.stroke(); }
      if (pal.ticks) { ctx.save(); ctx.strokeStyle = pal.axis; ctx.beginPath(); ctx.moveTo(L.x - 3 * k, y); ctx.lineTo(L.x, y); ctx.stroke(); ctx.restore(); }
      ctx.fillText(o.yfmt ? o.yfmt(v) : fmt(v), L.x - 6 * k, y);
    }
  }
  ctx.strokeStyle = pal.axis; ctx.lineWidth = 1 * LW(pal);
  ctx.beginPath(); ctx.moveTo(L.x, L.y + L.h); ctx.lineTo(L.x + L.w, L.y + L.h); if (!o.noy) { ctx.moveTo(L.x, L.y); ctx.lineTo(L.x, L.y + L.h); } ctx.stroke();
  ctx.fillStyle = pal.fg; ctx.font = font(pal, 11);
  if (o.xlabel) { ctx.textAlign = 'center'; ctx.textBaseline = 'alphabetic'; ctx.fillText(o.xlabel, L.x + L.w / 2, L.y + L.h + 31 * k); }
  if (o.ylabel) { ctx.save(); ctx.translate(Math.max(8 * k, L.x - (L.yw || 30 * k) - 13 * k), L.y + L.h / 2); ctx.rotate(-Math.PI / 2); ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillText(o.ylabel, 0, 0); ctx.restore(); }
  ctx.restore();
}

function clipRect(ctx, L) { ctx.save(); ctx.beginPath(); ctx.rect(L.x, L.y, L.w, L.h); ctx.clip(); }

function mapper(L) {
  const X = v => L.x + L.w * (v - L.xr[0]) / (L.xr[1] - L.xr[0]);
  const Y = v => L.y + L.h - L.h * (v - L.yr[0]) / (L.yr[1] - L.yr[0]);
  const iX = px => L.xr[0] + (px - L.x) / L.w * (L.xr[1] - L.xr[0]);
  const iY = py => L.yr[0] + (L.y + L.h - py) / L.h * (L.yr[1] - L.yr[0]);
  return Object.assign(L, { X, Y, iX, iY });
}

// ------------------------------------------------------------ raw traces
/** Stacked min/max envelopes. d: {mm, nch, nout, names, t0, dur, scale, colors, hi (index)} */
export function traces(ctx, w, h, pal, d) {
  const k = K(pal);
  const L = mapper({ x: 74 * k, y: 8 * k, w: w - 84 * k, h: h - 40 * k, xr: [d.t0, d.t0 + d.dur], yr: [d.nch, 0], kind: 'traces' });
  axes(ctx, L, pal, { noy: true, xlabel: 'time (s)' });
  const dy = L.h / Math.max(d.nch, 1);
  L.dy = dy;
  clipRect(ctx, { x: 0, y: L.y, w, h: L.h });
  for (let c = 0; c < d.nch; c++) {
    const yc = L.y + dy * (c + 0.5), hi = d.hi === c;
    ctx.fillStyle = hi ? pal.acc : pal.dim; ctx.font = font(pal, 9.5, hi ? 'bold' : '');
    ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
    const sel = d.sel ? d.sel[c] : false;
    if (dy > 8.5 * k || hi || sel) { ctx.fillStyle = hi ? pal.acc : sel ? pal.fg : pal.dim; ctx.fillText(d.names[c] || '', L.x - 6 * k, yc); }
    ctx.strokeStyle = hi ? pal.acc : (d.colors ? d.colors[c] : pal.trace); ctx.lineWidth = (hi ? 1.4 : sel ? 1.2 : 0.9) * LW(pal);
    const sc = Array.isArray(d.scale) ? d.scale[c] : d.scale;
    ctx.beginPath();
    for (let o = 0; o < d.nout; o++) {
      const x = L.x + L.w * o / d.nout;
      const a = d.mm[(c * d.nout + o) * 2], b = d.mm[(c * d.nout + o) * 2 + 1];
      ctx.moveTo(x, yc - a * sc * dy); ctx.lineTo(x, yc - b * sc * dy - 0.5);
    }
    ctx.stroke();
  }
  ctx.restore();
  if (d.events) {
    ctx.save(); ctx.font = font(pal, 9); ctx.textAlign = 'left'; ctx.textBaseline = 'top';
    for (const [t, id] of d.events) {
      const x = L.X(t); if (x < L.x || x > L.x + L.w) continue;
      ctx.strokeStyle = pal.acc2; ctx.globalAlpha = 0.55; ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(x, L.y); ctx.lineTo(x, L.y + L.h); ctx.stroke();
      ctx.setLineDash([]); ctx.globalAlpha = 1; ctx.fillStyle = pal.acc2; ctx.fillText(String(id), x + 2, L.y + 1);
    }
    ctx.restore();
  }
  return L;
}

// ------------------------------------------------------------ line plots
/** d: {xs, ys:[...], colors, lw, legend, xlabel, ylabel, zero, fill:{y, color}, hi, view:{x,y}, alpha} */
export function lines(ctx, w, h, pal, d) {
  let lo = Infinity, hi = -Infinity;
  const xr0 = [d.xs[0], d.xs[d.xs.length - 1]];
  const xr = d.view?.x || xr0;
  for (const y of d.ys) for (let i = 0; i < y.length; i++) {
    const x = d.xs[i]; if (x < xr[0] || x > xr[1]) continue;
    const v = y[i]; if (isFinite(v)) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
  }
  if (d.fill) for (const v of d.fill.y) if (isFinite(v)) { hi = Math.max(hi, v); lo = Math.min(lo, d.fill.base ?? 0); }
  if (!isFinite(lo)) { lo = 0; hi = 1; }
  if (hi === lo) hi = lo + 1;
  const pad = (hi - lo) * 0.06;
  const yr = d.view?.y || d.ylim || [lo - pad, hi + pad];
  const k = K(pal), hh = h - (d.xlabel ? 46 : 30) * k;
  const yw = yTickWidth(ctx, pal, yr, hh);
  const left = yw + (d.ylabel ? 26 : 12) * k;
  const L = mapper({ x: left, y: 10 * k, w: w - left - 12 * k, h: hh - 4 * k, xr, yr, kind: 'lines', full: { x: xr0, y: [lo - pad, hi + pad] }, yw });
  if (d.logx) L.logx = true;
  axes(ctx, L, pal, { xlabel: d.xlabel, ylabel: d.ylabel, xfmt: d.xfmt, noy: d.noy });
  clipRect(ctx, L);
  if (d.bands) for (const b of d.bands) { ctx.fillStyle = b.color; ctx.fillRect(L.X(b.x0), L.y, L.X(b.x1) - L.X(b.x0), L.h); }
  if (d.zero && yr[0] < 0 && yr[1] > 0) { ctx.strokeStyle = pal.zero; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(L.x, L.Y(0)); ctx.lineTo(L.x + L.w, L.Y(0)); ctx.stroke(); }
  if (d.fill) {
    const g = ctx.createLinearGradient(0, L.y, 0, L.y + L.h);
    g.addColorStop(0, d.fill.color); g.addColorStop(1, 'rgba(250,70,22,0.02)');
    ctx.fillStyle = g; ctx.beginPath();
    const base = L.Y(d.fill.base ?? Math.max(yr[0], 0));
    ctx.moveTo(L.X(d.xs[0]), base);
    for (let i = 0; i < d.xs.length; i++) ctx.lineTo(L.X(d.xs[i]), L.Y(d.fill.y[i]));
    ctx.lineTo(L.X(d.xs[d.xs.length - 1]), base); ctx.closePath(); ctx.fill();
  }
  // decimate long series to ~2 points per pixel (min/max)
  const n = d.xs.length;
  d.ys.forEach((y, k) => {
    if (d.shade && d.shade[k]) {
      // shaded band (mean ± sd): shade[k] = [lo[], hi[]]
      const [a, b] = d.shade[k];
      ctx.save(); ctx.fillStyle = d.colors ? d.colors[k % d.colors.length] : pal.series[k % pal.series.length]; ctx.globalAlpha = 0.16; ctx.beginPath();
      for (let i = 0; i < n; i++) { const x = L.X(d.xs[i]), y2 = L.Y(b[i]); i ? ctx.lineTo(x, y2) : ctx.moveTo(x, y2); }
      for (let i = n - 1; i >= 0; i--) ctx.lineTo(L.X(d.xs[i]), L.Y(a[i]));
      ctx.closePath(); ctx.fill(); ctx.restore();
    }
    const isHi = d.hi === k;
    ctx.strokeStyle = isHi ? pal.acc : (d.colors ? d.colors[k % d.colors.length] : pal.series[k % pal.series.length]);
    ctx.lineWidth = (isHi ? (d.lw || 1) + 1.4 : (d.lws ? d.lws[k] : d.lw || 1)) * LW(pal);
    if (d.dash && d.dash[k]) ctx.setLineDash(d.dash[k]); else ctx.setLineDash([]);
    ctx.globalAlpha = d.hi !== undefined && d.hi !== null && d.hi >= 0 && !isHi && d.dimOthers ? 0.35 : 1;
    ctx.beginPath();
    let started = false;
    const pxPer = L.w / Math.max(1e-12, (xr[1] - xr[0])) * ((xr0[1] - xr0[0]) / Math.max(1, n - 1));
    if (pxPer < 0.5) {
      // bucket by pixel column
      let col = -1, mn = 0, mx = 0;
      for (let i = 0; i < n; i++) {
        const xv = d.xs[i]; if (xv < xr[0] || xv > xr[1]) continue;
        const c = Math.floor(L.X(xv)), v = y[i];
        if (c !== col) {
          if (col >= 0) { ctx.lineTo(col, L.Y(mn)); ctx.lineTo(col, L.Y(mx)); }
          else { ctx.moveTo(c, L.Y(v)); started = true; }
          col = c; mn = mx = v;
        } else { mn = Math.min(mn, v); mx = Math.max(mx, v); }
      }
      if (col >= 0) { ctx.lineTo(col, L.Y(mn)); ctx.lineTo(col, L.Y(mx)); }
    } else {
      for (let i = 0; i < n; i++) {
        const p = [L.X(d.xs[i]), L.Y(y[i])];
        if (!isFinite(p[1])) { started = false; continue; }
        started ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]); started = true;
      }
    }
    ctx.stroke();
  });
  ctx.globalAlpha = 1; ctx.setLineDash([]);
  if (d.hi !== undefined && d.hi !== null && d.hi >= 0 && d.ys[d.hi]) {
    // redraw highlighted on top
    const y = d.ys[d.hi]; ctx.strokeStyle = d.colors ? d.colors[d.hi % d.colors.length] : pal.series[d.hi % pal.series.length]; ctx.lineWidth = (d.lw || 1) + 1.4; ctx.beginPath();
    for (let i = 0; i < n; i++) { const p = [L.X(d.xs[i]), L.Y(y[i])]; i ? ctx.lineTo(...p) : ctx.moveTo(...p); }
    ctx.stroke();
  }
  ctx.restore();
  if (d.legend) {
    const kk = K(pal), maxN = d.legendMax || 14, items = d.legend.map((l, i) => [l, i]).filter(x => x[0] != null && x[0] !== '').slice(0, maxN);
    ctx.save(); ctx.font = font(pal, 10.5); ctx.textBaseline = 'middle'; ctx.textAlign = 'left';
    const lh = 15 * kk, lw = Math.max(...items.map(([l]) => ctx.measureText(l).width)) + 34 * kk;
    const x0 = L.x + L.w - lw - 6 * kk, y0 = L.y + 6 * kk;
    ctx.fillStyle = pal.mode === 'dark' ? 'rgba(25,25,27,0.72)' : 'rgba(255,255,255,0.8)';
    ctx.beginPath(); ctx.roundRect(x0, y0, lw, lh * items.length + 8 * kk, 6 * kk); ctx.fill();
    items.forEach(([l, i], r) => {
      ctx.strokeStyle = d.colors ? d.colors[i % d.colors.length] : pal.series[i % pal.series.length]; ctx.lineWidth = 2.2 * LW(pal);
      if (d.dash && d.dash[i]) ctx.setLineDash(d.dash[i]); else ctx.setLineDash([]);
      const yy = y0 + 4 * kk + lh * (r + 0.5);
      ctx.beginPath(); ctx.moveTo(x0 + 8 * kk, yy); ctx.lineTo(x0 + 24 * kk, yy); ctx.stroke();
      ctx.fillStyle = pal.fg; ctx.font = font(pal, 11, d.hi === i ? 600 : ''); ctx.fillText(l, x0 + 30 * kk, yy);
    });
    ctx.setLineDash([]);
    ctx.restore();
  }
  return L;
}

// ------------------------------------------------------------ colorbar
export function colorbar(ctx, x, y, w, h, cmap, lo, hi, label, pal, vertical = false) {
  ctx.save();
  const n = 64;
  for (let i = 0; i < n; i++) {
    ctx.fillStyle = css(cmap(i / (n - 1)));
    if (vertical) ctx.fillRect(x, y + h - (i + 1) * h / n, w, h / n + 0.6);
    else ctx.fillRect(x + i * w / n, y, w / n + 0.6, h);
  }
  ctx.strokeStyle = pal.axis; ctx.lineWidth = 0.8; ctx.strokeRect(x, y, w, h);
  ctx.fillStyle = pal.dim; ctx.font = font(pal, 10);
  if (vertical) {
    ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
    ctx.fillText(fmt(hi), x + w + 4, y + 4); ctx.fillText(fmt(lo), x + w + 4, y + h - 4);
    if (label) { ctx.save(); ctx.translate(x + w + 4, y + h / 2); ctx.fillText(label, 0, 0); ctx.restore(); }
  } else {
    ctx.textBaseline = 'top'; ctx.textAlign = 'left'; ctx.fillText(fmt(lo), x, y + h + 3 * K(pal));
    ctx.textAlign = 'right'; ctx.fillText(fmt(hi), x + w, y + h + 3 * K(pal));
    if (label) { ctx.textAlign = 'center'; ctx.fillText(label, x + w / 2, y + h + 3 * K(pal)); }
  }
  ctx.restore();
}

// -------------------------------------------------------------- topomap
/** d: {grid, n, pos, names, radius, vmax, unit, small, hi (name), title} */
export function topomap(ctx, w, h, pal, d) {
  const cbh = d.small ? 0 : d.noBar ? 20 : 34;
  const s = Math.min(w, h - cbh) * 0.84, ox = (w - s) / 2, oy = (h - cbh - s) / 2 + (d.small ? 0 : 6);
  const n = d.n, grid = d.grid;
  let m = 0;
  for (let k = 0; k < n * n; k++) {
    const x = (k % n) / (n - 1) * 2 - 1, y = Math.floor(k / n) / (n - 1) * 2 - 1;
    if (x * x + y * y <= 1 && isFinite(grid[k])) m = Math.max(m, Math.abs(grid[k]));
  }
  m = d.vmax || m || 1;
  const img = new ImageData(n, n);
  for (let k = 0; k < n * n; k++) {
    const v = grid[k];
    const r = Math.floor(k / n), c = k % n, dst = ((n - 1 - r) * n + c) * 4;
    if (!isFinite(v)) continue;
    const col = cmaps.ufdiv(0.5 + 0.5 * v / m);
    img.data[dst] = col[0]; img.data[dst + 1] = col[1]; img.data[dst + 2] = col[2]; img.data[dst + 3] = 255;
  }
  const tmp = new OffscreenCanvas(n, n); tmp.getContext('2d').putImageData(img, 0, 0);
  const cx = ox + s / 2, cy = oy + s / 2, R = s / 2;
  ctx.save(); ctx.beginPath(); ctx.arc(cx, cy, R, 0, Math.PI * 2); ctx.clip();
  ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(tmp, ox, oy, s, s);
  // iso-contours (marching squares on the grid)
  if (!d.small) {
    ctx.strokeStyle = pal.mode === 'dark' ? 'rgba(15,15,16,0.45)' : 'rgba(23,23,23,0.35)'; ctx.lineWidth = 0.7;
    const levels = [-0.8, -0.6, -0.4, -0.2, 0.2, 0.4, 0.6, 0.8].map(f => f * m);
    const G = (r, c) => grid[r * n + c];
    const P = (r, c) => [ox + (c / (n - 1)) * s, oy + s - (r / (n - 1)) * s];
    ctx.beginPath();
    for (const lv of levels) for (let r = 0; r < n - 1; r++) for (let c = 0; c < n - 1; c++) {
      const v = [G(r, c), G(r, c + 1), G(r + 1, c + 1), G(r + 1, c)];
      if (v.some(x => !isFinite(x))) continue;
      const pts = [];
      const e = [[0, 1, [r, c], [r, c + 1]], [1, 2, [r, c + 1], [r + 1, c + 1]], [2, 3, [r + 1, c + 1], [r + 1, c]], [3, 0, [r + 1, c], [r, c]]];
      for (const [a, b, pa, pb] of e) if ((v[a] - lv) * (v[b] - lv) < 0) {
        const t = (lv - v[a]) / (v[b] - v[a]), A = P(...pa), B = P(...pb);
        pts.push([A[0] + t * (B[0] - A[0]), A[1] + t * (B[1] - A[1])]);
      }
      if (pts.length >= 2) { ctx.moveTo(...pts[0]); ctx.lineTo(...pts[1]); }
      if (pts.length === 4) { ctx.moveTo(...pts[2]); ctx.lineTo(...pts[3]); }
    }
    ctx.stroke();
  }
  ctx.restore();
  // head outline, nose, ears
  ctx.strokeStyle = pal.head; ctx.lineWidth = d.small ? 1 : 1.6;
  ctx.beginPath(); ctx.arc(cx, cy, R, 0, Math.PI * 2); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(cx - R * 0.09, cy - R * 0.995); ctx.lineTo(cx, cy - R * 1.09); ctx.lineTo(cx + R * 0.09, cy - R * 0.995); ctx.stroke();
  for (const sg of [-1, 1]) { ctx.beginPath(); ctx.ellipse(cx + sg * R * 1.03, cy, R * 0.05, R * 0.16, 0, 0, Math.PI * 2); ctx.stroke(); }
  const sens = [];
  if (d.pos) {
    for (let i = 0; i < d.pos.length; i++) {
      const p = d.pos[i], x = cx + (p[0] / d.radius) * R, y = cy - (p[1] / d.radius) * R;
      sens.push([x, y]);
      if (d.small) continue;
      const isHi = d.hi && d.names && d.names[i] && d.names[i].split(/[ ,/]+/).includes(d.hi);
      const isSel = d.sel && d.sel.has(i), k = K(pal);
      if (isSel) {
        ctx.fillStyle = pal.acc; ctx.globalAlpha = 0.9; ctx.beginPath(); ctx.arc(x, y, (d.big ? 5.5 : 3.6) * k, 0, Math.PI * 2); ctx.fill(); ctx.globalAlpha = 1;
        if (d.big) { ctx.strokeStyle = pal.mode === 'dark' ? '#fff' : '#171717'; ctx.lineWidth = 0.8 * k; ctx.stroke(); }
      }
      ctx.fillStyle = isHi ? pal.acc2 : (pal.mode === 'dark' ? 'rgba(200,210,240,0.75)' : 'rgba(20,24,43,0.6)');
      ctx.beginPath(); ctx.arc(x, y, (isHi ? 4.2 : d.big ? 2.4 : 1.5) * k, 0, Math.PI * 2); ctx.fill();
      if (d.labelsOn && d.names) { ctx.save(); ctx.font = font(pal, 7); ctx.fillStyle = pal.dim; ctx.textAlign = 'center'; ctx.textBaseline = 'top'; ctx.fillText(String(d.names[i]).split(/[ ,/]+/)[0].replace(/^MEG ?/, ''), x, y + 3 * k); ctx.restore(); }
    }
  }
  if (!d.small && !d.noBar) { const k = K(pal); colorbar(ctx, w / 2 - 80 * k, h - 24 * k, 160 * k, 7 * k, cmaps.ufdiv, -m, m, d.unit || '', pal); }
  return { kind: 'topo', cx, cy, R, sens, vmax: m };
}

// ---------------------------------------------------------- matrix heatmap
/** d: {M, n, colors, labels, directed, view:{x:[c0,c1], y:[r0,r1]}, hi:{i,j}, roi, cmap} */
export function matrix(ctx, w, h, pal, d) {
  const n = d.n, M = d.M;
  const cmap = cmaps[d.cmap || 'ufheat'];
  const c0 = Math.max(0, Math.floor(d.view?.x?.[0] ?? 0)), c1 = Math.min(n, Math.ceil(d.view?.x?.[1] ?? n));
  const r0 = Math.max(0, Math.floor(d.view?.y?.[0] ?? 0)), r1 = Math.min(n, Math.ceil(d.view?.y?.[1] ?? n));
  const nc = Math.max(1, c1 - c0), nr = Math.max(1, r1 - r0);
  const strip = 9, pad = 22, cbw = 46;
  const s = Math.max(40, Math.min(w - pad - cbw - 8, h - pad - 22));
  const L = { kind: 'matrix', x: pad + 4, y: pad, w: s, h: s, c0, c1, r0, r1, n };
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) if (i !== j) { const v = M[i * n + j]; if (isFinite(v)) { lo = Math.min(lo, v); hi = Math.max(hi, v); } }
  if (!isFinite(lo)) { lo = 0; hi = 1; }
  L.lo = lo; L.hi = hi;
  const img = new ImageData(nc, nr);
  for (let i = r0; i < r1; i++) for (let j = c0; j < c1; j++) {
    const v = i === j ? lo : M[i * n + j], c = cmap((v - lo) / (hi - lo || 1)), k = ((i - r0) * nc + (j - c0)) * 4;
    img.data[k] = c[0]; img.data[k + 1] = c[1]; img.data[k + 2] = c[2]; img.data[k + 3] = 255;
  }
  const tmp = new OffscreenCanvas(nc, nr); tmp.getContext('2d').putImageData(img, 0, 0);
  ctx.save(); ctx.imageSmoothingEnabled = false; ctx.drawImage(tmp, L.x, L.y, s, s); ctx.restore();
  const cw = s / nc, rh = s / nr;
  for (let j = c0; j < c1; j++) { ctx.fillStyle = css(d.colors[j]); ctx.fillRect(L.x + (j - c0) * cw, L.y - strip - 3, Math.max(1, cw), strip); }
  for (let i = r0; i < r1; i++) { ctx.fillStyle = css(d.colors[i]); ctx.fillRect(L.x - strip - 3, L.y + (i - r0) * rh, strip, Math.max(1, rh)); }
  // labels when zoomed in enough
  if (rh >= 9 && d.labels) {
    ctx.save(); ctx.font = font(pal, Math.min(10, rh * 0.8)); ctx.fillStyle = pal.dim; ctx.textBaseline = 'middle'; ctx.textAlign = 'left';
    for (let i = r0; i < r1; i++) ctx.fillText(d.labels[i], L.x + s + 4, L.y + (i - r0 + 0.5) * rh);
    ctx.restore();
  }
  const hl = (i, j, col, lw) => {
    ctx.strokeStyle = col; ctx.lineWidth = lw;
    if (i >= r0 && i < r1) ctx.strokeRect(L.x, L.y + (i - r0) * rh, s, rh);
    if (j >= c0 && j < c1) ctx.strokeRect(L.x + (j - c0) * cw, L.y, cw, s);
  };
  if (d.roi !== undefined && d.roi !== null && d.roi >= 0) hl(d.roi, d.roi, pal.acc, 1.4);
  if (d.hi) { ctx.strokeStyle = pal.fg; ctx.lineWidth = 2; ctx.strokeRect(L.x + (d.hi.j - c0) * cw, L.y + (d.hi.i - r0) * rh, Math.max(cw, 2), Math.max(rh, 2)); }
  ctx.strokeStyle = pal.axis; ctx.lineWidth = 0.8; ctx.strokeRect(L.x, L.y, s, s);
  colorbar(ctx, L.x + s + (rh >= 9 ? 120 : 14), L.y, 10, s, cmap, lo, hi, '', pal, true);
  ctx.fillStyle = pal.dim; ctx.font = font(pal, 10); ctx.textAlign = 'left'; ctx.textBaseline = 'top';
  ctx.fillText(d.caption ?? (d.directed ? 'rows: target ← columns: source' : `${n} regions${nc < n ? ` · showing ${nr}×${nc}` : ''}`), L.x, L.y + s + 6);
  return L;
}

// ------------------------------------------------------------------ chord
/** d: {M, n, labels, colors, hemi, directed, hi:{i,j}, roi, topk} */
export function chord(ctx, w, h, pal, d) {
  const n = d.n, M = d.M;
  const cx = w / 2, cy = h / 2, R = Math.min(w, h) / 2 - (n <= 80 ? 74 : 26);
  const lh = [], rh = [];
  for (let i = 0; i < n; i++) (d.hemi[i] ? rh : lh).push(i);
  const order = [...lh, ...rh.slice().reverse()];
  const ang = new Float64Array(n);
  order.forEach((p, k) => { ang[p] = Math.PI / 2 + (k + 0.5) / n * Math.PI * 2; });
  const edges = [];
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) if (i !== j && (d.directed || j > i)) edges.push([M[i * n + j], i, j]);
  edges.sort((a, b) => b[0] - a[0]);
  const k = Math.min(edges.length, d.topk || Math.max(20, Math.round(n * 1.5)));
  const top = edges.slice(0, k), vmax = top[0] ? top[0][0] : 1, vmin = top.length ? top[top.length - 1][0] : 0;
  const P = (a, r = R) => [cx + r * Math.cos(a), cy - r * Math.sin(a)];
  const focus = d.roi !== undefined && d.roi !== null && d.roi >= 0 ? d.roi : null;
  // hemisphere arcs
  ctx.lineWidth = 3; ctx.lineCap = 'round';
  for (const [grp, col] of [[lh, pal.acc2], [rh, pal.acc]]) {
    if (!grp.length) continue;
    const a0 = ang[grp[0]], a1 = ang[grp[grp.length - 1]];
    ctx.strokeStyle = col; ctx.globalAlpha = 0.5; ctx.beginPath();
    ctx.arc(cx, cy, R + 5, -Math.max(a0, a1) - 0.02, -Math.min(a0, a1) + 0.02); ctx.stroke(); ctx.globalAlpha = 1;
  }
  ctx.lineCap = 'butt';
  const drawn = [];
  for (let e = top.length - 1; e >= 0; e--) {
    const [v, i, j] = top[e], t = (v - vmin) / (vmax - vmin || 1);
    const isF = focus === null || i === focus || j === focus;
    const isHi = d.hi && ((d.hi.i === i && d.hi.j === j) || (!d.directed && d.hi.i === j && d.hi.j === i));
    const [x1, y1] = P(ang[i]), [x2, y2] = P(ang[j]);
    ctx.strokeStyle = isHi ? pal.fg : css(cmaps.ufheat(0.3 + 0.65 * t), isF ? 0.3 + 0.65 * t : 0.06);
    ctx.lineWidth = isHi ? 3.5 : 0.6 + 2.6 * t;
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.quadraticCurveTo(cx, cy, x2, y2); ctx.stroke();
    drawn.push({ i, j, v, x1, y1, x2, y2 });
  }
  const nodes = [];
  for (let i = 0; i < n; i++) {
    const a = ang[i], [x, y] = P(a);
    nodes.push([x, y]);
    ctx.fillStyle = css(d.colors[i]);
    ctx.beginPath(); ctx.arc(x, y, i === focus ? 6 : n > 150 ? 2 : 4, 0, Math.PI * 2); ctx.fill();
    if (i === focus) { ctx.strokeStyle = pal.acc; ctx.lineWidth = 2; ctx.stroke(); }
    if (n <= 80 || i === focus) {
      ctx.save(); const [tx, ty] = P(a, R + 11); ctx.translate(tx, ty);
      let rot = -a, align = 'left';
      if (Math.cos(a) < 0) { rot += Math.PI; align = 'right'; }
      ctx.rotate(rot); ctx.textAlign = align; ctx.textBaseline = 'middle';
      ctx.fillStyle = i === focus ? pal.acc : pal.dim; ctx.font = font(pal, n > 70 ? 8 : 9, i === focus ? 'bold' : '');
      ctx.fillText(d.labels[i].replace(/[-_](lh|rh)$/, ''), 0, 0); ctx.restore();
    }
  }
  ctx.fillStyle = pal.dim; ctx.font = font(pal, 10); ctx.textAlign = 'left'; ctx.textBaseline = 'top';
  ctx.fillText(`top ${k} edges · left and right hemisphere`, 8, 6);
  return { kind: 'chord', nodes, edges: drawn, cx, cy, R };
}

// --------------------------------------------------------- simple bars
/** Horizontal bar chart. d: {labels, values, colors, xlabel, hi} */
export function bars(ctx, w, h, pal, d) {
  const k = K(pal), n = d.labels.length;
  ctx.save(); ctx.font = font(pal, 11); const left = Math.min(Math.max(...d.labels.map(l => ctx.measureText(l).width), 20) + 14 * k, w * 0.45); ctx.restore();
  const vmax = Math.max(...d.values.map(Math.abs), 1e-12);
  const L = mapper({ x: left, y: 6 * k, w: w - left - 16 * k, h: h - 38 * k, xr: [0, vmax * 1.05], yr: [n, 0], kind: 'bars' });
  axes(ctx, L, pal, { noy: true, xlabel: d.xlabel });
  const bh = L.h / Math.max(1, n);
  L.bh = bh;
  for (let i = 0; i < n; i++) {
    const y = L.y + i * bh, isHi = d.hi === i;
    ctx.fillStyle = d.colors ? d.colors[i] : pal.acc2; ctx.globalAlpha = isHi ? 1 : 0.85;
    ctx.beginPath(); ctx.roundRect(L.x, y + bh * 0.15, Math.max(1, L.X(Math.abs(d.values[i])) - L.x), bh * 0.7, 3); ctx.fill();
    ctx.globalAlpha = 1;
    ctx.fillStyle = isHi ? pal.acc : pal.fg; ctx.font = font(pal, Math.min(11, bh * 0.75 / k), isHi ? 'bold' : '');
    ctx.textAlign = 'right'; ctx.textBaseline = 'middle'; ctx.fillText(d.labels[i], L.x - 6 * k, y + bh / 2);
  }
  return L;
}

// -------------------------------------------------------------- heatmap
/** Time × frequency (or any x × y) image. d: {xs (n_x centres), ys (n_y centres),
 *  Z (array of n_x columns, each n_y values), lo, hi, cmap, view, xlabel, ylabel, unit, xfmt, signed} */
export function heatmap(ctx, w, h, pal, d) {
  const k = K(pal), nx = d.xs.length, ny = d.ys.length;
  if (!nx || !ny) return null;
  const dx = nx > 1 ? d.xs[1] - d.xs[0] : 1, dy = ny > 1 ? d.ys[1] - d.ys[0] : 1;
  const xr0 = [d.xs[0] - dx / 2, d.xs[nx - 1] + dx / 2], yr0 = [d.ys[0] - dy / 2, d.ys[ny - 1] + dy / 2];
  const xr = d.view?.x || xr0, yr = d.view?.y || yr0;
  const hh = h - (d.xlabel ? 46 : 30) * k - (d.unit != null ? 26 * k : 0);
  const yw = yTickWidth(ctx, pal, yr, hh, d.yfmt || fmt);
  const left = yw + (d.ylabel ? 26 : 12) * k;
  const L = mapper({ x: left, y: 10 * k, w: w - left - 12 * k, h: hh - 4 * k, xr, yr, kind: 'heatmap', full: { x: xr0, y: yr0 }, yw });
  let lo = d.lo, hi = d.hi;
  if (lo == null || hi == null) {
    const vals = []; for (const col of d.Z) for (const v of col) if (isFinite(v)) vals.push(v);
    vals.sort((a, b) => a - b);
    const q = (p) => vals[Math.min(vals.length - 1, Math.floor(p * (vals.length - 1)))] ?? 0;
    if (d.signed) { const m = Math.max(Math.abs(q(0.02)), Math.abs(q(0.98)), 1e-30); lo = -m; hi = m; } else { lo = q(0.02); hi = q(0.98); }
    if (!(hi > lo)) hi = lo + 1;
  }
  const cmap = cmaps[d.cmap || (d.signed ? 'ufdiv' : 'magma')];
  ctx.save(); ctx.beginPath(); ctx.rect(L.x, L.y, L.w, L.h); ctx.clip();
  // at most one cell per pixel column
  const i0 = Math.max(0, Math.floor((xr[0] - xr0[0]) / dx)), i1 = Math.min(nx, Math.ceil((xr[1] - xr0[0]) / dx));
  const stepX = Math.max(1, Math.floor((i1 - i0) / Math.max(1, L.w)));
  for (let i = i0; i < i1; i += stepX) {
    const col = d.Z[i]; const xa = L.X(d.xs[i] - dx / 2), xb = L.X(d.xs[Math.min(nx - 1, i + stepX - 1)] + dx / 2);
    for (let j = 0; j < ny; j++) {
      const v = col[j]; if (!isFinite(v)) continue;
      ctx.fillStyle = css(cmap(Math.min(1, Math.max(0, (v - lo) / (hi - lo)))));
      const ya = L.Y(d.ys[j] + dy / 2), yb = L.Y(d.ys[j] - dy / 2);
      ctx.fillRect(xa, ya, xb - xa + 0.6, yb - ya + 0.6);
    }
  }
  ctx.restore();
  axes(ctx, L, pal, { xlabel: d.xlabel, ylabel: d.ylabel, xfmt: d.xfmt, yfmt: d.yfmt });
  if (d.unit != null) colorbar(ctx, L.x + L.w / 2 - 70 * k, L.y + L.h + (d.xlabel ? 42 : 26) * k, 140 * k, 6 * k, cmap, lo, hi, d.unit, pal);
  L.lo = lo; L.hi = hi;
  return L;
}
