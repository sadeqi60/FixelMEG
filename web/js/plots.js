// Canvas plotting helpers (HiDPI aware). Pure rendering; all numbers come from Rust.

export function setup(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}

// ------------------------------------------------------------- colormaps
const lerp = (a, b, t) => a + (b - a) * t;
function ramp(stops) {
  return (t) => {
    t = Math.max(0, Math.min(1, t));
    const n = stops.length - 1, i = Math.min(n - 1, Math.floor(t * n)), f = t * n - i;
    const a = stops[i], b = stops[i + 1];
    return [lerp(a[0], b[0], f), lerp(a[1], b[1], f), lerp(a[2], b[2], f)];
  };
}
export const cmaps = {
  rdbu: ramp([[5, 48, 97], [33, 102, 172], [67, 147, 195], [146, 197, 222], [247, 247, 247], [244, 165, 130], [214, 96, 77], [178, 24, 43], [103, 0, 31]]),
  hot: ramp([[20, 0, 0], [120, 10, 10], [220, 60, 10], [255, 160, 20], [255, 240, 120], [255, 255, 255]]),
  viridis: ramp([[68, 1, 84], [72, 40, 120], [62, 74, 137], [49, 104, 142], [38, 130, 142], [31, 158, 137], [53, 183, 121], [109, 205, 89], [180, 222, 44], [253, 231, 37]]),
  magma: ramp([[0, 0, 4], [28, 16, 68], [79, 18, 123], [129, 37, 129], [181, 54, 122], [229, 80, 100], [251, 135, 97], [254, 194, 135], [252, 253, 191]]),
};
export const css = (c, a = 1) => `rgba(${c[0] | 0},${c[1] | 0},${c[2] | 0},${a})`;

// ---------------------------------------------------------------- axes
export function axes(ctx, x0, y0, w, h, xr, yr, opts = {}) {
  ctx.strokeStyle = '#23304f'; ctx.fillStyle = '#8a98b8'; ctx.font = '11px system-ui'; ctx.lineWidth = 1;
  const nt = opts.nx || 6;
  for (let i = 0; i <= nt; i++) {
    const v = xr[0] + (xr[1] - xr[0]) * i / nt, x = x0 + w * i / nt;
    ctx.beginPath(); ctx.moveTo(x, y0); ctx.lineTo(x, y0 + h); ctx.stroke();
    ctx.fillText(fmt(v) + (i === nt && opts.xunit ? ' ' + opts.xunit : ''), x - 10, y0 + h + 14);
  }
  if (yr) {
    const ny = opts.ny || 4;
    for (let i = 0; i <= ny; i++) {
      const v = yr[0] + (yr[1] - yr[0]) * i / ny, y = y0 + h - h * i / ny;
      ctx.beginPath(); ctx.moveTo(x0, y); ctx.lineTo(x0 + w, y); ctx.stroke();
      ctx.fillText(fmt(v), 2, y + 4);
    }
  }
}
export function fmt(v) {
  const a = Math.abs(v);
  if (a === 0) return '0';
  if (a >= 1000 || a < 0.01) return v.toExponential(1);
  return (+v.toFixed(a >= 10 ? 0 : a >= 1 ? 1 : 2)).toString();
}

// -------------------------------------------------------- raw traces
// mm: per channel [min,max] pairs for n_out pixels; names; scale per channel
export function traces(canvas, mm, nch, nout, names, t0, dur, scale, colors) {
  const { ctx, w, h } = setup(canvas);
  const left = 70, top = 6, H = h - 24, W = w - left - 8;
  axes(ctx, left, top, W, H, [t0, t0 + dur], null, { xunit: 's', nx: 10 });
  const dy = H / Math.max(nch, 1);
  for (let c = 0; c < nch; c++) {
    const yc = top + dy * (c + 0.5);
    ctx.fillStyle = '#8a98b8'; ctx.font = '10px system-ui';
    if (dy > 9) ctx.fillText(names[c] || '', 4, yc + 3);
    ctx.strokeStyle = colors ? colors[c] : '#7dd3fc'; ctx.lineWidth = 1;
    ctx.beginPath();
    for (let o = 0; o < nout; o++) {
      const x = left + W * o / nout;
      const a = mm[(c * nout + o) * 2], b = mm[(c * nout + o) * 2 + 1];
      ctx.moveTo(x, yc - a * scale * dy); ctx.lineTo(x, yc - b * scale * dy - 0.5);
    }
    ctx.stroke();
  }
}

// ------------------------------------------------------ line plots
export function lines(canvas, xs, ys, opts = {}) {
  const { ctx, w, h } = setup(canvas);
  const left = 52, top = 10, W = w - left - 10, H = h - 32;
  let lo = Infinity, hi = -Infinity;
  for (const y of ys) for (const v of y) { if (isFinite(v)) { lo = Math.min(lo, v); hi = Math.max(hi, v); } }
  if (opts.ylim) [lo, hi] = opts.ylim;
  if (hi === lo) hi = lo + 1;
  const pad = (hi - lo) * 0.05; lo -= pad; hi += pad;
  const xr = [xs[0], xs[xs.length - 1]];
  axes(ctx, left, top, W, H, xr, [lo, hi], { xunit: opts.xunit });
  const X = v => left + W * (v - xr[0]) / (xr[1] - xr[0]), Y = v => top + H - H * (v - lo) / (hi - lo);
  if (opts.zero && lo < 0 && hi > 0) { ctx.strokeStyle = '#3a4a70'; ctx.beginPath(); ctx.moveTo(left, Y(0)); ctx.lineTo(left + W, Y(0)); ctx.stroke(); }
  if (opts.vline !== undefined) { ctx.strokeStyle = '#e879f9'; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(X(opts.vline), top); ctx.lineTo(X(opts.vline), top + H); ctx.stroke(); }
  ys.forEach((y, k) => {
    ctx.strokeStyle = opts.colors ? opts.colors[k % opts.colors.length] : css(cmaps.viridis(k / Math.max(1, ys.length - 1)), opts.alpha || 0.8);
    ctx.lineWidth = opts.lw || 1;
    ctx.beginPath();
    for (let i = 0; i < y.length; i++) { const p = [X(xs[i]), Y(y[i])]; i ? ctx.lineTo(...p) : ctx.moveTo(...p); }
    ctx.stroke();
  });
  if (opts.legend) {
    opts.legend.forEach((l, k) => { ctx.fillStyle = opts.colors[k % opts.colors.length]; ctx.fillRect(left + 10, top + 8 + 14 * k, 10, 3); ctx.fillStyle = '#dbe4f5'; ctx.fillText(l, left + 26, top + 12 + 14 * k); });
  }
  return { X, Y, left, top, W, H };
}

// -------------------------------------------------------- topomap
export function topomap(canvas, grid, n, pos, radius, opts = {}) {
  const { ctx, w, h } = setup(canvas);
  const s = Math.min(w, h) * 0.86, ox = (w - s) / 2, oy = (h - s) / 2 + (opts.small ? 0 : 6);
  let m = 0;
  for (let k = 0; k < n * n; k++) {
    const x = (k % n) / (n - 1) * 2 - 1, y = Math.floor(k / n) / (n - 1) * 2 - 1;
    if (x * x + y * y <= 1 && isFinite(grid[k])) m = Math.max(m, Math.abs(grid[k]));
  }
  m = opts.vmax || m || 1;
  const img = ctx.createImageData(n, n);
  for (let k = 0; k < n * n; k++) {
    const v = grid[k];
    // grid row 0 = y=-1 (posterior); flip so anterior is up
    const r = Math.floor(k / n), c = k % n, dst = ((n - 1 - r) * n + c) * 4;
    if (!isFinite(v)) { img.data[dst + 3] = 0; continue; }
    const col = cmaps.rdbu(0.5 + 0.5 * v / m);
    img.data[dst] = col[0]; img.data[dst + 1] = col[1]; img.data[dst + 2] = col[2]; img.data[dst + 3] = 255;
  }
  const tmp = new OffscreenCanvas(n, n); tmp.getContext('2d').putImageData(img, 0, 0);
  const cx = ox + s / 2, cy = oy + s / 2, R = s / 2;
  ctx.save(); ctx.beginPath(); ctx.arc(cx, cy, R, 0, Math.PI * 2); ctx.clip();
  ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(tmp, ox, oy, s, s);
  ctx.restore();
  // head outline, nose, ears
  ctx.strokeStyle = '#dbe4f5'; ctx.lineWidth = opts.small ? 1 : 1.6;
  ctx.beginPath(); ctx.arc(cx, cy, R, 0, Math.PI * 2); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(cx - R * 0.09, cy - R * 0.995); ctx.lineTo(cx, cy - R * 1.09); ctx.lineTo(cx + R * 0.09, cy - R * 0.995); ctx.stroke();
  for (const sg of [-1, 1]) { ctx.beginPath(); ctx.ellipse(cx + sg * R * 1.03, cy, R * 0.05, R * 0.16, 0, 0, Math.PI * 2); ctx.stroke(); }
  if (pos && !opts.small) {
    ctx.fillStyle = '#0008';
    for (const p of pos) { ctx.beginPath(); ctx.arc(cx + (p[0] / radius) * R, cy - (p[1] / radius) * R, 1.6, 0, Math.PI * 2); ctx.fill(); }
  }
  if (!opts.small) {
    ctx.fillStyle = '#8a98b8'; ctx.font = '11px system-ui';
    ctx.fillText(`±${fmt(m)} ${opts.unit || ''}`, 8, h - 8);
  }
}

// ---------------------------------------------------- matrix heatmap
export function matrix(canvas, M, n, colors, opts = {}) {
  const { ctx, w, h } = setup(canvas);
  const pad = 18, s = Math.min(w, h) - pad - 4;
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) if (i !== j) { lo = Math.min(lo, M[i * n + j]); hi = Math.max(hi, M[i * n + j]); }
  const img = ctx.createImageData(n, n);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
    const v = i === j ? lo : M[i * n + j], c = cmaps.magma((v - lo) / (hi - lo || 1)), k = (i * n + j) * 4;
    img.data[k] = c[0]; img.data[k + 1] = c[1]; img.data[k + 2] = c[2]; img.data[k + 3] = 255;
  }
  const tmp = new OffscreenCanvas(n, n); tmp.getContext('2d').putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(tmp, pad, pad, s, s);
  // parcel color strips
  for (let i = 0; i < n; i++) {
    ctx.fillStyle = css(colors[i]);
    ctx.fillRect(pad + s * i / n, 4, Math.max(1, s / n), 10);
    ctx.fillRect(4, pad + s * i / n, 10, Math.max(1, s / n));
  }
  ctx.fillStyle = '#8a98b8'; ctx.font = '11px system-ui';
  ctx.fillText(`${fmt(lo)} … ${fmt(hi)}${opts.directed ? '  (row ← col)' : ''}`, pad, h - 2);
  return { pad, s };
}

// ------------------------------------------------------------ chord
export function chord(canvas, M, n, labels, colors, hemi, opts = {}) {
  const { ctx, w, h } = setup(canvas);
  const cx = w / 2, cy = h / 2, R = Math.min(w, h) / 2 - (n <= 80 ? 70 : 24);
  // order: left hemisphere going up on the left, right hemisphere on the right
  const lh = [], rh = [];
  for (let i = 0; i < n; i++) (hemi[i] ? rh : lh).push(i);
  const order = [...lh, ...rh.slice().reverse()];
  const ang = new Float64Array(n);
  order.forEach((p, k) => { ang[p] = Math.PI / 2 + (k + 0.5) / n * Math.PI * 2; });
  // edges: top k strongest
  const edges = [];
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) if (i !== j && (opts.directed || j > i)) edges.push([M[i * n + j], i, j]);
  edges.sort((a, b) => b[0] - a[0]);
  const k = Math.min(edges.length, opts.topk || Math.max(20, Math.round(n * 1.5)));
  const top = edges.slice(0, k), vmax = top[0] ? top[0][0] : 1, vmin = top.length ? top[top.length - 1][0] : 0;
  for (let e = top.length - 1; e >= 0; e--) {
    const [v, i, j] = top[e], t = (v - vmin) / (vmax - vmin || 1);
    const a1 = ang[i], a2 = ang[j];
    ctx.strokeStyle = css(cmaps.magma(0.35 + 0.65 * t), 0.25 + 0.7 * t); ctx.lineWidth = 0.6 + 2.6 * t;
    ctx.beginPath(); ctx.moveTo(cx + R * Math.cos(a1), cy - R * Math.sin(a1));
    ctx.quadraticCurveTo(cx, cy, cx + R * Math.cos(a2), cy - R * Math.sin(a2)); ctx.stroke();
  }
  for (let i = 0; i < n; i++) {
    const a = ang[i];
    ctx.fillStyle = css(colors[i]);
    ctx.beginPath(); ctx.arc(cx + R * Math.cos(a), cy - R * Math.sin(a), n > 150 ? 2 : 4, 0, Math.PI * 2); ctx.fill();
    if (n <= 80) {
      ctx.save(); ctx.translate(cx + (R + 8) * Math.cos(a), cy - (R + 8) * Math.sin(a));
      let rot = -a; let align = 'left';
      if (Math.cos(a) < 0) { rot += Math.PI; align = 'right'; }
      ctx.rotate(rot); ctx.textAlign = align; ctx.fillStyle = '#aab6d3'; ctx.font = `${n > 70 ? 8 : 9}px system-ui`;
      ctx.fillText(labels[i].replace(/-(lh|rh)$/, ''), 0, 3); ctx.restore();
    }
  }
}
