// A Canvas2D-compatible context that records drawing as SVG, so every figure
// renders through the same code for the screen (canvas) and for vector export
// (SVG -> Typst PDF). Implements the subset of the Canvas2D API used by plots.js.

const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
const r2 = (v) => Math.round(v * 100) / 100;

let measurer = null;
function measureCtx() {
  if (!measurer) measurer = document.createElement('canvas').getContext('2d');
  return measurer;
}

/** Split a CSS color into an opaque color and an alpha. */
export function splitColor(c) {
  if (typeof c !== 'string') return ['#000', 1];
  const s = c.trim();
  let m = s.match(/^rgba?\(([^)]+)\)$/i);
  if (m) {
    const p = m[1].split(/[\s,/]+/).filter(Boolean).map(Number);
    return [`rgb(${p[0] | 0},${p[1] | 0},${p[2] | 0})`, p.length > 3 ? p[3] : 1];
  }
  m = s.match(/^#([0-9a-f]{8})$/i);
  if (m) return ['#' + m[1].slice(0, 6), parseInt(m[1].slice(6), 16) / 255];
  m = s.match(/^#([0-9a-f]{4})$/i);
  if (m) return ['#' + m[1].slice(0, 3), parseInt(m[1][3] + m[1][3], 16) / 255];
  if (s === 'transparent') return ['#000', 0];
  return [s, 1];
}

function parseFont(f) {
  // e.g. "600 11px Arimo, sans-serif" / "italic 10px system-ui"
  const m = String(f).match(/^\s*((?:italic|oblique|normal|bold|bolder|lighter|\d{3}|small-caps)\s+)*([\d.]+)px\s+(.+)$/i);
  if (!m) return { size: 10, family: '"IBM Plex Sans", Helvetica, Arial, sans-serif', weight: 'normal', style: 'normal' };
  const pre = (f.slice(0, f.indexOf(m[2] + 'px')) || '').toLowerCase();
  const w = (pre.match(/\b(bold|bolder|lighter|\d{3})\b/) || [])[1] || 'normal';
  const st = /italic|oblique/.test(pre) ? 'italic' : 'normal';
  return { size: +m[2], family: m[3], weight: w, style: st };
}

class Gradient {
  constructor(kind, args) { this.kind = kind; this.args = args; this.stops = []; }
  addColorStop(o, c) { this.stops.push([o, c]); }
}

export class SvgCtx {
  constructor(w, h) {
    this.w = w; this.h = h;
    this.defs = []; this.root = []; this.stack = [this.root];
    this.uid = 0;
    this.st = this.defaultState();
    this.saved = [];
    this.path = [];
    this.canvas = { width: w, height: h };
  }
  defaultState() {
    return { m: [1, 0, 0, 1, 0, 0], fillStyle: '#000', strokeStyle: '#000', lineWidth: 1, font: '10px "IBM Plex Sans"', textAlign: 'start',
      textBaseline: 'alphabetic', globalAlpha: 1, lineCap: 'butt', lineJoin: 'miter', dash: [], groups: 0 };
  }
  // ------------------------------------------------------------ state props
  get fillStyle() { return this.st.fillStyle; } set fillStyle(v) { this.st.fillStyle = v; }
  get strokeStyle() { return this.st.strokeStyle; } set strokeStyle(v) { this.st.strokeStyle = v; }
  get lineWidth() { return this.st.lineWidth; } set lineWidth(v) { this.st.lineWidth = v; }
  get font() { return this.st.font; } set font(v) { this.st.font = v; }
  get textAlign() { return this.st.textAlign; } set textAlign(v) { this.st.textAlign = v; }
  get textBaseline() { return this.st.textBaseline; } set textBaseline(v) { this.st.textBaseline = v; }
  get globalAlpha() { return this.st.globalAlpha; } set globalAlpha(v) { this.st.globalAlpha = v; }
  get lineCap() { return this.st.lineCap; } set lineCap(v) { this.st.lineCap = v; }
  get lineJoin() { return this.st.lineJoin; } set lineJoin(v) { this.st.lineJoin = v; }
  set imageSmoothingEnabled(v) { this.st.smooth = v; } get imageSmoothingEnabled() { return this.st.smooth !== false; }
  set imageSmoothingQuality(v) { }
  set shadowBlur(v) { } set shadowColor(v) { }
  setLineDash(d) { this.st.dash = d || []; }
  save() { this.saved.push({ ...this.st, m: [...this.st.m], dash: [...this.st.dash], groups: 0 }); }
  restore() {
    for (let i = 0; i < this.st.groups; i++) this.closeGroup();
    if (this.saved.length) this.st = this.saved.pop();
  }
  // -------------------------------------------------------------- transform
  setTransform(a, b, c, d, e, f) { if (typeof a === 'object') ({ a, b, c, d, e, f } = a); this.st.m = [a, b, c, d, e, f]; }
  resetTransform() { this.st.m = [1, 0, 0, 1, 0, 0]; }
  transform(a, b, c, d, e, f) {
    const [A, B, C, D, E, F] = this.st.m;
    this.st.m = [A * a + C * b, B * a + D * b, A * c + C * d, B * c + D * d, A * e + C * f + E, B * e + D * f + F];
  }
  translate(x, y) { this.transform(1, 0, 0, 1, x, y); }
  scale(x, y) { this.transform(x, 0, 0, y ?? x, 0, 0); }
  rotate(a) { const c = Math.cos(a), s = Math.sin(a); this.transform(c, s, -s, c, 0, 0); }
  P(x, y) { const [a, b, c, d, e, f] = this.st.m; return [a * x + c * y + e, b * x + d * y + f]; }
  sc() { const [a, b] = this.st.m; return Math.hypot(a, b); }
  // ------------------------------------------------------------------ paths
  beginPath() { this.path = []; }
  moveTo(x, y) { const p = this.P(x, y); this.path.push(['M', p]); }
  lineTo(x, y) { const p = this.P(x, y); this.path.push([this.path.length ? 'L' : 'M', p]); }
  closePath() { this.path.push(['Z']); }
  quadraticCurveTo(cx, cy, x, y) { this.path.push(['Q', this.P(cx, cy), this.P(x, y)]); }
  bezierCurveTo(c1x, c1y, c2x, c2y, x, y) { this.path.push(['C', this.P(c1x, c1y), this.P(c2x, c2y), this.P(x, y)]); }
  rect(x, y, w, h) { this.moveTo(x, y); this.lineTo(x + w, y); this.lineTo(x + w, y + h); this.lineTo(x, y + h); this.closePath(); }
  roundRect(x, y, w, h, r = 0) {
    r = Math.min(typeof r === 'number' ? r : (r[0] || 0), w / 2, h / 2);
    this.moveTo(x + r, y); this.lineTo(x + w - r, y); this.arcTo(x + w, y, x + w, y + r, r);
    this.lineTo(x + w, y + h - r); this.arcTo(x + w, y + h, x + w - r, y + h, r);
    this.lineTo(x + r, y + h); this.arcTo(x, y + h, x, y + h - r, r);
    this.lineTo(x, y + r); this.arcTo(x, y, x + r, y, r); this.closePath();
  }
  arcTo(x1, y1, x2, y2, r) { this.quadraticCurveTo(x1, y1, x2, y2); }
  arc(x, y, r, a0, a1, ccw = false) { this.ellipse(x, y, r, r, 0, a0, a1, ccw); }
  ellipse(x, y, rx, ry, rot, a0, a1, ccw = false) {
    let span = a1 - a0;
    if (!ccw && span < 0) span = span % (2 * Math.PI) + 2 * Math.PI;
    if (ccw && span > 0) span = span % (2 * Math.PI) - 2 * Math.PI;
    if (Math.abs(a1 - a0) >= 2 * Math.PI - 1e-9) span = ccw ? -2 * Math.PI : 2 * Math.PI;
    const n = Math.max(8, Math.ceil(Math.abs(span) / (Math.PI / 24)));
    const cr = Math.cos(rot), sr = Math.sin(rot);
    for (let i = 0; i <= n; i++) {
      const a = a0 + span * i / n, ex = rx * Math.cos(a), ey = ry * Math.sin(a);
      const px = x + ex * cr - ey * sr, py = y + ex * sr + ey * cr;
      if (i === 0) this.path.length ? this.lineTo(px, py) : this.moveTo(px, py); else this.lineTo(px, py);
    }
  }
  d() {
    return this.path.map(s => s[0] === 'Z' ? 'Z' : s[0] + s.slice(1).map(p => r2(p[0]) + ' ' + r2(p[1])).join(' ')).join('');
  }
  // ---------------------------------------------------------------- paint
  paint(style, alphaKey) {
    if (style instanceof Gradient) return [`url(#${this.gradient(style)})`, this.st.globalAlpha];
    const [c, a] = splitColor(style);
    return [c, a * this.st.globalAlpha];
  }
  gradient(g) {
    const id = 'g' + (++this.uid);
    const stops = g.stops.map(([o, c]) => { const [cc, a] = splitColor(c); return `<stop offset="${o}" stop-color="${cc}" stop-opacity="${a}"/>`; }).join('');
    if (g.kind === 'linear') {
      const [x0, y0, x1, y1] = g.args, p0 = this.P(x0, y0), p1 = this.P(x1, y1);
      this.defs.push(`<linearGradient id="${id}" gradientUnits="userSpaceOnUse" x1="${r2(p0[0])}" y1="${r2(p0[1])}" x2="${r2(p1[0])}" y2="${r2(p1[1])}">${stops}</linearGradient>`);
    } else {
      const [x0, y0, r0, x1, y1, r1] = g.args, p1 = this.P(x1, y1);
      this.defs.push(`<radialGradient id="${id}" gradientUnits="userSpaceOnUse" cx="${r2(p1[0])}" cy="${r2(p1[1])}" r="${r2(r1 * this.sc())}">${stops}</radialGradient>`);
    }
    return id;
  }
  createLinearGradient(...a) { return new Gradient('linear', a); }
  createRadialGradient(...a) { return new Gradient('radial', a); }
  emit(s) { this.stack[this.stack.length - 1].push(s); }
  strokeAttrs() {
    const [c, a] = this.paint(this.st.strokeStyle);
    const lw = this.st.lineWidth * this.sc();
    let s = `fill="none" stroke="${c}" stroke-width="${r2(lw)}"`;
    if (a < 1) s += ` stroke-opacity="${r2(a)}"`;
    if (this.st.lineCap !== 'butt') s += ` stroke-linecap="${this.st.lineCap}"`;
    if (this.st.lineJoin !== 'miter') s += ` stroke-linejoin="${this.st.lineJoin}"`;
    if (this.st.dash.length) s += ` stroke-dasharray="${this.st.dash.map(v => r2(v * this.sc())).join(' ')}"`;
    return s;
  }
  fillAttrs() {
    const [c, a] = this.paint(this.st.fillStyle);
    return `fill="${c}"` + (a < 1 ? ` fill-opacity="${r2(a)}"` : '');
  }
  stroke() { if (this.path.length) this.emit(`<path d="${this.d()}" ${this.strokeAttrs()}/>`); }
  fill(rule) { if (this.path.length) this.emit(`<path d="${this.d()}" ${this.fillAttrs()}${rule === 'evenodd' ? ' fill-rule="evenodd"' : ''}/>`); }
  fillRect(x, y, w, h) { const keep = this.path; this.beginPath(); this.rect(x, y, w, h); this.fill(); this.path = keep; }
  strokeRect(x, y, w, h) { const keep = this.path; this.beginPath(); this.rect(x, y, w, h); this.stroke(); this.path = keep; }
  clearRect() { }
  clip(rule) {
    const id = 'c' + (++this.uid);
    this.defs.push(`<clipPath id="${id}"><path d="${this.d()}"${rule === 'evenodd' ? ' clip-rule="evenodd"' : ''}/></clipPath>`);
    const g = [];
    this.emit({ open: `<g clip-path="url(#${id})">`, kids: g });
    this.stack.push(g);
    this.st.groups++;
  }
  closeGroup() { if (this.stack.length > 1) this.stack.pop(); }
  // ------------------------------------------------------------------ text
  measureText(t) { const c = measureCtx(); c.font = this.st.font; return c.measureText(t); }
  fillText(text, x, y) {
    const f = parseFont(this.st.font), [px, py] = this.P(x, y), [a, b] = this.st.m;
    const rot = Math.atan2(b, a) * 180 / Math.PI, size = f.size * this.sc();
    const anchor = { start: 'start', left: 'start', center: 'middle', end: 'end', right: 'end' }[this.st.textAlign] || 'start';
    const base = { top: 'hanging', hanging: 'hanging', middle: 'central', alphabetic: 'auto', ideographic: 'auto', bottom: 'text-after-edge' }[this.st.textBaseline] || 'auto';
    // usvg/Typst handle dominant-baseline poorly: shift manually instead
    const dy = base === 'hanging' ? size * 0.78 : base === 'central' ? size * 0.35 : base === 'text-after-edge' ? -size * 0.22 : 0;
    const [c, al] = this.paint(this.st.fillStyle);
    const tr = Math.abs(rot) > 0.01 ? ` transform="rotate(${r2(rot)} ${r2(px)} ${r2(py)})"` : '';
    this.emit(`<text x="${r2(px)}" y="${r2(py + dy)}" font-family="${esc(f.family.replace(/"/g, "'"))}" font-size="${r2(size)}"` +
      (f.weight !== 'normal' ? ` font-weight="${f.weight}"` : '') + (f.style !== 'normal' ? ` font-style="${f.style}"` : '') +
      ` text-anchor="${anchor}" fill="${c}"${al < 1 ? ` fill-opacity="${r2(al)}"` : ''}${tr}>${esc(text)}</text>`);
  }
  strokeText() { }
  // ----------------------------------------------------------------- images
  drawImage(img, ...a) {
    let sx = 0, sy = 0, sw = img.width, sh = img.height, dx, dy, dw, dh;
    if (a.length === 2) [dx, dy] = a, dw = sw, dh = sh;
    else if (a.length === 4) [dx, dy, dw, dh] = a;
    else [sx, sy, sw, sh, dx, dy, dw, dh] = a;
    const c = document.createElement('canvas'); c.width = Math.max(1, Math.round(sw)); c.height = Math.max(1, Math.round(sh));
    c.getContext('2d').drawImage(img, sx, sy, sw, sh, 0, 0, c.width, c.height);
    const url = c.toDataURL('image/png');
    const [ma, mb, mc, md, me, mf] = this.st.m;
    const smooth = this.st.smooth === false ? ' style="image-rendering:pixelated" image-rendering="optimizeSpeed"' : '';
    this.emit(`<image href="${url}" xlink:href="${url}" x="0" y="0" width="${c.width}" height="${c.height}" preserveAspectRatio="none"${smooth}` +
      ` transform="matrix(${[ma, mb, mc, md, me, mf].map(r2).join(' ')}) translate(${r2(dx)} ${r2(dy)}) scale(${dw / c.width} ${dh / c.height})"` +
      (this.st.globalAlpha < 1 ? ` opacity="${this.st.globalAlpha}"` : '') + '/>');
  }
  createImageData(w, h) { return new ImageData(w, h); }
  putImageData(img, x, y) { const c = new OffscreenCanvas(img.width, img.height); c.getContext('2d').putImageData(img, 0, 0); this.drawImage(c, x, y); }
  // ---------------------------------------------------------------- output
  serialize(nodes) { return nodes.map(n => typeof n === 'string' ? n : n.open + this.serialize(n.kids) + '</g>').join(''); }
  toString(bg) {
    return `<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="${this.w}" height="${this.h}" viewBox="0 0 ${this.w} ${this.h}">` +
      (this.defs.length ? `<defs>${this.defs.join('')}</defs>` : '') +
      (bg ? `<rect width="100%" height="100%" fill="${bg}"/>` : '') + this.serialize(this.root) + '</svg>';
  }
}
