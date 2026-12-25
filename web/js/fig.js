// Interactive figure framework: every plot is a Figure with zoom/pan, brush
// selection, hover inspection, linked cursors (through the bus), pinned
// annotations with dynamic connectors, and SVG / PNG / CSV / JSON export.
import { SvgCtx } from './svgctx.js';
import { palette, printPalette } from './theme.js';
import { annoIn, annoOut } from './motion.js';

// ------------------------------------------------------------------ bus
/** Linked state shared by all figures (time, channel, ROI, edge, ...). */
export const bus = {
  state: {}, ls: {},
  on(k, fn) { (this.ls[k] ||= new Set()).add(fn); return () => this.ls[k].delete(fn); },
  get(k) { return this.state[k]; },
  set(k, v, src) {
    const old = this.state[k];
    if (old === v || (v && old && typeof v === 'object' && JSON.stringify(v) === JSON.stringify(old))) return;
    this.state[k] = v;
    (this.ls[k] || []).forEach(fn => { try { fn(v, src); } catch (e) { console.error(e); } });
  },
};

export const figures = new Map();
export const hooks = { pdf: null, pdfSized: null, pub: null, annotationsChanged: null, reportChanged: null, mesh: null };
/** Annotation colors (cycled with the palette button on a pinned note). */
export const ANNO_COLORS = ['#FA4616', '#0ea5e9', '#22a06b', '#9b6cf0', '#d19a21', '#e0559b'];
const CONN_STYLES = ['curve', 'elbow', 'straight'];
/** The figure under the pointer (for the P shortcut). */
let hovered = null;
window.addEventListener('keydown', (e) => {
  if (!hovered || e.ctrlKey || e.metaKey || e.altKey || /INPUT|TEXTAREA|SELECT/.test(e.target.tagName) || e.target.isContentEditable) return;
  if ((e.key === 'p' || e.key === 'P') && hovered._hoverP) { e.preventDefault(); hovered.pin(hovered._hoverP, hovered._hoverHit); }
});

export const ICON = {
  reset: '<path d="M4 4v5h5M20 20v-5h-5M5.6 15A7 7 0 0 0 18 17M18.4 9A7 7 0 0 0 6 7"/>',
  pin: '<path d="M9 3h6l-1 6 4 4H6l4-4-1-6zM12 13v8"/>',
  dl: '<path d="M12 3v12m0 0-4.5-4.5M12 15l4.5-4.5M4 19h16"/>',
  zoom: '<circle cx="10.5" cy="10.5" r="6.5"/><path d="m15.5 15.5 5 5M8 10.5h5M10.5 8v5"/>',
  x: '<path d="M6 6l12 12M18 6 6 18"/>',
  play: '<path d="M7 4.5v15l12.5-7.5z"/>',
  pause: '<path d="M7 4.5h3.5v15H7zM13.5 4.5H17v15h-3.5z"/>',
  first: '<path d="M6 5v14M19 5 9 12l10 7z"/>',
  last: '<path d="M18 5v14M5 5l10 7-10 7z"/>',
  loop: '<path d="M4 12a7 7 0 0 1 12-5l2 2M20 12a7 7 0 0 1-12 5l-2-2M18 4v5h-5M6 20v-5h5"/>',
  expand: '<path d="M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5"/>',
  pdf: '<path d="M6 3h8l4 4v14H6zM14 3v4h4M9 13h6M9 17h4"/>',
  svg: '<path d="M4 18c4-10 12-2 16-12M4 18h0M20 6h0"/><circle cx="4" cy="18" r="1.6"/><circle cx="20" cy="6" r="1.6"/>',
  csv: '<path d="M4 5h16v14H4zM4 10h16M4 14.5h16M10 5v14"/>',
  json: '<path d="M9 4c-2 0-2 1.5-2 3s0 3-2 3c2 0 2 1.5 2 3s0 3 2 3M15 4c2 0 2 1.5 2 3s0 3 2 3c-2 0-2 1.5-2 3s0 3-2 3"/>',
  report: '<path d="M6 3h8l4 4v14H6zM14 3v4h4"/><path class="tick" d="M9 14l2.2 2.2L15.5 12"/>',
  edit: '<path d="M4 20h4L19 9l-4-4L4 16z M13.5 6.5l4 4"/>',
  palette: '<circle cx="12" cy="12" r="8.5"/><circle cx="9" cy="9" r="1.4"/><circle cx="14.5" cy="8.5" r="1.4"/><circle cx="16" cy="13.5" r="1.4"/>',
  conn: '<path d="M4 18c6 0 4-12 12-12"/><circle cx="4" cy="18" r="1.8"/><path d="M15 3.5 18 6l-3 2.5"/>',
  quad: '<rect x="3.5" y="3.5" width="7" height="7" rx="1.5"/><rect x="13.5" y="3.5" width="7" height="7" rx="1.5"/><rect x="3.5" y="13.5" width="7" height="7" rx="1.5"/><rect x="13.5" y="13.5" width="7" height="7" rx="1.5"/>',
  cube: '<path d="M12 3 20 7.5v9L12 21l-8-4.5v-9z M4 7.5l8 4.5 8-4.5M12 12v9"/>',
};
export const icon = (k, cls = '') => `<svg class="ic ${cls}" viewBox="0 0 24 24" aria-hidden="true">${ICON[k]}</svg>`;

const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const escH = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;');
let annoSeq = 0;

export function download(name, data, type) {
  const a = document.createElement('a');
  a.href = typeof data === 'string' && data.startsWith('data:') ? data : URL.createObjectURL(data instanceof Blob ? data : new Blob([data], { type }));
  a.download = name; document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 4000);
}

// ---------------------------------------------------------------- Figure
export class Figure {
  /**
   * spec: { id, title, subtitle, section, zoom: 'x'|'xy'|'px'|null, height,
   *   ready(): bool, empty: html, render(ctx, w, h, fig, pal) -> layout,
   *   hover(px, py, fig) -> {html, text, anchor, onHover}, click(px, py, hit, fig), select(range, fig),
   *   wheelY(factor, fig), leave(), csv() -> string|{name:csv}, json() -> object, project3d(p) }
   */
  constructor(host, spec) {
    this.spec = spec; this.id = spec.id; this.section = spec.section;
    this.view = { x: null, y: null }; this.pz = { k: 1, tx: 0, ty: 0 };
    this.annos = []; this.markers = {}; this.sel = null; this.annotate = false; this.L = null; this.inReport = true;
    this.host = host;
    host.classList.add('fig');
    if (spec.height) host.style.setProperty('--fig-h', spec.height + 'px');
    host.innerHTML = `
      <div class="fig-head">
        <div class="fig-title"><span>${spec.title}</span><small>${spec.subtitle || ''}</small></div>
        <div class="fig-extra"></div>
        <div class="fig-tools">
          ${spec.zoom ? `<button class="tool" data-a="reset" title="Reset zoom (double-click)">${icon('reset')}</button>` : ''}
          <button class="tool" data-a="pin" title="Pin annotations: click a point (or Alt+click, or press P while hovering)">${icon('pin')}</button>
          <button class="tool rep-tog on" data-a="rep" title="Included in the PDF report (click to leave it out)">${icon('report')}</button>
          <div class="menu"><button class="tool" data-a="dl" title="Export this figure">${icon('dl')}</button>
            <div class="menu-pop"><button data-x="pub" class="pub-btn">Publication figure…</button><button data-x="svg">SVG vector</button><button data-x="pdf">PDF (Typst)</button><button data-x="png">PNG image</button><button data-x="csv">CSV data</button><button data-x="json">JSON data</button>${spec.meshes ? '<hr><button data-x="mesh-gltf">3D mesh · glTF</button><button data-x="mesh-ply">3D mesh · PLY (colors)</button><button data-x="mesh-obj">3D mesh · OBJ</button>' : ''}</div></div>
        </div>
      </div>
      <div class="fig-body">
        ${spec.custom ? '' : '<canvas class="fig-canvas"></canvas>'}
        <svg class="fig-over"></svg>
        <div class="fig-annos"></div>
        <div class="fig-tip"></div>
        <div class="fig-sel"><button data-s="zoom">${icon('zoom')} zoom</button><button data-s="clear">${icon('x')}</button></div>
        <div class="fig-empty">${spec.empty || 'No data yet'}</div>
      </div>`;
    this.body = host.querySelector('.fig-body');
    this.canvas = host.querySelector('.fig-canvas');
    this.over = host.querySelector('.fig-over');
    this.annoEl = host.querySelector('.fig-annos');
    this.tip = host.querySelector('.fig-tip');
    this.selEl = host.querySelector('.fig-sel');
    this.extra = host.querySelector('.fig-extra');
    if (spec.custom) spec.custom(this.body, this);
    host.querySelector('[data-a=reset]')?.addEventListener('click', () => this.reset());
    host.querySelector('[data-a=pin]').addEventListener('click', (e) => { this.annotate = !this.annotate; e.currentTarget.classList.toggle('on', this.annotate); this.body.classList.toggle('annotating', this.annotate); });
    host.querySelector('[data-a=rep]').addEventListener('click', (e) => { e.stopPropagation(); this.setInReport(!this.inReport); });
    host.querySelectorAll('.menu-pop button').forEach(b => b.addEventListener('click', () => this.export(b.dataset.x)));
    this.selEl.querySelector('[data-s=zoom]').addEventListener('click', () => this.zoomToSelection());
    this.selEl.querySelector('[data-s=clear]').addEventListener('click', () => this.clearSelection());
    this.bindPointer();
    new ResizeObserver(() => this.redraw()).observe(this.body);
    figures.set(this.id, this);
  }

  ready() { return this.spec.ready ? !!this.spec.ready() : true; }
  setInReport(on, quiet = false) {
    this.inReport = !!on;
    const b = this.host.querySelector('[data-a=rep]');
    b.classList.toggle('on', this.inReport);
    b.title = this.inReport ? 'Included in the PDF report (click to leave it out)' : 'Left out of the PDF report (click to include it)';
    this.host.classList.toggle('no-report', !this.inReport);
    if (!quiet) hooks.reportChanged?.(this);
  }
  redraw() {
    if (this._raf) return;
    this._raf = requestAnimationFrame(() => { this._raf = 0; this.draw(); });
  }
  draw() {
    const ok = this.ready();
    this.host.classList.toggle('empty', !ok);
    if (!ok || !this.body.offsetParent) { if (!ok) this.over.innerHTML = ''; return; }
    if (this.spec.custom) { this.L = this.spec.render?.(null, this.body.clientWidth, this.body.clientHeight, this, palette()) || this.L; this.drawOverlay(); return; }
    const dpr = window.devicePixelRatio || 1, w = this.body.clientWidth, h = this.body.clientHeight;
    if (w < 10 || h < 10) return;
    const cv = this.canvas;
    if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
    const ctx = cv.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, w, h);
    ctx.save();
    if (this.spec.zoom === 'px') ctx.transform(this.pz.k, 0, 0, this.pz.k, this.pz.tx, this.pz.ty);
    try { this.L = this.spec.render(ctx, w, h, this, palette()) || null; } catch (e) { console.error(this.id, e); }
    ctx.restore();
    this.drawOverlay();
  }

  // ---------------------------------------------------------- coordinates
  local(e) { const r = this.body.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; }
  /** screen px -> figure px (undo px-zoom) */
  unzoom(p) { return this.spec.zoom === 'px' ? [(p[0] - this.pz.tx) / this.pz.k, (p[1] - this.pz.ty) / this.pz.k] : p; }
  rezoom(p) { return this.spec.zoom === 'px' ? [p[0] * this.pz.k + this.pz.tx, p[1] * this.pz.k + this.pz.ty] : p; }
  anchorPx(a, L = this.L) {
    if (!a) return null;
    if (a.space === 'data') return L && L.X ? [L.X(a.x), L.Y(a.y)] : null;
    if (a.space === '3d') return this.spec.project3d ? this.spec.project3d(a.p, a) : null;
    return this.rezoom([a.x, a.y]);
  }
  hasXY() { return this.L && this.L.X && (this.spec.zoom === 'x' || this.spec.zoom === 'xy'); }

  // ------------------------------------------------------------- pointer
  bindPointer() {
    const b = this.body;
    let drag = null;
    b.addEventListener('pointerdown', (e) => {
      if (e.button !== 0 || e.target.closest('.anno, .anno-pt, .fig-sel, button, input, select')) return;
      if (!this.ready()) return;
      const p = this.local(e);
      drag = { p0: p, moved: false, brush: e.shiftKey && this.spec.zoom, view: { x: this.view.x || this.L?.xr, y: this.view.y || this.L?.yr }, pz: { ...this.pz }, e0: e };
      if (this.spec.pointerDown?.(p, e, this)) { drag.custom = true; }
      if (!this.spec.custom) b.setPointerCapture(e.pointerId);
    });
    b.addEventListener('pointermove', (e) => {
      const p = this.local(e);
      if (drag) {
        const dx = p[0] - drag.p0[0], dy = p[1] - drag.p0[1];
        if (Math.abs(dx) + Math.abs(dy) > 3) drag.moved = true;
        if (!drag.moved || drag.custom) { if (drag.custom) this.spec.pointerDrag?.(p, e, this); return; }
        if (drag.brush) { this.sel = { p0: drag.p0, p1: p }; this.drawOverlay(); return; }
        this.pan(dx, dy, drag);
        return;
      }
      if (e.target.closest?.('.anno, .anno-pt')) { this.tip.classList.remove('show'); return; }
      this.hover(p, e);
    });
    b.addEventListener('pointerup', (e) => {
      if (!drag) return;
      const p = this.local(e), d = drag; drag = null;
      if (d.custom) { this.spec.pointerUp?.(p, e, this); }
      if (d.brush && d.moved) { this.finishSelection(); return; }
      if (!d.moved) {
        const hit = this.spec.hover ? this.spec.hover(...this.unzoom(p), this) : null;
        if (this.annotate || e.altKey) this.pin(p, hit);
        else this.spec.click?.(...this.unzoom(p), hit, this, e);
      } else this.spec.panEnd?.(this);
    });
    b.addEventListener('pointerenter', () => { hovered = this; });
    b.addEventListener('pointerleave', () => { if (hovered === this) hovered = null; this._hoverP = null; this.tip.classList.remove('show'); this.cross = null; this.drawOverlay(); this.spec.leave?.(this); });
    b.addEventListener('dblclick', (e) => { if (!e.target.closest('.anno, .anno-pt')) this.reset(); });
    b.addEventListener('wheel', (e) => {
      if (!this.spec.zoom || !this.ready()) return;
      e.preventDefault();
      const f = Math.exp(clamp(e.deltaY, -200, 200) * 0.0016), p = this.local(e);
      if (this.spec.zoom === 'px') {
        const k = clamp(this.pz.k / f, 1, 12);
        const s = k / this.pz.k;
        this.pz = k === 1 ? { k: 1, tx: 0, ty: 0 } : { k, tx: p[0] - (p[0] - this.pz.tx) * s, ty: p[1] - (p[1] - this.pz.ty) * s };
        this.redraw(); return;
      }
      if (!this.L || !this.L.iX) return;
      if (e.shiftKey && this.spec.wheelY) { this.spec.wheelY(f, this); return; }
      const L = this.L, full = L.full || {};
      if (e.shiftKey && this.spec.zoom === 'xy') {
        const yr = this.view.y || L.yr, c = L.iY(p[1]);
        this.view.y = [c + (yr[0] - c) * f, c + (yr[1] - c) * f];
      } else {
        const xr = this.view.x || L.xr, c = L.iX(p[0]);
        let nx = [c + (xr[0] - c) * f, c + (xr[1] - c) * f];
        if (full.x) {
          const span = Math.min(nx[1] - nx[0], full.x[1] - full.x[0]);
          if (span >= (full.x[1] - full.x[0]) * 0.999) nx = null;
          else { nx[0] = clamp(nx[0], full.x[0], full.x[1] - span); nx[1] = nx[0] + span; }
        }
        this.view.x = nx;
        if (this.spec.zoom === 'xy' && this.spec.zoomBoth) {
          const yr = this.view.y || L.yr, cy = L.iY(p[1]);
          this.view.y = nx ? [cy + (yr[0] - cy) * f, cy + (yr[1] - cy) * f] : null;
        }
      }
      this.spec.viewChanged?.(this);
      this.redraw();
    }, { passive: false });
  }

  pan(dx, dy, d) {
    if (this.spec.zoom === 'px') { this.pz = { k: d.pz.k, tx: d.pz.tx + dx, ty: d.pz.ty + dy }; if (this.pz.k === 1) this.pz = { k: 1, tx: 0, ty: 0 }; this.redraw(); return; }
    if (!this.L || !this.L.iX || !this.spec.zoom || !d.view.x) return;
    const L = this.L, xr = d.view.x, full = L.full || {};
    const sx = (xr[1] - xr[0]) / L.w;
    let nx = [xr[0] - dx * sx, xr[1] - dx * sx];
    if (full.x) { const span = nx[1] - nx[0]; nx[0] = clamp(nx[0], full.x[0], Math.max(full.x[0], full.x[1] - span)); nx[1] = nx[0] + span; }
    this.view.x = nx;
    if (this.spec.zoom === 'xy' && d.view.y && this.view.y) { const yr = d.view.y, sy = (yr[1] - yr[0]) / L.h; this.view.y = [yr[0] + dy * sy, yr[1] + dy * sy]; }
    this.spec.viewChanged?.(this);
    this.redraw();
  }
  reset() { this.view = { x: null, y: null }; this.pz = { k: 1, tx: 0, ty: 0 }; this.clearSelection(); this.spec.viewChanged?.(this); this.redraw(); }

  hover(p, e) {
    if (!this.ready() || !this.spec.hover) return;
    const q = this.unzoom(p);
    const hit = this.spec.hover(q[0], q[1], this);
    this._hoverP = p; this._hoverHit = hit;
    this.cross = this.hasXY() && this.L && p[0] >= this.L.x && p[0] <= this.L.x + this.L.w ? p[0] : null;
    if (hit && hit.html) {
      this.tip.innerHTML = hit.html + '<div class="tip-hint">P or Alt+click to pin</div>';
      const w = this.body.clientWidth, tw = this.tip.offsetWidth || 160;
      this.tip.style.left = (p[0] + 14 + tw > w ? p[0] - tw - 12 : p[0] + 14) + 'px';
      this.tip.style.top = Math.max(4, p[1] - 10) + 'px';
      this.tip.classList.add('show');
    } else this.tip.classList.remove('show');
    hit?.onHover?.();
    this.drawOverlay();
  }

  // ----------------------------------------------------------- selection
  finishSelection() {
    const s = this.sel; if (!s) return;
    const L = this.L;
    let range;
    if (this.hasXY()) {
      const xa = [L.iX(Math.min(s.p0[0], s.p1[0])), L.iX(Math.max(s.p0[0], s.p1[0]))];
      const ya = this.spec.zoom === 'xy' ? [L.iY(Math.max(s.p0[1], s.p1[1])), L.iY(Math.min(s.p0[1], s.p1[1]))] : null;
      range = { x: xa, y: ya };
    } else range = { px: [this.unzoom(s.p0), this.unzoom(s.p1)] };
    this.sel.range = range;
    this.selEl.style.left = Math.max(s.p0[0], s.p1[0]) - 4 + 'px'; this.selEl.style.top = Math.min(s.p0[1], s.p1[1]) + 4 + 'px';
    this.selEl.classList.add('show');
    this.spec.select?.(range, this);
    this.drawOverlay();
  }
  zoomToSelection() {
    const r = this.sel?.range; if (!r) return;
    if (r.x) { this.view.x = r.x; if (r.y) this.view.y = r.y; }
    else if (r.px) {
      const [a, b] = r.px, w = this.body.clientWidth, h = this.body.clientHeight;
      const k = clamp(Math.min(w / Math.max(4, Math.abs(b[0] - a[0])), h / Math.max(4, Math.abs(b[1] - a[1]))), 1, 12);
      const cx = (a[0] + b[0]) / 2, cy = (a[1] + b[1]) / 2;
      this.pz = { k, tx: w / 2 - cx * k, ty: h / 2 - cy * k };
    }
    this.clearSelection(); this.spec.viewChanged?.(this); this.redraw();
  }
  clearSelection() { this.sel = null; this.selEl.classList.remove('show'); this.spec.select?.(null, this); this.drawOverlay(); }

  // --------------------------------------------------------- annotations
  // A pinned annotation keeps the hover content (rich HTML with the ROI color
  // swatch) until it is edited. It has a draggable label, a draggable anchor
  // (dropping it re-reads the hover content at the new point), a connector whose
  // shape (curve / elbow / straight) and color can be changed, and edit / delete
  // buttons. All of it is saved in the session and drawn into every export.
  anchorFor(p, hit) {
    if (hit?.anchor) return { ...hit.anchor };
    if (this.hasXY()) return { space: 'data', x: this.L.iX(p[0]), y: this.L.iY(p[1]) };
    const q = this.unzoom(p); return { space: 'px', x: q[0], y: q[1] };
  }
  static hitContent(hit) {
    const html = hit?.html || '';
    const text = (hit?.text || (html ? html.replace(/<br\s*\/?>/g, '\n').replace(/<[^>]+>/g, '').replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&amp;/g, '&') : '') || 'note').trim();
    const sw = (html.match(/class="sw"[^>]*background:\s*([^;"]+)/) || [])[1] || null;
    return { html, text, sw };
  }
  pin(p, hit) {
    const anchor = this.anchorFor(p, hit);
    const w = this.body.clientWidth;
    const c = Figure.hitContent(hit);
    const a = { id: 'a' + (++annoSeq) + Date.now().toString(36).slice(-3), ...anchor, dx: p[0] > w * 0.6 ? -170 : 46, dy: p[1] < 70 ? 44 : -58, ...c, edited: false, color: ANNO_COLORS[this.annos.length % ANNO_COLORS.length], conn: 'curve' };
    this.annos.push(a);
    this.drawOverlay();
    hooks.annotationsChanged?.();
    return a;
  }
  removeAnno(id) {
    const els = [...this.annoEl.querySelectorAll(`[data-id="${id}"]`)];
    this.over.querySelectorAll(`[data-id="${id}"]`).forEach(e => e.style.opacity = '0');
    annoOut(els, () => { this.annos = this.annos.filter(a => a.id !== id); this.drawOverlay(); hooks.annotationsChanged?.(); });
  }

  /** Label box and connector for an anchor point p and a label of size (tw, th). */
  annoGeom(a, p, tw, th) {
    const bx = p[0] + a.dx, by = p[1] + a.dy;
    const cands = [[bx + tw / 2, by], [bx + tw / 2, by + th], [bx, by + th / 2], [bx + tw, by + th / 2]];
    let end = cands[0], bd = Infinity;
    for (const c of cands) { const dd = Math.hypot(c[0] - p[0], c[1] - p[1]); if (dd < bd) { bd = dd; end = c; } }
    const horiz = end === cands[2] || end === cands[3];
    let d;
    const st = a.conn || 'curve';
    if (st === 'straight') d = `M${p[0]},${p[1]} L${end[0]},${end[1]}`;
    else if (st === 'elbow') d = horiz ? `M${p[0]},${p[1]} L${p[0]},${end[1]} L${end[0]},${end[1]}` : `M${p[0]},${p[1]} L${end[0]},${p[1]} L${end[0]},${end[1]}`;
    else { const mx = (p[0] + end[0]) / 2, my = (p[1] + end[1]) / 2; d = horiz ? `M${p[0]},${p[1]} C${mx},${p[1]} ${mx},${end[1]} ${end[0]},${end[1]}` : `M${p[0]},${p[1]} C${p[0]},${my} ${end[0]},${my} ${end[0]},${end[1]}`; }
    return { bx, by, tw, th, end, d, horiz };
  }
  /** Lines of plain text for exports. */
  static annoLines(a) { return String(a.text).split('\n').map(l => l.trim()).filter(Boolean).slice(0, 7); }

  drawOverlay() {
    const w = this.body.clientWidth, h = this.body.clientHeight;
    let s = '';
    const L = this.L;
    if (L && L.X && this.ready()) {
      for (const [k, m] of Object.entries(this.markers)) {
        if (m == null) continue;
        const list = Array.isArray(m) ? m : [m];
        for (const mk of list) {
          if (mk.x != null) { const x = L.X(mk.x); if (x >= L.x - 1 && x <= L.x + L.w + 1) s += `<line class="mk mk-${k}" x1="${x}" x2="${x}" y1="${L.y}" y2="${L.y + L.h}"/>`; }
          if (mk.x0 != null) { const x0 = clamp(L.X(mk.x0), L.x, L.x + L.w), x1 = clamp(L.X(mk.x1), L.x, L.x + L.w); if (x1 > x0) s += `<rect class="mk-band" x="${x0}" y="${L.y}" width="${x1 - x0}" height="${L.h}"/>`; }
        }
      }
      if (this.cross != null) s += `<line class="cross" x1="${this.cross}" x2="${this.cross}" y1="${L.y}" y2="${L.y + L.h}"/>`;
    }
    if (this.sel) {
      const { p0, p1 } = this.sel;
      let x = Math.min(p0[0], p1[0]), y = Math.min(p0[1], p1[1]), ww = Math.abs(p1[0] - p0[0]), hh = Math.abs(p1[1] - p0[1]);
      if (this.spec.zoom === 'x' && L) { y = L.y; hh = L.h; }
      s += `<rect class="selbox" x="${x}" y="${y}" width="${ww}" height="${hh}" rx="3"/>`;
    }
    // labels first (HTML, re-used between frames so dragging and editing survive redraws), then connectors
    const ok = this.ready();
    const seen = new Set();
    const geo = [];
    for (const a of this.annos) {
      const p = ok ? this.anchorPx(a) : null;
      if (!p || !isFinite(p[0]) || !isFinite(p[1])) continue;
      seen.add(a.id);
      let el = this.annoEl.querySelector(`.anno[data-id="${a.id}"]`);
      if (!el) {
        el = document.createElement('div'); el.className = 'anno'; el.dataset.id = a.id;
        el.innerHTML = `<div class="anno-t"></div><div class="anno-bar"><button data-b="edit" title="Edit text (or double-click)">${icon('edit')}</button><button data-b="color" title="Color">${icon('palette')}</button><button data-b="conn" title="Connector shape: curve, elbow, straight">${icon('conn')}</button><button data-b="del" title="Delete">${icon('x')}</button></div>`;
        const pt = document.createElement('div'); pt.className = 'anno-pt'; pt.dataset.id = a.id; pt.title = 'Drag to move the anchor';
        this.annoEl.append(el, pt);
        this.bindAnno(el, pt);
        annoIn(el, pt);
      }
      const t = el.querySelector('.anno-t');
      const key = `${a.edited}|${a.text}|${a.edited ? '' : a.html}`;
      if (t.dataset.key !== key && t.contentEditable !== 'true') {
        t.dataset.key = key;
        t.innerHTML = !a.edited && a.html ? a.html : escH(a.text).replace(/\n/g, '<br>');
      }
      el.style.setProperty('--ac', a.color || ANNO_COLORS[0]);
      el.style.left = p[0] + a.dx + 'px'; el.style.top = p[1] + a.dy + 'px';
      const pt = this.annoEl.querySelector(`.anno-pt[data-id="${a.id}"]`);
      pt.style.setProperty('--ac', a.color || ANNO_COLORS[0]); pt.style.left = p[0] + 'px'; pt.style.top = p[1] + 'px';
      geo.push([a, p, el]);
    }
    this.annoEl.querySelectorAll('.anno, .anno-pt').forEach(el => { if (!seen.has(el.dataset.id)) el.remove(); });
    for (const [a, p, el] of geo) {
      const g = this.annoGeom(a, p, el.offsetWidth || 120, el.offsetHeight || 24);
      const col = a.color || ANNO_COLORS[0];
      s += `<path class="conn" data-id="${a.id}" d="${g.d}" stroke="${col}"/><circle class="anchor-ring" cx="${p[0]}" cy="${p[1]}" r="8" stroke="${col}"/><circle class="anchor" data-id="${a.id}" cx="${p[0]}" cy="${p[1]}" r="3.8" fill="${col}"/><circle class="conn-end" data-id="${a.id}" cx="${g.end[0]}" cy="${g.end[1]}" r="2.4" fill="${col}"/>`;
    }
    this.over.setAttribute('viewBox', `0 0 ${w} ${h}`);
    this.over.innerHTML = s;
  }

  /** Redraw one connector while its label or anchor is dragged. */
  updateConnector(a, p) {
    const el = this.annoEl.querySelector(`.anno[data-id="${a.id}"]`); if (!el || !p) return;
    const g = this.annoGeom(a, p, el.offsetWidth, el.offsetHeight);
    this.over.querySelector(`path.conn[data-id="${a.id}"]`)?.setAttribute('d', g.d);
    const an = this.over.querySelector(`circle.anchor[data-id="${a.id}"]`); if (an) { an.setAttribute('cx', p[0]); an.setAttribute('cy', p[1]); }
    const ce = this.over.querySelector(`circle.conn-end[data-id="${a.id}"]`); if (ce) { ce.setAttribute('cx', g.end[0]); ce.setAttribute('cy', g.end[1]); }
  }

  bindAnno(el, pt) {
    const id = el.dataset.id, A = () => this.annos.find(x => x.id === id);
    const t = el.querySelector('.anno-t');
    const edit = () => {
      const a = A(); if (!a) return;
      t.textContent = a.text; t.contentEditable = 'true'; t.focus(); el.classList.add('editing');
      const r = document.createRange(); r.selectNodeContents(t); const sel = getSelection(); sel.removeAllRanges(); sel.addRange(r);
    };
    el.querySelector('[data-b=del]').addEventListener('click', (e) => { e.stopPropagation(); this.removeAnno(id); });
    el.querySelector('[data-b=edit]').addEventListener('click', (e) => { e.stopPropagation(); edit(); });
    el.querySelector('[data-b=color]').addEventListener('click', (e) => { e.stopPropagation(); const a = A(); a.color = ANNO_COLORS[(ANNO_COLORS.indexOf(a.color) + 1) % ANNO_COLORS.length]; this.drawOverlay(); hooks.annotationsChanged?.(); });
    el.querySelector('[data-b=conn]').addEventListener('click', (e) => { e.stopPropagation(); const a = A(); a.conn = CONN_STYLES[(CONN_STYLES.indexOf(a.conn || 'curve') + 1) % CONN_STYLES.length]; this.drawOverlay(); hooks.annotationsChanged?.(); });
    el.addEventListener('dblclick', (e) => { e.stopPropagation(); edit(); });
    t.addEventListener('keydown', (e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); t.blur(); } if (e.key === 'Escape') { t.dataset.cancel = 1; t.blur(); } e.stopPropagation(); });
    t.addEventListener('blur', () => {
      if (t.contentEditable !== 'true') return;
      t.contentEditable = 'false'; el.classList.remove('editing');
      const a = A(); if (!a) return;
      if (!t.dataset.cancel) { const v = t.innerText.trim(); if (v && v !== a.text) { a.text = v; a.edited = true; } }
      delete t.dataset.cancel; t.dataset.key = '';
      this.drawOverlay(); hooks.annotationsChanged?.();
    });
    // drag the label
    let d = null;
    el.addEventListener('pointerdown', (e) => { if (t.contentEditable === 'true' || e.target.closest('button')) return; e.stopPropagation(); const a = A(); d = { x: e.clientX, y: e.clientY, dx: a.dx, dy: a.dy }; el.setPointerCapture(e.pointerId); el.classList.add('drag'); });
    el.addEventListener('pointermove', (e) => { if (!d) return; const a = A(); a.dx = d.dx + e.clientX - d.x; a.dy = d.dy + e.clientY - d.y; const p = this.anchorPx(a); if (p) { el.style.left = p[0] + a.dx + 'px'; el.style.top = p[1] + a.dy + 'px'; this.updateConnector(a, p); } });
    el.addEventListener('pointerup', () => { if (d) { d = null; el.classList.remove('drag'); hooks.annotationsChanged?.(); } });
    // drag the anchor: the label stays where it is, the connector follows, and the
    // content is re-read at the drop point unless the text was edited by hand
    let q = null;
    pt.addEventListener('pointerdown', (e) => { e.stopPropagation(); e.preventDefault(); const a = A(), p = this.anchorPx(a); if (!p) return; q = { label: [p[0] + a.dx, p[1] + a.dy] }; pt.setPointerCapture(e.pointerId); pt.classList.add('drag'); });
    pt.addEventListener('pointermove', (e) => {
      if (!q) return; const a = A(), p = this.local(e);
      pt.style.left = p[0] + 'px'; pt.style.top = p[1] + 'px';
      const tmp = { ...a, dx: q.label[0] - p[0], dy: q.label[1] - p[1] }; this.updateConnector(tmp, p);
    });
    pt.addEventListener('pointerup', (e) => {
      if (!q) return; pt.classList.remove('drag');
      const a = A(), p = this.local(e), lab = q.label; q = null;
      const hit = this.spec.hover ? this.spec.hover(...this.unzoom(p), this) : null;
      Object.assign(a, this.anchorFor(p, hit));
      if (!hit?.anchor || hit.anchor.space !== '3d') delete a.p;
      if (!hit?.anchor || hit.anchor.vp == null) delete a.vp; else a.vp = hit.anchor.vp;
      if (hit && !a.edited) Object.assign(a, Figure.hitContent(hit));
      const np = this.anchorPx(a) || p; a.dx = lab[0] - np[0]; a.dy = lab[1] - np[1];
      this.drawOverlay(); hooks.annotationsChanged?.();
    });
  }

  /** Draw annotations and markers through a Canvas2D-like context (exports). */
  drawAnnosCtx(ctx, L, pal) {
    if (L && L.X) {
      for (const [k, m] of Object.entries(this.markers)) {
        if (m == null || k === 'hover') continue;
        for (const mk of (Array.isArray(m) ? m : [m])) if (mk.x != null) {
          const x = L.X(mk.x); if (x < L.x || x > L.x + L.w) continue;
          ctx.save(); ctx.strokeStyle = pal.acc; ctx.lineWidth = 1.2; ctx.setLineDash([4, 3]);
          ctx.beginPath(); ctx.moveTo(x, L.y); ctx.lineTo(x, L.y + L.h); ctx.stroke(); ctx.restore();
        }
      }
    }
    ctx.save();
    const fs = 10.5 * (pal.fscale || 1), lh = fs * 1.32;
    for (const a of this.annos) {
      const p = this.anchorPx(a, L); if (!p || !isFinite(p[0])) continue;
      const col = a.color || ANNO_COLORS[0];
      const lines = Figure.annoLines(a);
      ctx.font = `${fs}px ${pal.font}`;
      const swW = a.sw ? fs * 0.9 + 5 : 0;
      const tw = Math.min(280, Math.max(...lines.map((l, i) => ctx.measureText(l).width + (i === 0 ? swW : 0)))) + 18, th = lh * lines.length + 10;
      const g = this.annoGeom(a, p, tw, th);
      ctx.strokeStyle = col; ctx.lineWidth = 1.5 * (pal.lwscale || 1);
      ctx.beginPath(); ctx.moveTo(p[0], p[1]);
      const e = g.end, st = a.conn || 'curve';
      if (st === 'straight') ctx.lineTo(e[0], e[1]);
      else if (st === 'elbow') { if (g.horiz) ctx.lineTo(p[0], e[1]); else ctx.lineTo(e[0], p[1]); ctx.lineTo(e[0], e[1]); }
      else { const mx = (p[0] + e[0]) / 2, my = (p[1] + e[1]) / 2; if (g.horiz) ctx.bezierCurveTo(mx, p[1], mx, e[1], e[0], e[1]); else ctx.bezierCurveTo(p[0], my, e[0], my, e[0], e[1]); }
      ctx.stroke();
      ctx.fillStyle = col; ctx.globalAlpha = 0.22; ctx.beginPath(); ctx.arc(p[0], p[1], 7, 0, Math.PI * 2); ctx.fill(); ctx.globalAlpha = 1;
      ctx.beginPath(); ctx.arc(p[0], p[1], 3.4, 0, Math.PI * 2); ctx.fill();
      ctx.beginPath(); ctx.arc(g.end[0], g.end[1], 2.2, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = pal.mode === 'dark' ? 'rgba(14,22,52,0.94)' : 'rgba(255,255,255,0.96)';
      ctx.strokeStyle = col; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.roundRect(g.bx, g.by, g.tw, g.th, 6); ctx.fill(); ctx.stroke();
      ctx.fillStyle = col; ctx.fillRect(g.bx, g.by + 4, 2.5, g.th - 8);
      if (a.sw) { ctx.fillStyle = a.sw; ctx.beginPath(); ctx.roundRect(g.bx + 9, g.by + 5 + (lh - fs * 0.9) / 2, fs * 0.9, fs * 0.9, 2); ctx.fill(); }
      ctx.fillStyle = pal.fg; ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
      lines.forEach((l, i) => { ctx.font = `${i === 0 ? '600 ' : ''}${fs}px ${pal.font}`; ctx.fillText(l, g.bx + 9 + (i === 0 ? swW : 0), g.by + 5 + lh * (i + 0.5)); });
    }
    ctx.restore();
  }

  // --------------------------------------------------------------- export
  size() { return this._sizeOverride || [Math.max(320, this.body.clientWidth || 640), Math.max(160, this.body.clientHeight || this.spec.height || 360)]; }
  toSVG(pal = printPalette(), size) {
    const [w, h] = size || this.size();
    if (this.spec.toSVG) return this.spec.toSVG(pal, w, h, this);
    const ctx = new SvgCtx(w, h);
    if (this.spec.zoom === 'px') ctx.transform(this.pz.k, 0, 0, this.pz.k, this.pz.tx, this.pz.ty);
    let L = null;
    ctx.save();
    try { L = this.spec.render(ctx, w, h, this, pal); } catch (e) { console.error(e); }
    ctx.restore(); ctx.resetTransform();
    this.drawAnnosCtx(ctx, L, pal);
    return ctx.toString(pal.bg);
  }
  toPNG(scale = 3, pal = palette()) {
    const [w, h] = this.size();
    if (this.spec.toPNG) return this.spec.toPNG(scale, pal, this);
    const c = document.createElement('canvas'); c.width = Math.round(w * scale); c.height = Math.round(h * scale);
    const ctx = c.getContext('2d');
    if (!pal.transparent) { ctx.fillStyle = pal.print ? pal.bg : pal.mode === 'dark' ? pal.paper : '#ffffff'; ctx.fillRect(0, 0, c.width, c.height); }
    ctx.setTransform(scale, 0, 0, scale, 0, 0);
    ctx.save(); if (this.spec.zoom === 'px') ctx.transform(this.pz.k, 0, 0, this.pz.k, this.pz.tx, this.pz.ty);
    const L = this.spec.render(ctx, w, h, this, pal); ctx.restore();
    this.drawAnnosCtx(ctx, L, pal);
    return c.toDataURL('image/png');
  }
  csv() { return this.spec.csv ? this.spec.csv(this) : null; }
  json() { return this.spec.json ? this.spec.json(this) : null; }
  async export(kind) {
    const base = `fixelfellow-${this.id}`;
    if (!this.ready()) return;
    if (kind === 'svg') download(base + '.svg', this.toSVG(), 'image/svg+xml');
    else if (kind === 'png') download(base + '.png', this.toPNG(), 'image/png');
    else if (kind === 'csv') {
      const c = this.csv(); if (!c) return;
      if (typeof c === 'string') download(base + '.csv', c, 'text/csv');
      else for (const [k, v] of Object.entries(c)) download(`${base}-${k}.csv`, v, 'text/csv');
    } else if (kind === 'json') download(base + '.json', JSON.stringify({ figure: this.id, title: this.spec.title, annotations: this.annos, data: this.json() }, null, 1), 'application/json');
    else if (kind === 'pdf') hooks.pdf?.(this);
    else if (kind === 'pub') hooks.pub?.(this);
    else if (kind.startsWith('mesh-')) hooks.mesh?.(this, kind.slice(5));
  }
  state() { return { view: this.view, pz: this.pz, annos: this.annos, inReport: this.inReport, ...(this.spec.saveState?.(this) || {}) }; }
  restore(s) { if (!s) return; this.view = s.view || this.view; this.pz = s.pz || this.pz; this.annos = s.annos || []; if (s.inReport != null) this.setInReport(s.inReport, true); this.spec.restoreState?.(s, this); this.redraw(); }
}

// ---------------------------------------------------------------- Player
/** Transport bar for playing streams/changes along an axis (time, windows). */
export class Player {
  constructor(el, o) {
    this.o = o; this.el = el; this.playing = false; this.loop = o.loop ?? true;
    const speeds = o.speeds || [0.05, 0.1, 0.25, 0.5, 1, 2, 4];
    el.classList.add('player');
    el.innerHTML = `<button class="tool" data-p="first" title="Start">${icon('first')}</button>
      <button class="tool play" data-p="play" title="Play / pause">${icon('play')}</button>
      <button class="tool" data-p="last" title="End">${icon('last')}</button>
      <input type="range" class="pl-pos" min="0" max="1000" value="0">
      <span class="pl-read mono"></span>
      <select class="pl-speed" title="Playback speed">${speeds.map(s => `<option value="${s}"${s === (o.speed ?? 1) ? ' selected' : ''}>${s}×</option>`).join('')}</select>
      <button class="tool${this.loop ? ' on' : ''}" data-p="loop" title="Loop">${icon('loop')}</button>`;
    this.pos = el.querySelector('.pl-pos'); this.read = el.querySelector('.pl-read'); this.spd = el.querySelector('.pl-speed');
    el.querySelector('[data-p=play]').onclick = () => this.toggle();
    el.querySelector('[data-p=first]').onclick = () => { const [a] = o.range(); o.set(a); this.sync(); };
    el.querySelector('[data-p=last]').onclick = () => { const [, b] = o.range(); o.set(b); this.sync(); };
    el.querySelector('[data-p=loop]').onclick = (e) => { this.loop = !this.loop; e.currentTarget.classList.toggle('on', this.loop); };
    this.pos.addEventListener('input', () => { const [a, b] = o.range(); o.set(a + (b - a) * this.pos.value / 1000); this.sync(false); });
  }
  sync(setPos = true) {
    const r = this.o.range(), v = this.o.get();
    if (v == null || !r) { this.read.textContent = '–'; return; }
    if (setPos) this.pos.value = Math.round(1000 * (v - r[0]) / ((r[1] - r[0]) || 1));
    this.read.textContent = this.o.label ? this.o.label(v) : v.toFixed(3);
  }
  toggle() { this.playing ? this.stop() : this.play(); }
  play() {
    if (!this.o.range()) return;
    this.playing = true; this.el.querySelector('[data-p=play]').innerHTML = icon('pause'); this.el.classList.add('playing');
    let last = performance.now();
    const tick = (now) => {
      if (!this.playing) return;
      const dt = Math.min(0.1, (now - last) / 1000); last = now;
      const [a, b] = this.o.range();
      let v = (this.o.get() ?? a) + dt * (this.o.rate || 1) * +this.spd.value;
      if (this.o.quantize) v = this.o.quantize(v, dt * (this.o.rate || 1) * +this.spd.value);
      if (v > b) { if (this.loop) v = a; else { v = b; this.stop(); } }
      this.o.set(v); this.sync();
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }
  stop() { this.playing = false; this.el.querySelector('[data-p=play]').innerHTML = icon('play'); this.el.classList.remove('playing'); }
}
