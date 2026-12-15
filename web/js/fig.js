// Interactive figure framework: every plot is a Figure with zoom/pan, brush
// selection, hover inspection, linked cursors (through the bus), pinned
// annotations with dynamic connectors, and SVG / PNG / CSV / JSON export.
import { SvgCtx } from './svgctx.js';
import { palette, printPalette } from './theme.js';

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
export const hooks = { pdf: null, pdfSized: null, pub: null, annotationsChanged: null };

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
    this.annos = []; this.markers = {}; this.sel = null; this.annotate = false; this.L = null;
    this.host = host;
    host.classList.add('fig');
    if (spec.height) host.style.setProperty('--fig-h', spec.height + 'px');
    host.innerHTML = `
      <div class="fig-head">
        <div class="fig-title"><span>${spec.title}</span><small>${spec.subtitle || ''}</small></div>
        <div class="fig-extra"></div>
        <div class="fig-tools">
          ${spec.zoom ? `<button class="tool" data-a="reset" title="Reset zoom (double-click)">${icon('reset')}</button>` : ''}
          <button class="tool" data-a="pin" title="Pin annotations: click a point (or Alt+click any time)">${icon('pin')}</button>
          <div class="menu"><button class="tool" data-a="dl" title="Export this figure">${icon('dl')}</button>
            <div class="menu-pop"><button data-x="pub" class="pub-btn">Publication figure…</button><button data-x="svg">SVG vector</button><button data-x="pdf">PDF (Typst)</button><button data-x="png">PNG image</button><button data-x="csv">CSV data</button><button data-x="json">JSON data</button></div></div>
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
    host.querySelectorAll('.menu-pop button').forEach(b => b.addEventListener('click', () => this.export(b.dataset.x)));
    this.selEl.querySelector('[data-s=zoom]').addEventListener('click', () => this.zoomToSelection());
    this.selEl.querySelector('[data-s=clear]').addEventListener('click', () => this.clearSelection());
    this.bindPointer();
    new ResizeObserver(() => this.redraw()).observe(this.body);
    figures.set(this.id, this);
  }

  ready() { return this.spec.ready ? !!this.spec.ready() : true; }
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
    if (a.space === '3d') return this.spec.project3d ? this.spec.project3d(a.p) : null;
    return this.rezoom([a.x, a.y]);
  }
  hasXY() { return this.L && this.L.X && (this.spec.zoom === 'x' || this.spec.zoom === 'xy'); }

  // ------------------------------------------------------------- pointer
  bindPointer() {
    const b = this.body;
    let drag = null;
    b.addEventListener('pointerdown', (e) => {
      if (e.button !== 0 || e.target.closest('.anno, .fig-sel, button, input, select')) return;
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
    b.addEventListener('pointerleave', () => { this.tip.classList.remove('show'); this.cross = null; this.drawOverlay(); this.spec.leave?.(this); });
    b.addEventListener('dblclick', (e) => { if (!e.target.closest('.anno')) this.reset(); });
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
    this.cross = this.hasXY() && this.L && p[0] >= this.L.x && p[0] <= this.L.x + this.L.w ? p[0] : null;
    if (hit && hit.html) {
      this.tip.innerHTML = hit.html;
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
  pin(p, hit) {
    let anchor;
    if (hit?.anchor) anchor = { ...hit.anchor };
    else if (this.hasXY()) anchor = { space: 'data', x: this.L.iX(p[0]), y: this.L.iY(p[1]) };
    else { const q = this.unzoom(p); anchor = { space: 'px', x: q[0], y: q[1] }; }
    const text = (hit?.text || (hit?.html ? hit.html.replace(/<br\s*\/?>/g, '\n').replace(/<[^>]+>/g, '') : '') || 'note').trim();
    const w = this.body.clientWidth;
    const a = { id: 'a' + (++annoSeq) + Date.now().toString(36).slice(-3), ...anchor, dx: p[0] > w * 0.6 ? -150 : 46, dy: p[1] < 70 ? 44 : -54, text };
    this.annos.push(a);
    this.drawOverlay();
    hooks.annotationsChanged?.();
  }
  removeAnno(id) { this.annos = this.annos.filter(a => a.id !== id); this.drawOverlay(); hooks.annotationsChanged?.(); }

  /** Geometry of an annotation label + connector for a given anchor px. */
  annoGeom(a, p, measure) {
    const lines = String(a.text).split('\n').slice(0, 6);
    const tw = Math.min(260, Math.max(...lines.map(l => measure(l))) + 18), th = 14 * lines.length + 10;
    const bx = p[0] + a.dx, by = p[1] + a.dy;
    const ex = clamp(p[0], bx, bx + tw), ey = clamp(p[1], by, by + th);
    // connector end: nearest edge midpoint of the label
    const cands = [[bx + tw / 2, by], [bx + tw / 2, by + th], [bx, by + th / 2], [bx + tw, by + th / 2]];
    let best = cands[0], bd = Infinity;
    for (const c of cands) { const dd = Math.hypot(c[0] - p[0], c[1] - p[1]); if (dd < bd) { bd = dd; best = c; } }
    const inside = ex === p[0] && ey === p[1];
    const mx = (p[0] + best[0]) / 2;
    const c1 = [mx, p[1]], c2 = [mx, best[1]];
    return { lines, bx, by, tw, th, end: best, c1, c2, inside };
  }

  drawOverlay() {
    const w = this.body.clientWidth, h = this.body.clientHeight, pal = palette();
    let s = `<defs><linearGradient id="cg-${this.id}" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="#FA4616"/><stop offset="1" stop-color="${pal.acc2}"/></linearGradient></defs>`;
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
    // annotations: connectors in SVG, labels as HTML
    const meas = (t) => t.length * 6.3;
    let html = '';
    for (const a of this.annos) {
      const p = this.ready() ? this.anchorPx(a) : null;
      if (!p || !isFinite(p[0]) || !isFinite(p[1])) continue;
      const g = this.annoGeom(a, p, meas);
      s += `<path class="conn" d="M${p[0]},${p[1]} C${g.c1[0]},${g.c1[1]} ${g.c2[0]},${g.c2[1]} ${g.end[0]},${g.end[1]}" stroke="url(#cg-${this.id})"/>`;
      s += `<circle class="anchor-ring" cx="${p[0]}" cy="${p[1]}" r="8"/><circle class="anchor" cx="${p[0]}" cy="${p[1]}" r="3.6"/>`;
      html += `<div class="anno" data-id="${a.id}" style="left:${g.bx}px;top:${g.by}px;max-width:260px"><span class="anno-t">${escH(a.text).replace(/\n/g, '<br>')}</span><button class="anno-x" title="Remove">${icon('x')}</button></div>`;
    }
    this.over.setAttribute('viewBox', `0 0 ${w} ${h}`);
    this.over.innerHTML = s;
    this.annoEl.innerHTML = html;
    this.annoEl.querySelectorAll('.anno').forEach(el => this.bindAnno(el));
  }

  bindAnno(el) {
    const a = this.annos.find(x => x.id === el.dataset.id); if (!a) return;
    el.querySelector('.anno-x').addEventListener('click', (e) => { e.stopPropagation(); this.removeAnno(a.id); });
    const t = el.querySelector('.anno-t');
    el.addEventListener('dblclick', (e) => {
      e.stopPropagation(); t.contentEditable = 'true'; t.focus();
      const r = document.createRange(); r.selectNodeContents(t); const s = getSelection(); s.removeAllRanges(); s.addRange(r);
    });
    t.addEventListener('keydown', (e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); t.blur(); } e.stopPropagation(); });
    t.addEventListener('blur', () => { if (t.contentEditable === 'true') { t.contentEditable = 'false'; a.text = t.innerText.trim() || 'note'; this.drawOverlay(); hooks.annotationsChanged?.(); } });
    let d = null;
    el.addEventListener('pointerdown', (e) => { if (t.contentEditable === 'true' || e.target.closest('.anno-x')) return; e.stopPropagation(); d = { x: e.clientX, y: e.clientY, dx: a.dx, dy: a.dy }; el.setPointerCapture(e.pointerId); el.classList.add('drag'); });
    el.addEventListener('pointermove', (e) => { if (!d) return; a.dx = d.dx + e.clientX - d.x; a.dy = d.dy + e.clientY - d.y; const p = this.anchorPx(a); if (p) { el.style.left = p[0] + a.dx + 'px'; el.style.top = p[1] + a.dy + 'px'; this.drawConnectorsOnly(); } });
    el.addEventListener('pointerup', () => { if (d) { d = null; el.classList.remove('drag'); this.drawOverlay(); hooks.annotationsChanged?.(); } });
  }
  drawConnectorsOnly() {
    const meas = (t) => t.length * 6.3;
    const conns = this.over.querySelectorAll('path.conn'), rings = this.over.querySelectorAll('circle.anchor-ring');
    let k = 0;
    for (const a of this.annos) {
      const p = this.anchorPx(a); if (!p || !isFinite(p[0])) continue;
      const el = this.annoEl.querySelector(`[data-id="${a.id}"]`);
      const g = this.annoGeom(a, p, el ? (t) => Math.max(meas(t), el.offsetWidth - 18) : meas);
      if (el) { g.tw = el.offsetWidth; g.th = el.offsetHeight; }
      const cands = [[g.bx + g.tw / 2, g.by], [g.bx + g.tw / 2, g.by + g.th], [g.bx, g.by + g.th / 2], [g.bx + g.tw, g.by + g.th / 2]];
      let best = cands[0], bd = Infinity; for (const c of cands) { const dd = Math.hypot(c[0] - p[0], c[1] - p[1]); if (dd < bd) { bd = dd; best = c; } }
      const mx = (p[0] + best[0]) / 2;
      conns[k]?.setAttribute('d', `M${p[0]},${p[1]} C${mx},${p[1]} ${mx},${best[1]} ${best[0]},${best[1]}`);
      k++;
    }
    void rings;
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
    ctx.font = `11px ${pal.font}`;
    for (const a of this.annos) {
      const p = this.anchorPx(a, L); if (!p || !isFinite(p[0])) continue;
      const g = this.annoGeom(a, p, (t) => ctx.measureText(t).width);
      const grad = ctx.createLinearGradient(p[0], p[1], g.end[0], g.end[1]);
      grad.addColorStop(0, '#FA4616'); grad.addColorStop(1, pal.acc2);
      ctx.strokeStyle = grad; ctx.lineWidth = 1.6;
      ctx.beginPath(); ctx.moveTo(p[0], p[1]); ctx.bezierCurveTo(g.c1[0], g.c1[1], g.c2[0], g.c2[1], g.end[0], g.end[1]); ctx.stroke();
      ctx.fillStyle = 'rgba(250,70,22,0.22)'; ctx.beginPath(); ctx.arc(p[0], p[1], 7, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = '#FA4616'; ctx.beginPath(); ctx.arc(p[0], p[1], 3.4, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = pal.mode === 'dark' ? 'rgba(14,22,52,0.92)' : 'rgba(255,255,255,0.95)';
      ctx.strokeStyle = 'rgba(250,70,22,0.85)'; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.roundRect(g.bx, g.by, g.tw, g.th, 7); ctx.fill(); ctx.stroke();
      ctx.fillStyle = pal.fg; ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
      g.lines.forEach((l, i) => ctx.fillText(l, g.bx + 9, g.by + 12 + 14 * i));
    }
    ctx.restore();
  }

  // --------------------------------------------------------------- export
  size() { return this._sizeOverride || [Math.max(320, this.body.clientWidth || 640), Math.max(220, this.body.clientHeight || 360)]; }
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
    if (!pal.transparent) { ctx.fillStyle = pal.print ? pal.bg : pal.mode === 'dark' ? '#0d1530' : '#ffffff'; ctx.fillRect(0, 0, c.width, c.height); }
    ctx.setTransform(scale, 0, 0, scale, 0, 0);
    ctx.save(); if (this.spec.zoom === 'px') ctx.transform(this.pz.k, 0, 0, this.pz.k, this.pz.tx, this.pz.ty);
    const L = this.spec.render(ctx, w, h, this, pal); ctx.restore();
    this.drawAnnosCtx(ctx, L, pal);
    return c.toDataURL('image/png');
  }
  csv() { return this.spec.csv ? this.spec.csv(this) : null; }
  json() { return this.spec.json ? this.spec.json(this) : null; }
  async export(kind) {
    const base = `fixelmeg-${this.id}`;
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
  }
  state() { return { view: this.view, pz: this.pz, annos: this.annos }; }
  restore(s) { if (!s) return; this.view = s.view || this.view; this.pz = s.pz || this.pz; this.annos = s.annos || []; this.redraw(); }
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
