// Brainchop-style MRI viewer: axial / coronal / sagittal slices plus a 3D view
// with textured slice planes, head, cortex and deep structures. Interactive
// colormaps, window/level, overlay opacity/outline, per-label color and
// visibility, zoom/pan, crosshair and high-resolution export.
//
// Volume: conformed 256^3 LIA (i -> Left, j -> Inferior, k -> Anterior).
// World (3D) coordinates: FreeSurfer tkr RAS mm: x = 128 - i, y = k - 128, z = 128 - j.
import * as THREE from 'three';
import { Scene3D, meshFrom } from './brain3d.js';
import { ramp, cmaps } from './theme.js';
import { esc } from './core.js';

const D = 256;
export const T1_MAPS = {
  gray: (t) => [t * 255, t * 255, t * 255],
  bone: ramp([[0, 0, 0], [84, 84, 116], [169, 200, 200], [255, 255, 255]]),
  hot: cmaps.hot,
  inferno: ramp([[0, 0, 4], [40, 11, 84], [101, 21, 110], [159, 42, 99], [212, 72, 66], [245, 125, 21], [250, 193, 39], [252, 255, 164]]),
  viridis: cmaps.viridis,
  winter: ramp([[0, 0, 255], [0, 128, 192], [0, 255, 128]]),
  'invert': (t) => [255 - t * 255, 255 - t * 255, 255 - t * 255],
};
const VIEWS = ['ax', 'co', 'sa'];
// screen left = subject left (neurological convention, as in brainchop / NiiVue defaults)
const ORIENT = { ax: ['L', 'R', 'A', 'P'], co: ['L', 'R', 'S', 'I'], sa: ['A', 'P', 'S', 'I'] };
const vidx = (i, j, k) => i + D * (j + D * k);
export const vox2tkr = (v) => [128 - v[0], v[2] - 128, 128 - v[1]];
export const tkr2vox = (r) => [Math.round(128 - r[0]), Math.round(128 - r[2]), Math.round(r[1] + 128)];

/** Screen pixel (sx, sy) of a 256 view -> voxel, given the current crosshair. */
function px2vox(k, sx, sy, cur) {
  const [i, j, kk] = cur;
  if (k === 'ax') return [D - 1 - sx, j, D - 1 - sy];
  if (k === 'co') return [D - 1 - sx, sy, kk];
  return [i, sy, D - 1 - sx];
}
function vox2px(k, v) {
  if (k === 'ax') return [D - 1 - v[0], D - 1 - v[2]];
  if (k === 'co') return [D - 1 - v[0], v[1]];
  return [D - 1 - v[2], v[1]];
}

export class MriViewer {
  /**
   * host: element; o: { onPick(voxel, label), onHover(info|null), status(el) }
   */
  constructor(host, o = {}) {
    this.o = o; this.host = host;
    this.t1 = null; this.ov = null; // overlay: {vol, colors: [[r,g,b]] by value, names: [] by value, title}
    this.cur = [128, 128, 128];
    this.win = [0, 255]; this.cmap = 'gray'; this.alpha = 0.55; this.outline = false; this.smooth = true;
    this.hidden = new Set(); this.colorOverride = new Map(); this.showCross = true; this.showOrient = true; this.hideAir = true;
    this.zoom = 1; this.pan = { ax: [0, 0], co: [0, 0], sa: [0, 0] };
    this.layout = '2x2'; this.big = null;
    this.three = { head: true, cortex: true, deep: true, planes: true, cut: true, headOpacity: 0.28 };
    host.classList.add('mv');
    host.innerHTML = `<div class="mv-grid l-2x2">
        ${VIEWS.map(k => `<div class="mv-pane" data-k="${k}"><canvas></canvas><span class="mv-tag">${{ ax: 'axial', co: 'coronal', sa: 'sagittal' }[k]}</span><span class="mv-slice mono"></span></div>`).join('')}
        <div class="mv-pane" data-k="3d"><div class="mv-3d"></div><span class="mv-tag">3D</span></div>
      </div>
      <div class="mv-status mono"></div>`;
    this.grid = host.querySelector('.mv-grid');
    this.statusEl = host.querySelector('.mv-status');
    this.panes = {}; this.off = {}; this.offOv = {};
    for (const k of VIEWS) {
      const p = host.querySelector(`.mv-pane[data-k=${k}]`);
      this.panes[k] = { el: p, cv: p.querySelector('canvas'), sl: p.querySelector('.mv-slice') };
      this.off[k] = Object.assign(document.createElement('canvas'), { width: D, height: D });
      this.offOv[k] = Object.assign(document.createElement('canvas'), { width: D, height: D });
      this.bindPane(k);
    }
    this.scene = null; this.planes = null; this.objs = { head: null, cortex: [], deep: [] };
    this.lut = null; this.buildLut();
    new ResizeObserver(() => this.draw()).observe(this.grid);
  }

  // ------------------------------------------------------------- data
  setT1(t1) {
    this.t1 = t1;
    if (t1) { // robust window: 0.5–99.5 percentile of non-zero voxels
      const h = new Uint32Array(256); let n = 0;
      for (let v = 0; v < t1.length; v += 7) if (t1[v] > 2) { h[t1[v]]++; n++; }
      let c = 0, lo = 0, hi = 255;
      for (let b = 0; b < 256; b++) { c += h[b]; if (c < n * 0.005) lo = b; if (c < n * 0.995) hi = b + 1; }
      this.win = [0, Math.max(hi, lo + 10)];
    }
    this.draw(); this.update3dPlanes();
  }
  /** vol: Uint8Array | Uint16Array (256^3), colors[value] = [r,g,b], names[value] */
  setOverlay(ov) { this.ov = ov; this.hidden = new Set(); this.colorOverride = new Map(); this.draw(); this.recolor3d(); this.o.overlayChanged?.(); }
  colorOf(l) { return this.colorOverride.get(l) || this.ov?.colors?.[l] || [200, 200, 200]; }
  setLabelColor(l, rgb) { this.colorOverride.set(l, rgb); this.draw(); this.recolor3d(); }
  setHidden(set) { this.hidden = new Set(set); this.draw(); this.recolor3d(); }
  labelAt(v) { return this.ov?.vol ? this.ov.vol[vidx(...v)] : 0; }
  labelsPresent() {
    if (!this.ov?.vol) return [];
    const seen = new Set(); const vol = this.ov.vol;
    for (let x = 0; x < vol.length; x += 3) if (vol[x]) seen.add(vol[x]);
    return [...seen].sort((a, b) => a - b);
  }
  buildLut() {
    const f = T1_MAPS[this.cmap] || T1_MAPS.gray, [lo, hi] = this.win, lut = new Uint8ClampedArray(256 * 3);
    for (let g = 0; g < 256; g++) { const c = f(Math.max(0, Math.min(1, (g - lo) / Math.max(1, hi - lo)))); lut[g * 3] = c[0]; lut[g * 3 + 1] = c[1]; lut[g * 3 + 2] = c[2]; }
    this.lut = lut;
  }
  set(o) { Object.assign(this, o); if ('win' in o || 'cmap' in o) this.buildLut(); this.draw(); this.update3dPlanes(); if ('alpha' in o || 'outline' in o) this.recolor3d(); }
  setLayout(l) { this.layout = l; this.grid.className = `mv-grid l-${l}`; this.draw(); this.scene?.resize(); }

  // ---------------------------------------------------------- rendering
  /** Render one view into its 256x256 offscreen canvases (T1 layer + overlay layer). */
  renderOff(k) {
    const base = this.off[k].getContext('2d'), img = base.createImageData(D, D), d = img.data;
    const ovc = this.offOv[k].getContext('2d'), oimg = ovc.createImageData(D, D), od = oimg.data;
    const lut = this.lut, t1 = this.t1, vol = this.ov?.vol, cur = this.cur, a = Math.round(this.alpha * 255);
    const cache = new Map(), col = (l) => { let c = cache.get(l); if (!c) { c = this.colorOf(l); cache.set(l, c); } return c; };
    const lab = vol ? new Uint16Array(D * D) : null;
    for (let sy = 0; sy < D; sy++) for (let sx = 0; sx < D; sx++) {
      const v = px2vox(k, sx, sy, cur), x = vidx(v[0], v[1], v[2]), o = (sy * D + sx) * 4, g = t1[x];
      d[o] = lut[g * 3]; d[o + 1] = lut[g * 3 + 1]; d[o + 2] = lut[g * 3 + 2]; d[o + 3] = 255;
      if (lab) lab[sy * D + sx] = vol[x];
    }
    if (lab) for (let p = 0; p < D * D; p++) {
      const l = lab[p]; if (!l || this.hidden.has(l)) continue;
      if (this.outline) {
        const sx = p % D, sy = (p / D) | 0;
        const edge = sx === 0 || sy === 0 || sx === D - 1 || sy === D - 1 || lab[p - 1] !== l || lab[p + 1] !== l || lab[p - D] !== l || lab[p + D] !== l;
        if (!edge) continue;
      }
      const c = col(l), o = p * 4;
      od[o] = c[0]; od[o + 1] = c[1]; od[o + 2] = c[2]; od[o + 3] = this.outline ? 255 : a;
    }
    base.putImageData(img, 0, 0); ovc.putImageData(oimg, 0, 0);
  }
  /** Geometry of view k in a w x h box: scale and offset of the 256 image. */
  geom(k, w, h) {
    const s = Math.min(w, h) / D * this.zoom, p = this.pan[k];
    return { s, ox: (w - D * s) / 2 + p[0], oy: (h - D * s) / 2 + p[1] };
  }
  /** Paint view k into a 2D context of size w x h (css px). */
  paint(ctx, k, w, h, opt = {}) {
    const g = this.geom(k, w, h);
    ctx.fillStyle = opt.bg || '#000'; ctx.fillRect(0, 0, w, h);
    ctx.imageSmoothingEnabled = this.smooth; ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(this.off[k], g.ox, g.oy, D * g.s, D * g.s);
    ctx.imageSmoothingEnabled = false;
    if (this.ov) ctx.drawImage(this.offOv[k], g.ox, g.oy, D * g.s, D * g.s);
    const fs = opt.font || 12;
    if (this.showCross) {
      const [cx, cy] = vox2px(k, this.cur);
      const X = g.ox + (cx + 0.5) * g.s, Y = g.oy + (cy + 0.5) * g.s, gap = 6 * (opt.scale || 1);
      ctx.strokeStyle = 'rgba(250,70,22,0.9)'; ctx.lineWidth = 1 * (opt.scale || 1);
      ctx.beginPath(); ctx.moveTo(X, 0); ctx.lineTo(X, Y - gap); ctx.moveTo(X, Y + gap); ctx.lineTo(X, h); ctx.moveTo(0, Y); ctx.lineTo(X - gap, Y); ctx.moveTo(X + gap, Y); ctx.lineTo(w, Y); ctx.stroke();
    }
    if (this.showOrient) {
      const [l, r, t, b] = ORIENT[k];
      ctx.fillStyle = 'rgba(255,255,255,0.85)'; ctx.font = `600 ${fs}px "IBM Plex Sans", Helvetica, Arial, sans-serif`; ctx.textBaseline = 'middle';
      const m = fs * 0.9;
      ctx.textAlign = 'left'; ctx.fillText(l, m * 0.5, h / 2); ctx.textAlign = 'right'; ctx.fillText(r, w - m * 0.5, h / 2);
      ctx.textAlign = 'center'; ctx.fillText(t, w / 2, m); ctx.fillText(b, w / 2, h - m);
    }
  }
  draw() {
    if (!this.t1) return;
    for (const k of VIEWS) {
      const P = this.panes[k];
      if (!P.el.offsetParent) continue;
      this.renderOff(k);
      const dpr = window.devicePixelRatio || 1, w = P.el.clientWidth, h = P.el.clientHeight;
      if (w < 4 || h < 4) continue;
      if (P.cv.width !== Math.round(w * dpr) || P.cv.height !== Math.round(h * dpr)) { P.cv.width = Math.round(w * dpr); P.cv.height = Math.round(h * dpr); }
      const ctx = P.cv.getContext('2d'); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      this.paint(ctx, k, w, h);
      const n = k === 'ax' ? D - 1 - this.cur[1] : k === 'co' ? this.cur[2] : D - 1 - this.cur[0];
      P.sl.textContent = `${n + 1}/${D}`;
    }
    this.update3dPlanes();
    this.readout();
  }
  readout(v = this.cur) {
    if (!this.t1) return;
    const l = this.labelAt(v), r = vox2tkr(v), g = this.t1[vidx(...v)];
    const name = l ? (this.ov?.names?.[l] || `label ${l}`) : '';
    this.statusEl.innerHTML = `voxel ${v.join(', ')} · ${r.map(x => x.toFixed(0)).join(', ')} mm · T1 ${g}${name ? ` · <b>${esc(name)}</b>` : ''} · window ${this.win[0]}–${this.win[1]}`;
  }

  // ------------------------------------------------------- interaction
  bindPane(k) {
    const cv = this.panes[k].cv;
    const toVox = (e) => {
      const r = cv.getBoundingClientRect(), g = this.geom(k, r.width, r.height);
      const sx = Math.floor((e.clientX - r.left - g.ox) / g.s), sy = Math.floor((e.clientY - r.top - g.oy) / g.s);
      if (sx < 0 || sy < 0 || sx >= D || sy >= D) return null;
      return px2vox(k, sx, sy, this.cur);
    };
    let drag = null;
    cv.addEventListener('contextmenu', (e) => e.preventDefault());
    cv.addEventListener('pointerdown', (e) => {
      cv.setPointerCapture(e.pointerId);
      const mode = e.button === 2 || (e.button === 0 && e.shiftKey) ? 'wl' : e.button === 1 || (e.button === 0 && e.altKey) ? 'pan' : 'nav';
      drag = { mode, x: e.clientX, y: e.clientY, win: [...this.win], pan: [...this.pan[k]] };
      if (mode === 'nav') { const v = toVox(e); if (v) this.pick(v); }
      e.preventDefault();
    });
    cv.addEventListener('pointermove', (e) => {
      if (!drag) { const v = toVox(e); if (v) { this.readout(v); this.o.onHover?.({ voxel: v, label: this.labelAt(v), name: this.ov?.names?.[this.labelAt(v)] }); } return; }
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      if (drag.mode === 'nav') { const v = toVox(e); if (v) this.pick(v); }
      else if (drag.mode === 'pan') { this.pan[k] = [drag.pan[0] + dx, drag.pan[1] + dy]; this.draw(); }
      else { // window / level: horizontal = width, vertical = level
        const wdt = Math.max(4, (drag.win[1] - drag.win[0]) * Math.exp(dx / 200)), lev = (drag.win[0] + drag.win[1]) / 2 - dy * 0.8;
        this.set({ win: [Math.round(lev - wdt / 2), Math.round(lev + wdt / 2)] });
        this.o.windowChanged?.(this.win);
      }
    });
    const end = () => { drag = null; };
    cv.addEventListener('pointerup', end); cv.addEventListener('pointercancel', end);
    cv.addEventListener('pointerleave', () => { if (!drag) { this.readout(); this.o.onHover?.(null); } });
    cv.addEventListener('wheel', (e) => {
      e.preventDefault();
      if (e.ctrlKey || e.metaKey) {
        const r = cv.getBoundingClientRect(), f = Math.exp(-e.deltaY * 0.0015), z = Math.max(0.5, Math.min(12, this.zoom * f));
        // keep the point under the cursor fixed
        for (const kk of VIEWS) { const p = this.pan[kk], cx = e.clientX - r.left - r.width / 2, cy = e.clientY - r.top - r.height / 2; const q = z / this.zoom; this.pan[kk] = kk === k ? [cx - (cx - p[0]) * q, cy - (cy - p[1]) * q] : [p[0] * q, p[1] * q]; }
        this.zoom = z; this.draw(); return;
      }
      const step = (e.deltaY > 0 ? -1 : 1) * (e.shiftKey ? 5 : 1), c = [...this.cur];
      if (k === 'ax') c[1] = Math.max(0, Math.min(D - 1, c[1] - step));
      else if (k === 'co') c[2] = Math.max(0, Math.min(D - 1, c[2] + step));
      else c[0] = Math.max(0, Math.min(D - 1, c[0] - step));
      this.pick(c);
    }, { passive: false });
    cv.addEventListener('dblclick', () => this.setLayout(this.layout === k ? (this._prevLayout || '2x2') : (this._prevLayout = this.layout, k)));
  }
  pick(v) { this.cur = v.map(x => Math.max(0, Math.min(D - 1, x | 0))); this.draw(); this.o.onPick?.(this.cur, this.labelAt(this.cur)); }
  /** Move the crosshair to a world point (tkr mm). */
  goto(r) { this.pick(tkr2vox(r)); }
  resetView() { this.zoom = 1; this.pan = { ax: [0, 0], co: [0, 0], sa: [0, 0] }; this.draw(); }

  // --------------------------------------------------------------- 3D
  init3d() {
    if (this.scene) return this.scene;
    const el = this.host.querySelector('.mv-3d');
    this.scene = new Scene3D(el);
    this.scene.renderer.localClippingEnabled = true;
    this.scene.view('oblique', 430);
    this.scene.controls.addEventListener('change', () => this.updateCut());
    // textured slice planes
    const grp = new THREE.Group(); this.planes = {};
    for (const k of VIEWS) {
      const tex = new THREE.CanvasTexture(document.createElement('canvas'));
      tex.colorSpace = THREE.SRGBColorSpace; tex.magFilter = THREE.LinearFilter; tex.minFilter = THREE.LinearFilter;
      const geo = new THREE.PlaneGeometry(D, D);
      if (k === 'co') geo.rotateX(Math.PI / 2);
      if (k === 'sa') { geo.rotateX(Math.PI / 2); geo.rotateZ(-Math.PI / 2); }
      const m = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ map: tex, side: THREE.DoubleSide, transparent: true, alphaTest: 0.5, toneMapped: false }));
      m.userData.view = k; this.planes[k] = m; grp.add(m);
    }
    this.scene.set('planes', grp);
    const pickIn3d = (e) => {
      const r = el.getBoundingClientRect();
      const objs = [...Object.values(this.planes).filter(m => m.visible), ...this.objs.cortex, ...this.objs.deep].filter(o => o?.visible);
      const hit = this.scene.pick(e.clientX - r.left, e.clientY - r.top, objs);
      if (hit) this.goto(hit.point);
    };
    let down = null;
    el.addEventListener('pointerdown', (e) => { down = [e.clientX, e.clientY]; });
    el.addEventListener('pointerup', (e) => { if (down && Math.hypot(e.clientX - down[0], e.clientY - down[1]) < 4) pickIn3d(e); down = null; });
    this.update3dPlanes();
    return this.scene;
  }
  update3dPlanes() {
    if (!this.planes || !this.t1) return;
    const [i, j, k] = this.cur;
    for (const v of VIEWS) {
      const m = this.planes[v], tex = m.material.map, c = tex.image;
      c.width = D; c.height = D;
      const ctx = c.getContext('2d');
      ctx.clearRect(0, 0, D, D); ctx.drawImage(this.off[v], 0, 0); if (this.ov) ctx.drawImage(this.offOv[v], 0, 0);
      if (this.hideAir) { // transparent outside the head
        const img = ctx.getImageData(0, 0, D, D), d = img.data;
        for (let sy = 0; sy < D; sy++) for (let sx = 0; sx < D; sx++) { const vv = px2vox(v, sx, sy, this.cur); if (this.t1[vidx(...vv)] < 12 && !this.labelAt(vv)) d[(sy * D + sx) * 4 + 3] = 0; }
        ctx.putImageData(img, 0, 0);
      }
      tex.needsUpdate = true;
      m.visible = this.three.planes;
    }
    this.planes.ax.position.set(0, 0, 128 - j);
    this.planes.co.position.set(0, k - 128, 0);
    this.planes.sa.position.set(128 - i, 0, 0);
    this.updateCut();
  }
  /** Octant cut-away at the crosshair facing the camera (brainchop-style clip). */
  updateCut() {
    if (!this.scene) return;
    const c = vox2tkr(this.cur), cam = this.scene.camera.position;
    const sx = cam.x > c[0] ? 1 : -1, sy = cam.y > c[1] ? 1 : -1, sz = cam.z > c[2] ? 1 : -1;
    const planes = this.three.cut ? [new THREE.Plane(new THREE.Vector3(-sx, 0, 0), sx * c[0]), new THREE.Plane(new THREE.Vector3(0, -sy, 0), sy * c[1]), new THREE.Plane(new THREE.Vector3(0, 0, -sz), sz * c[2])] : [];
    for (const o of [this.objs.head, ...this.objs.cortex, ...this.objs.deep]) {
      if (!o) continue;
      o.material.clippingPlanes = planes; o.material.clipIntersection = true; o.material.needsUpdate = true;
    }
    this.scene.dirty = true;
  }
  /** Surfaces: {head:{pos,nrm,idx}, lh, rh, deep:[{label, name, pos, nrm, idx}]} */
  setSurfaces(s) {
    this.init3d();
    this.surf = s;
    const grp = new THREE.Group();
    this.objs = { head: null, cortex: [], deep: [] };
    if (s.head) {
      const m = meshFrom(s.head.pos, s.head.nrm, s.head.idx, { color: 0xf0c8b0, opacity: this.three.headOpacity, shininess: 30, side: THREE.DoubleSide });
      m.renderOrder = 10; m.visible = this.three.head; this.objs.head = m; grp.add(m);
    }
    for (const h of ['lh', 'rh']) if (s[h]) {
      const n = s[h].pos.length / 3, m = meshFrom(s[h].pos, s[h].nrm, s[h].idx, { colors: new Float32Array(n * 3), shininess: 22 });
      m.userData.h = h; m.visible = this.three.cortex; this.objs.cortex.push(m); grp.add(m);
    }
    for (const dm of s.deep || []) {
      const n = dm.pos.length / 3, m = meshFrom(dm.pos, dm.nrm, dm.idx, { colors: new Float32Array(n * 3), shininess: 30 });
      m.userData.label = dm.label; m.userData.name = dm.name; m.visible = this.three.deep; this.objs.deep.push(m); grp.add(m);
    }
    this.scene.set('anat', grp);
    this.recolor3d(); this.updateCut();
  }
  /** Color cortex and deep meshes by sampling the overlay just inside each vertex. */
  recolor3d() {
    if (!this.scene || !this.surf) return;
    const vol = this.ov?.vol, a = this.outline ? 0.85 : Math.max(0.35, this.alpha);
    const paint = (m, conv, base) => {
      const pos = m.geometry.getAttribute('position').array, nrm = m.geometry.getAttribute('normal').array, col = m.geometry.getAttribute('color');
      const out = col.array, n = pos.length / 3;
      for (let v = 0; v < n; v++) {
        const g = base ? base(v) : 0.72 - 0.3 * (conv ? conv[v] : 0.5);
        let r = g, gg = g, b = g;
        if (vol) {
          let l = 0;
          for (const depth of [1.0, 2.0, 0.0]) {
            const x = pos[v * 3] - depth * nrm[v * 3], y = pos[v * 3 + 1] - depth * nrm[v * 3 + 1], z = pos[v * 3 + 2] - depth * nrm[v * 3 + 2];
            const i = Math.round(128 - x), j = Math.round(128 - z), k = Math.round(y + 128);
            if (i < 0 || j < 0 || k < 0 || i >= D || j >= D || k >= D) continue;
            l = vol[vidx(i, j, k)]; if (l) break;
          }
          if (l && !this.hidden.has(l)) { const c = this.colorOf(l); r = (1 - a) * g + a * c[0] / 255; gg = (1 - a) * g + a * c[1] / 255; b = (1 - a) * g + a * c[2] / 255; }
        }
        out[v * 3] = r; out[v * 3 + 1] = gg; out[v * 3 + 2] = b;
      }
      col.needsUpdate = true;
    };
    for (const m of this.objs.cortex) paint(m, this.surf[m.userData.h].conv);
    for (const m of this.objs.deep) {
      const c = (this.ov?.colors && !vol) ? this.colorOf(m.userData.label) : null;
      if (c || !vol) { const cc = c || (this.surf.deepColors?.[m.userData.label]) || [200, 200, 200]; const arr = m.geometry.getAttribute('color'); for (let v = 0; v < arr.count; v++) { arr.array[v * 3] = cc[0] / 255; arr.array[v * 3 + 1] = cc[1] / 255; arr.array[v * 3 + 2] = cc[2] / 255; } arr.needsUpdate = true; }
      else paint(m, null, () => 0.62);
    }
    this.scene.dirty = true;
  }
  set3d(o) {
    Object.assign(this.three, o);
    if (this.objs.head) { this.objs.head.visible = this.three.head; this.objs.head.material.opacity = this.three.headOpacity; this.objs.head.material.transparent = this.three.headOpacity < 1; this.objs.head.material.depthWrite = this.three.headOpacity >= 1; }
    this.objs.cortex.forEach(m => (m.visible = this.three.cortex));
    this.objs.deep.forEach(m => (m.visible = this.three.deep));
    if (this.planes) Object.values(this.planes).forEach(m => (m.visible = this.three.planes));
    this.updateCut();
  }

  // ------------------------------------------------------------ export
  /**
   * Publication montage: the visible panes laid out like the screen grid, rendered at
   * `scale` x css size (slices are re-sampled from the volume, 3D re-rendered at full resolution).
   */
  composite(scale = 3, opt = {}) {
    // exported while another step is open: lay the hidden view out off-screen for the measurement
    const view = this.grid.closest('.view');
    if (this.grid.offsetParent || !view || view.classList.contains('measuring')) return this.compose(scale, opt);
    view.classList.add('measuring');
    try { return this.compose(scale, opt); } finally { view.classList.remove('measuring'); }
  }
  compose(scale, opt) {
    if (this.t1) for (const k of VIEWS) if (this.panes[k].el.offsetParent) this.renderOff(k);
    const panes = [...this.grid.querySelectorAll('.mv-pane')].filter(p => p.offsetParent);
    const gr = this.grid.getBoundingClientRect();
    const W = Math.round(gr.width * scale), H = Math.round(gr.height * scale);
    const c = document.createElement('canvas'); c.width = W; c.height = H;
    const ctx = c.getContext('2d'); ctx.fillStyle = opt.bg || '#000'; ctx.fillRect(0, 0, W, H);
    for (const p of panes) {
      const r = p.getBoundingClientRect(), x = (r.left - gr.left) * scale, y = (r.top - gr.top) * scale, w = r.width * scale, h = r.height * scale;
      const k = p.dataset.k;
      ctx.save(); ctx.translate(x, y); ctx.beginPath(); ctx.rect(0, 0, w, h); ctx.clip();
      if (k === '3d') { if (this.scene) { ctx.fillStyle = opt.bg3d || opt.bg || '#000'; ctx.fillRect(0, 0, w, h); ctx.drawImage(this.scene.renderAt(Math.round(w), Math.round(h)), 0, 0, w, h); } }
      else {
        const g0 = this.geom(k, r.width, r.height); this.pan[k] = this.pan[k]; // keep framing
        const savePan = this.pan[k]; this.pan[k] = [savePan[0] * scale, savePan[1] * scale];
        this.paint(ctx, k, w, h, { scale, font: (opt.fontPx || 12) * scale / 1.5, bg: opt.bg }); this.pan[k] = savePan; void g0;
      }
      if (opt.labels !== false) { ctx.fillStyle = 'rgba(255,255,255,0.8)'; ctx.font = `600 ${11 * scale / 1.5}px "IBM Plex Sans", Helvetica, Arial, sans-serif`; ctx.textAlign = 'left'; ctx.textBaseline = 'bottom'; ctx.fillText({ ax: 'Axial', co: 'Coronal', sa: 'Sagittal', '3d': '3D' }[k], 8 * scale / 1.5, h - 6 * scale / 1.5); }
      ctx.restore();
    }
    return c;
  }
}
