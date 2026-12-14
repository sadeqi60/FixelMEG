// three.js scenes: cortex with atlas / source colors, head + sensors for
// coregistration, glass-brain connectome.
import * as THREE from 'three';
import { OrbitControls } from '../vendor/OrbitControls.js';
import { cmaps } from './plots.js';

export class Scene3D {
  constructor(el) {
    this.el = el;
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
    this.renderer.setPixelRatio(window.devicePixelRatio || 1);
    el.appendChild(this.renderer.domElement);
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(32, 1, 1, 5000);
    this.camera.up.set(0, 0, 1);
    this.camera.position.set(-520, 0, 60);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.scene.add(new THREE.AmbientLight(0xffffff, 0.55));
    const d1 = new THREE.DirectionalLight(0xffffff, 1.6); this.camera.add(d1); d1.position.set(0.3, 0.6, 1);
    this.scene.add(this.camera);
    this.groups = {};
    this.dirty = true;
    this.controls.addEventListener('change', () => (this.dirty = true));
    new ResizeObserver(() => this.resize()).observe(el);
    this.resize();
    const loop = () => {
      requestAnimationFrame(loop);
      if (!this.el.offsetParent) return; // hidden view
      this.controls.update();
      if (this.dirty) { this.renderer.render(this.scene, this.camera); this.dirty = false; }
    };
    loop();
  }
  resize() {
    const w = this.el.clientWidth || 400, h = this.el.clientHeight || 300;
    this.renderer.setSize(w, h, false);
    this.renderer.domElement.style.width = '100%'; this.renderer.domElement.style.height = '100%';
    this.camera.aspect = w / h; this.camera.updateProjectionMatrix(); this.dirty = true;
  }
  set(name, obj) {
    if (this.groups[name]) { this.scene.remove(this.groups[name]); dispose(this.groups[name]); }
    if (obj) { this.groups[name] = obj; this.scene.add(obj); } else delete this.groups[name];
    this.dirty = true;
  }
  view(v, dist = 520) {
    const P = { 'lat-l': [-dist, 0, 20], 'lat-r': [dist, 0, 20], top: [0, -1, dist], bottom: [0, 1, -dist], back: [0, -dist, 40], front: [0, dist, 40] }[v] || [-dist, 0, 20];
    this.camera.position.set(...P); this.controls.target.set(0, -15, 10); this.controls.update(); this.dirty = true;
  }
  png() { this.renderer.render(this.scene, this.camera); return this.renderer.domElement.toDataURL('image/png'); }
}

function dispose(o) {
  o.traverse(x => { if (x.geometry) x.geometry.dispose(); if (x.material) (Array.isArray(x.material) ? x.material : [x.material]).forEach(m => m.dispose()); });
}

export function meshFrom(pos, nrm, idx, opts = {}) {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  if (nrm) g.setAttribute('normal', new THREE.BufferAttribute(nrm, 3)); else g.computeVertexNormals();
  g.setIndex(new THREE.BufferAttribute(idx, 1));
  if (opts.colors) g.setAttribute('color', new THREE.BufferAttribute(opts.colors, 3));
  const m = new THREE.MeshPhongMaterial({
    color: opts.color ?? 0xffffff, vertexColors: !!opts.colors, shininess: opts.shininess ?? 18, specular: 0x222222,
    transparent: (opts.opacity ?? 1) < 1, opacity: opts.opacity ?? 1, depthWrite: (opts.opacity ?? 1) >= 1, side: opts.side ?? THREE.FrontSide,
  });
  return new THREE.Mesh(g, m);
}

/** Convexity shading (sulci darker) from mesh geometry; returns per-vertex [0,1]. */
export function convexity(pos, idx) {
  const n = pos.length / 3, sum = new Float32Array(n * 3), cnt = new Uint16Array(n);
  for (let t = 0; t < idx.length; t += 3) {
    for (let k = 0; k < 3; k++) {
      const a = idx[t + k], b = idx[t + (k + 1) % 3];
      for (let d = 0; d < 3; d++) { sum[a * 3 + d] += pos[b * 3 + d]; sum[b * 3 + d] += pos[a * 3 + d]; }
      cnt[a]++; cnt[b]++;
    }
  }
  // approximate normals by centroid direction is unreliable; use smoothed laplacian magnitude projected on radial
  const cx = [0, 0, 0]; for (let i = 0; i < n; i++) for (let d = 0; d < 3; d++) cx[d] += pos[i * 3 + d] / n;
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    let lx = 0, rx = 0, l2 = 0;
    for (let d = 0; d < 3; d++) {
      const L = sum[i * 3 + d] / Math.max(cnt[i], 1) - pos[i * 3 + d];
      const r = pos[i * 3 + d] - cx[d];
      lx += L * r; rx += r * r; l2 += L * L;
    }
    out[i] = lx / Math.sqrt(rx + 1e-9); // >0: concave (sulcus)
  }
  // smooth twice
  for (let it = 0; it < 2; it++) {
    const acc = new Float32Array(n), c2 = new Uint16Array(n);
    for (let t = 0; t < idx.length; t += 3) for (let k = 0; k < 3; k++) { const a = idx[t + k], b = idx[t + (k + 1) % 3]; acc[a] += out[b]; acc[b] += out[a]; c2[a]++; c2[b]++; }
    for (let i = 0; i < n; i++) out[i] = 0.5 * out[i] + 0.5 * acc[i] / Math.max(c2[i], 1);
  }
  let s = 0; for (let i = 0; i < n; i++) s += out[i] * out[i];
  const sd = Math.sqrt(s / n) || 1;
  for (let i = 0; i < n; i++) out[i] = 1 / (1 + Math.exp(-out[i] / sd * 2.2));
  return out;
}

/** Fill a color buffer: base gray by convexity, overlay parcel colors (alpha) */
export function atlasColors(conv, parcels, colors, alpha = 0.85) {
  const n = conv.length, out = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const g = 0.72 - 0.32 * conv[i], c = colors[parcels[i]] || [180, 180, 180];
    for (let d = 0; d < 3; d++) out[i * 3 + d] = (1 - alpha) * g + alpha * (c[d] / 255) * (0.85 + 0.25 * (0.5 - conv[i]));
  }
  return out;
}

/** Source overlay: values per source, map via pial->src index, threshold fraction of vmax */
export function sourceColors(out, conv, map, vals, nt, t, vmax, thr, signed) {
  const n = conv.length;
  for (let i = 0; i < n; i++) {
    const v = vals[map[i] * nt + t];
    const g = 0.62 - 0.3 * conv[i];
    const a = Math.abs(v) / vmax;
    if (a < thr) { out[i * 3] = out[i * 3 + 1] = out[i * 3 + 2] = g; continue; }
    const f = Math.min(1, (a - thr) / (1 - thr));
    const c = signed ? cmaps.rdbu(0.5 + 0.5 * Math.sign(v) * (0.35 + 0.65 * f)) : cmaps.hot(0.25 + 0.75 * f);
    const w = Math.min(1, 0.55 + 0.6 * f);
    for (let d = 0; d < 3; d++) out[i * 3 + d] = (1 - w) * g + w * c[d] / 255;
  }
}

export function points(pts, color, size) {
  const g = new THREE.SphereGeometry(size, 10, 8);
  const m = new THREE.MeshPhongMaterial({ color });
  const im = new THREE.InstancedMesh(g, m, pts.length);
  const M = new THREE.Matrix4(), c = new THREE.Color();
  pts.forEach((p, i) => {
    M.makeTranslation(p[0], p[1], p[2]); im.setMatrixAt(i, M);
    if (p.color) { c.setRGB(p.color[0], p.color[1], p.color[2]); im.setColorAt(i, c); }
  });
  return im;
}

export function connectome(cent, M, n, colors, strength, topk, directed) {
  const grp = new THREE.Group();
  const edges = [];
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) if (i !== j && (directed || j > i)) edges.push([M[i * n + j], i, j]);
  edges.sort((a, b) => b[0] - a[0]);
  const top = edges.slice(0, topk);
  const vmax = top[0] ? top[0][0] : 1, vmin = top.length ? top[top.length - 1][0] : 0;
  const pos = [], col = [];
  for (const [v, i, j] of top) {
    const t = (v - vmin) / (vmax - vmin || 1), c = cmaps.magma(0.3 + 0.7 * t);
    const a = cent[i], b = cent[j];
    // arc lifted upwards for readability
    const mid = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2 + 0.25 * Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2])];
    let prev = a;
    for (let s = 1; s <= 12; s++) {
      const u = s / 12, p = [0, 1, 2].map(d => (1 - u) * (1 - u) * a[d] + 2 * u * (1 - u) * mid[d] + u * u * b[d]);
      pos.push(...prev, ...p); col.push(...c.map(x => x / 255), ...c.map(x => x / 255)); prev = p;
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
  grp.add(new THREE.LineSegments(g, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.9 })));
  const smax = Math.max(...strength, 1e-9);
  const nodes = cent.map((p, i) => Object.assign([...p], { color: colors[i].map(x => x / 255) }));
  const sg = new THREE.SphereGeometry(1, 12, 10), sm = new THREE.MeshPhongMaterial({ color: 0xffffff });
  const im = new THREE.InstancedMesh(sg, sm, n), Mx = new THREE.Matrix4(), c = new THREE.Color();
  nodes.forEach((p, i) => {
    const r = 1.5 + 5 * Math.sqrt(strength[i] / smax);
    Mx.makeScale(r, r, r).setPosition(p[0], p[1], p[2]); im.setMatrixAt(i, Mx);
    c.setRGB(...p.color); im.setColorAt(i, c);
  });
  grp.add(im);
  return grp;
}
