// The brain view: cortex regions, deep structures, sensors and the functional network share one stage; click any of
// them to see what the pipeline found for it (source activity, connectivity, PSD, raw signal, quality flags). It is
// the first thing the app shows. Until a subject's own anatomy is built it draws the MNI152 template brain, which
// says so in the readout and carries no measurements.
import * as THREE from 'three';
import { EffectComposer } from '../vendor/post/postprocessing/EffectComposer.js';
import { RenderPass } from '../vendor/post/postprocessing/RenderPass.js';
import { UnrealBloomPass } from '../vendor/post/postprocessing/UnrealBloomPass.js';
import { OutputPass } from '../vendor/post/postprocessing/OutputPass.js';
import { $, S, eng, esc, toast, job, record } from './core.js';
import { bus } from './fig.js';
import { fig3d, atlasInfo, ensureAtlas, flatFor } from './anat.js';
import { faceSwitch } from './duo.js';
import { drawFlat, flatHit } from './flatmap.js';
import { SvgCtx } from './svgctx.js';
import { cmaps, palette, mode, css } from './theme.js';
import * as P from './plots.js';

const BANDS = [['delta', 1, 4], ['theta', 4, 8], ['alpha', 8, 13], ['beta', 13, 30], ['gamma', 30, 45]];
const TYPE_RGB = { mag: [0.52, 0.58, 0.66], grad: [0.58, 0.54, 0.7], eeg: [0.36, 0.72, 0.58] };
// categorical colors for network modules
const MODULES = [[255, 99, 72], [64, 156, 255], [46, 213, 115], [255, 196, 0], [190, 90, 255], [0, 210, 211], [255, 107, 181], [160, 220, 60], [255, 150, 40], [120, 130, 255]];
const LAYERS = [['cortex', 'Cortex'], ['deep', 'Deep'], ['sensors', 'Sensors'], ['net', 'Network'], ['head', 'Scalp']];
const MODES = [['atlas', 'Atlas'], ['activity', 'Activity'], ['peak', 'Peak'], ['spectra', 'Spectra'], ['hubs', 'Hubs'], ['modules', 'Modules']];
const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;

/** Explorer state. */
const EX = {
  atlas: null, a: null, built: false, building: false,
  layers: { cortex: true, deep: true, sensors: true, net: true, head: false },
  colorBy: 'atlas', sensorBy: 'type', band: 2, explode: 0, glass: 0.16, src: null, bloom: true, motion: !reduced,
  sel: null, hov: null, playing: false,
  hemi: [], deep: [], sens: null, nodes: null, links: null, lattice: null, head: null,
  face: 'solid', flat: null, fills: [],
  pal: null, palTex: null, sensors: [], sites: [], psd: {}, raw: null, rpsd: {}, psdBand: 2, deepPsd: {},
};
const isFlat = () => EX.face === 'flat';
let flatCv = null, flatDirty = false;
S.explorer = EX;
EX.pick = (px, py) => pickAt(px, py);

// --------------------------------------------------------------- shaders
const GLASS_VS = /* glsl */`
attribute float aParcel; attribute float aBound;
varying vec3 vN; varying vec3 vW; varying float vB;
flat varying float vP;
void main() {
  vP = aParcel; vB = aBound;
  vec4 w = modelMatrix * vec4(position, 1.0);
  vW = w.xyz; vN = normalize(mat3(modelMatrix) * normal);
  gl_Position = projectionMatrix * viewMatrix * w;
}`;
const GLASS_FS = /* glsl */`
layout(location = 0) out highp vec4 pc_fragColor;
#define gl_FragColor pc_fragColor
uniform sampler2D uPal; uniform vec3 uBase; uniform vec3 uRim;
uniform float uTime, uSel, uHov, uAlpha, uFocus, uBack, uLight;
varying vec3 vN; varying vec3 vW; varying float vB;
flat varying float vP;
void main() {
  vec3 N = normalize(vN); if (!gl_FrontFacing) N = -N;
  vec3 V = normalize(cameraPosition - vW);
  float ndv = clamp(dot(N, V), 0.0, 1.0);
  float fres = pow(1.0 - ndv, 2.6);
  vec4 pc = vP >= 0.0 ? texelFetch(uPal, ivec2(int(vP + 0.5), 0), 0) : vec4(uBase, 0.35);
  vec3 base = pc.rgb; float emph = pc.a;
  vec3 H = normalize(V + normalize(vec3(-0.35, 0.45, 0.85)));
  float dif = 0.38 + 0.62 * max(dot(N, normalize(V + vec3(0.0, 0.0, 0.5))), 0.0);
  float spec = pow(max(dot(N, H), 0.0), 60.0);
  bool isSel = vP >= 0.0 && abs(vP - uSel) < 0.5;
  bool isHov = vP >= 0.0 && abs(vP - uHov) < 0.5;
  vec3 col, sel = min(base, vec3(0.75)) * (0.62 + 0.24 * sin(uTime * 3.6)) * dif;
  float a;
  if (uLight > 0.5) {
    // on a light page glass darkens towards its silhouette instead of glowing
    col = mix(base * (0.62 + 0.38 * dif), uRim, fres * 0.55) - base * vB * 0.16 + vec3(spec) * 0.2;
    a = uAlpha * (0.7 + 2.2 * emph) + fres * 0.42 + vB * 0.12 + spec * 0.15;
  } else {
    col = base * dif * (0.3 + 0.8 * emph) + uRim * fres * 0.5 + base * vB * 0.3 + vec3(spec) * 0.34;
    col = min(col, vec3(0.6));   // stay under the bloom threshold: only links, nodes and the selection glow
    a = uAlpha * (0.5 + 1.3 * emph) + fres * 0.32 + vB * 0.12 + spec * 0.24;
  }
  if (isHov) { col += uLight > 0.5 ? -base * 0.12 : base * 0.5 + 0.06; a += 0.22; }
  if (isSel) { col = sel + uRim * fres * 0.35 + vec3(spec) * 0.3; a = 0.94; }
  else if (uFocus > 0.5) { col = uLight > 0.5 ? mix(col, vec3(0.86), 0.5) : col * 0.42; a *= 0.55; }
  if (uBack > 0.5) a *= 0.45;
  gl_FragColor = vec4(col, clamp(a, 0.0, 1.0));
  #include <colorspace_fragment>
}`;
const LINK_VS = /* glsl */`
attribute float aT; attribute float aW; attribute vec3 aC; attribute vec2 aIJ;
varying float vT; varying float vWt; varying vec3 vC; varying float vOn;
uniform float uSel;
void main() {
  vT = aT; vWt = aW; vC = aC;
  vOn = uSel < 0.0 ? 1.0 : ((abs(aIJ.x - uSel) < 0.5 || abs(aIJ.y - uSel) < 0.5) ? 2.2 : 0.06);
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}`;
const LINK_FS = /* glsl */`
uniform float uTime, uFlow, uLight;
varying float vT; varying float vWt; varying vec3 vC; varying float vOn;
void main() {
  float pulse = uFlow > 0.5 ? smoothstep(0.82, 1.0, fract(vT * 3.0 - uTime * 0.45)) : 0.0;
  vec3 col = uLight > 0.5 ? vC * (0.8 + 0.2 * vWt) : vC * (0.3 + 0.5 * vWt) + vC * pulse * 1.3;
  float a = ((0.16 + 0.42 * vWt) + pulse * 0.45) * vOn * (1.0 + 0.6 * uLight);
  gl_FragColor = vec4(uLight > 0.5 ? col : col * vOn, clamp(a, 0.0, 1.0));
  #include <colorspace_fragment>
}`;
const TILE_VS = /* glsl */`
varying vec3 vN; varying vec3 vW; varying vec3 vC; flat varying float vI;
void main() {
  vI = float(gl_InstanceID);
  vC = instanceColor;
  vec4 w = modelMatrix * instanceMatrix * vec4(position, 1.0);
  vW = w.xyz; vN = normalize(mat3(modelMatrix) * mat3(instanceMatrix) * normal);
  gl_Position = projectionMatrix * viewMatrix * w;
}`;
const TILE_FS = /* glsl */`
layout(location = 0) out highp vec4 pc_fragColor;
#define gl_FragColor pc_fragColor
uniform float uTime, uSel, uHov, uLight;
varying vec3 vN; varying vec3 vW; varying vec3 vC; flat varying float vI;
void main() {
  vec3 N = normalize(vN); vec3 V = normalize(cameraPosition - vW);
  float fres = pow(1.0 - abs(dot(N, V)), 2.0);
  vec3 col = vC * (0.35 + 0.4 * abs(dot(N, V))) + vC * fres * 0.9;
  float a = 0.34 + fres * 0.4;
  if (uLight > 0.5) { col = vC * (0.5 + 0.3 * abs(dot(N, V))); a = 0.62; }
  if (abs(vI - uHov) < 0.5) { col = col * 1.5 + 0.15; a = 1.0; }
  if (abs(vI - uSel) < 0.5) { col = col * (1.6 + 0.5 * sin(uTime * 4.0)) + 0.2; a = 1.0; }
  gl_FragColor = vec4(col, a);
  #include <colorspace_fragment>
}`;

const light = () => mode() === 'light';
const rimColor = () => light() ? new THREE.Color(0.16, 0.24, 0.36) : new THREE.Color(0.66, 0.74, 0.86);
function glassMaterial(palTex, back) {
  return new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3, vertexShader: GLASS_VS, fragmentShader: GLASS_FS,
    uniforms: {
      uPal: { value: palTex }, uBase: { value: new THREE.Color(0.72, 0.83, 1.0).convertSRGBToLinear() }, uRim: { value: rimColor() }, uLight: { value: light() ? 1 : 0 },
      uTime: { value: 0 }, uSel: { value: -9 }, uHov: { value: -9 }, uAlpha: { value: EX.glass }, uFocus: { value: 0 }, uBack: { value: back ? 1 : 0 },
    },
    transparent: true, depthWrite: false, side: back ? THREE.BackSide : THREE.FrontSide, extensions: {},
  });
}
const lin = (c) => new THREE.Color(c[0] / 255, c[1] / 255, c[2] / 255).convertSRGBToLinear();

// ---------------------------------------------------------------- figure
let scene = null, composer = null, bloomPass = null, OV = {};
const fEx = fig3d($('f-explorer'), {
  id: 'explorer', section: 'explore', title: 'Brain', subtitle: '', height: 760,
  empty: '',
  ready: () => !!EX.src,
  hover(px, py) {
    const h = pickAt(px, py);
    setHover(h); cursor(h);
    if (!h) return null;
    return { html: tipHtml(h), text: entityName(h), anchor: h.point ? { space: '3d', p: h.point } : { space: 'px', x: px, y: py } };
  },
  click(px, py, hit, fig, e) { select(pickAt(px, py), true); },
  leave() { setHover(null); cursor(null); },
});
scene = fEx.scene;
scene.controls.autoRotateSpeed = 0.6;
fEx.host.classList.add('explorer-fig');
setupComposer();
buildOverlay();
setupFlat();

function setupComposer() {
  const r = scene.renderer;
  composer = new EffectComposer(r);
  composer.addPass(new RenderPass(scene.scene, scene.camera));
  bloomPass = new UnrealBloomPass(new THREE.Vector2(512, 512), 0.55, 0.45, 0.62);
  composer.addPass(bloomPass); composer.addPass(new OutputPass());
  const base = scene.draw.bind(scene);
  scene.draw = () => { if (EX.bloom && !light() && !scene.quad && scene.el.clientWidth) composer.render(); else base(); };
  const rs = scene.resize.bind(scene);
  scene.resize = () => { rs(); const w = scene.el.clientWidth || 400, h = scene.el.clientHeight || 300; composer.setPixelRatio(r.getPixelRatio()); composer.setSize(w, h); centerStage(w, h); };
  // exports show the brain in the middle of the picture, on the page's own background
  const at = scene.renderAt.bind(scene);
  scene.renderAt = (...a) => { const bg = scene.scene.background; scene.scene.background = null; scene.camera.clearViewOffset(); try { return at(...a); } finally { scene.scene.background = bg; scene.resize(); scene.dirty = true; } };
  scene.scene.background = new THREE.Color(palette().paper);
  scene.resize();
}
// ------------------------------------------------------------- flat map
// The same stage as a flat map: side views of both hemispheres with the regions in their current colors. Hovering,
// selecting, the inspector and playback work as they do in 3D; layers that only exist in space are set aside.
function setupFlat() {
  flatCv = document.createElement('canvas'); flatCv.className = 'ex-flat'; flatCv.hidden = true;
  fEx.body.querySelector('.view3d').after(flatCv);
  new ResizeObserver(() => { flatDirty = true; }).observe(fEx.body);
  // notes stay with the drawing they were pinned on
  const at = fEx.anchorPx.bind(fEx);
  fEx.anchorPx = (a, L) => (a?.space === '3d') === isFlat() ? null : at(a, L);
  const sp = fEx.spec, svg = sp.toSVG, png = sp.toPNG;
  sp.toSVG = (pal, w, h, fig) => {
    if (!isFlat()) return svg(pal, w, h, fig);
    const ctx = new SvgCtx(w, h); paintFlat(ctx, w, h, pal); fig.drawAnnosCtx(ctx, null, pal); return ctx.toString(pal.bg);
  };
  sp.toPNG = (scale, pal, fig) => {
    if (!isFlat()) return png(scale, pal, fig);
    const [w, h] = fig.size(), c = document.createElement('canvas'), ctx = c.getContext('2d'); c.width = w * scale; c.height = h * scale;
    if (!pal.transparent) { ctx.fillStyle = pal.paper; ctx.fillRect(0, 0, c.width, c.height); }
    ctx.setTransform(scale, 0, 0, scale, 0, 0); paintFlat(ctx, w, h, pal); fig.drawAnnosCtx(ctx, null, pal); return c.toDataURL('image/png');
  };
  const state = sp.saveState, back = sp.restoreState;
  sp.saveState = () => ({ ...state(), face: EX.face });
  sp.restoreState = (st) => { back(st); if (st.face) setFace(st.face); };
}
export async function setFace(face) {
  EX.face = face;
  OV.face.show(face); fEx.host.classList.toggle('is-flat', isFlat());
  fEx.body.querySelector('.view3d').style.visibility = isFlat() ? 'hidden' : '';
  flatCv.hidden = !isFlat();
  if (isFlat()) await loadFlat();
  setHover(null); scene.dirty = flatDirty = true; fEx.drawOverlay(); drawLegend();
}
/** Outlines for the current atlas: made by the engine for a subject, shipped with the template. */
async function loadFlat() {
  if (!EX.src || !EX.a) return;
  const key = EX.src.template ? 'template' : EX.atlas;
  if (EX.flat?.key === key && EX.flat.src === EX.src) return;
  const views = key === 'template' ? (await (await fetch(new URL('../template/flat.json', import.meta.url))).json()).views : (await flatFor(key)).views;
  EX.flat = { key, src: EX.src, views }; flatDirty = true;
}
function paintFlat(ctx, w, h, pal) {
  if (!EX.flat?.views?.length) {
    ctx.fillStyle = pal.dim; ctx.font = `13px ${pal.font}`; ctx.textAlign = 'center';
    ctx.fillText(EX.flat ? 'This atlas has no cortical regions. Pick a cortical atlas, or switch to 3D.' : '', w / 2, h / 2);
    return null;
  }
  const hov = EX.hov?.kind === 'roi' ? EX.hov.p : bus.get('roi')?.atlas === EX.atlas && EX.atlas != null ? bus.get('roi').p : -1;
  return drawFlat(ctx, w, h, pal, { views: EX.flat.views, colors: EX.fills, mode: 'atlas', hi: EX.sel?.kind === 'roi' ? EX.sel.p : hov, hi2: hov });
}
/** The part of the stage that the bars and the inspector leave free: x, y, width, height. */
function freeStage() {
  const w = fEx.body.clientWidth, h = fEx.body.clientHeight, side = document.body.classList.contains('drawer-pinned') && innerWidth > 760 ? $('drawer').offsetWidth + 16 : 0;
  return [16, 64, w - side - 32, h - 64 - 80];
}
function drawStage() {
  flatDirty = false;
  const w = fEx.body.clientWidth, h = fEx.body.clientHeight, k = devicePixelRatio || 1, [x, y, fw, fh] = freeStage();
  if (flatCv.width !== Math.round(w * k) || flatCv.height !== Math.round(h * k)) { flatCv.width = Math.round(w * k); flatCv.height = Math.round(h * k); }
  const g = flatCv.getContext('2d'); g.setTransform(1, 0, 0, 1, 0, 0); g.clearRect(0, 0, flatCv.width, flatCv.height); g.setTransform(k, 0, 0, k, x * k, y * k);
  EX.flatL = fw > 50 && fh > 50 ? { L: paintFlat(g, fw, fh, palette()), x, y } : null;
}

/** Keep the brain in the middle of the part of the stage that the inspector leaves free. */
function centerStage(w = scene.el.clientWidth, h = scene.el.clientHeight) {
  const off = document.body.classList.contains('drawer-pinned') && innerWidth > 760 ? ($('drawer').offsetWidth + 16) / 2 : 0;
  if (w && h) scene.camera.setViewOffset(w, h, off, 0, w, h);
  scene.dirty = flatDirty = true;
}
new MutationObserver(() => centerStage()).observe(document.body, { attributes: true, attributeFilter: ['class'] });
/** Repaint the stage for the current theme. */
export function themeChanged() {
  scene.scene.background = new THREE.Color(palette().paper); flatDirty = true;
  if (!EX.built) { scene.dirty = true; return; }
  EX.root.traverse(o => {
    const m = o.material; if (!m) return;
    if (m.uniforms?.uLight) m.uniforms.uLight.value = light() ? 1 : 0;
    if (m.uniforms?.uRim) m.uniforms.uRim.value = rimColor();
  });
  themeLines(); recolor(); renderInfo();
}
function themeLines() {
  const b = light() ? THREE.NormalBlending : THREE.AdditiveBlending;
  if (EX.links) { EX.links.material.blending = b; EX.links.material.needsUpdate = true; }
  if (EX.lattice) { EX.lattice.material.blending = b; EX.lattice.material.color.set(light() ? 0x8a8a90 : 0x8a8a90); EX.lattice.material.needsUpdate = true; }
}

// animation: shader time, camera flights, activity playback
let flight = null, t0 = performance.now(), lastPlay = 0;
function tick(now) {
  requestAnimationFrame(tick);
  if (!EX.built || !fEx.body.offsetParent) return;
  if (isFlat() && flatDirty) drawStage();
  const t = (now - t0) / 1000;
  let live = false;
  if ((EX.motion && EX.links?.visible) || (EX.sel && !reduced)) { setU('uTime', t); live = true; }
  if (flight) {
    const u = Math.min(1, (now - flight.t0) / flight.ms), e = u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
    scene.camera.position.lerpVectors(flight.p0, flight.p1, e); scene.controls.target.lerpVectors(flight.c0, flight.c1, e);
    if (u >= 1) flight = null; live = true;
  }
  if (EX.playing && S.stc && now - lastPlay > 40) {
    lastPlay = now;
    const s = S.stc, tc = bus.get('time') ?? s.tmin, end = s.time(s.nt - 1);
    bus.set('time', tc + s.tstep * Math.max(1, Math.round(0.004 / s.tstep)) > end ? s.tmin : tc + s.tstep * Math.max(1, Math.round(0.004 / s.tstep)), 'explorer');
  }
  if (scene.controls.autoRotate) live = true;
  if (live && !isFlat()) scene.dirty = true;
}
requestAnimationFrame(tick);
function setU(name, v) {
  for (const h of EX.hemi) for (const m of [h.front, h.back]) m.material.uniforms[name] && (m.material.uniforms[name].value = v);
  for (const d of EX.deep) d.material.uniforms[name] && (d.material.uniforms[name].value = v);
  if (name === 'uTime') { if (EX.links) EX.links.material.uniforms.uTime.value = v; sensMeshes().forEach(m => m.material.uniforms.uTime.value = v); }
}

// ------------------------------------------------------------- building
/** Default atlas: the network's, else the source step's, else the MRI step's. */
function defaultAtlas() {
  if (S.conn) return S.conn.req.atlas;
  const src = +($('src-atlas')?.value); if (S.stc && Number.isFinite(src)) return src;
  return S.curAtlas ?? 0;
}
/** The MNI152 template brain, made by running this app's own MRI pipeline on the template T1 (tools/template). */
let tplP = null;
function loadTemplate() {
  return tplP ??= (async () => {
    const url = (f) => new URL('../template/' + f, import.meta.url);
    const [j, buf] = await Promise.all([fetch(url('brain.json')).then(r => r.json()), fetch(url('brain.bin')).then(r => r.arrayBuffer())]);
    const mesh = (m) => {
      const q = new Uint16Array(buf, m.pos, m.nv * 3), pos = new Float32Array(m.nv * 3);
      for (let k = 0; k < pos.length; k++) pos[k] = m.lo[k % 3] + q[k] * m.step[k % 3];
      const ix = m.nv > 65535 ? new Uint32Array(buf, m.idx, m.nt * 3) : new Uint16Array(buf, m.idx, m.nt * 3);
      return { pos, idx: new Uint32Array(ix) };
    };
    const vp = ['lh', 'rh'].map(h => Uint32Array.from(new Uint8Array(buf, j[h].parcel, j[h].nv), p => p === 255 ? 1e9 : p));
    return { template: true, lh: mesh(j.lh), rh: mesh(j.rh), deep: j.deep.map(d => ({ ...mesh(d), label: d.label, name: d.name, color: d.color })), atlas: { ...j.atlas, vp } };
  })();
}
/** What the stage draws: the subject's anatomy once it is built, else the template. */
async function source() { return S.surf?.lh && S.anatReady ? S.surf : loadTemplate(); }

export async function build(force = false) {
  if (EX.building) return;
  if (EX.built && !force) return;
  EX.building = true;
  try {
    const surf = EX.src = await source();
    if (surf.template) { EX.atlas = null; EX.a = surf.atlas; }
    else { if (EX.atlas == null || !S.atlases[EX.atlas]) EX.atlas = defaultAtlas(); EX.a = await atlasInfo(EX.atlas); }
    syncAtlasSelect();
    const grp = new THREE.Group();
    EX.np = EX.a.labels.length;
    EX.pal = new Float32Array(Math.max(1, EX.np) * 4);
    EX.palTex = new THREE.DataTexture(EX.pal, Math.max(1, EX.np), 1, THREE.RGBAFormat, THREE.FloatType);
    EX.palTex.needsUpdate = true;
    EX.hemi = ['lh', 'rh'].map((h, k) => {
      const s = surf[h], g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.BufferAttribute(s.pos, 3));
      g.setIndex(new THREE.BufferAttribute(s.idx, 1)); // index before normals
      if (s.nrm) g.setAttribute('normal', new THREE.BufferAttribute(s.nrm, 3)); else g.computeVertexNormals();
      const vp = EX.a.vp[k], n = s.pos.length / 3, par = new Float32Array(n), bnd = new Float32Array(n);
      for (let v = 0; v < n; v++) par[v] = vp[v] < EX.np ? vp[v] : -1;
      // parcel boundaries: vertices with a neighbour in another parcel
      const idx = s.idx;
      for (let t = 0; t < idx.length; t += 3) {
        const a = idx[t], b = idx[t + 1], c = idx[t + 2];
        if (par[a] !== par[b] || par[b] !== par[c]) { bnd[a] = 1; bnd[b] = 1; bnd[c] = 1; }
      }
      g.setAttribute('aParcel', new THREE.BufferAttribute(par, 1));
      g.setAttribute('aBound', new THREE.BufferAttribute(bnd, 1));
      g.computeBoundingBox();
      const back = new THREE.Mesh(g, glassMaterial(EX.palTex, true)); back.renderOrder = 1;
      const front = new THREE.Mesh(g, glassMaterial(EX.palTex, false)); front.renderOrder = 3;
      const o = new THREE.Group(); o.add(back, front); o.userData.hemi = k; grp.add(o);
      return { g: o, back, front, k, vp };
    });
    EX.bounds = EX.hemi[0].front.geometry.boundingBox.clone().union(EX.hemi[1].front.geometry.boundingBox);
    EX.center = EX.bounds.getCenter(new THREE.Vector3());
    // deep structures (brainchop): glass solids, one color each
    EX.deep = (surf.deep || []).map((d, i) => {
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.BufferAttribute(d.pos, 3));
      g.setIndex(new THREE.BufferAttribute(d.idx, 1));
      if (d.nrm) g.setAttribute('normal', new THREE.BufferAttribute(d.nrm, 3)); else g.computeVertexNormals();
      const n = d.pos.length / 3;
      g.setAttribute('aParcel', new THREE.BufferAttribute(new Float32Array(n), 1));
      g.setAttribute('aBound', new THREE.BufferAttribute(new Float32Array(n), 1));
      const c = lin(d.color), tex = new THREE.DataTexture(new Float32Array([c.r * 1.2, c.g * 1.2, c.b * 1.2, 0.55]), 1, 1, THREE.RGBAFormat, THREE.FloatType); tex.needsUpdate = true;
      const m = new THREE.Mesh(g, glassMaterial(tex, false)); m.material.uniforms.uAlpha.value = 0.5; m.material.depthWrite = true; m.renderOrder = 0;
      g.computeBoundingBox(); const cen = g.boundingBox.getCenter(new THREE.Vector3());
      let vol = 0; const p = d.pos, ix = d.idx;
      for (let t = 0; t < ix.length; t += 3) { const a = ix[t] * 3, b = ix[t + 1] * 3, cc = ix[t + 2] * 3; vol += (p[a] * (p[b + 1] * p[cc + 2] - p[b + 2] * p[cc + 1]) - p[a + 1] * (p[b] * p[cc + 2] - p[b + 2] * p[cc]) + p[a + 2] * (p[b] * p[cc + 1] - p[b + 1] * p[cc])) / 6; }
      m.userData = { deep: i, label: d.label, name: d.name, color: d.color, center: cen, volume: Math.abs(vol) };
      grp.add(m); return m;
    });
    // translucent scalp
    const head = surf['head-hd'] || surf.head;
    if (head) {
      const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(head.pos, 3)); g.setIndex(new THREE.BufferAttribute(head.idx, 1));
      if (head.nrm) g.setAttribute('normal', new THREE.BufferAttribute(head.nrm, 3)); else g.computeVertexNormals();
      const n = head.pos.length / 3; g.setAttribute('aParcel', new THREE.BufferAttribute(new Float32Array(n).fill(-1), 1)); g.setAttribute('aBound', new THREE.BufferAttribute(new Float32Array(n), 1));
      EX.head = new THREE.Mesh(g, glassMaterial(EX.palTex, false)); EX.head.material.uniforms.uAlpha.value = 0.02;
      EX.head.material.uniforms.uBase.value = new THREE.Color(0.9, 0.75, 0.65).convertSRGBToLinear(); EX.head.renderOrder = 6;
      grp.add(EX.head);
    } else EX.head = null;
    scene.set('brain', grp);
    EX.root = grp;
    await buildSensors();
    buildNetwork();
    EX.built = true;
    themeLines();
    if (EX.sel?.kind === 'roi' && EX.sel.atlas !== EX.atlas) EX.sel = null;
    if (isFlat()) await loadFlat();
    recolor(); applyLayers(); applyExplode();
    if (!EX.viewed) { homeView(); EX.viewed = true; }
    refreshOverlay();
    renderInfo();
  } catch (e) { console.error(e); toast('Brain view: ' + (e.message || e), true); }
  finally { EX.building = false; fEx.redraw(); }
}

/** Sensors: one glass tile per MEG location (gradiometer pairs share one), spheres for EEG, plus a lattice between neighbours. */
async function buildSensors() {
  for (const k of ['sens', 'lattice']) if (EX[k]) { EX.root?.remove(EX[k]); EX[k] = null; }
  EX.sensors = []; EX.sites = [];
  if (!S.trans || !S.info || EX.src.template) return;
  let lay;
  try { lay = JSON.parse(await eng.call('sensor_layout')); } catch (e) { console.warn('sensor layout', e); return; }
  EX.sensors = lay.sensors;
  const bykey = new Map();
  for (const s of lay.sensors) {
    const key = s.r.map(x => x.toFixed(1)).join(',');
    if (!bykey.has(key)) bykey.set(key, { r: s.r, n: s.n, ch: [] });
    bykey.get(key).ch.push(s);
  }
  EX.sites = [...bykey.values()];
  if (!EX.sites.length) return;
  // MEG sites as hexagonal glass tiles, EEG electrodes as beads; each kind gets its own lattice
  const grp = new THREE.Group(), pos = [];
  for (const eeg of [false, true]) {
    const ids = EX.sites.map((s, i) => i).filter(i => (EX.sites[i].ch[0].kind === 'eeg') === eeg);
    if (!ids.length) continue;
    const geo = eeg ? new THREE.SphereGeometry(3.4, 16, 12) : new THREE.CylinderGeometry(7.2, 7.2, 2.2, 6, 1);
    if (!eeg) geo.rotateX(Math.PI / 2);
    const mat = new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, vertexShader: TILE_VS, fragmentShader: TILE_FS, transparent: true, depthWrite: true,
      uniforms: { uTime: { value: 0 }, uSel: { value: -9 }, uHov: { value: -9 }, uLight: { value: light() ? 1 : 0 } } });
    const im = new THREE.InstancedMesh(geo, mat, ids.length);
    im.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(ids.length * 3), 3);
    im.renderOrder = 5; im.userData = { sensors: true, ids, local: new Map(ids.map((s, k) => [s, k])) };
    grp.add(im);
    ids.forEach(i => {
      const s = EX.sites[i];
      const d = ids.filter(j => j !== i).map(j => [j, (EX.sites[j].r[0] - s.r[0]) ** 2 + (EX.sites[j].r[1] - s.r[1]) ** 2 + (EX.sites[j].r[2] - s.r[2]) ** 2]).sort((x, y) => x[1] - y[1]).slice(0, 4);
      for (const [j] of d) pos.push(i, j);
    });
  }
  // drop duplicate pairs
  const seen = new Set(), pairs = [];
  for (let k = 0; k < pos.length; k += 2) { const a = Math.min(pos[k], pos[k + 1]), b = Math.max(pos[k], pos[k + 1]), key = a * 100000 + b; if (!seen.has(key)) { seen.add(key); pairs.push(a, b); } }
  EX.latticePairs = pairs;
  const lg = new THREE.BufferGeometry(); lg.setAttribute('position', new THREE.BufferAttribute(new Float32Array(pairs.length * 3), 3));
  EX.lattice = new THREE.LineSegments(lg, new THREE.LineBasicMaterial({ color: 0x8a8a90, transparent: true, opacity: 0.22, depthWrite: false, blending: THREE.AdditiveBlending }));
  EX.lattice.renderOrder = 4;
  EX.sens = grp;
  EX.root.add(grp, EX.lattice);
}
const sensMeshes = () => EX.sens ? EX.sens.children : [];
/** Set a per-instance uniform (hover / selection) on the mesh holding site i. */
function sensU(name, site) {
  for (const m of sensMeshes()) m.material.uniforms[name].value = site != null && m.userData.local.has(site) ? m.userData.local.get(site) : -9;
}

/** Network: glowing arcs with travelling pulses between the strongest pairs, and nodes sized by strength. */
function buildNetwork() {
  for (const k of ['links', 'nodes']) if (EX[k]) { EX.root?.remove(EX[k]); EX[k].geometry.dispose(); EX[k] = null; }
  const c = S.conn; if (!c || c.req.atlas !== EX.atlas || !EX.a) return;
  const n = c.n, M = connMatrix(), cent = nodePositions();
  const edges = [];
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) if (i !== j && (c.directed || j > i) && M[i * n + j] > 0) edges.push([M[i * n + j], i, j]);
  edges.sort((x, y) => y[0] - x[0]);
  const top = edges.slice(0, Math.max(40, Math.round(n * 1.5)));
  // the selected region keeps its own strongest links even outside the global top
  if (EX.sel?.kind === 'roi') { const s = EX.sel.p; edges.filter(e => e[1] === s || e[2] === s).slice(0, 10).forEach(e => { if (!top.includes(e)) top.push(e); }); }
  EX.linkTop = top;
  const vmax = top[0]?.[0] || 1, vmin = top.length ? top[top.length - 1][0] : 0;
  const P0 = [], T = [], W = [], C = [], IJ = [], I = [];
  const seg = 40, rad = 6;
  let base = 0;
  for (const [v, i, j] of top) {
    const w = (v - vmin) / (vmax - vmin || 1), a = new THREE.Vector3(...cent[i]), b = new THREE.Vector3(...cent[j]);
    const mid = a.clone().add(b).multiplyScalar(0.5), up = mid.clone().sub(EX.center).normalize();
    mid.addScaledVector(up, 0.32 * a.distanceTo(b) + 6);
    const curve = new THREE.QuadraticBezierCurve3(a, mid, b);
    const col = cmaps.ufheat(0.34 + 0.46 * w), cl = lin(col), r = 0.3 + 0.85 * w;
    const frames = curve.computeFrenetFrames(seg, false);
    for (let s = 0; s <= seg; s++) {
      const u = s / seg, p = curve.getPoint(u), N = frames.normals[s], B = frames.binormals[s];
      for (let k = 0; k < rad; k++) {
        const th = k / rad * Math.PI * 2, cs = Math.cos(th), sn = Math.sin(th);
        P0.push(p.x + r * (cs * N.x + sn * B.x), p.y + r * (cs * N.y + sn * B.y), p.z + r * (cs * N.z + sn * B.z));
        T.push(u); W.push(w); C.push(cl.r, cl.g, cl.b); IJ.push(i, j);
      }
    }
    for (let s = 0; s < seg; s++) for (let k = 0; k < rad; k++) {
      const a0 = base + s * rad + k, a1 = base + s * rad + (k + 1) % rad, b0 = a0 + rad, b1 = a1 + rad;
      I.push(a0, b0, a1, a1, b0, b1);
    }
    base += (seg + 1) * rad;
  }
  if (top.length) {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(P0, 3)); g.setAttribute('aT', new THREE.Float32BufferAttribute(T, 1));
    g.setAttribute('aW', new THREE.Float32BufferAttribute(W, 1)); g.setAttribute('aC', new THREE.Float32BufferAttribute(C, 3));
    g.setAttribute('aIJ', new THREE.Float32BufferAttribute(IJ, 2)); g.setIndex(I);
    EX.links = new THREE.Mesh(g, new THREE.ShaderMaterial({ vertexShader: LINK_VS, fragmentShader: LINK_FS, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
      uniforms: { uTime: { value: 0 }, uSel: { value: EX.sel?.kind === 'roi' ? EX.sel.p : -1 }, uFlow: { value: EX.motion ? 1 : 0 }, uLight: { value: light() ? 1 : 0 } } }));
    EX.links.renderOrder = 7; EX.root.add(EX.links); themeLines();
  }
  // nodes
  const sg = new THREE.IcosahedronGeometry(1, 2);
  const im = new THREE.InstancedMesh(sg, new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.95 }), n);
  const smax = Math.max(...c.graph.strength, 1e-9), Mx = new THREE.Matrix4(), col = new THREE.Color();
  for (let i = 0; i < n; i++) {
    const r = 1.6 + 4.2 * Math.sqrt(Math.max(0, c.graph.strength[i]) / smax);
    Mx.makeScale(r, r, r).setPosition(...cent[i]); im.setMatrixAt(i, Mx);
    const cc = c.colors[i] || [200, 200, 200]; col.setRGB(cc[0] / 255, cc[1] / 255, cc[2] / 255, THREE.SRGBColorSpace); im.setColorAt(i, col);
  }
  im.renderOrder = 8; im.userData.nodes = true; EX.nodes = im; EX.root.add(im);
}
const connMatrix = () => { const c = S.conn; return c.win != null && c.sliding?.matrices?.[c.win] ? c.sliding.matrices[c.win] : c.matrix; };
/** Node positions with the exploded-view offsets applied. */
function nodePositions() {
  const a = EX.a, off = EX.explode * 45;
  const c = EX.center || { x: 0, y: 0, z: 0 };
  return a.centroids.map((p, i) => p.every(Number.isFinite) ? [p[0] + (a.hemi[i] ? off : -off), p[1], p[2]] : [c.x, c.y, c.z]);
}

// -------------------------------------------------------------- colors
// ---------------------------------------------------------------- spectra
/** Region-spectra request: the Source step's spectrum settings, for the explorer's atlas. */
function specRequest(atlas, extra = {}) {
  return { atlas, source: $('sp-src')?.value || 'auto', fmin: +($('sp-fmin')?.value || 1), fmax: +($('sp-fmax')?.value || 45), seg_len: +($('sp-seg')?.value || 2),
    inverse: S.stc?.req?.method && S.stc.req.method !== 'lcmv' ? S.stc.req.method : 'dSPM', snr: 1, flip: true, tmin: 0, tmax: Math.min(S.info?.duration || 300, 300), ...extra };
}
/** Region spectra for the explorer's atlas: the Source step's if they match, else the explorer's own. */
function regionSpec() { return S.spec?.req?.atlas === EX.atlas ? S.spec : EX.rpsd[EX.atlas] || null; }
async function ensureRegionSpec() {
  if (regionSpec() || !S.info || !S.trans || !EX.a) return regionSpec();
  const req = specRequest(EX.atlas);
  const r = await job('region spectra', () => eng.json('region_psd', [JSON.stringify(req)]));
  const nf = r.nf;
  r.rows = [...Array(r.n).keys()].map(l => Float64Array.from(r.psd.slice(l * nf, (l + 1) * nf)));
  r.total = r.band_power.map(b => b.reduce((a, x) => a + x, 0)); r.req = req;
  EX.rpsd[EX.atlas] = r; record('region_psd', req);
  return r;
}
/** Sensor PSDs for every sensor type shown (reuses the Data step's PSD where it has them). */
async function ensureSensorPsd() {
  if (!S.info) return;
  const kinds = [...new Set(EX.sites.flatMap(s => s.ch.map(c => c.kind)))];
  for (const kind of kinds) {
    const name = EX.sites.flatMap(s => s.ch).find(c => c.kind === kind)?.name;
    if (!name || psdFor(name)) continue;
    const fmax = Math.min(S.info.sfreq / 2 - 1, 120);
    const r = await job('PSD ' + kind, () => eng.json('psd', [0.5, fmax, kind]));
    const nf = r.nf, ys = [], names = [];
    for (let c = 0; c < r.n_ch; c++) { ys.push(r.psd_db.slice(c * nf, (c + 1) * nf)); names.push(r.names?.[c] ?? `${kind}${c}`); }
    EX.psd[kind] = { freqs: r.freqs, ys, names };
  }
}
/** Select and fly to the strongest region (or sensor) for the current spectral coloring. */
function jumpToPeak() {
  const pv = EX.pv, band = EX.psdBand === 'peak' ? 2 : EX.psdBand;
  if (EX.colorBy === 'spectra' && regionSpec()) {
    const r = regionSpec(), vals = r.band_power.map((b, l) => (EX.psdBand === 'peak' && r.peak_alpha[l] == null) ? -1 : b[band] / (r.total[l] || 1));
    let best = 0; vals.forEach((v, l) => { if (v > vals[best]) best = l; });
    return select({ kind: 'roi', atlas: EX.atlas, p: best }, true);
  }
  if (EX.colorBy === 'activity' || EX.colorBy === 'peak') {
    const P0 = S.srcParcels?.[EX.atlas]; if (!P0) return;
    let best = 0; P0.peak.forEach((v, l) => { if (v > P0.peak[best]) best = l; });
    bus.set('time', P0.lat[best], 'explorer'); return select({ kind: 'roi', atlas: EX.atlas, p: best }, true);
  }
  if (pv?.vals && pv.kind !== 'modules') { let best = 0; pv.vals.forEach((v, l) => { if (v > pv.vals[best]) best = l; }); return select({ kind: 'roi', atlas: EX.atlas, p: best }, true); }
  // sensors by band power
  let best = -1, bv = -Infinity;
  EX.sites.forEach((s, i) => { const p = psdFor(s.ch[0].name); if (p && p.rel[band] > bv) { bv = p.rel[band]; best = i; } });
  if (best >= 0) select({ kind: 'sensor', i: best }, true);
}
async function setPsdBand(b) {
  EX.psdBand = b;
  OV.bands?.querySelectorAll('[data-b]').forEach(x => x.classList.toggle('on', x.dataset.b === String(b)));
  if (EX.colorBy !== 'spectra') return setColorBy('spectra');
  recolor(); renderInfo();
}

/** Parcel color + emphasis for the current color mode, written to the palette texture. */
function parcelValues() {
  const n = EX.np, out = { vals: null, kind: EX.colorBy, max: 1, signed: false, unit: '' };
  if (EX.colorBy === 'activity' && S.stc) {
    const P0 = S.srcParcels?.[EX.atlas]; if (!P0) return out;
    const k = curT(), v = new Float32Array(n); for (let l = 0; l < n; l++) v[l] = P0.tc[l * P0.nt + k];
    return { vals: v, kind: 'activity', max: P0.vmax || 1, signed: S.stc.signed, unit: S.stc.req.method };
  }
  if (EX.colorBy === 'peak' && S.stc) {
    const P0 = S.srcParcels?.[EX.atlas]; if (!P0) return out;
    let m = 0; for (const x of P0.peak) m = Math.max(m, x);
    return { vals: P0.peak, kind: 'peak', max: m || 1, signed: false, unit: S.stc.req.method };
  }
  if (EX.colorBy === 'spectra') {
    const r = regionSpec(); if (!r) return out;
    if (EX.psdBand === 'peak') return { vals: r.peak_alpha.map(x => x ?? NaN), kind: 'peakfreq', lo: 7, hi: 14, unit: 'alpha peak (Hz)' };
    const v = r.band_power.map((b, l) => b[EX.psdBand] / (r.total[l] || 1)), ok = v.filter(Number.isFinite);
    return { vals: v, kind: 'band', lo: Math.min(...ok), hi: Math.max(...ok), unit: `relative ${BANDS[EX.psdBand][0]} power`, pct: true };
  }
  if ((EX.colorBy === 'hubs' || EX.colorBy === 'modules') && S.conn?.req.atlas === EX.atlas) {
    if (EX.colorBy === 'modules') return { vals: S.conn.graph.communities, kind: 'modules' };
    let m = 0; for (const x of S.conn.graph.strength) m = Math.max(m, x);
    return { vals: S.conn.graph.strength, kind: 'hubs', max: m || 1, unit: 'strength' };
  }
  return out;
}
function recolor() {
  if (!EX.pal || !EX.a) return;
  const n = EX.np, a = EX.a, pv = parcelValues(); EX.pv = pv; EX.fills = []; flatDirty = true;
  for (let l = 0; l < n; l++) {
    let c = a.colors[l] || [180, 180, 180], e = 0.5;
    if (pv.vals && pv.kind === 'modules') { c = MODULES[pv.vals[l] % MODULES.length]; e = 0.62; }
    else if (pv.vals && pv.lo != null) {
      const v = pv.vals[l];
      if (!Number.isFinite(v)) { c = [120, 130, 160]; e = 0.06; EX.fills[l] = palette().neutral; }
      else { const u = Math.max(0, Math.min(1, (v - pv.lo) / (pv.hi - pv.lo || 1))); c = pv.kind === 'peakfreq' ? cmaps.viridis(u) : cmaps.magma(0.25 + 0.75 * u); e = 0.15 + 0.85 * u * u; }
    }
    else if (pv.vals) {
      const x = pv.vals[l] / pv.max, ax = Math.min(1, Math.abs(x));
      c = pv.signed ? cmaps.ufdiv(0.5 + 0.5 * Math.sign(x) * (0.25 + 0.75 * ax)) : cmaps.ufheat(0.3 + 0.68 * ax);
      e = 0.08 + 0.92 * ax * ax;
    } else {
      EX.fills[l] = c;
      // the cortex reads as one pale shell with a tint per region, so the deep structures and links stay visible inside it
      const m = (c[0] + c[1] + c[2]) / 3, sh = [184, 212, 255], mix = EX.sites.length || EX.links ? 0.5 : 0.42;
      c = c.map((x, d) => Math.max(0, Math.min(255, m + (x - m) * 1.35)) * (1 - mix) + sh[d] * mix); e = 0.3;
    }
    EX.fills[l] ??= c;
    const cl = lin(c), boost = pv.vals && pv.kind !== 'modules' ? 1 + (pv.lo != null ? 0.7 : 1.4) * e : 1.15;
    EX.pal[l * 4] = cl.r * boost; EX.pal[l * 4 + 1] = cl.g * boost; EX.pal[l * 4 + 2] = cl.b * boost; EX.pal[l * 4 + 3] = e;
  }
  EX.palTex.needsUpdate = true;
  paintSensors();
  drawLegend();
  scene.dirty = true;
}
const curT = () => { const s = S.stc; if (!s) return 0; const t = bus.get('time') ?? s.tmin; return Math.max(0, Math.min(s.nt - 1, Math.round((t - s.tmin) / s.tstep))); };

/** Relative band power of one channel from the step-1 PSD (or a PSD computed here). */
function psdFor(name) {
  const src = S.psd?.names?.includes(name) ? S.psd : Object.values(EX.psd).find(p => p.names.includes(name));
  if (!src) return null;
  const i = src.names.indexOf(name), y = src.ys[i], f = src.freqs;
  const lin10 = Array.from(y, v => Math.pow(10, v / 10));
  let tot = 0; const bp = BANDS.map(() => 0);
  for (let k = 0; k < f.length; k++) { if (f[k] < 1 || f[k] > 45) continue; tot += lin10[k]; BANDS.forEach(([, lo, hi], b) => { if (f[k] >= lo && f[k] < hi) bp[b] += lin10[k]; }); }
  // alpha peak: largest excess over the straight log-log line between 7 and 14 Hz
  const ks = [...f.keys()].filter(k => f[k] >= 7 && f[k] <= 14);
  let peak = null;
  if (ks.length > 2) {
    const k0 = ks[0], k1 = ks[ks.length - 1], lf0 = Math.log(f[k0]), lf1 = Math.log(f[k1]); let best = 0.05 * 10 / Math.LN10;
    for (const k of ks) { const tr = y[k0] + (y[k1] - y[k0]) * (Math.log(f[k]) - lf0) / (lf1 - lf0), e = y[k] - tr; if (e > best) { best = e; peak = f[k]; } }
  }
  return { freqs: f, db: y, rel: bp.map(x => x / (tot || 1)), peak };
}
function fmFlags(name) {
  const r = S.fm?.rec; if (!r?.channels) return null;
  return r.channels.find(c => c.name === name) || null;
}
function paintSensors() {
  if (!EX.sens) return;
  const col = new THREE.Color(), rel = [];
  const mode = sensorMode(), band = EX.colorBy === 'spectra' && EX.psdBand !== 'peak' ? EX.psdBand : EX.band;
  if (mode === 'band') EX.sites.forEach(s => { const p = psdFor(s.ch[0].name); rel.push(p ? p.rel[band] : null); });
  if (mode === 'peak') EX.sites.forEach(s => { const p = psdFor(s.ch[0].name); rel.push(p?.peak ?? null); });
  const ok = rel.filter(x => x != null), lo = Math.min(...ok), hi = Math.max(...ok);
  EX.sites.forEach((s, i) => {
    const bad = s.ch.some(c => isBad(c.name)), fl = s.ch.some(c => fmFlags(c.name)?.flag);
    let c;
    if (mode === 'peak') { const v = rel[i]; c = v == null ? [0.25, 0.3, 0.4] : cmaps.viridis((v - 7) / 7).map(x => x / 255); }
    else if (mode === 'flags') c = bad ? [1.0, 0.25, 0.3] : fl ? [1.0, 0.72, 0.1] : [0.2, 0.75, 0.9];
    else if (mode === 'band') { const v = rel[i]; c = v == null ? [0.25, 0.3, 0.4] : cmaps.viridis((v - lo) / (hi - lo || 1)).map(x => x / 255); }
    else c = bad ? [1.0, 0.25, 0.3] : TYPE_RGB[s.ch.find(x => x.kind === 'mag')?.kind || s.ch[0].kind] || [0.8, 0.8, 0.8];
    col.setRGB(c[0] * 0.85, c[1] * 0.85, c[2] * 0.85, THREE.SRGBColorSpace);
    for (const m of sensMeshes()) if (m.userData.local.has(i)) m.setColorAt(m.userData.local.get(i), col);
  });
  sensMeshes().forEach(m => m.instanceColor.needsUpdate = true);
  scene.dirty = true;
}
/** Sensor coloring: follows the spectral band when regions are colored by spectra. */
const sensorMode = () => EX.colorBy === 'spectra' ? (EX.psdBand === 'peak' ? 'peak' : 'band') : EX.sensorBy;
const isBad = (name) => !!(S.info?.bads || []).includes(name);

// ------------------------------------------------------- layers, explode
function applyLayers() {
  const L = EX.layers;
  EX.hemi.forEach(h => h.g.visible = L.cortex);
  EX.deep.forEach(d => d.visible = L.deep);
  if (EX.sens) EX.sens.visible = L.sensors; if (EX.lattice) EX.lattice.visible = L.sensors;
  if (EX.links) EX.links.visible = L.net; if (EX.nodes) EX.nodes.visible = L.net;
  if (EX.head) EX.head.visible = L.head;
  setU('uAlpha', EX.glass); EX.deep.forEach(d => d.material.uniforms.uAlpha.value = 0.5); if (EX.head) EX.head.material.uniforms.uAlpha.value = 0.02;
  scene.dirty = true;
}
function applyExplode() {
  const off = EX.explode * 45;
  EX.hemi.forEach(h => h.g.position.set(h.k ? off : -off, 0, 0));
  EX.deep.forEach(d => { const c = d.userData.center; d.position.set(Math.sign(c.x - (EX.center?.x || 0)) * EX.explode * 14, 0, -EX.explode * 10); });
  if (EX.sens) {
    const M = new THREE.Matrix4(), q = new THREE.Quaternion(), z = new THREE.Vector3(0, 0, 1), one = new THREE.Vector3(1, 1, 1), lp = EX.lattice.geometry.attributes.position;
    const sp = EX.sites.map(s => { const n = new THREE.Vector3(...s.n).normalize(); return [new THREE.Vector3(...s.r).addScaledVector(n, EX.explode * 28), n]; });
    for (const m of sensMeshes()) {
      m.userData.ids.forEach((i, k) => { const [p, n] = sp[i]; q.setFromUnitVectors(z, n); M.compose(p, q, one); m.setMatrixAt(k, M); });
      m.instanceMatrix.needsUpdate = true; m.computeBoundingSphere();
    }
    EX.latticePairs.forEach((s, k) => lp.setXYZ(k, sp[s][0].x, sp[s][0].y, sp[s][0].z)); lp.needsUpdate = true;
  }
  if (S.conn?.req.atlas === EX.atlas) { buildNetwork(); applyLayers(); }
  scene.dirty = true;
}

// --------------------------------------------------------------- picking
function pickAt(px, py) {
  if (!EX.built) return null;
  if (isFlat()) {
    const f = EX.flatL, hit = f?.L ? flatHit(f.L, px - f.x, py - f.y) : -1;
    return hit === -1 ? null : { kind: 'roi', atlas: EX.atlas, p: hit.p };
  }
  const objs = [];
  if (EX.layers.sensors) objs.push(...sensMeshes());
  if (EX.layers.net && EX.nodes) objs.push(EX.nodes);
  // instanced objects (sensors, nodes) win over the glass they sit in front of or inside
  if (objs.length) {
    const h = scene.pick(px, py, objs);
    if (h && h.instanceId != null) {
      if (h.object.userData.sensors) return { kind: 'sensor', i: h.object.userData.ids[h.instanceId], point: h.point };
      return { kind: 'roi', atlas: EX.atlas, p: h.instanceId, point: h.point, node: true };
    }
  }
  const surf = [];
  if (EX.layers.cortex) EX.hemi.forEach(h => surf.push(h.front));
  if (EX.layers.deep) surf.push(...EX.deep);
  if (!surf.length) return null;
  const h = scene.pick(px, py, surf); if (!h) return null;
  if (h.object.userData.deep != null) return { kind: 'deep', i: h.object.userData.deep, point: h.point };
  const k = EX.hemi.findIndex(x => x.front === h.object); if (k < 0) return null;
  const p = EX.hemi[k].vp[h.vertex];
  if (!(p < EX.np)) return { kind: 'cortex', k, vertex: h.vertex, point: h.point };
  return { kind: 'roi', atlas: EX.atlas, p, point: h.point, k, vertex: h.vertex };
}
function entityName(h) {
  if (!h) return '';
  if (h.kind === 'roi') return EX.a.labels[h.p];
  if (h.kind === 'deep') return EX.deep[h.i].userData.name;
  if (h.kind === 'sensor') return EX.sites[h.i].ch.map(c => c.name).join(' · ');
  return h.k ? 'Right cortex, outside the atlas' : 'Left cortex, outside the atlas';
}
function tipHtml(h) {
  const name = esc(entityName(h));
  if (h.kind === 'roi') {
    const c = EX.a.colors[h.p], pv = EX.pv?.vals;
    const extra = pv && EX.pv.kind !== 'modules' ? `<br>${EX.pv.unit} ${P.fmt(pv[h.p])}` : pv ? `<br>module ${pv[h.p] + 1}` : '';
    return `<span class="sw" style="background:rgb(${c})"></span><b>${name}</b><br>${esc(EX.a.name)} · ${EX.a.hemi[h.p] ? 'right' : 'left'}${extra}`;
  }
  if (h.kind === 'sensor') { const s = EX.sites[h.i]; return `<b>${name}</b><br>${s.ch.map(c => c.kind).join(' / ')}${s.ch.some(c => isBad(c.name)) ? ' · <span class="bad">bad</span>' : ''}`; }
  if (h.kind === 'deep') return `<b>${name}</b><br>${EX.src.template ? 'Template structure' : 'Segmented structure'}`;
  return name;
}
function hiParcel() { return EX.sel?.kind === 'roi' ? EX.sel.p : -9; }
function setHover(h) {
  EX.hov = h; flatDirty = true;
  const hp = h?.kind === 'roi' ? h.p : (bus.get('roi')?.atlas === EX.atlas ? bus.get('roi').p : -9);
  EX.hemi.forEach(x => { x.front.material.uniforms.uHov.value = hp; x.back.material.uniforms.uHov.value = hp; });
  sensU('uHov', h?.kind === 'sensor' ? h.i : null);
  scene.dirty = true;
}
function select(h, fly = false) {
  EX.sel = h && h.kind !== 'cortex' ? { ...h } : null; flatDirty = true;
  const sp = hiParcel();
  EX.hemi.forEach(x => { for (const m of [x.front, x.back]) { m.material.uniforms.uSel.value = sp; m.material.uniforms.uFocus.value = sp >= 0 ? 1 : 0; } });
  EX.deep.forEach((d, i) => { d.material.uniforms.uSel.value = EX.sel?.kind === 'deep' && EX.sel.i === i ? 0 : -9; });
  sensU('uSel', EX.sel?.kind === 'sensor' ? EX.sel.i : null);
  if (S.conn?.req.atlas === EX.atlas) { buildNetwork(); applyLayers(); }
  if (EX.sel?.kind === 'roi' && !EX.src.template) bus.set('roi', { atlas: EX.atlas, p: EX.sel.p }, 'explorer');
  if (EX.sel?.kind === 'sensor') bus.set('channel', EX.sites[EX.sel.i].ch[0].name, 'explorer');
  if (fly && EX.sel) flyTo(entityPos(EX.sel));
  EX.raw = null;
  if (EX.sel) document.dispatchEvent(new CustomEvent('fx-pane', { detail: 'inspect' }));
  fEx.tip?.classList.remove('show');
  renderInfo();
  scene.dirty = true;
}
function entityPos(s) {
  const off = EX.explode * 45;
  if (s.kind === 'roi') { const c = EX.a.centroids[s.p]; return new THREE.Vector3(c[0] + (EX.a.hemi[s.p] ? off : -off), c[1], c[2]); }
  if (s.kind === 'deep') return EX.deep[s.i].userData.center.clone().add(EX.deep[s.i].position);
  if (s.kind === 'sensor') return new THREE.Vector3(...EX.sites[s.i].r);
  return new THREE.Vector3(...s.point);
}
/** Oblique view framing the brain, and the sensors when they are shown. */
function homeView() {
  const c = EX.center || new THREE.Vector3(0, -15, 10), d = EX.sites.length && EX.layers.sensors ? 520 : 400;
  scene.camera.position.set(c.x - d * 0.62, c.y + d * 0.62, c.z + d * 0.38); scene.controls.target.copy(c); scene.controls.update(); scene.dirty = true;
}
/** Turn to one of the standard views. */
function view(dir) {
  const c = (EX.center || new THREE.Vector3()).clone(), d = scene.camera.position.distanceTo(scene.controls.target);
  const v = { ant: [0, 1, 0], post: [0, -1, 0], left: [-1, 0, 0], right: [1, 0, 0], sup: [0, -0.001, 1] }[dir];
  flight = { t0: performance.now(), ms: reduced ? 1 : 700, p0: scene.camera.position.clone(), c0: scene.controls.target.clone(), c1: c, p1: c.clone().add(new THREE.Vector3(...v).multiplyScalar(d)) };
}
function flyTo(p) {
  const cam = scene.camera, ctr = scene.controls.target, dir = cam.position.clone().sub(ctr).normalize();
  const out = p.clone().sub(EX.center || new THREE.Vector3()); out.x *= 1.4;
  if (out.length() > 8) dir.lerp(out.normalize(), 0.65).normalize();
  const dist = Math.max(260, Math.min(520, cam.position.distanceTo(ctr)));
  const c1 = p.clone().lerp(EX.center || p, 0.45);
  flight = { t0: performance.now(), ms: reduced ? 1 : 900, p0: cam.position.clone(), c0: ctr.clone(), c1, p1: c1.clone().addScaledVector(dir, dist) };
}

// ------------------------------------------------------------ info panel
function buildOverlay() {
  const body = fEx.body;
  const stop = (el) => ['pointerdown', 'pointerup', 'pointermove', 'click', 'dblclick', 'wheel'].forEach(ev => el.addEventListener(ev, e => e.stopPropagation()));
  const chip = (attr, label, on = false, title = '') => `<button type="button" class="chip${on ? ' on' : ''}" ${attr}${title ? ` title="${title}"` : ''}>${label}</button>`;
  const dock = document.createElement('div'); dock.className = 'ex-dock';
  const face = faceSwitch(EX.face, (f) => setFace(f)); face.classList.add('large');
  dock.innerHTML = `<button type="button" class="btn ex-trigger" aria-expanded="false">View and tools</button><div class="ex-panel">
    ${[['ant', 'Ant'], ['post', 'Post'], ['left', 'Left'], ['right', 'Right'], ['sup', 'Sup']].map(([k, l]) => chip(`data-v="${k}"`, l)).join('')}${chip('id="ex-reset"', 'Reset')}${chip('id="ex-spin"', 'Rotate')}<span class="ex-sep"></span>
    ${LAYERS.map(([k, l]) => chip(`data-l="${k}"`, l, EX.layers[k])).join('')}<span class="ex-sep"></span>
    ${chip('id="ex-jump"', 'Go to peak', false, 'Select the region or sensor with the highest value')}${chip('id="ex-play"', 'Play', false, 'Play the source time course')}${chip('id="ex-note"', 'Annotate', false, 'Click a point to pin a note')}
    <input id="ex-find" type="search" list="ex-names" placeholder="Find a region or sensor" aria-label="Find a region or sensor"><datalist id="ex-names"></datalist></div>`;
  const foot = document.createElement('div'); foot.className = 'ex-foot';
  foot.innerHTML = `<div class="ex-left"><div class="ex-legend" id="ex-legend"></div><div class="ex-stats" id="ex-stats"></div></div>
    <div class="ex-center"><div class="ex-modes ex-bandbar" id="ex-bands">${BANDS.map(([n, lo, hi], b) => chip(`data-b="${b}"`, n[0].toUpperCase() + n.slice(1), b === EX.psdBand, `${lo}–${hi} Hz`)).join('')}${chip('data-b="peak"', 'Alpha peak', false, 'Alpha peak frequency, 7–14 Hz')}</div>
    <div class="ex-modes" id="ex-color" role="group" aria-label="Color regions by">${MODES.map(([k, l]) => chip(`data-c="${k}"`, l, EX.colorBy === k)).join('')}</div></div>`;
  dock.prepend(face); ['pointerdown', 'pointerup', 'wheel'].forEach(ev => face.addEventListener(ev, e => e.stopPropagation()));
  [dock, foot].forEach(el => { body.appendChild(el); [...el.querySelectorAll('.ex-trigger, .ex-panel, .ex-modes, .ex-legend, .ex-stats')].forEach(stop); });
  OV = { bar: dock, foot, face, info: $('ex-info'), legend: foot.querySelector('#ex-legend'), stats: foot.querySelector('#ex-stats'), bands: foot.querySelector('#ex-bands') };
  const trig = dock.querySelector('.ex-trigger');
  trig.onclick = () => trig.setAttribute('aria-expanded', dock.classList.toggle('open'));
  dock.querySelectorAll('[data-v]').forEach(b => b.onclick = () => view(b.dataset.v));
  dock.querySelectorAll('[data-l]').forEach(b => b.onclick = () => { EX.layers[b.dataset.l] = !EX.layers[b.dataset.l]; b.classList.toggle('on', EX.layers[b.dataset.l]); applyLayers(); drawLegend(); });
  OV.bands.querySelectorAll('[data-b]').forEach(b => b.onclick = () => setPsdBand(b.dataset.b === 'peak' ? 'peak' : +b.dataset.b));
  foot.querySelectorAll('[data-c]').forEach(b => b.onclick = () => setColorBy(b.dataset.c));
  $('ex-jump').onclick = () => jumpToPeak();
  $('ex-play').onclick = () => togglePlay();
  $('ex-note').onclick = () => { fEx.host.querySelector('[data-a=pin]').click(); $('ex-note').classList.toggle('on', fEx.annotate); };
  $('ex-spin').onclick = () => { scene.controls.autoRotate = !scene.controls.autoRotate; $('ex-spin').classList.toggle('on', scene.controls.autoRotate); };
  $('ex-reset').onclick = () => { flight = null; homeView(); };
  $('ex-find').addEventListener('change', () => findEntity($('ex-find').value));
  $('ex-find').addEventListener('keydown', (e) => { if (e.key === 'Enter') findEntity($('ex-find').value); });
  OV.info.addEventListener('click', (e) => {
    const go = e.target.closest('[data-go]'); if (go) { const [k, v] = go.dataset.go.split(':'); select(k === 'roi' ? { kind: 'roi', atlas: EX.atlas, p: +v } : k === 'sensor' ? { kind: 'sensor', i: +v } : { kind: 'deep', i: +v }, true); return; }
    const act = e.target.closest('[data-act]'); if (act) infoAction(act.dataset.act, act);
  });
}
/** The readout: what is drawn, the point under the pointer and the time during playback. */
function cursor(h) { EX.cur = h?.point ? [...h.point] : null; drawStats(); }
function drawStats() {
  if (!OV.stats || !EX.src) return;
  const it = (k, v) => `<span><i>${k}</i> ${v}</span>`, parts = [EX.src.template ? it('Template', 'MNI152') : it('Subject', 'T1')];
  if (EX.sites.length) parts.push(it('Sensors', EX.sensors.length));
  if (EX.links) parts.push(it('Links', EX.linkTop.length));
  if (S.stc && EX.colorBy === 'activity') parts.push(it('Time', `${(S.stc.time(curT()) * 1000).toFixed(0)} ms`));
  if (EX.cur) parts.push(it('mm', EX.cur.map(x => x.toFixed(1)).join(' ')));
  OV.stats.innerHTML = parts.join('');
}
function refreshOverlay() {
  if (!EX.src) return;
  const names = [];
  if (EX.a) EX.a.labels.forEach(l => names.push(l));
  EX.deep.forEach(d => names.push(d.userData.name));
  EX.sites.forEach(s => s.ch.forEach(c => names.push(c.name)));
  $('ex-names').innerHTML = names.map(n => `<option value="${esc(n)}">`).join('');
  OV.foot.querySelectorAll('[data-c]').forEach(b => {
    const k = b.dataset.c, ok = k === 'atlas' || (k === 'spectra' && !!S.trans && !!S.info) || ((k === 'activity' || k === 'peak') && !!S.stc) || ((k === 'hubs' || k === 'modules') && S.conn?.req.atlas === EX.atlas);
    b.disabled = !ok; b.title = ok ? '' : (k === 'activity' || k === 'peak') ? 'Compute a source estimate (step 6)' : 'Compute connectivity with this atlas (step 7)';
  });
  // until there is something to choose, the mode bar would be one lit button and five dead ones
  $('ex-color').hidden = ![...OV.foot.querySelectorAll('[data-c]')].slice(1).some(b => !b.disabled);
  $('ex-files').hidden = !!S.info && !!S.surf?.lh && !!S.anatReady;
  const f = S.fileName || S.inputsLoaded?.rec; if (S.info && f) $('exf-meg').textContent = f;
  if (S.inputsLoaded?.t1) $('exf-mri').textContent = S.inputsLoaded.t1;
  $('ex-atlas').closest('.form').previousElementSibling.hidden = $('ex-atlas').closest('.form').hidden = !!EX.src.template;
  $('ex-play').disabled = !S.stc; $('ex-jump').disabled = !S.stc && !S.conn && !S.psd && !regionSpec();
  OV.bar.querySelector('[data-l=sensors]').disabled = !EX.sens; OV.bar.querySelector('[data-l=net]').disabled = !EX.links && !EX.nodes;
  OV.bar.querySelector('[data-l=head]').disabled = !EX.head; OV.bar.querySelector('[data-l=deep]').disabled = !EX.deep.length;
  drawStats();
}
function findEntity(q) {
  q = String(q || '').trim().toLowerCase(); if (!q) return;
  let p = EX.a?.labels.findIndex(l => l.toLowerCase() === q) ?? -1;
  if (p < 0) p = EX.a?.labels.findIndex(l => l.toLowerCase().includes(q)) ?? -1;
  if (p >= 0) return select({ kind: 'roi', atlas: EX.atlas, p }, true);
  const s = EX.sites.findIndex(x => x.ch.some(c => c.name.toLowerCase() === q || c.name.toLowerCase().replace(/\s/g, '') === q.replace(/\s/g, '')));
  if (s >= 0) return select({ kind: 'sensor', i: s }, true);
  const d = EX.deep.findIndex(x => x.userData.name.toLowerCase().includes(q));
  if (d >= 0) return select({ kind: 'deep', i: d }, true);
  toast(`Nothing called “${q}” in this view`);
}
function setColorBy(k) {
  EX.colorBy = k;
  OV.foot.querySelectorAll('[data-c]').forEach(b => b.classList.toggle('on', b.dataset.c === k));
  if ($('ex-colorby')) $('ex-colorby').value = k;
  OV.foot.classList.toggle('spectra', k === 'spectra');
  const prep = k === 'spectra' ? Promise.all([ensureRegionSpec(), ensureSensorPsd()]) : ensureParcels();
  prep.catch(e => toast(String(e.message || e), true)).then(() => { recolor(); renderInfo(); });
}
async function ensureParcels() {
  if (!S.stc || !EX.a) return;
  S.srcParcels ||= {};
  if (S.srcParcels[EX.atlas]) return;
  const tc = await eng.call('stc_parcels', [EX.atlas]);
  const n = EX.np, nt = S.stc.nt, peak = new Float32Array(n), lat = new Float32Array(n);
  let vmax = 0;
  for (let l = 0; l < n; l++) { let m = 0, k = 0; for (let t = 0; t < nt; t++) { const v = Math.abs(tc[l * nt + t]); if (v > m) { m = v; k = t; } } peak[l] = m; lat[l] = S.stc.time(k); vmax = Math.max(vmax, m); }
  S.srcParcels[EX.atlas] = { tc, n, nt, peak, lat, vmax };
}
function togglePlay(on = !EX.playing) {
  if (on && !S.stc) return;
  EX.playing = on; $('ex-play').classList.toggle('on', on); $('ex-play').textContent = on ? 'Pause' : 'Play';
  if (on && EX.colorBy !== 'activity') setColorBy('activity');
}
function drawLegend() {
  const pv = EX.pv, el = OV.legend; if (!el) return;
  let html = '';
  if (!pv?.vals) html = '';
  else if (pv.lo != null) {
    const stops = [...Array(9).keys()].map(i => i / 8), cm = pv.kind === 'peakfreq' ? (u) => cmaps.viridis(u) : (u) => cmaps.magma(0.25 + 0.75 * u), f = (v) => pv.pct ? `${(100 * v).toFixed(0)}%` : v.toFixed(1);
    html = `<b>Regions: ${esc(pv.unit)}</b><div class="ex-ramp" style="background:linear-gradient(90deg,${stops.map(u => `rgb(${cm(u).map(x => x | 0)})`).join(',')})"></div><div class="ex-ticks"><span>${f(pv.lo)}</span><span>${f(pv.hi)}</span></div>`;
  }
  else if (pv.kind === 'modules') { const m = Math.max(...pv.vals) + 1; html = `<b>Network modules</b><div class="ex-mods">${[...Array(Math.min(m, MODULES.length)).keys()].map(i => `<span style="background:rgb(${MODULES[i]})">${i + 1}</span>`).join('')}</div>`; }
  else {
    const stops = [...Array(9).keys()].map(i => i / 8), cm = pv.signed ? (u) => cmaps.ufdiv(u) : (u) => cmaps.ufheat(0.3 + 0.68 * u);
    html = `<b>${pv.kind === 'hubs' ? 'Node strength' : pv.kind === 'peak' ? `Peak ${esc(pv.unit)}` : esc(pv.unit)}</b><div class="ex-ramp" style="background:linear-gradient(90deg,${stops.map(u => `rgb(${cm(u).map(x => x | 0)})`).join(',')})"></div><div class="ex-ticks"><span>${pv.signed ? P.fmt(-pv.max) : 0}</span><span>${P.fmt(pv.max)}</span></div>`;
  }
  if (EX.sens && EX.layers.sensors && !isFlat()) {
    const sm = sensorMode(), sb = sm === 'peak' ? 'Sensors: alpha peak frequency (7 → 14 Hz, viridis)' : sm === 'band' ? `Sensors: relative ${BANDS[EX.colorBy === 'spectra' ? EX.psdBand : EX.band][0]} power (low → high)` : sm === 'flags' ? 'Sensors: <i style="color:#f2696d">bad</i> · <i style="color:#f5a524">model-flagged</i> · ok' : `Sensors: ${[['mag', 'MEG', '#8594a8'], ['eeg', 'EEG', '#5cb894']].filter(([k]) => EX.sites.some(s => s.ch.some(c => c.kind === k || (k === 'mag' && c.kind === 'grad')))).map(([, l, c]) => `<i style="color:${c}">${l}</i>`).join(' · ')} · <i style="color:#f2696d">bad</i>`;
    html += `<div class="ex-sub">${sb}</div>`;
  }
  el.innerHTML = html;
  drawStats();
}

/** The side panel: everything the app knows about the selected item. */
function renderInfo() {
  const el = OV.info; if (!el) return;
  const s = EX.sel;
  if (!s) { el.innerHTML = ''; return; }
  if (s.kind === 'roi') el.innerHTML = roiInfo(s.p);
  else if (s.kind === 'deep') el.innerHTML = deepInfo(s.i);
  else if (s.kind === 'sensor') { el.innerHTML = sensorInfo(s.i); fetchRaw(s.i); }
  drawSparks();
}
/** Band-power bars; click one to color the brain by that band. */
function bandBars(rel) {
  const cur = EX.colorBy === 'spectra' ? EX.psdBand : -1, m = Math.max(...rel) || 1;
  return `<div class="ex-bands">${BANDS.map(([n, lo, hi], b) => `<div data-act="band" data-b="${b}" class="${b === cur ? 'on' : ''}" title="Color the brain by relative ${n} power (${lo}–${hi} Hz)"><i style="height:${(100 * rel[b] / m).toFixed(0)}%"></i><span>${n}</span><em>${(100 * rel[b]).toFixed(0)}%</em></div>`).join('')}</div>`;
}
const row = (k, v) => `<div class="ex-kv"><span>${k}</span><b>${v}</b></div>`;
const mm = (p) => p.map(x => x.toFixed(1)).join(', ');
function head(title, sub, color, kind) {
  return `<div class="ex-head"><span class="ex-dot" style="background:${color}"></span><div><div class="ex-kind">${kind}</div><h3>${esc(title)}</h3><p>${sub}</p></div><button class="btn tiny ex-x" type="button" data-act="close">Clear</button></div>`;
}
function nearestSites(p, k = 4) {
  return EX.sites.map((s, i) => [i, Math.hypot(s.r[0] - p[0], s.r[1] - p[1], s.r[2] - p[2])]).sort((a, b) => a[1] - b[1]).slice(0, k);
}
function roiInfo(p) {
  const a = EX.a, c = a.centroids[p], col = `rgb(${a.colors[p]})`;
  let h = head(a.labels[p], `${esc(a.name)} · ${a.hemi[p] ? 'right' : 'left'} hemisphere · ${esc(a.kind || 'cortical')}`, col, 'Region');
  h += `<section><h4>Anatomy</h4>${row('centroid (MRI, mm)', mm(c))}${a.counts?.[p] != null ? row('sources in region', a.counts[p]) : ''}${a.volume?.[p] ? row('volume sources', 'yes') : ''}</section>`;
  if (S.stc) {
    const P0 = S.srcParcels?.[EX.atlas];
    if (P0) {
      const rank = [...P0.peak].filter(x => x > P0.peak[p]).length + 1, k = curT();
      h += `<section><h4>Source activity <small>${esc(S.stc.req.method)}</small></h4>${row('peak', `${P.fmt(P0.peak[p])} at ${(P0.lat[p] * 1000).toFixed(0)} ms`)}${row('now', `<span id="ex-now">${P.fmt(P0.tc[p * P0.nt + k])} at ${(S.stc.time(k) * 1000).toFixed(0)} ms</span>`)}${row('rank by peak', `${rank} of ${P0.n}`)}
        <canvas class="ex-spark" data-spark="roi" data-p="${p}"></canvas><div class="ex-btns"><button data-act="peak" data-p="${p}">Jump to peak</button></div></section>`;
    } else h += `<section><h4>Source activity</h4><div class="ex-btns"><button data-act="parcels">Load region time courses</button></div></section>`;
  } else h += `<section class="ex-empty">Compute a source estimate (step 6) to see this region's activity.</section>`;
  const rs = regionSpec();
  if (rs) {
    const rel = rs.band_power[p].map(x => x / (rs.total[p] || 1)), dom = rel.indexOf(Math.max(...rel));
    const b = EX.psdBand === 'peak' ? 2 : EX.psdBand, all = rs.band_power.map((x, l) => x[b] / (rs.total[l] || 1)), rank = all.filter(x => x > all[p]).length + 1;
    h += `<section><h4>Spectrum <small>${esc(rs.method || rs.req?.inverse || '')} source PSD · ${rs.n_segments} × ${(rs.seg_times / rs.sfreq).toFixed(1)} s</small></h4>
      ${row('alpha peak', rs.peak_alpha[p] != null ? `${(+rs.peak_alpha[p]).toFixed(1)} Hz` : 'none above the 1/f trend')}${row('dominant band', BANDS[dom][0])}${row(`rank by ${BANDS[b][0]}`, `${rank} of ${rs.n}`)}
      <canvas class="ex-spark tall" data-spark="rpsd" data-p="${p}"></canvas>${bandBars(rel)}
      <div class="ex-btns"><button data-act="jump">Jump to the strongest ${BANDS[b][0]} region</button></div></section>`;
  } else if (S.trans) h += `<section><h4>Spectrum</h4><div class="ex-btns"><button data-act="rspec">Compute region spectra</button></div></section>`;
  const cn = S.conn;
  if (cn && cn.req.atlas === EX.atlas) {
    const n = cn.n, M = connMatrix(), g = cn.graph;
    const nb = [...Array(n).keys()].filter(j => j !== p).map(j => [j, Math.max(M[p * n + j], cn.directed ? M[j * n + p] : 0)]).sort((x, y) => y[1] - x[1]);
    const deg = nb.filter(x => x[1] >= (g.threshold ?? Infinity)).length, top = nb.slice(0, 6), vmax = top[0]?.[1] || 1;
    const rank = [...g.strength].filter(x => x > g.strength[p]).length + 1;
    h += `<section><h4>Connectivity <small>${esc(cn.req.method || '')}${cn.req.fmin != null ? ` · ${cn.req.fmin}–${cn.req.fmax} Hz` : ''}</small></h4>${row('strength', `${P.fmt(g.strength[p])} (hub rank ${rank} of ${n})`)}${row('degree', `${deg} of ${n - 1} at density ${P.fmt(g.density)}`)}${row('betweenness', P.fmt(g.betweenness[p]))}${row('clustering', P.fmt(g.clustering[p]))}${row('module', `<span class="ex-mod" style="background:rgb(${MODULES[g.communities[p] % MODULES.length]})">${g.communities[p] + 1}</span>`)}
      <h5>Strongest links</h5><ul class="ex-links">${top.map(([j, v]) => `<li data-go="roi:${j}"><span class="sw" style="background:rgb(${a.colors[j]})"></span><span class="nm">${esc(a.labels[j])}</span><i style="width:${(54 * v / vmax).toFixed(0)}px"></i><em>${P.fmt(v)}</em></li>`).join('')}</ul></section>`;
  } else if (cn) h += `<section class="ex-empty">The network was computed with ${esc(S.atlases[cn.req.atlas]?.name || 'another atlas')}. Switch the explorer to it to see links.</section>`;
  else h += `<section class="ex-empty">Compute connectivity (step 7) to see this region's links.</section>`;
  if (EX.sites.length) h += `<section><h4>Nearest sensors</h4><ul class="ex-links">${nearestSites(c).map(([i, d]) => `<li data-go="sensor:${i}"><span class="sw" style="background:${EX.sites[i].ch.some(x => isBad(x.name)) ? '#f2696d' : '#8594a8'}"></span><span class="nm">${esc(EX.sites[i].ch.map(x => x.name).join(' · '))}</span><em>${d.toFixed(0)} mm</em></li>`).join('')}</ul></section>`;
  return h;
}
function deepInfo(i) {
  const d = EX.deep[i].userData;
  let h = head(d.name, `brainchop segmentation · label ${d.label}`, `rgb(${d.color})`, 'Deep structure');
  h += `<section><h4>Anatomy</h4>${row('center (MRI, mm)', mm([d.center.x, d.center.y, d.center.z]))}${row('volume', `${(d.volume / 1000).toFixed(2)} cm³`)}</section>`;
  // atlas parcels whose centroid falls nearest to this structure
  const a = EX.a, near = a.centroids.map((c, p) => [p, Math.hypot(c[0] - d.center.x, c[1] - d.center.y, c[2] - d.center.z)]).sort((x, y) => x[1] - y[1]).slice(0, 4);
  h += `<section><h4>Nearest ${esc(a.name)} regions</h4><ul class="ex-links">${near.map(([p, dd]) => `<li data-go="roi:${p}"><span class="sw" style="background:rgb(${a.colors[p]})"></span><span class="nm">${esc(a.labels[p])}</span><em>${dd.toFixed(0)} mm</em></li>`).join('')}</ul></section>`;
  const dp = EX.deepPsd[i];
  if (dp) {
    const rel = dpRel(dp);
    h += `<section><h4>Spectrum <small>volume source ${dp.src} · ${dp.dist.toFixed(0)} mm from the center</small></h4><canvas class="ex-spark tall" data-spark="dpsd" data-i="${i}"></canvas>${bandBars(rel)}</section>`;
  } else if (S.volSrc && S.trans) h += `<section><h4>Spectrum</h4><div class="ex-btns"><button data-act="dpsd" data-i="${i}">Compute the PSD inside this structure</button></div></section>`;
  else h += `<section class="ex-empty">Build the anatomy with deep sources (step 4) to get a spectrum inside this structure.</section>`;
  if (EX.sites.length) h += `<section><h4>Nearest sensors</h4><ul class="ex-links">${nearestSites([d.center.x, d.center.y, d.center.z], 3).map(([j, dd]) => `<li data-go="sensor:${j}"><span class="sw" style="background:var(--muted)"></span><span class="nm">${esc(EX.sites[j].ch.map(x => x.name).join(' · '))}</span><em>${dd.toFixed(0)} mm</em></li>`).join('')}</ul></section>`;
  return h;
}
function dpRel(dp) {
  const tot = dp.freqs.reduce((a, f, k) => a + (f >= 1 && f < 45 ? dp.psd[k] : 0), 0) || 1;
  return BANDS.map(([, lo, hi]) => dp.freqs.reduce((a, f, k) => a + (f >= lo && f < hi ? dp.psd[k] : 0), 0) / tot);
}
function sensorInfo(i) {
  const s = EX.sites[i], names = s.ch.map(c => c.name), bad = s.ch.filter(c => isBad(c.name));
  const kinds = [...new Set(s.ch.map(c => c.kind))].join(' + ');
  let h = head(names.join(' · '), `${kinds} · ${s.ch.length > 1 ? `${s.ch.length} channels at this location` : 'single channel'}`, bad.length ? '#f2696d' : `rgb(${(TYPE_RGB[s.ch[0].kind] || [0.8, 0.8, 0.8]).map(x => x * 255 | 0)})`, 'Sensor');
  // nearest cortex point and its region
  let best = null;
  EX.hemi.forEach((hm, k) => {
    const pos = EX.src[k ? 'rh' : 'lh'].pos;
    for (let v = 0; v < pos.length / 3; v += 3) { const d = (pos[v * 3] - s.r[0]) ** 2 + (pos[v * 3 + 1] - s.r[1]) ** 2 + (pos[v * 3 + 2] - s.r[2]) ** 2; if (!best || d < best.d) best = { d, k, v }; }
  });
  const p = best ? EX.hemi[best.k].vp[best.v] : -1;
  h += `<section><h4>Position</h4>${row('location (MRI, mm)', mm(s.r))}${best ? row('distance to cortex', `${Math.sqrt(best.d).toFixed(0)} mm`) : ''}${p < EX.np ? `<ul class="ex-links"><li data-go="roi:${p}"><span class="sw" style="background:rgb(${EX.a.colors[p]})"></span><span class="nm">${esc(EX.a.labels[p])}</span><em>closest region</em></li></ul>` : ''}</section>`;
  // quality flags
  const fl = s.ch.map(c => [c, fmFlags(c.name)]).filter(x => x[1]);
  h += `<section><h4>Quality</h4>${s.ch.map(c => row(esc(c.name), isBad(c.name) ? '<span class="ex-tag bad">marked bad</span>' : '<span class="ex-tag ok">good</span>')).join('')}
    ${fl.length ? fl.map(([c, f]) => row(`${esc(c.name)} · BrainOmni`, `${f.flag ? '<span class="ex-tag warn">flagged</span> ' : ''}z ${(f.z ?? 0).toFixed(1)} · r ${(f.score ?? NaN).toFixed(2)}`)).join('') : `<p class="ex-note">${S.fm?.rec ? 'Not scored by the foundation model.' : 'Run BrainOmni reconstruction (step 13) for model-based bad-channel flags.'}</p>`}
    <div class="ex-btns">${s.ch.map(c => `<button data-act="bad" data-ch="${esc(c.name)}">${isBad(c.name) ? 'Unmark' : 'Mark'} ${esc(c.name)} bad</button>`).join('')}</div></section>`;
  // signal
  h += `<section><h4>Signal <small id="ex-raw-note">Loading</small></h4><canvas class="ex-spark tall" data-spark="raw"></canvas></section>`;
  // spectrum
  const ps = s.ch.map(c => [c, psdFor(c.name)]).filter(x => x[1]);
  if (ps.length) {
    const r = ps[0][1];
    h += `<section><h4>Spectrum <small>${esc(ps.map(x => x[0].name).join(', '))}</small></h4><canvas class="ex-spark tall" data-spark="psd" data-i="${i}"></canvas>
      ${row('alpha peak', r.peak != null ? `${r.peak.toFixed(1)} Hz` : 'none above the 1/f trend')}${bandBars(r.rel)}</section>`;
  } else h += `<section><h4>Spectrum</h4><div class="ex-btns"><button data-act="psd" data-kind="${s.ch[0].kind}">Compute ${esc(s.ch[0].kind)} PSD</button></div></section>`;
  return h;
}
async function infoAction(act, b) {
  try {
    if (act === 'close') return select(null);
    if (act === 'peak') { const P0 = S.srcParcels[EX.atlas]; bus.set('time', P0.lat[+b.dataset.p], 'explorer'); if (EX.colorBy !== 'activity') setColorBy('activity'); return; }
    if (act === 'parcels') { await ensureParcels(); return renderInfo(); }
    if (act === 'band') return setPsdBand(+b.dataset.b);
    if (act === 'jump') return jumpToPeak();
    if (act === 'rspec') { b.disabled = true; b.textContent = 'Computing'; await ensureRegionSpec(); if (EX.colorBy === 'spectra') recolor(); return renderInfo(); }
    if (act === 'dpsd') {
      const i = +b.dataset.i, c = EX.deep[i].userData.center, rr = S.volSrc.rr, n0 = S.volSrc.n_surf;
      let best = -1, bd = Infinity;
      for (let s = 0; s < rr.length / 3; s++) { const d = (rr[s * 3] - c.x) ** 2 + (rr[s * 3 + 1] - c.y) ** 2 + (rr[s * 3 + 2] - c.z) ** 2; if (d < bd) { bd = d; best = s; } }
      if (best < 0) return;
      b.disabled = true; b.textContent = 'Computing';
      const r = JSON.parse(await job('deep-source PSD', () => eng.call('source_psd', [n0 + best, JSON.stringify(specRequest(EX.atlas, { mixed: true }))])));
      EX.deepPsd[i] = { ...r, src: n0 + best, dist: Math.sqrt(bd) };
      return renderInfo();
    }
    if (act === 'psd') {
      const kind = b.dataset.kind; b.disabled = true; b.textContent = 'Computing';
      const fmax = Math.min(S.info.sfreq / 2 - 1, 120);
      const r = await job('PSD ' + kind, () => eng.json('psd', [0.5, fmax, kind]));
      const nf = r.nf, ys = [], names = [];
      for (let c = 0; c < r.n_ch; c++) { ys.push(r.psd_db.slice(c * nf, (c + 1) * nf)); names.push(r.names?.[c] ?? `${kind}${c}`); }
      EX.psd[kind] = { freqs: r.freqs, ys, names };
      paintSensors(); return renderInfo();
    }
    if (act === 'bad') {
      const ch = b.dataset.ch, cur = new Set(S.info.bads || []);
      cur.has(ch) ? cur.delete(ch) : cur.add(ch);
      const bads = [...cur];
      await eng.call('set_bads', [JSON.stringify(bads)]);
      S.info.bads = bads; S.info.channels?.forEach(c => { if (c.name === ch) c.bad = cur.has(ch); });
      record('set_bads', { bads });
      toast(`${ch} ${cur.has(ch) ? 'marked bad' : 'unmarked'} (${bads.length} bad in total). Re-run later steps to use it.`, 'ok');
      EX.sensors.forEach(s => { if (s.name === ch) s.bad = cur.has(ch); });
      paintSensors(); return renderInfo();
    }
  } catch (e) { toast(String(e.message || e), true); }
}
async function fetchRaw(i) {
  const s = EX.sites[i]; if (!S.info) return;
  const ch = s.ch[0], idx = S.info.channels.findIndex(c => c.name === ch.name); if (idx < 0) return;
  const t0 = Math.max(0, bus.get('rawTime') ?? 0), dur = Math.min(10, S.info.duration - t0), nout = 400;
  try {
    const mmv = await eng.call('raw_window', [new Uint32Array([idx]), t0, dur, nout]);
    if (EX.sel?.kind !== 'sensor' || EX.sel.i !== i) return;
    EX.raw = { mm: mmv, t0, dur, nout, name: ch.name, kind: ch.kind };
    const n = $('ex-raw-note'); if (n) n.textContent = `${ch.name} · ${t0.toFixed(1)}–${(t0 + dur).toFixed(1)} s`;
    drawSparks();
  } catch (e) { const n = $('ex-raw-note'); if (n) n.textContent = 'unavailable'; }
}
/** Shade the current spectral band on a spectrum plot. */
function bandShade(g, xs, w, hh) {
  if (EX.colorBy !== 'spectra' || !xs.length) return;
  const [lo, hi] = EX.psdBand === 'peak' ? [7, 14] : BANDS[EX.psdBand].slice(1), X = (f) => 4 + (w - 8) * (f - xs[0]) / (xs[xs.length - 1] - xs[0] || 1);
  g.fillStyle = 'rgba(250, 70, 22, 0.14)'; g.fillRect(X(Math.max(lo, xs[0])), 0, X(Math.min(hi, xs[xs.length - 1])) - X(Math.max(lo, xs[0])), hh);
}
/** Small canvas plots in the info panel. */
function drawSparks() {
  const pal = palette();
  OV.info.querySelectorAll('canvas.ex-spark').forEach(cv => {
    const w = cv.clientWidth || 280, hh = cv.clientHeight || 64, k = devicePixelRatio || 1;
    cv.width = w * k; cv.height = hh * k; const g = cv.getContext('2d'); g.scale(k, k); g.clearRect(0, 0, w, hh);
    const kind = cv.dataset.spark;
    const line = (ys, xs, color, fill) => {
      let lo = Infinity, hi = -Infinity; ys.forEach(v => { if (v < lo) lo = v; if (v > hi) hi = v; });
      const X = (i) => 4 + (w - 8) * (xs ? (xs[i] - xs[0]) / (xs[xs.length - 1] - xs[0] || 1) : i / (ys.length - 1 || 1)), Y = (v) => hh - 6 - (hh - 14) * (v - lo) / (hi - lo || 1);
      g.beginPath(); ys.forEach((v, i) => i ? g.lineTo(X(i), Y(v)) : g.moveTo(X(i), Y(v)));
      if (fill) { const gr = g.createLinearGradient(0, 0, 0, hh); gr.addColorStop(0, fill); gr.addColorStop(1, 'rgba(0,0,0,0)'); g.save(); g.lineTo(X(ys.length - 1), hh); g.lineTo(X(0), hh); g.closePath(); g.fillStyle = gr; g.fill(); g.restore(); g.beginPath(); ys.forEach((v, i) => i ? g.lineTo(X(i), Y(v)) : g.moveTo(X(i), Y(v))); }
      g.strokeStyle = color; g.lineWidth = 1.5; g.stroke();
      return { X, Y };
    };
    g.font = `10px ${pal.font}`; g.fillStyle = pal.dim;
    if (kind === 'roi' && S.srcParcels?.[EX.atlas]) {
      const P0 = S.srcParcels[EX.atlas], p = +cv.dataset.p, ys = Array.from(P0.tc.subarray(p * P0.nt, (p + 1) * P0.nt)), c = EX.a.colors[p];
      const { X } = line(ys, null, `rgb(${c})`, `rgba(${c},0.35)`);
      const k0 = curT(); g.strokeStyle = pal.dim; g.setLineDash([3, 3]); g.beginPath(); g.moveTo(X(k0), 2); g.lineTo(X(k0), hh); g.stroke(); g.setLineDash([]);
      g.fillText(`${(S.stc.tmin * 1000).toFixed(0)} ms`, 4, 10); g.textAlign = 'right'; g.fillText(`${(S.stc.time(P0.nt - 1) * 1000).toFixed(0)} ms`, w - 4, 10);
    } else if (kind === 'raw' && EX.raw) {
      const r = EX.raw, n = r.nout;
      let lo = Infinity, hi = -Infinity; for (const v of r.mm) { if (v < lo) lo = v; if (v > hi) hi = v; }
      const mid = (lo + hi) / 2, sc = (hh - 12) / (hi - lo || 1);
      g.strokeStyle = r.kind === 'eeg' ? pal.series[2] : pal.acc2; g.lineWidth = 1;
      g.beginPath(); for (let o = 0; o < n; o++) { const x = 4 + (w - 8) * o / (n - 1); g.moveTo(x, hh / 2 - (r.mm[o * 2 + 1] - mid) * sc); g.lineTo(x, hh / 2 - (r.mm[o * 2] - mid) * sc + 0.5); } g.stroke();
      g.fillText(`${r.dur.toFixed(0)} s`, 4, 10);
    } else if (kind === 'rpsd' || kind === 'dpsd') {
      const r = kind === 'rpsd' ? regionSpec() : EX.deepPsd[+cv.dataset.i]; if (!r) return;
      const row = kind === 'rpsd' ? r.rows[+cv.dataset.p] : r.psd, keep = [...r.freqs.keys()].filter(k => r.freqs[k] >= 1 && r.freqs[k] <= 45);
      const xs = keep.map(k => r.freqs[k]), ys = keep.map(k => 10 * Math.log10(Math.max(row[k], 1e-30)));
      const c = kind === 'rpsd' ? EX.a.colors[+cv.dataset.p] : EX.deep[+cv.dataset.i].userData.color;
      bandShade(g, xs, w, hh);
      const { X } = line(ys, xs, `rgb(${c})`, `rgba(${c},0.3)`);
      const pk = kind === 'rpsd' ? r.peak_alpha[+cv.dataset.p] : null;
      if (pk != null) { const kk = xs.findIndex(f => f >= pk); g.strokeStyle = pal.acc; g.setLineDash([3, 3]); g.beginPath(); g.moveTo(X(kk), 2); g.lineTo(X(kk), hh); g.stroke(); g.setLineDash([]); g.fillStyle = pal.acc; g.fillText(`${(+pk).toFixed(1)} Hz`, X(kk) + 3, 10); g.fillStyle = pal.dim; }
      g.fillText('1', 4, hh - 1); g.textAlign = 'right'; g.fillText('45 Hz', w - 4, hh - 1);
    } else if (kind === 'psd') {
      const s = EX.sites[+cv.dataset.i], colors = [pal.acc2, pal.series[4], pal.series[3]];
      s.ch.forEach((c, j) => { const p = psdFor(c.name); if (!p) return; const keep = [...p.freqs.keys()].filter(k => p.freqs[k] <= 60); const ys = keep.map(k => p.db[k]), xs = keep.map(k => p.freqs[k]); if (!j) bandShade(g, xs, w, hh); const { X } = line(ys, xs, colors[j % 3], j ? null : 'rgba(56,189,248,0.2)');
        if (!j) { BANDS.forEach(([n, lo]) => { const kk = xs.findIndex(f => f >= lo); if (kk > 0) { g.strokeStyle = pal.grid; g.beginPath(); g.moveTo(X(kk), 0); g.lineTo(X(kk), hh); g.stroke(); } }); } });
      g.fillText('1', 4, hh - 1); g.textAlign = 'right'; g.fillText('60 Hz', w - 4, hh - 1);
    }
  });
}

// ------------------------------------------------------- controls (drawer)
function syncAtlasSelect() {
  const sel = $('ex-atlas'); if (!sel) return;
  const src = $('atlas-sel'); if (src && sel.options.length !== src.options.length) sel.innerHTML = src.innerHTML;
  if (EX.atlas != null) sel.value = String(EX.atlas);
}
document.addEventListener('fx-atlases', syncAtlasSelect);
if ($('ex-motion')) $('ex-motion').checked = EX.motion;
$('ex-atlas')?.addEventListener('change', async () => {
  const sel = $('ex-atlas');
  try { EX.atlas = await ensureAtlas(sel.value); EX.sel = null; if (S.stc) { await ensureParcels(); } await build(true); }
  catch (e) { toast(String(e.message || e), true); }
});
$('ex-colorby')?.addEventListener('change', () => setColorBy($('ex-colorby').value));
$('ex-sensorby')?.addEventListener('change', async () => {
  EX.sensorBy = $('ex-sensorby').value;
  if (EX.sensorBy === 'band' || EX.sensorBy === 'peak') await ensureSensorPsd().catch(e => toast(String(e.message || e), true));
  paintSensors(); drawLegend();
});
$('ex-band')?.addEventListener('change', () => { EX.band = +$('ex-band').value; paintSensors(); drawLegend(); });
$('ex-explode')?.addEventListener('input', () => { EX.explode = +$('ex-explode').value; applyExplode(); });
$('ex-glass')?.addEventListener('input', () => { EX.glass = +$('ex-glass').value; applyLayers(); });
$('ex-bloom')?.addEventListener('change', () => { EX.bloom = $('ex-bloom').checked; scene.dirty = true; });
$('ex-motion')?.addEventListener('change', () => { EX.motion = $('ex-motion').checked; if (EX.links) EX.links.material.uniforms.uFlow.value = EX.motion ? 1 : 0; scene.dirty = true; });
$('ex-shot')?.addEventListener('click', () => {
  scene.draw(); const url = isFlat() ? fEx.toPNG(2) : scene.renderer.domElement.toDataURL('image/png');
  const a = document.createElement('a'); a.href = url; a.download = 'fixelfellow-explorer.png'; a.click();
});

// ------------------------------------------------------------ live links
bus.on('time', () => {
  if (!EX.built) return;
  if (EX.colorBy === 'activity') recolor();
  const P0 = S.srcParcels?.[EX.atlas], now = $('ex-now');
  if (EX.sel?.kind === 'roi' && P0) { drawSparks(); if (now) { const k = curT(); now.textContent = `${P.fmt(P0.tc[EX.sel.p * P0.nt + k])} at ${(S.stc.time(k) * 1000).toFixed(0)} ms`; } }
});
bus.on('roi', (r, src) => { if (src !== 'explorer' && EX.built) setHover(EX.hov); });
/** Called when the explorer view is shown, and after pipeline steps change what it can show. */
export async function refresh() {
  if (!S.surf?.lh || !S.anatReady) {
    if (!EX.src?.template) { EX.built = false; EX.viewed = false; EX.sel = null; EX.colorBy = 'atlas'; }
    await build(!EX.built); refreshOverlay(); return;
  }
  if (EX.src?.template) { EX.viewed = false; EX.sel = null; EX.atlas = null; }
  const sig = [!!S.trans, (S.info?.bads || []).join(','), S.stc?.req?.method, S.stc?.n_src, S.conn?.req?.atlas, S.conn?.req?.method, S.conn?.win, S.fm?.rec ? 1 : 0, S.psd ? S.psd.names.length : 0, S.spec?.req?.atlas, S.spec?.ms?.total].join('|');
  const anatChanged = EX.sigAnat !== S.surf.lh, transChanged = EX.sigTrans !== S.trans, connChanged = EX.sigConn !== (S.conn || null), stcChanged = EX.sigStc !== (S.stc || null);
  if (EX.built && !anatChanged && !transChanged && !connChanged && !stcChanged && sig === EX.sig) { scene.dirty = true; return; }
  let atlasChanged = false;
  if (connChanged && S.conn && EX.atlas !== S.conn.req.atlas) { EX.atlas = S.conn.req.atlas; atlasChanged = true; }
  EX.sig = sig; EX.sigAnat = S.surf.lh; EX.sigTrans = S.trans; EX.sigConn = S.conn || null; EX.sigStc = S.stc || null;
  if (EX.atlas == null) EX.atlas = defaultAtlas();
  // pick the most informative coloring the first time results exist
  if ((connChanged || stcChanged) && EX.colorBy === 'atlas') EX.colorBy = S.conn?.req.atlas === EX.atlas ? 'hubs' : S.stc ? 'peak' : 'atlas';
  if (S.stc) { EX.a = await atlasInfo(EX.atlas); EX.np = EX.a.labels.length; await ensureParcels(); }
  if (!EX.built || anatChanged || transChanged || atlasChanged) await build(true);
  else { buildNetwork(); applyLayers(); recolor(); refreshOverlay(); renderInfo(); }
  OV.foot.querySelectorAll('[data-c]').forEach(b => b.classList.toggle('on', b.dataset.c === EX.colorBy));
  if ($('ex-colorby')) $('ex-colorby').value = EX.colorBy;
}
document.querySelector('nav#steps button[data-view=explore]')?.addEventListener('click', () => setTimeout(refresh, 30));
