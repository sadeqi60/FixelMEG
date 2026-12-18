// Brain explorer: an interactive glass brain. Cortex parcels, deep structures,
// MEG/EEG sensors and the functional network share one scene; click any of them
// to see what the pipeline found for it (source activity, connectivity, PSD,
// raw signal, bad-channel and foundation-model flags).
import * as THREE from 'three';
import { EffectComposer } from '../vendor/post/postprocessing/EffectComposer.js';
import { RenderPass } from '../vendor/post/postprocessing/RenderPass.js';
import { UnrealBloomPass } from '../vendor/post/postprocessing/UnrealBloomPass.js';
import { OutputPass } from '../vendor/post/postprocessing/OutputPass.js';
import { $, S, eng, esc, toast, job, record } from './core.js';
import { bus } from './fig.js';
import { fig3d, atlasInfo, ensureAtlas } from './anat.js';
import { cmaps, palette } from './theme.js';
import * as P from './plots.js';

const BANDS = [['delta', 1, 4], ['theta', 4, 8], ['alpha', 8, 13], ['beta', 13, 30], ['gamma', 30, 45]];
const TYPE_RGB = { mag: [0.25, 0.85, 1.0], grad: [0.62, 0.48, 1.0], eeg: [0.3, 1.0, 0.62] };
// categorical colours for network modules (vivid, distinct on a dark background)
const MODULES = [[255, 99, 72], [64, 156, 255], [46, 213, 115], [255, 196, 0], [190, 90, 255], [0, 210, 211], [255, 107, 181], [160, 220, 60], [255, 150, 40], [120, 130, 255]];
const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;

/** Explorer state. */
const EX = {
  atlas: null, a: null, built: false, building: false,
  layers: { cortex: true, deep: true, sensors: true, net: true, head: false },
  colorBy: 'atlas', sensorBy: 'type', band: 2, explode: 0, glass: 0.16, grid: 6, bloom: true, motion: !reduced,
  sel: null, hov: null, playing: false,
  hemi: [], deep: [], sens: null, nodes: null, links: null, lattice: null, head: null,
  pal: null, palTex: null, sensors: [], sites: [], psd: {}, raw: null, rpsd: {}, psdBand: 2, deepPsd: {},
};
S.explorer = EX;
EX.pick = (px, py) => pickAt(px, py);

// --------------------------------------------------------------- shaders
const GLASS_VS = /* glsl */`
attribute float aParcel; attribute float aBound;
varying vec3 vN; varying vec3 vW; varying vec3 vL; varying float vB;
flat varying float vP;
void main() {
  vP = aParcel; vB = aBound; vL = position;
  vec4 w = modelMatrix * vec4(position, 1.0);
  vW = w.xyz; vN = normalize(mat3(modelMatrix) * normal);
  gl_Position = projectionMatrix * viewMatrix * w;
}`;
const GLASS_FS = /* glsl */`
layout(location = 0) out highp vec4 pc_fragColor;
#define gl_FragColor pc_fragColor
uniform sampler2D uPal; uniform vec3 uBase; uniform vec3 uRim;
uniform float uTime, uSel, uHov, uAlpha, uGrid, uScan, uFocus, uBack;
varying vec3 vN; varying vec3 vW; varying vec3 vL; varying float vB;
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
  vec3 q = vL / uGrid; vec3 gw = abs(fract(q - 0.5) - 0.5) / max(fwidth(q), vec3(1e-4));
  float grid = uGrid > 0.0 ? 1.0 - min(min(gw.y, gw.z), 1.0) : 0.0;
  float scan = uScan > -900.0 ? exp(-pow((vL.y - uScan) / 3.0, 2.0)) : 0.0;
  bool isSel = vP >= 0.0 && abs(vP - uSel) < 0.5;
  bool isHov = vP >= 0.0 && abs(vP - uHov) < 0.5;
  vec3 col = base * dif * (0.3 + 0.8 * emph) + uRim * fres * 0.45 + base * grid * (0.35 + 0.6 * emph) + base * vB * 0.45 + vec3(spec) * 0.3 + uRim * scan * 0.45;
  float a = uAlpha * (0.5 + 1.3 * emph) + fres * 0.3 + grid * 0.14 + vB * 0.16 + scan * 0.14 + spec * 0.2;
  if (isHov) { col += base * 0.55 + 0.08; a += 0.22; }
  if (isSel) { float p = 0.78 + 0.22 * sin(uTime * 3.6); col = min(base, vec3(0.75)) * (0.5 + 0.4 * p) * dif + uRim * fres * 0.5 + vec3(spec) * 0.3 + 0.04; a = 0.94; }
  else if (uFocus > 0.5) { col *= 0.42; a *= 0.55; }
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
uniform float uTime, uFlow;
varying float vT; varying float vWt; varying vec3 vC; varying float vOn;
void main() {
  float pulse = uFlow > 0.5 ? smoothstep(0.82, 1.0, fract(vT * 3.0 - uTime * 0.45)) : 0.0;
  vec3 col = vC * (0.3 + 0.5 * vWt) + vC * pulse * 1.3;
  float a = ((0.16 + 0.42 * vWt) + pulse * 0.45) * vOn;
  gl_FragColor = vec4(col * vOn, clamp(a, 0.0, 1.0));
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
uniform float uTime, uSel, uHov;
varying vec3 vN; varying vec3 vW; varying vec3 vC; flat varying float vI;
void main() {
  vec3 N = normalize(vN); vec3 V = normalize(cameraPosition - vW);
  float fres = pow(1.0 - abs(dot(N, V)), 2.0);
  vec3 col = vC * (0.35 + 0.4 * abs(dot(N, V))) + vC * fres * 0.9;
  float a = 0.5 + fres * 0.4;
  if (abs(vI - uHov) < 0.5) { col = col * 1.5 + 0.15; a = 1.0; }
  if (abs(vI - uSel) < 0.5) { col = col * (1.6 + 0.5 * sin(uTime * 4.0)) + 0.2; a = 1.0; }
  gl_FragColor = vec4(col, a);
  #include <colorspace_fragment>
}`;

function glassMaterial(palTex, back) {
  return new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3, vertexShader: GLASS_VS, fragmentShader: GLASS_FS,
    uniforms: {
      uPal: { value: palTex }, uBase: { value: new THREE.Color(0.55, 0.65, 0.9).convertSRGBToLinear() }, uRim: { value: new THREE.Color(0.45, 0.72, 1.0) },
      uTime: { value: 0 }, uSel: { value: -9 }, uHov: { value: -9 }, uAlpha: { value: EX.glass }, uGrid: { value: EX.grid }, uScan: { value: -999 }, uFocus: { value: 0 }, uBack: { value: back ? 1 : 0 },
    },
    transparent: true, depthWrite: false, side: back ? THREE.BackSide : THREE.FrontSide, extensions: {},
  });
}
const lin = (c) => new THREE.Color(c[0] / 255, c[1] / 255, c[2] / 255).convertSRGBToLinear();

// ---------------------------------------------------------------- figure
let scene = null, composer = null, bloomPass = null, OV = {};
const fEx = fig3d($('f-explorer'), {
  id: 'explorer', section: 'explore', title: 'Brain explorer', subtitle: 'click a region, structure, network node or sensor', height: 760,
  empty: 'Build the anatomy (step 4) to explore the brain. Coregistration adds the sensors, a source estimate adds activity, connectivity adds the network.',
  ready: () => !!S.surf?.lh && !!S.anatReady,
  hover(px, py) {
    const h = pickAt(px, py);
    setHover(h);
    if (!h) return null;
    return { html: tipHtml(h), text: entityName(h), anchor: { space: '3d', p: h.point } };
  },
  click(px, py, hit, fig, e) { select(pickAt(px, py), true); },
  leave() { setHover(null); },
});
scene = fEx.scene;
scene.controls.autoRotateSpeed = 0.6;
fEx.host.classList.add('explorer-fig');
setupComposer();
buildOverlay();

function setupComposer() {
  const r = scene.renderer;
  composer = new EffectComposer(r);
  composer.addPass(new RenderPass(scene.scene, scene.camera));
  bloomPass = new UnrealBloomPass(new THREE.Vector2(512, 512), 0.55, 0.45, 0.62);
  composer.addPass(bloomPass); composer.addPass(new OutputPass());
  const base = scene.draw.bind(scene);
  scene.draw = () => { if (EX.bloom && !scene.quad && scene.el.clientWidth) composer.render(); else base(); };
  const rs = scene.resize.bind(scene);
  scene.resize = () => { rs(); const w = scene.el.clientWidth || 400, h = scene.el.clientHeight || 300; composer.setPixelRatio(r.getPixelRatio()); composer.setSize(w, h); };
  scene.resize();
  scene.scene.background = backdrop();
}
function backdrop() {
  const c = document.createElement('canvas'); c.width = 16; c.height = 512;
  const g = c.getContext('2d'), gr = g.createLinearGradient(0, 0, 0, 512);
  gr.addColorStop(0, '#0b1640'); gr.addColorStop(0.55, '#050a20'); gr.addColorStop(1, '#02040c');
  g.fillStyle = gr; g.fillRect(0, 0, 16, 512);
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; return t;
}

// animation: shader time, scan line, camera flights, activity playback
let flight = null, t0 = performance.now(), lastPlay = 0;
function tick(now) {
  requestAnimationFrame(tick);
  if (!EX.built || !fEx.body.offsetParent) return;
  const t = (now - t0) / 1000;
  let live = false;
  if (EX.motion) {
    setU('uTime', t); live = true;
    const scan = EX.bounds ? EX.bounds.min.y + ((t * 22) % ((EX.bounds.max.y - EX.bounds.min.y) * 2.2)) : -999;
    setU('uScan', scan);
  } else if (EX.sel) { setU('uTime', t); live = true; }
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
  if (live) scene.dirty = true;
}
requestAnimationFrame(tick);
function setU(name, v) {
  for (const h of EX.hemi) for (const m of [h.front, h.back]) m.material.uniforms[name] && (m.material.uniforms[name].value = v);
  for (const d of EX.deep) d.material.uniforms[name] && (d.material.uniforms[name].value = name === 'uScan' ? -999 : v);
  if (name === 'uTime') { if (EX.links) EX.links.material.uniforms.uTime.value = v; sensMeshes().forEach(m => m.material.uniforms.uTime.value = v); }
}

// ------------------------------------------------------------- building
/** Default atlas: the network's, else the source step's, else the MRI step's. */
function defaultAtlas() {
  if (S.conn) return S.conn.req.atlas;
  const src = +($('src-atlas')?.value); if (S.stc && Number.isFinite(src)) return src;
  return S.curAtlas ?? 0;
}
export async function build(force = false) {
  if (!S.surf?.lh || !S.anatReady || EX.building) return;
  if (EX.built && !force) return;
  EX.building = true;
  try {
    if (EX.atlas == null || !S.atlases[EX.atlas]) EX.atlas = defaultAtlas();
    syncAtlasSelect();
    EX.a = await atlasInfo(EX.atlas);
    const grp = new THREE.Group();
    EX.np = EX.a.labels.length;
    EX.pal = new Float32Array(Math.max(1, EX.np) * 4);
    EX.palTex = new THREE.DataTexture(EX.pal, Math.max(1, EX.np), 1, THREE.RGBAFormat, THREE.FloatType);
    EX.palTex.needsUpdate = true;
    EX.hemi = ['lh', 'rh'].map((h, k) => {
      const s = S.surf[h], g = new THREE.BufferGeometry();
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
    // deep structures (brainchop): glass solids, one colour each
    EX.deep = (S.surf.deep || []).map((d, i) => {
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.BufferAttribute(d.pos, 3));
      g.setIndex(new THREE.BufferAttribute(d.idx, 1));
      if (d.nrm) g.setAttribute('normal', new THREE.BufferAttribute(d.nrm, 3)); else g.computeVertexNormals();
      const n = d.pos.length / 3;
      g.setAttribute('aParcel', new THREE.BufferAttribute(new Float32Array(n), 1));
      g.setAttribute('aBound', new THREE.BufferAttribute(new Float32Array(n), 1));
      const c = lin(d.color), tex = new THREE.DataTexture(new Float32Array([c.r * 1.2, c.g * 1.2, c.b * 1.2, 0.55]), 1, 1, THREE.RGBAFormat, THREE.FloatType); tex.needsUpdate = true;
      const m = new THREE.Mesh(g, glassMaterial(tex, false)); m.material.uniforms.uGrid.value = 0; m.material.uniforms.uAlpha.value = 0.3; m.material.depthWrite = true; m.renderOrder = 0;
      g.computeBoundingBox(); const cen = g.boundingBox.getCenter(new THREE.Vector3());
      let vol = 0; const p = d.pos, ix = d.idx;
      for (let t = 0; t < ix.length; t += 3) { const a = ix[t] * 3, b = ix[t + 1] * 3, cc = ix[t + 2] * 3; vol += (p[a] * (p[b + 1] * p[cc + 2] - p[b + 2] * p[cc + 1]) - p[a + 1] * (p[b] * p[cc + 2] - p[b + 2] * p[cc]) + p[a + 2] * (p[b] * p[cc + 1] - p[b + 1] * p[cc])) / 6; }
      m.userData = { deep: i, label: d.label, name: d.name, color: d.color, center: cen, volume: Math.abs(vol) };
      grp.add(m); return m;
    });
    // translucent scalp
    const head = S.surf['head-hd'] || S.surf.head;
    if (head) {
      const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(head.pos, 3)); g.setIndex(new THREE.BufferAttribute(head.idx, 1));
      if (head.nrm) g.setAttribute('normal', new THREE.BufferAttribute(head.nrm, 3)); else g.computeVertexNormals();
      const n = head.pos.length / 3; g.setAttribute('aParcel', new THREE.BufferAttribute(new Float32Array(n).fill(-1), 1)); g.setAttribute('aBound', new THREE.BufferAttribute(new Float32Array(n), 1));
      EX.head = new THREE.Mesh(g, glassMaterial(EX.palTex, false)); EX.head.material.uniforms.uAlpha.value = 0.02; EX.head.material.uniforms.uGrid.value = 9;
      EX.head.material.uniforms.uBase.value = new THREE.Color(0.9, 0.75, 0.65).convertSRGBToLinear(); EX.head.renderOrder = 6;
      grp.add(EX.head);
    } else EX.head = null;
    scene.set('brain', grp);
    EX.root = grp;
    await buildSensors();
    buildNetwork();
    EX.built = true;
    if (EX.sel?.kind === 'roi' && EX.sel.atlas !== EX.atlas) EX.sel = null;
    recolor(); applyLayers(); applyExplode();
    if (!EX.viewed) { homeView(); EX.viewed = true; }
    refreshOverlay();
    renderInfo();
  } catch (e) { console.error(e); toast('Brain explorer: ' + (e.message || e), true); }
  finally { EX.building = false; fEx.redraw(); }
}

/** Sensors: one glass tile per MEG location (gradiometer pairs share one), spheres for EEG, plus a lattice between neighbours. */
async function buildSensors() {
  for (const k of ['sens', 'lattice']) if (EX[k]) { EX.root?.remove(EX[k]); EX[k] = null; }
  EX.sensors = []; EX.sites = [];
  if (!S.trans || !S.info) return;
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
      uniforms: { uTime: { value: 0 }, uSel: { value: -9 }, uHov: { value: -9 } } });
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
  EX.lattice = new THREE.LineSegments(lg, new THREE.LineBasicMaterial({ color: new THREE.Color(0.35, 0.7, 1.0), transparent: true, opacity: 0.22, depthWrite: false, blending: THREE.AdditiveBlending }));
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
      uniforms: { uTime: { value: 0 }, uSel: { value: EX.sel?.kind === 'roi' ? EX.sel.p : -1 }, uFlow: { value: EX.motion ? 1 : 0 } } }));
    EX.links.renderOrder = 7; EX.root.add(EX.links);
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

// -------------------------------------------------------------- colours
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
/** Select and fly to the strongest region (or sensor) for the current spectral colouring. */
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

/** Parcel colour + emphasis for the current colour mode, written to the palette texture. */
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
  const n = EX.np, a = EX.a, pv = parcelValues(); EX.pv = pv;
  for (let l = 0; l < n; l++) {
    let c = a.colors[l] || [180, 180, 180], e = 0.5;
    if (pv.vals && pv.kind === 'modules') { c = MODULES[pv.vals[l] % MODULES.length]; e = 0.62; }
    else if (pv.vals && pv.lo != null) {
      const v = pv.vals[l];
      if (!Number.isFinite(v)) { c = [120, 130, 160]; e = 0.06; }
      else { const u = Math.max(0, Math.min(1, (v - pv.lo) / (pv.hi - pv.lo || 1))); c = pv.kind === 'peakfreq' ? cmaps.viridis(u) : cmaps.magma(0.25 + 0.75 * u); e = 0.15 + 0.85 * u * u; }
    }
    else if (pv.vals) {
      const x = pv.vals[l] / pv.max, ax = Math.min(1, Math.abs(x));
      c = pv.signed ? cmaps.ufdiv(0.5 + 0.5 * Math.sign(x) * (0.25 + 0.75 * ax)) : cmaps.ufheat(0.3 + 0.68 * ax);
      e = 0.08 + 0.92 * ax * ax;
    } else {
      // atlas colours, slightly saturated so they read through the glass
      const m = (c[0] + c[1] + c[2]) / 3; c = c.map(x => Math.max(0, Math.min(255, m + (x - m) * 1.35)));
    }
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
/** Sensor colouring: follows the spectral band when regions are coloured by spectra. */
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
  setU('uAlpha', EX.glass); EX.deep.forEach(d => d.material.uniforms.uAlpha.value = 0.3); if (EX.head) EX.head.material.uniforms.uAlpha.value = 0.02;
  EX.hemi.forEach(h => { h.front.material.uniforms.uGrid.value = EX.grid; h.back.material.uniforms.uGrid.value = EX.grid; });
  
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
  return h.k ? 'right cortex (no parcel)' : 'left cortex (no parcel)';
}
function tipHtml(h) {
  const name = esc(entityName(h));
  if (h.kind === 'roi') {
    const c = EX.a.colors[h.p], pv = EX.pv?.vals;
    const extra = pv && EX.pv.kind !== 'modules' ? `<br>${EX.pv.unit} ${P.fmt(pv[h.p])}` : pv ? `<br>module ${pv[h.p] + 1}` : '';
    return `<span class="sw" style="background:rgb(${c})"></span><b>${name}</b><br>${esc(EX.a.name)} · ${EX.a.hemi[h.p] ? 'right' : 'left'}${extra}`;
  }
  if (h.kind === 'sensor') { const s = EX.sites[h.i]; return `<b>${name}</b><br>${s.ch.map(c => c.kind).join(' / ')}${s.ch.some(c => isBad(c.name)) ? ' · <span class="bad">bad</span>' : ''}`; }
  if (h.kind === 'deep') return `<b>${name}</b><br>brainchop structure`;
  return name;
}
function hiParcel() { return EX.sel?.kind === 'roi' ? EX.sel.p : -9; }
function setHover(h) {
  EX.hov = h;
  const hp = h?.kind === 'roi' ? h.p : (bus.get('roi')?.atlas === EX.atlas ? bus.get('roi').p : -9);
  EX.hemi.forEach(x => { x.front.material.uniforms.uHov.value = hp; x.back.material.uniforms.uHov.value = hp; });
  sensU('uHov', h?.kind === 'sensor' ? h.i : null);
  scene.dirty = true;
}
function select(h, fly = false) {
  EX.sel = h && h.kind !== 'cortex' ? { ...h } : null;
  const sp = hiParcel();
  EX.hemi.forEach(x => { for (const m of [x.front, x.back]) { m.material.uniforms.uSel.value = sp; m.material.uniforms.uFocus.value = sp >= 0 ? 1 : 0; } });
  EX.deep.forEach((d, i) => { d.material.uniforms.uSel.value = EX.sel?.kind === 'deep' && EX.sel.i === i ? 0 : -9; });
  sensU('uSel', EX.sel?.kind === 'sensor' ? EX.sel.i : null);
  if (S.conn?.req.atlas === EX.atlas) { buildNetwork(); applyLayers(); }
  if (EX.sel?.kind === 'roi') bus.set('roi', { atlas: EX.atlas, p: EX.sel.p }, 'explorer');
  if (EX.sel?.kind === 'sensor') bus.set('channel', EX.sites[EX.sel.i].ch[0].name, 'explorer');
  if (fly && EX.sel) flyTo(entityPos(EX.sel));
  EX.raw = null;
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
  const c = EX.center || new THREE.Vector3(0, -15, 10), d = EX.sites.length && EX.layers.sensors ? 560 : 440;
  scene.camera.position.set(c.x - d * 0.66, c.y + d * 0.55, c.z + d * 0.42); scene.controls.target.copy(c); scene.controls.update(); scene.dirty = true;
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
  const bar = document.createElement('div'); bar.className = 'ex-bar';
  bar.innerHTML = `
    <div class="ex-search"><svg viewBox="0 0 24 24"><circle cx="11" cy="11" r="6.5"/><path d="M16 16l4.5 4.5"/></svg><input id="ex-find" list="ex-names" placeholder="find a region or sensor"><datalist id="ex-names"></datalist></div>
    <div class="ex-chips" id="ex-layers">${[['cortex', 'Cortex'], ['deep', 'Deep'], ['sensors', 'Sensors'], ['net', 'Network'], ['head', 'Scalp']].map(([k, l]) => `<button data-l="${k}" class="${EX.layers[k] ? 'on' : ''}">${l}</button>`).join('')}</div>
    <div class="ex-chips seg" id="ex-color">${[['atlas', 'Atlas'], ['activity', 'Activity'], ['peak', 'Peak'], ['spectra', 'Spectra'], ['hubs', 'Hubs'], ['modules', 'Modules']].map(([k, l]) => `<button data-c="${k}" class="${EX.colorBy === k ? 'on' : ''}">${l}</button>`).join('')}</div>
    <div class="ex-chips ex-bandbar" id="ex-bands">${BANDS.map(([n, lo, hi], b) => `<button data-b="${b}" class="${b === EX.psdBand ? 'on' : ''}" title="${n} ${lo}–${hi} Hz">${'δθαβγ'[b]} ${n}</button>`).join('')}<button data-b="peak" title="Individual alpha peak frequency (7–14 Hz)">α peak Hz</button></div>
    <div class="ex-chips"><button id="ex-jump" title="Select the region (or sensor) with the highest value in the current colouring">⤒ Jump to peak</button><button id="ex-play" title="Play the source time course on the glass brain">▶ Play</button><button id="ex-spin" title="Rotate slowly">⟳ Orbit</button><button id="ex-reset" title="Reset the view">⌂</button></div>`;
  const info = document.createElement('aside'); info.className = 'ex-info'; info.id = 'ex-info';
  const legend = document.createElement('div'); legend.className = 'ex-legend'; legend.id = 'ex-legend';
  const stamp = document.createElement('div'); stamp.className = 'ex-stamp'; stamp.id = 'ex-stamp';
  [bar, info, legend, stamp].forEach(el => { stop(el); body.appendChild(el); });
  OV = { bar, info, legend, stamp, bands: bar.querySelector('#ex-bands') };
  OV.bands.querySelectorAll('[data-b]').forEach(b => b.onclick = () => setPsdBand(b.dataset.b === 'peak' ? 'peak' : +b.dataset.b));
  bar.querySelector('#ex-jump').onclick = () => jumpToPeak();
  bar.querySelectorAll('[data-l]').forEach(b => b.onclick = () => { EX.layers[b.dataset.l] = !EX.layers[b.dataset.l]; b.classList.toggle('on', EX.layers[b.dataset.l]); syncCtl(); applyLayers(); });
  bar.querySelectorAll('[data-c]').forEach(b => b.onclick = () => setColorBy(b.dataset.c));
  $('ex-play').onclick = () => togglePlay();
  $('ex-spin').onclick = () => { scene.controls.autoRotate = !scene.controls.autoRotate; $('ex-spin').classList.toggle('on', scene.controls.autoRotate); };
  $('ex-reset').onclick = () => { flight = null; homeView(); };
  $('ex-find').addEventListener('change', () => findEntity($('ex-find').value));
  $('ex-find').addEventListener('keydown', (e) => { if (e.key === 'Enter') findEntity($('ex-find').value); });
  info.addEventListener('click', (e) => {
    const go = e.target.closest('[data-go]'); if (go) { const [k, v] = go.dataset.go.split(':'); select(k === 'roi' ? { kind: 'roi', atlas: EX.atlas, p: +v } : k === 'sensor' ? { kind: 'sensor', i: +v } : { kind: 'deep', i: +v }, true); return; }
    const act = e.target.closest('[data-act]'); if (act) infoAction(act.dataset.act, act);
  });
}
function refreshOverlay() {
  const names = [];
  if (EX.a) EX.a.labels.forEach(l => names.push(l));
  EX.deep.forEach(d => names.push(d.userData.name));
  EX.sites.forEach(s => s.ch.forEach(c => names.push(c.name)));
  $('ex-names').innerHTML = names.map(n => `<option value="${esc(n)}">`).join('');
  OV.bar.querySelectorAll('[data-c]').forEach(b => {
    const k = b.dataset.c, ok = k === 'atlas' || (k === 'spectra' && !!S.trans && !!S.info) || ((k === 'activity' || k === 'peak') && !!S.stc) || ((k === 'hubs' || k === 'modules') && S.conn?.req.atlas === EX.atlas);
    b.disabled = !ok; b.title = ok ? '' : (k === 'activity' || k === 'peak') ? 'Compute a source estimate (step 6)' : 'Compute connectivity with this atlas (step 7)';
  });
  $('ex-play').disabled = !S.stc;
  OV.bar.querySelector('[data-l=sensors]').disabled = !EX.sens; OV.bar.querySelector('[data-l=net]').disabled = !EX.links && !EX.nodes;
  OV.bar.querySelector('[data-l=head]').disabled = !EX.head; OV.bar.querySelector('[data-l=deep]').disabled = !EX.deep.length;
  fEx.host.querySelector('.fig-title small').textContent = `${EX.a?.name || ''}${EX.sites.length ? ` · ${EX.sensors.length} sensors` : ''}${EX.linkTop?.length ? ` · ${EX.linkTop.length} links` : ''}`;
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
  OV.bar.querySelectorAll('[data-c]').forEach(b => b.classList.toggle('on', b.dataset.c === k));
  if ($('ex-colorby')) $('ex-colorby').value = k;
  OV.bar.classList.toggle('spectra', k === 'spectra');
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
  EX.playing = on; $('ex-play').classList.toggle('on', on); $('ex-play').textContent = on ? '❚❚ Pause' : '▶ Play';
  if (on && EX.colorBy !== 'activity') setColorBy('activity');
}
function drawLegend() {
  const pv = EX.pv, el = OV.legend; if (!el) return;
  let html = '';
  if (!pv?.vals) html = `<b>${esc(EX.a?.name || '')}</b> parcels`;
  else if (pv.lo != null) {
    const stops = [...Array(9).keys()].map(i => i / 8), cm = pv.kind === 'peakfreq' ? (u) => cmaps.viridis(u) : (u) => cmaps.magma(0.25 + 0.75 * u), f = (v) => pv.pct ? `${(100 * v).toFixed(0)}%` : v.toFixed(1);
    html = `<b>Regions: ${esc(pv.unit)}</b><div class="ex-ramp" style="background:linear-gradient(90deg,${stops.map(u => `rgb(${cm(u).map(x => x | 0)})`).join(',')})"></div><div class="ex-ticks"><span>${f(pv.lo)}</span><span>${f(pv.hi)}</span></div>`;
  }
  else if (pv.kind === 'modules') { const m = Math.max(...pv.vals) + 1; html = `<b>Network modules</b><div class="ex-mods">${[...Array(Math.min(m, MODULES.length)).keys()].map(i => `<span style="background:rgb(${MODULES[i]})">${i + 1}</span>`).join('')}</div>`; }
  else {
    const stops = [...Array(9).keys()].map(i => i / 8), cm = pv.signed ? (u) => cmaps.ufdiv(u) : (u) => cmaps.ufheat(0.3 + 0.68 * u);
    html = `<b>${pv.kind === 'hubs' ? 'Node strength' : pv.kind === 'peak' ? `Peak ${esc(pv.unit)}` : esc(pv.unit)}</b><div class="ex-ramp" style="background:linear-gradient(90deg,${stops.map(u => `rgb(${cm(u).map(x => x | 0)})`).join(',')})"></div><div class="ex-ticks"><span>${pv.signed ? P.fmt(-pv.max) : 0}</span><span>${P.fmt(pv.max)}</span></div>`;
  }
  if (EX.sens && EX.layers.sensors) {
    const sm = sensorMode(), sb = sm === 'peak' ? 'sensors: alpha peak frequency (7 → 14 Hz, viridis)' : sm === 'band' ? `sensors: relative ${BANDS[EX.colorBy === 'spectra' ? EX.psdBand : EX.band][0]} power (low → high)` : sm === 'flags' ? 'sensors: <i style="color:#ff4050">bad</i> · <i style="color:#ffb81a">model-flagged</i> · ok' : `sensors: ${[['mag', 'MEG', '#40d9ff'], ['eeg', 'EEG', '#4dff9e']].filter(([k]) => EX.sites.some(s => s.ch.some(c => c.kind === k || (k === 'mag' && c.kind === 'grad')))).map(([, l, c]) => `<i style="color:${c}">${l}</i>`).join(' · ')} · <i style="color:#ff4050">bad</i>`;
    html += `<div class="ex-sub">${sb}</div>`;
  }
  el.innerHTML = html;
  OV.stamp.textContent = S.stc && (EX.colorBy === 'activity') ? `${(S.stc.time(curT()) * 1000).toFixed(0)} ms` : '';
}

/** The side panel: everything the app knows about the selected item. */
function renderInfo() {
  const el = OV.info; if (!el) return;
  const s = EX.sel;
  el.classList.toggle('on', !!s);
  if (!s) { el.innerHTML = ''; return; }
  if (s.kind === 'roi') el.innerHTML = roiInfo(s.p);
  else if (s.kind === 'deep') el.innerHTML = deepInfo(s.i);
  else if (s.kind === 'sensor') { el.innerHTML = sensorInfo(s.i); fetchRaw(s.i); }
  drawSparks();
}
/** Band-power bars; click one to colour the brain by that band. */
function bandBars(rel) {
  const cur = EX.colorBy === 'spectra' ? EX.psdBand : -1, m = Math.max(...rel) || 1;
  return `<div class="ex-bands">${BANDS.map(([n, lo, hi], b) => `<div data-act="band" data-b="${b}" class="${b === cur ? 'on' : ''}" title="Colour the brain by relative ${n} power (${lo}–${hi} Hz)"><i style="height:${(100 * rel[b] / m).toFixed(0)}%"></i><span>${n}</span><em>${(100 * rel[b]).toFixed(0)}%</em></div>`).join('')}</div>`;
}
const row = (k, v) => `<div class="ex-kv"><span>${k}</span><b>${v}</b></div>`;
const mm = (p) => p.map(x => x.toFixed(1)).join(', ');
function head(title, sub, color, kind) {
  return `<div class="ex-head"><span class="ex-dot" style="background:${color}"></span><div><div class="ex-kind">${kind}</div><h3>${esc(title)}</h3><p>${sub}</p></div><button class="ex-x" data-act="close" title="Close">×</button></div>`;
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
  if (EX.sites.length) h += `<section><h4>Nearest sensors</h4><ul class="ex-links">${nearestSites(c).map(([i, d]) => `<li data-go="sensor:${i}"><span class="sw" style="background:${EX.sites[i].ch.some(x => isBad(x.name)) ? '#ff4050' : '#40d9ff'}"></span><span class="nm">${esc(EX.sites[i].ch.map(x => x.name).join(' · '))}</span><em>${d.toFixed(0)} mm</em></li>`).join('')}</ul></section>`;
  return h;
}
function deepInfo(i) {
  const d = EX.deep[i].userData;
  let h = head(d.name, `brainchop segmentation · label ${d.label}`, `rgb(${d.color})`, 'Deep structure');
  h += `<section><h4>Anatomy</h4>${row('centre (MRI, mm)', mm([d.center.x, d.center.y, d.center.z]))}${row('volume', `${(d.volume / 1000).toFixed(2)} cm³`)}</section>`;
  // atlas parcels whose centroid falls nearest to this structure
  const a = EX.a, near = a.centroids.map((c, p) => [p, Math.hypot(c[0] - d.center.x, c[1] - d.center.y, c[2] - d.center.z)]).sort((x, y) => x[1] - y[1]).slice(0, 4);
  h += `<section><h4>Nearest ${esc(a.name)} regions</h4><ul class="ex-links">${near.map(([p, dd]) => `<li data-go="roi:${p}"><span class="sw" style="background:rgb(${a.colors[p]})"></span><span class="nm">${esc(a.labels[p])}</span><em>${dd.toFixed(0)} mm</em></li>`).join('')}</ul></section>`;
  const dp = EX.deepPsd[i];
  if (dp) {
    const rel = dpRel(dp);
    h += `<section><h4>Spectrum <small>volume source ${dp.src} · ${dp.dist.toFixed(0)} mm from the centre</small></h4><canvas class="ex-spark tall" data-spark="dpsd" data-i="${i}"></canvas>${bandBars(rel)}</section>`;
  } else if (S.volSrc && S.trans) h += `<section><h4>Spectrum</h4><div class="ex-btns"><button data-act="dpsd" data-i="${i}">Compute the PSD inside this structure</button></div></section>`;
  else h += `<section class="ex-empty">Build the anatomy with deep sources (step 4) to get a spectrum inside this structure.</section>`;
  if (EX.sites.length) h += `<section><h4>Nearest sensors</h4><ul class="ex-links">${nearestSites([d.center.x, d.center.y, d.center.z], 3).map(([j, dd]) => `<li data-go="sensor:${j}"><span class="sw" style="background:#40d9ff"></span><span class="nm">${esc(EX.sites[j].ch.map(x => x.name).join(' · '))}</span><em>${dd.toFixed(0)} mm</em></li>`).join('')}</ul></section>`;
  return h;
}
function dpRel(dp) {
  const tot = dp.freqs.reduce((a, f, k) => a + (f >= 1 && f < 45 ? dp.psd[k] : 0), 0) || 1;
  return BANDS.map(([, lo, hi]) => dp.freqs.reduce((a, f, k) => a + (f >= lo && f < hi ? dp.psd[k] : 0), 0) / tot);
}
function sensorInfo(i) {
  const s = EX.sites[i], names = s.ch.map(c => c.name), bad = s.ch.filter(c => isBad(c.name));
  const kinds = [...new Set(s.ch.map(c => c.kind))].join(' + ');
  let h = head(names.join(' · '), `${kinds} · ${s.ch.length > 1 ? `${s.ch.length} channels at this location` : 'single channel'}`, bad.length ? '#ff4050' : `rgb(${(TYPE_RGB[s.ch[0].kind] || [0.8, 0.8, 0.8]).map(x => x * 255 | 0)})`, 'Sensor');
  // nearest cortex point and its region
  let best = null;
  EX.hemi.forEach((hm, k) => {
    const pos = S.surf[k ? 'rh' : 'lh'].pos;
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
  h += `<section><h4>Signal <small id="ex-raw-note">loading…</small></h4><canvas class="ex-spark tall" data-spark="raw"></canvas></section>`;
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
    if (act === 'rspec') { b.disabled = true; b.textContent = 'computing…'; await ensureRegionSpec(); if (EX.colorBy === 'spectra') recolor(); return renderInfo(); }
    if (act === 'dpsd') {
      const i = +b.dataset.i, c = EX.deep[i].userData.center, rr = S.volSrc.rr, n0 = S.volSrc.n_surf;
      let best = -1, bd = Infinity;
      for (let s = 0; s < rr.length / 3; s++) { const d = (rr[s * 3] - c.x) ** 2 + (rr[s * 3 + 1] - c.y) ** 2 + (rr[s * 3 + 2] - c.z) ** 2; if (d < bd) { bd = d; best = s; } }
      if (best < 0) return;
      b.disabled = true; b.textContent = 'computing…';
      const r = JSON.parse(await job('deep-source PSD', () => eng.call('source_psd', [n0 + best, JSON.stringify(specRequest(EX.atlas, { mixed: true }))])));
      EX.deepPsd[i] = { ...r, src: n0 + best, dist: Math.sqrt(bd) };
      return renderInfo();
    }
    if (act === 'psd') {
      const kind = b.dataset.kind; b.disabled = true; b.textContent = 'computing…';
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
  g.fillStyle = 'rgba(255, 200, 120, 0.13)'; g.fillRect(X(Math.max(lo, xs[0])), 0, X(Math.min(hi, xs[xs.length - 1])) - X(Math.max(lo, xs[0])), hh);
}
/** Small canvas plots in the info panel. */
function drawSparks() {
  const pal = palette('dark');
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
    g.font = '10px Arimo, sans-serif'; g.fillStyle = pal.dim;
    if (kind === 'roi' && S.srcParcels?.[EX.atlas]) {
      const P0 = S.srcParcels[EX.atlas], p = +cv.dataset.p, ys = Array.from(P0.tc.subarray(p * P0.nt, (p + 1) * P0.nt)), c = EX.a.colors[p];
      const { X } = line(ys, null, `rgb(${c})`, `rgba(${c},0.35)`);
      const k0 = curT(); g.strokeStyle = 'rgba(255,255,255,0.7)'; g.setLineDash([3, 3]); g.beginPath(); g.moveTo(X(k0), 2); g.lineTo(X(k0), hh); g.stroke(); g.setLineDash([]);
      g.fillText(`${(S.stc.tmin * 1000).toFixed(0)} ms`, 4, 10); g.textAlign = 'right'; g.fillText(`${(S.stc.time(P0.nt - 1) * 1000).toFixed(0)} ms`, w - 4, 10);
    } else if (kind === 'raw' && EX.raw) {
      const r = EX.raw, n = r.nout;
      let lo = Infinity, hi = -Infinity; for (const v of r.mm) { if (v < lo) lo = v; if (v > hi) hi = v; }
      const mid = (lo + hi) / 2, sc = (hh - 12) / (hi - lo || 1);
      g.strokeStyle = r.kind === 'eeg' ? '#4dff9e' : '#40d9ff'; g.lineWidth = 1;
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
      if (pk != null) { const kk = xs.findIndex(f => f >= pk); g.strokeStyle = '#ffe08a'; g.setLineDash([3, 3]); g.beginPath(); g.moveTo(X(kk), 2); g.lineTo(X(kk), hh); g.stroke(); g.setLineDash([]); g.fillStyle = '#ffe08a'; g.fillText(`${(+pk).toFixed(1)} Hz`, X(kk) + 3, 10); g.fillStyle = pal.dim; }
      g.fillText('1', 4, hh - 1); g.textAlign = 'right'; g.fillText('45 Hz', w - 4, hh - 1);
    } else if (kind === 'psd') {
      const s = EX.sites[+cv.dataset.i], colors = ['#40d9ff', '#b48cff', '#ffb81a'];
      s.ch.forEach((c, j) => { const p = psdFor(c.name); if (!p) return; const keep = [...p.freqs.keys()].filter(k => p.freqs[k] <= 60); const ys = keep.map(k => p.db[k]), xs = keep.map(k => p.freqs[k]); if (!j) bandShade(g, xs, w, hh); const { X } = line(ys, xs, colors[j % 3], j ? null : 'rgba(64,217,255,0.25)');
        if (!j) { BANDS.forEach(([n, lo]) => { const kk = xs.findIndex(f => f >= lo); if (kk > 0) { g.strokeStyle = 'rgba(255,255,255,0.12)'; g.beginPath(); g.moveTo(X(kk), 0); g.lineTo(X(kk), hh); g.stroke(); } }); } });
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
function syncCtl() {
  for (const k of Object.keys(EX.layers)) { const c = $(`ex-l-${k}`); if (c) c.checked = EX.layers[k]; }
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
$('ex-grid')?.addEventListener('input', () => { EX.grid = +$('ex-grid').value; applyLayers(); });
$('ex-bloom')?.addEventListener('change', () => { EX.bloom = $('ex-bloom').checked; scene.dirty = true; });
$('ex-motion')?.addEventListener('change', () => { EX.motion = $('ex-motion').checked; if (!EX.motion) setU('uScan', -999); if (EX.links) EX.links.material.uniforms.uFlow.value = EX.motion ? 1 : 0; scene.dirty = true; });
for (const k of Object.keys(EX.layers)) $(`ex-l-${k}`)?.addEventListener('change', (e) => { EX.layers[k] = e.target.checked; OV.bar.querySelector(`[data-l=${k}]`)?.classList.toggle('on', EX.layers[k]); applyLayers(); });
$('ex-shot')?.addEventListener('click', () => {
  scene.draw(); const url = scene.renderer.domElement.toDataURL('image/png');
  const a = document.createElement('a'); a.href = url; a.download = 'fixelmeg-explorer.png'; a.click();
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
  if (!S.surf?.lh || !S.anatReady) { fEx.redraw(); return; }
  const sig = [!!S.trans, (S.info?.bads || []).join(','), S.stc?.req?.method, S.stc?.n_src, S.conn?.req?.atlas, S.conn?.req?.method, S.conn?.win, S.fm?.rec ? 1 : 0, S.psd ? S.psd.names.length : 0, S.spec?.req?.atlas, S.spec?.ms?.total].join('|');
  const anatChanged = EX.sigAnat !== S.surf.lh, transChanged = EX.sigTrans !== S.trans, connChanged = EX.sigConn !== (S.conn || null), stcChanged = EX.sigStc !== (S.stc || null);
  if (EX.built && !anatChanged && !transChanged && !connChanged && !stcChanged && sig === EX.sig) { scene.dirty = true; return; }
  let atlasChanged = false;
  if (connChanged && S.conn && EX.atlas !== S.conn.req.atlas) { EX.atlas = S.conn.req.atlas; atlasChanged = true; }
  EX.sig = sig; EX.sigAnat = S.surf.lh; EX.sigTrans = S.trans; EX.sigConn = S.conn || null; EX.sigStc = S.stc || null;
  if (EX.atlas == null) EX.atlas = defaultAtlas();
  // pick the most informative colouring the first time results exist
  if ((connChanged || stcChanged) && EX.colorBy === 'atlas') EX.colorBy = S.conn?.req.atlas === EX.atlas ? 'hubs' : S.stc ? 'peak' : 'atlas';
  if (S.stc) { EX.a = await atlasInfo(EX.atlas); EX.np = EX.a.labels.length; await ensureParcels(); }
  if (!EX.built || anatChanged || transChanged || atlasChanged) await build(true);
  else { buildNetwork(); applyLayers(); recolor(); refreshOverlay(); renderInfo(); }
  OV.bar.querySelectorAll('[data-c]').forEach(b => b.classList.toggle('on', b.dataset.c === EX.colorBy));
  if ($('ex-colorby')) $('ex-colorby').value = EX.colorBy;
}
document.querySelector('nav#steps button[data-view=explore]')?.addEventListener('click', () => setTimeout(refresh, 30));
