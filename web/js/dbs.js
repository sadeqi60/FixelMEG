// DBS electrode localisation (ported from FixeLead): post-op CT/MRI -> pre-op T1 -> MNI152, automatic
// electrode reconstruction, directional orientation, contacts in subcortical atlases. Numerics in Rust
// (fxcore dbs/, session_dbs.rs), validated in validation/val_dbs.py and val_dbs_leads.py.
import * as THREE from 'three';
import { $, S, eng, toast, fmtMs, kv, esc, job, busy, markDone, table, csvRows } from './core.js';
import { Figure } from './fig.js';
import { fig3d } from './anat.js';
import { meshFrom } from './brain3d.js';

const D = { pre: null, post: null, isCt: true, norm: null, coreg: null, leads: [], orient: {}, regions: null, atlasName: '', models: [], tplReady: false, atlases: {}, lib: {}, smReady: false };
S.dbs = D;
const SIDE_COL = { left: 0x4f7bff, right: 0xfa4616 };
// structures drawn per atlas (values from web/atlases/index.json)
const SHOW = { massp: ['subthalamic', 'globus pallidus interna', 'globus pallidus externa', 'substantia nigra', 'red nucleus', 'thalamus'], thalamic_nuclei: null };

let atlasIndex = null;
async function atlasMeta(id) {
  atlasIndex ??= await (await fetch('atlases/index.json')).json();
  return (atlasIndex.atlases || atlasIndex).find(a => a.id === id);
}
const getBytes = async (u) => new Uint8Array(await (await fetch(u)).arrayBuffer());

async function ensureTemplate() {
  if (D.tplReady) return;
  await eng.json('dbs_install_template', [await getBytes('dbs/mni152nlin2009casym_brain_2mm.nii.gz')]);
  D.tplReady = true;
}
async function ensureAtlas(id) {
  if (D.atlases[id]) return D.atlases[id];
  const meta = await atlasMeta(id);
  await eng.json('dbs_install_atlas', [id, await getBytes('atlases/' + meta.file)]);
  const want = SHOW[id];
  const labels = meta.labels.filter(l => !want || want.some(w => l.name.includes(w)));
  const r = await eng.json('dbs_atlas_meshes', [id, new Uint32Array(labels.map(l => l.value))]);
  D.atlases[id] = { meta, labels, meshes: r.meshes };
  return D.atlases[id];
}
const labelName = (id, v) => D.atlases[id]?.meta.labels.find(l => l.value === v)?.name || '';

// ---------------------------------------------------------------- atlas library (FixeLead, web/dbs/atlases)
// 77 MNI152 atlases as surface meshes (+ tracts for some); each downloads only when picked.
let catalog = null;
const sizeLbl = (kb) => kb > 1024 ? `${(kb / 1024).toFixed(1)} MB` : `${Math.round(kb)} KB`;
async function loadCatalog() {
  if (catalog) return catalog;
  catalog = (await (await fetch('dbs/atlases/catalog.json')).json()).atlases;
  const sel = $('dbs-atlas'), voxel = sel.innerHTML;
  const cats = [...new Set(catalog.map(a => a.category))];
  sel.innerHTML = cats.map(c => `<optgroup label="${esc(c)}">` + catalog.filter(a => a.category === c).map(a =>
    `<option value="lib:${esc(a.slug)}">${esc(a.name.replace(' [Default]', ''))} · ${sizeLbl(a.sizeKB)}</option>`).join('') + '</optgroup>').join('') + voxel;
  sel.value = 'lib:' + (catalog.find(a => a.defaultLoaded)?.slug || catalog[0].slug);
  return catalog;
}
async function ensureLib(slug) {
  if (D.lib[slug]) return D.lib[slug];
  await loadCatalog();
  const meta = catalog.find(a => a.slug === slug);
  if (!meta) throw new Error(`unknown atlas ${slug}`);
  const t0 = performance.now(), base = 'dbs/atlases/' + slug, L = { meta, structs: [], tracts: [] };
  if (meta.nStructures > 0) {
    const [txt, bin] = await Promise.all([fetch(base + '.json').then(r => { if (!r.ok) throw new Error(`atlas ${slug}: HTTP ${r.status}`); return r.text(); }), getBytes(base + '.bin')]);
    await eng.json('dbs_install_mesh_atlas', [slug, txt, bin]);
    L.structs = JSON.parse(txt).structures.map(s => ({ ...s,
      pos: new Float32Array(bin.buffer, s.vOff, s.nVerts * 3), nrm: new Float32Array(bin.buffer, s.nOff, s.nVerts * 3), idx: new Uint32Array(bin.buffer, s.fOff, s.nFaces * 3) }));
  }
  if (meta.nTracts > 0) {
    const [tj, tb] = await Promise.all([fetch(base + '_tracts.json').then(r => r.json()), getBytes(base + '_tracts.bin')]);
    L.tracts = (tj.tracts || []).map(t => ({ ...t, xyz: new Float32Array(tb.buffer, t.offset, t.nLines * t.nPts * 3) }));
  }
  L.ms = performance.now() - t0;
  D.lib[slug] = L;
  return L;
}
const isLib = (id) => id.startsWith('lib:');
const libStruct = (slug, sid) => D.lib[slug]?.structs.find(s => s.id === sid);
const libName = (slug, sid) => { const s = libStruct(slug, sid); return s ? `${s.name}${s.hemi === 'lh' ? ' L' : s.hemi === 'rh' ? ' R' : ''}` : sid; };
async function ensureSel() {
  const id = $('dbs-atlas').value;
  if (!isLib(id)) return ensureAtlas(id);
  const L = await ensureLib(id.slice(4));
  $('dbs-atlas-out').innerHTML = kv('atlas', esc(L.meta.name.replace(' [Default]', ''))) + kv('contents', `${L.structs.length} structures${L.tracts.length ? ` · ${L.tracts.length} tracts` : ''} · ${sizeLbl(L.meta.sizeKB)} · ${fmtMs(L.ms)}`);
  return L;
}
// one-line description of where a contact sits
function regionText(id, reg) {
  if (!reg) return '';
  if (isLib(id)) {
    const slug = id.slice(4);
    if (reg.inside.length) return reg.inside.map(s => libName(slug, s)).join(' / ');
    return reg.nearest ? `near ${libName(slug, reg.nearest.id)} (${reg.nearest.dist_mm.toFixed(1)} mm)` : 'outside';
  }
  return reg.value ? labelName(id, reg.value) : reg.nearest ? `near ${labelName(id, reg.nearest)} (${reg.dist_mm.toFixed(1)} mm)` : 'outside';
}
function vtaText(id, reg) {
  if (!reg?.vta?.length || !isLib(id)) return '';
  return reg.vta.slice().sort((a, b) => b.mm3 - a.mm3).slice(0, 3).map(v => `${libName(id.slice(4), v.id)} ${v.mm3.toFixed(1)} mm³`).join('; ');
}

// ---------------------------------------------------------------- inputs
function resetResults() { D.norm = null; D.coreg = null; D.leads = []; D.orient = {}; D.regions = null; redraw(); }
async function useSessionT1() {
  const r = await job('DBS pre-op T1', () => eng.json('dbs_use_session_mri', []));
  D.pre = 'session T1'; D.normStripped = r.skull_stripped; resetResults();
  $('dbs-pre-out').innerHTML = kv('pre-op', 'session T1') + kv('skull-stripped', r.skull_stripped ? 'yes (brainchop labels)' : '<b>no</b>: run segmentation on the MRI page first');
}
async function loadPre(file, brain = false) {
  const buf = new Uint8Array(await file.arrayBuffer());
  const r = await job('DBS pre-op T1', () => eng.json(brain ? 'dbs_load_preop_brain' : 'dbs_load_preop', [buf], null, [buf.buffer]));
  if (brain) { D.normStripped = true; D.norm = null; } else { D.pre = file.name; D.normStripped = false; resetResults(); }
  $('dbs-pre-out').innerHTML = kv(brain ? 'skull-stripped' : 'pre-op', esc(file.name)) + kv('grid', r.shape.join(' × '));
}
async function loadPost(file) {
  const buf = new Uint8Array(await file.arrayBuffer());
  const mod = $('dbs-mod').value;
  let r = await job('DBS post-op image', () => eng.json('dbs_load_postop', [buf.slice(), mod !== 'mri'], null));
  let isCt = mod === 'ct' || (mod === 'auto' && r.looks_ct);
  if (mod === 'auto' && !isCt) r = await eng.json('dbs_load_postop', [buf, false]);
  D.post = file.name; D.isCt = isCt; D.coreg = null; D.leads = []; D.orient = {}; D.regions = null;
  $('dbs-post-out').innerHTML = kv('post-op', esc(file.name)) + kv('modality', isCt ? 'CT' : 'MRI') + kv('grid', `${r.shape.join(' × ')} · ${r.spacing.map(v => v.toFixed(2)).join(' × ')} mm`);
  document.dispatchEvent(new Event('inputs-changed'));
  redraw();
}

// ---------------------------------------------------------------- registration
async function normalise() {
  await ensureTemplate();
  const m = $('dbs-norm-m').value;
  if (m === 'synthmorph' && !D.smReady) {
    const buf = await job('SynthMorph model (51 MB)', () => getBytes('dbs/models/synthmorph_fp16.onnx'));
    await eng.json('dbs_install_synthmorph', [buf], null, [buf.buffer]);
    D.smReady = true;
  }
  const r = await job('DBS normalisation', () => eng.json('dbs_normalize', [m, 48]));
  D.norm = r; D.normStripped = r.skull_stripped;
  regOut();
  if (!r.skull_stripped) toast('Normalised a T1 with the skull on: accuracy drops by several mm. Use a skull-stripped T1 (segment it on the MRI page).', true);
  if (D.leads.length) await refreshLeads();
  markDone('dbs');
}
async function coregister() {
  const r = await job('DBS co-registration', () => eng.json('dbs_coregister', ['rigid', 40, false]));
  D.coreg = r; D.leads = []; D.orient = {}; regOut(); redraw();
}
function regOut() {
  const n = D.norm, c = D.coreg;
  $('dbs-reg-out').innerHTML = (n ? kv('to MNI', `${esc(n.method)} · ${fmtMs(n.ms)}${n.nonlinear ? ` · warp max ${n.max_disp_mm.toFixed(1)} mm` : ''}`) : '') +
    (c ? kv('post-op → pre-op', `rigid · NMI ${c.metric_before.toFixed(3)} → ${c.metric_after.toFixed(3)} · ${fmtMs(c.ms)}`) : '');
}

// ---------------------------------------------------------------- electrodes
async function detect() {
  const thr = +$('dbs-thr').value || 0;
  const r = await job('DBS electrodes', () => eng.json('dbs_detect_leads', [$('dbs-model').value, thr]));
  D.orient = {};
  D.leads = r.leads; D.thr = r.threshold;
  $('dbs-lead-out').innerHTML = kv('found', r.leads.length ? r.leads.map(l => `${l.side} (${l.length_mm.toFixed(0)} mm, ${l.robust ? 'straight run' : 'all points'})`).join(', ') : '<b>none</b>: check the threshold') + kv('artefact voxels', r.n_artifact) + kv('time', fmtMs(r.ms));
  D.art = $('dbs-show-art').checked ? await eng.call('dbs_artifact_mni', []) : null;
  await labelContacts(); redraw();
}
async function orient(side) {
  const m = $('dbs-orm').value; D.orm = m;
  const o = await job(`DBS orientation (${side})`, () => eng.json('dbs_orientation', [side, m]));
  D.orient[side] = o; D.orientSel = side;
  await refreshLeads();
  $('dbs-lead-out').insertAdjacentHTML('beforeend', kv(`${side} rotation`, `${o.angle_deg.toFixed(1)}° (confidence ${o.confidence}, ±${o.uncertainty_deg.toFixed(1)}°)`));
}
async function refreshLeads() { D.leads = (await eng.json('dbs_leads', [])).leads; await labelContacts(); redraw(); }
async function labelContacts() {
  if (!D.leads.length || !D.norm) { D.regions = null; return; }
  const id = $('dbs-atlas').value;
  if (isLib(id)) {
    const L = await ensureSel();
    D.atlasName = L.meta.name.replace(' [Default]', '');
    D.regions = L.structs.length ? (await eng.json('dbs_mesh_regions', [id.slice(4), 2, Math.max(0, +$('dbs-vta').value || 0)])).contacts : null;
    return;
  }
  await ensureAtlas(id);
  D.atlasName = D.atlases[id].meta.name;
  D.regions = (await eng.json('dbs_contact_regions', [id])).contacts;
}

// ---------------------------------------------------------------- 3D view
function cylinder(a, b, r, color, opacity = 1) {
  const A = new THREE.Vector3(...a), B = new THREE.Vector3(...b), len = A.distanceTo(B);
  const g = new THREE.CylinderGeometry(r, r, len, 20);
  const m = new THREE.Mesh(g, new THREE.MeshPhongMaterial({ color, shininess: 60, transparent: opacity < 1, opacity }));
  m.position.copy(A.clone().add(B).multiplyScalar(0.5));
  m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), B.clone().sub(A).normalize());
  return m;
}
function sphere(p, r, color) {
  const m = new THREE.Mesh(new THREE.SphereGeometry(r, 16, 12), new THREE.MeshPhongMaterial({ color, shininess: 50 }));
  m.position.set(...p); return m;
}
const f3d = fig3d($('f-dbs-3d'), {
  id: 'dbs-3d', section: 'dbs', title: 'Electrodes in MNI space', subtitle: 'atlas structures, reconstructed leads and contacts',
  ready: () => !!(D.leads.length || Object.keys(D.atlases).length || Object.keys(D.lib).length),
  empty: '<p>Normalise the pre-op T1, co-register the post-op image and detect the electrodes.</p>',
  hover(px, py, fig) {
    const hit = fig.scene.pick(px, py); if (!hit) return null;
    const u = hit.object.userData; if (!u.label) return null;
    return { html: `<b>${esc(u.label)}</b><br>MNI ${hit.point.map(v => v.toFixed(1)).join(', ')}` };
  },
  csv: () => contactsCsv(),
});
function draw3d() {
  const sc = f3d.scene; if (!sc) return;
  const id = $('dbs-atlas').value, at = D.atlases[id];
  const g = new THREE.Group();
  if (isLib(id)) drawLib(g, id.slice(4));
  else if (at) for (const m of at.meshes) {
    const l = at.meta.labels.find(x => x.value === m.value); const col = l ? new THREE.Color(l.color[0] / 255, l.color[1] / 255, l.color[2] / 255) : new THREE.Color(0.7, 0.7, 0.7);
    const mesh = meshFrom(new Float32Array(m.pos), null, new Uint32Array(m.idx), { color: col.getHex(), opacity: /thalamus|caudate|putamen/.test(l?.name || '') ? 0.28 : 0.7, side: THREE.DoubleSide });
    mesh.userData.label = l?.name || String(m.value); g.add(mesh);
  }
  sc.set('atlas', g);
  const L = new THREE.Group();
  for (const l of D.leads) {
    if (!l.tip.mni) continue;
    const col = SIDE_COL[l.side] ?? 0xcccccc, model = D.models.find(m => m.name === l.model);
    const tip = l.tip.mni, ent = l.entry.mni;
    const shaft = cylinder(tip, ent, model?.radius ?? 0.65, 0xd9dde6, 0.9); shaft.userData.label = `${l.side} lead · ${l.model}`; L.add(shaft);
    for (const c of l.contacts) {
      if (!c.mni) continue;
      const reg = D.regions?.find(r => r.side === l.side && r.contact === c.name);
      const lbl = `${l.side} contact ${c.name}${reg ? ' · ' + regionText(id, reg) : ''}`;
      const ring = model && model.levels[c.level] === 'r';
      let o;
      if (ring) {
        const d = new THREE.Vector3(...ent).sub(new THREE.Vector3(...tip)).normalize().multiplyScalar((model.contact_len || 1.5) / 2);
        o = cylinder([c.mni[0] - d.x, c.mni[1] - d.y, c.mni[2] - d.z], [c.mni[0] + d.x, c.mni[1] + d.y, c.mni[2] + d.z], (model.radius || 0.65) * 1.08, col);
      } else o = sphere(c.mni, 0.55, col);
      o.userData.label = lbl; L.add(o);
    }
  }
  if (D.art && $('dbs-show-art').checked) {
    const geo = new THREE.BufferGeometry(); geo.setAttribute('position', new THREE.BufferAttribute(D.art, 3));
    L.add(new THREE.Points(geo, new THREE.PointsMaterial({ color: 0xfff2a8, size: 0.6, transparent: true, opacity: 0.35 })));
  }
  sc.set('leads', L);
  if (!f3d._framed) { sc.camera.position.set(-110, 90, 60); sc.controls.target.set(0, -14, -4); sc.controls.update(); f3d._framed = true; }
  sc.dirty = true;
}

// library atlas: targets (the atlas' default set) and structures near the contacts, or everything
function drawLib(g, slug) {
  const L = D.lib[slug]; if (!L) return;
  const near = new Set();
  for (const r of D.regions || []) { r.inside?.forEach(i => near.add(i)); r.near?.forEach(i => near.add(i)); if (r.nearest) near.add(r.nearest.id); }
  const anyDefault = L.structs.some(s => s.defaultVisible);
  const all = $('dbs-all').checked || (!near.size && !anyDefault);
  for (const s of L.structs) {
    if (!(all || near.has(s.id) || s.defaultVisible)) continue;
    const big = s.volumeMm3 > 3000;
    const mesh = meshFrom(s.pos, s.nrm, s.idx, { color: new THREE.Color(s.color || '#b0b0b0').getHex(), opacity: big ? 0.2 : near.has(s.id) ? 0.8 : 0.5, side: THREE.DoubleSide, shininess: 60 });
    mesh.userData.label = `${libName(slug, s.id)}${s.zone ? ' · ' + s.zone : ''}`; g.add(mesh);
  }
  // streamlines passing within the VTA radius (+1 mm) of a contact; all of them with "show every structure"
  const showAllT = $('dbs-all').checked;
  for (const { t, lines } of $('dbs-tracts').checked ? activeTracts(L, showAllT) : []) {
    const n = t.nPts, segs = new Float32Array(lines.length * (n - 1) * 6);
    let o = 0;
    for (const i of lines) for (let j = 0; j < n - 1; j++) {
      const a = (i * n + j) * 3;
      for (let k = 0; k < 6; k++) segs[o++] = t.xyz[a + k];
    }
    const geo = new THREE.BufferGeometry(); geo.setAttribute('position', new THREE.BufferAttribute(segs, 3));
    const ls = new THREE.LineSegments(geo, new THREE.LineBasicMaterial({ color: new THREE.Color(t.color || '#88ccff'), transparent: true, opacity: 0.55 }));
    ls.userData.label = `${t.name}${t.group ? ' · ' + t.group : ''}`; g.add(ls);
  }
}

function contactsMni() { return D.leads.flatMap(l => l.contacts.filter(c => c.mni).map(c => c.mni)); }
function activeTracts(L, all) {
  const cs = contactsMni(), r = Math.max(0, +$('dbs-vta').value || 0) + 1, r2 = r * r, out = [];
  for (const t of L.tracts) {
    const n = t.nPts, lines = [];
    for (let i = 0; i < t.nLines; i++) {
      let hit = all;
      for (let j = 0; j < n && !hit; j++) {
        const a = (i * n + j) * 3, x = t.xyz[a], y = t.xyz[a + 1], z = t.xyz[a + 2];
        for (const c of cs) if ((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2 <= r2) { hit = true; break; }
      }
      if (hit) lines.push(i);
    }
    if (lines.length) out.push({ t, lines });
  }
  return out;
}
function tractSummary() {
  const id = $('dbs-atlas').value, L = isLib(id) && D.lib[id.slice(4)];
  if (!L?.tracts.length || !D.leads.length) return '';
  const act = activeTracts(L, false);
  return act.length ? act.sort((a, b) => b.lines.length / b.t.nLines - a.lines.length / a.t.nLines).slice(0, 6).map(({ t, lines }) => `${esc(t.name)} (${Math.round(100 * lines.length / t.nLines)}%)`).join(', ') : 'none';
}

// ---------------------------------------------------------------- orientation figure
const fOr = new Figure($('f-dbs-orient'), {
  id: 'dbs-orient', section: 'dbs', title: 'Directional orientation', subtitle: 'CT slice through the marker and its polar intensity profile',
  ready: () => !!D.orient[D.orientSel],
  empty: '<p>Detect a directional lead on a post-op CT and press “Orient left/right”.</p>',
  render(ctx, w, h, f, pal) {
    const o = D.orient[D.orientSel]; const n = o.slice_size;
    const sz = Math.min(w / 2 - 24, h - 60), x0 = 16, y0 = 34;
    const img = ctx.createImageData(n, n);
    for (let i = 0; i < n * n; i++) { const v = o.slice[i]; img.data[4 * i] = img.data[4 * i + 1] = img.data[4 * i + 2] = v; img.data[4 * i + 3] = 255; }
    const c = document.createElement('canvas'); c.width = n; c.height = n; c.getContext('2d').putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = true; ctx.drawImage(c, x0, y0, sz, sz);
    const cx = x0 + sz / 2, cy = y0 + sz / 2, a = o.angle_deg * Math.PI / 180;
    ctx.strokeStyle = pal.acc; ctx.lineWidth = 2.5; ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(cx + Math.cos(a) * sz * 0.45, cy - Math.sin(a) * sz * 0.45); ctx.stroke();
    ctx.fillStyle = pal.fg; ctx.font = `600 12px ${pal.font || 'sans-serif'}`; ctx.textAlign = 'left';
    ctx.fillText(`${D.orientSel} · segment A at ${o.angle_deg.toFixed(1)}°`, x0, 20);
    ctx.font = `11px ${pal.font || 'sans-serif'}`; ctx.fillStyle = pal.dim;
    ctx.fillText(`${o.method} · confidence ${o.confidence} · ±${o.uncertainty_deg.toFixed(1)}° · marker ${o.marker_dist_mm.toFixed(2)} mm · FOV ${o.slice_fov_mm.toFixed(0)} mm`, x0, y0 + sz + 18);
    // polar profile
    const pr = o.polar, m = pr.length, R = Math.min(w / 2 - 30, h - 70) / 2, px = w * 0.75, py = y0 + sz / 2;
    const mx = Math.max(...pr), mn = Math.min(...pr), sc = (v) => R * (0.15 + 0.85 * (v - mn) / ((mx - mn) || 1));
    ctx.strokeStyle = pal.grid || pal.dim; ctx.lineWidth = 1;
    for (const k of [0.33, 0.66, 1]) { ctx.beginPath(); ctx.arc(px, py, R * k, 0, 2 * Math.PI); ctx.stroke(); }
    ctx.strokeStyle = pal.acc; ctx.lineWidth = 2; ctx.beginPath();
    for (let i = 0; i <= m; i++) { const t = (i % m) / m * 2 * Math.PI, r = sc(pr[i % m]); const X = px + Math.cos(t) * r, Y = py - Math.sin(t) * r; i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y); }
    ctx.stroke();
    ctx.strokeStyle = pal.fg; ctx.setLineDash([4, 3]); ctx.beginPath(); ctx.moveTo(px, py); ctx.lineTo(px + Math.cos(a) * R, py - Math.sin(a) * R); ctx.stroke(); ctx.setLineDash([]);
    return null;
  },
  csv() { const o = D.orient[D.orientSel]; return o ? csvRows(['angle_deg', 'intensity'], o.polar.map((v, i) => [(i * 360 / o.polar.length).toFixed(2), v])) : null; },
});

// ---------------------------------------------------------------- table
function contactRows() {
  const id = $('dbs-atlas').value, rows = [];
  for (const l of D.leads) for (const c of l.contacts) {
    const reg = D.regions?.find(r => r.side === l.side && r.contact === c.name);
    rows.push([l.side, c.name, ...(c.mni || [NaN, NaN, NaN]).map(v => v.toFixed(1)), ...c.preop.map(v => v.toFixed(1)), regionText(id, reg), vtaText(id, reg)]);
  }
  return rows;
}
const HEAD = ['side', 'contact', 'MNI x', 'MNI y', 'MNI z', 'pre-op x', 'pre-op y', 'pre-op z', 'atlas region', 'VTA overlap'];
function contactsCsv() { return D.leads.length ? csvRows(HEAD, contactRows()) : null; }
function renderTable() {
  $('dbs-table').innerHTML = D.leads.length ? table(HEAD, contactRows().map(r => r.map(esc)), { num: [2, 3, 4, 5, 6, 7] }) : '<p class="note">No electrodes yet.</p>';
  $('dbs-note').textContent = D.leads.length ? `${D.leads[0].model}${D.atlasName ? ' · ' + D.atlasName : ''}` : '';
  const ts = tractSummary();
  if (ts) $('dbs-table').insertAdjacentHTML('beforeend', `<p class="note">Tracts within the VTA radius + 1 mm of a contact (share of streamlines): ${ts}</p>`);
}

function redraw() { draw3d(); f3d.redraw(); fOr.redraw(); renderTable(); }

// ---------------------------------------------------------------- wiring
async function runBtn(id, fn) { const b = $(id); busy(b, true); try { await fn(); } catch (e) { if (!String(e?.message || e).includes('engine')) toast(String(e.message || e), true); } finally { busy(b, false); } }
$('dbs-use-t1').onclick = () => runBtn('dbs-use-t1', useSessionT1);
$('in-dbs-pre').addEventListener('change', (e) => { const f = e.target.files[0]; e.target.value = ''; if (f) loadPre(f).catch(err => toast(String(err.message || err), true)); });
$('in-dbs-brain').addEventListener('change', (e) => { const f = e.target.files[0]; e.target.value = ''; if (f) loadPre(f, true).catch(err => toast(String(err.message || err), true)); });
$('in-dbs-post').addEventListener('change', (e) => { const f = e.target.files[0]; e.target.value = ''; if (f) loadPost(f).catch(err => toast(String(err.message || err), true)); });
$('dbs-norm').onclick = () => runBtn('dbs-norm', normalise);
$('dbs-coreg').onclick = () => runBtn('dbs-coreg', coregister);
$('dbs-detect').onclick = () => runBtn('dbs-detect', detect);
$('dbs-or-left').onclick = () => runBtn('dbs-or-left', () => orient('left'));
$('dbs-or-right').onclick = () => runBtn('dbs-or-right', () => orient('right'));
$('dbs-atlas').onchange = () => runBtn('dbs-detect', async () => { $('dbs-atlas-out').innerHTML = isLib($('dbs-atlas').value) ? kv('atlas', 'loading…') : ''; await ensureSel(); await labelContacts(); redraw(); });
$('dbs-vta').onchange = () => runBtn('dbs-detect', async () => { await labelContacts(); redraw(); });
$('dbs-all').onchange = $('dbs-tracts').onchange = () => redraw();
$('dbs-show-art').onchange = async () => { if ($('dbs-show-art').checked && D.leads.length && !D.art) D.art = await eng.call('dbs_artifact_mni', []); redraw(); };
eng.ready.then(async () => {
  D.models = JSON.parse(await eng.call('dbs_lead_models', []));
  $('dbs-model').innerHTML = D.models.map(m => `<option>${esc(m.name)}</option>`).join('');
});
// atlas structures show as soon as the page is opened
document.querySelector('nav#steps button[data-view=dbs]')?.addEventListener('click', () => { loadCatalog().then(ensureSel).then(redraw).catch((e) => console.warn('DBS atlas', e)); });

export const API = { useSessionT1, loadPre, loadPost, normalise, coregister, detect, orient, loadCatalog, ensureSel, D };
window.DBS = API;
