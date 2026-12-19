// DBS Studio (ported from FixeLead and extended): post-op CT/MRI -> pre-op T1 -> MNI152 with registration QC,
// automatic or manual electrode reconstruction, directional orientation (CT marker, X-ray, manual), stimulation
// volumes and the pathways they reach, on a glass brain with the 77-atlas library. Numerics in Rust (fxcore dbs/,
// session_dbs.rs, session_dbs_qc.rs), validated in validation/val_dbs*.py.
import * as THREE from 'three';
import { EffectComposer } from '../vendor/post/postprocessing/EffectComposer.js';
import { RenderPass } from '../vendor/post/postprocessing/RenderPass.js';
import { UnrealBloomPass } from '../vendor/post/postprocessing/UnrealBloomPass.js';
import { OutputPass } from '../vendor/post/postprocessing/OutputPass.js';
import { $, S, eng, toast, fmtMs, kv, esc, job, busy, markDone, table, csvRows } from './core.js';
import { Figure, download } from './fig.js';
import { fig3d } from './anat.js';
import { openQC, qcBadge, loadNifti } from './dbsqc.js';

const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
const SIDES = ['left', 'right'];
const SIDE_HEX = { left: '#4f9bff', right: '#ff6a3d' };
const SIDE_COL = { left: new THREE.Color(SIDE_HEX.left), right: new THREE.Color(SIDE_HEX.right) };
const DEF_REFINE = { c: [0, -13, -6], d: [0, 0, 0], sigma: 14 };

// Clinical presets (FixeLead): structures (FOCUS codes) to show, camera, defaults for manually placed leads.
const PRESETS = {
  'PD — STN (bilateral)': { codes: ['STN', 'GPi', 'GPe', 'RN', 'SN', 'ZI', 'h1', 'h2', 'h'], target: [0, -13, -6], cam: [0, -150, 40], model: 'Boston', tips: { left: [-12.2, -13.6, -8.2], right: [12.4, -13.4, -8.1] }, ang: [62, 16], act: ['1a', '1b'], amp: 2.5 },
  'PD — GPi (bilateral)': { codes: ['GPi', 'GPe', 'STN', 'lml', 'mml', 'icml', 'al', 'ac'], target: [0, -7, -4], cam: [0, -160, 45], model: 'Medtronic SenSight', tips: { left: [-20.4, -6.5, -5.8], right: [20.6, -6.4, -5.8] }, ang: [65, 12], act: ['1a', '2a'], amp: 3.0 },
  'Essential tremor — Vim / PSA': { codes: ['VLP', 'VLa', 'VPL', 'ZI', 'STN', 'RN', 'h1', 'h2', 'DN'], target: [0, -17, -2], cam: [-120, -100, 45], model: 'Abbott', tips: { left: [-13.2, -17.4, -2.5], right: [13.5, -17.2, -2.4] }, ang: [58, 18], act: ['1a', '1b', '1c'], amp: 2.4 },
  "Dystonia — Forel's field H1": { codes: ['h1', 'h2', 'h', 'ZI', 'STN', 'RN', 'GPi', 'VLa', 'VM', 'mmt'], target: [-9, -13, -4], cam: [-90, -100, 25], model: 'Medtronic 3389', tips: { left: [-10.2, -12.8, -4.4], right: [10.4, -12.8, -4.4] }, ang: [60, 14], act: ['0', '1'], amp: 2.0 },
  'OCD — BNST / ventral striatum': { codes: ['Nac', 'VP', 'Si', 'ac', 'GPi', 'GPe', 'mdmc'], target: [0, 3, -3], cam: [0, 150, 40], model: 'Medtronic 3387', tips: { left: [-8.0, 5.5, -4.5], right: [8.2, 5.5, -4.5] }, ang: [68, 14], act: ['1', '2'], amp: 3.5 },
  'Ataxia — dentate nucleus': { codes: ['DN', 'FN', 'InPn', 'RN'], target: [0, -56, -32], cam: [0, -200, -40], model: 'Boston', tips: { left: [-13.8, -58.6, -34.7], right: [15.0, -58.7, -34.7] }, ang: [75, 8], act: ['1a', '2a'], amp: 2.5 },
  'Freezing of gait — PPN': { codes: ['PPN', 'RN', 'SN', 'STN', 'DN'], target: [0, -27, -22], cam: [0, -180, -30], model: 'Medtronic 3389', tips: { left: [-6.8, -28.0, -24.5], right: [7.0, -28.0, -24.5] }, ang: [64, 10], act: ['0', '1'], amp: 2.0 },
  'Epilepsy — CM / Pf thalamus': { codes: ['CM', 'Pf', 'Spf', 'VLP', 'RN', 'fr', 'h1'], target: [0, -18, 0], cam: [0, -150, 50], model: 'Medtronic 3389', tips: { left: [-9.2, -18.8, 0.2], right: [9.4, -18.8, 0.2] }, ang: [58, 15], act: ['1'], amp: 2.8 },
};

/** DBS state (results mirror the engine's). */
const D = {
  pre: null, post: null, isCt: true, norm: null, coreg: null, leads: [], orient: {}, regions: null, atlasName: '', models: [],
  tplReady: false, smReady: false, qcReady: false, hasAseg: false, normStripped: false,
  atlases: {}, lib: {}, overlays: [], visMode: 'targets', custom: new Set(), hemi: { lh: true, rh: true, mid: true }, op: { brain: 0.14, atlas: 0.55 },
  layers: { brain: true, atlas: true, tracts: true, leads: true, vta: true, art: true, ax: false, cor: false, sag: false, labels: true },
  tractMode: 'activated', tractGroups: null, fx: !reduced,
  stim: { left: { on: true, active: new Set(), amp: 2.5, unit: 'mA', z: 1000, r: 2.0 }, right: { on: true, active: new Set(), amp: 2.5, unit: 'mA', z: 1000, r: 2.0 } },
  vtaModel: 'efield', eThr: 0.2, vta: null, enabled: { left: true, right: true },
  refine: { ...DEF_REFINE, c: [...DEF_REFINE.c], d: [0, 0, 0] }, qc: { coreg: null, norm: null }, compare: null,
  sel: null, hov: null, editSide: 'left', orSide: 'left', stimSide: 'left', preset: Object.keys(PRESETS)[0], xray: { left: [0, 0], right: [0, 0] },
  adjust: false, tpl: null, art: null,
};
S.dbs = D;

// ---------------------------------------------------------------- resources
const getBytes = async (u) => { const r = await fetch(u); if (!r.ok) throw new Error(`${u}: HTTP ${r.status}`); return new Uint8Array(await r.arrayBuffer()); };
let atlasIndex = null;
async function atlasMeta(id) {
  atlasIndex ??= await (await fetch('atlases/index.json')).json();
  return (atlasIndex.atlases || atlasIndex).find(a => a.id === id);
}
async function ensureTemplate() {
  if (D.tplReady) return;
  await eng.json('dbs_install_template', [await getBytes('dbs/mni152nlin2009casym_brain_2mm.nii.gz')]);
  D.tplReady = true;
}
/** 1 mm template + aseg for QC and the 3D slice planes. */
export async function ensureQcAssets() {
  if (D.qcReady) return;
  const [t, a] = await Promise.all([getBytes('dbs/mni152nlin2009casym_brain_1mm_u8.nii.gz'), getBytes('dbs/mni152nlin2009casym_aseg_deep_1mm.nii.gz')]);
  D.tpl = await loadNifti(t.slice());
  await eng.json('dbs_install_qc_template', [t], null, [t.buffer]);
  await eng.json('dbs_install_qc_aseg', [a], null, [a.buffer]);
  D.qcReady = true;
}
async function ensureVoxelAtlas(id) {
  if (D.atlases[id]) return D.atlases[id];
  const meta = await atlasMeta(id);
  await eng.json('dbs_install_atlas', [id, await getBytes('atlases/' + meta.file)]);
  const r = await eng.json('dbs_atlas_meshes', [id, new Uint32Array(meta.labels.map(l => l.value))]);
  const structs = r.meshes.map(m => {
    const l = meta.labels.find(x => x.value === m.value) || { name: String(m.value), color: [180, 180, 180] };
    const hemi = /left|\bl\b|_l$|lh/i.test(l.name) ? 'lh' : /right|\br\b|_r$|rh/i.test(l.name) ? 'rh' : 'midline';
    return { id: String(m.value), code: l.name, name: l.name, hemi, zone: meta.name, color: `rgb(${l.color.join(',')})`, pos: new Float32Array(m.pos), idx: new Uint32Array(m.idx), nrm: null,
      defaultVisible: /subthalamic|pallid|nigra|red nucleus/i.test(l.name), volumeMm3: 0 };
  });
  D.atlases[id] = { meta, structs, tracts: [], voxel: true };
  return D.atlases[id];
}
let catalog = null;
const sizeLbl = (kb) => kb > 1024 ? `${(kb / 1024).toFixed(1)} MB` : `${Math.round(kb)} KB`;
const cleanName = (n) => String(n || '').replace(' [Default]', '');
async function loadCatalog() {
  if (catalog) return catalog;
  catalog = (await (await fetch('dbs/atlases/catalog.json')).json()).atlases;
  const sel = $('dbs-atlas'), voxel = sel.innerHTML;
  const cats = [...new Set(catalog.map(a => a.category))];
  const opts = cats.map(c => `<optgroup label="${esc(c)}">` + catalog.filter(a => a.category === c).map(a =>
    `<option value="lib:${esc(a.slug)}">${esc(cleanName(a.name))} · ${sizeLbl(a.sizeKB)}</option>`).join('') + '</optgroup>').join('');
  sel.innerHTML = opts + voxel;
  $('dbs-overlay').innerHTML = '<option value="">add an overlay…</option>' + opts;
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
const atlasId = () => $('dbs-atlas').value;
const isLib = (id) => id.startsWith('lib:');
/** The labelling atlas as {structs, tracts, meta}. */
async function ensurePrimary() {
  const id = atlasId();
  const A = isLib(id) ? await ensureLib(id.slice(4)) : await ensureVoxelAtlas(id);
  D.atlasName = cleanName(isLib(id) ? A.meta.name : A.meta.name);
  $('dbs-atlas-out').innerHTML = kv('atlas', esc(D.atlasName)) + kv('contents', `${A.structs.length} structures${A.tracts.length ? ` · ${A.tracts.length} tracts` : ''}${A.meta.sizeKB ? ' · ' + sizeLbl(A.meta.sizeKB) : ''}${A.ms ? ' · ' + fmtMs(A.ms) : ''}`);
  return A;
}
const primary = () => { const id = atlasId(); return isLib(id) ? D.lib[id.slice(4)] : D.atlases[id]; };
const structKey = (slug, s) => `${slug}|${s.id}`;
const hemiTag = (s) => s.hemi === 'lh' ? ' L' : s.hemi === 'rh' ? ' R' : '';
const structName = (s) => s ? `${s.name}${hemiTag(s)}` : '';
const findStruct = (id) => primary()?.structs.find(s => s.id === id);
let shell = null;
async function ensureShell() {
  if (shell) return shell;
  const [j, b] = await Promise.all([fetch('dbs/mni_brain_shell.json').then(r => r.json()), getBytes('dbs/mni_brain_shell.bin')]);
  shell = { pos: new Float32Array(b.buffer, j.vOff, j.nVerts * 3), nrm: new Float32Array(b.buffer, j.nOff, j.nVerts * 3), idx: new Uint32Array(b.buffer, j.fOff, j.nFaces * 3) };
  return shell;
}

// ---------------------------------------------------------------- inputs
function resetResults() { D.norm = null; D.coreg = null; D.leads = []; D.orient = {}; D.regions = null; D.qc = { coreg: null, norm: null }; D.compare = null; D.vta = null; D.refine = { c: [...DEF_REFINE.c], d: [0, 0, 0], sigma: DEF_REFINE.sigma }; syncRefine(); refreshAll(); }
export async function useSessionT1() {
  const r = await job('DBS pre-op T1', () => eng.json('dbs_use_session_mri', []));
  D.pre = 'session T1'; D.normStripped = r.skull_stripped; D.hasAseg = !!r.has_segmentation; resetResults();
  $('dbs-pre-out').innerHTML = kv('pre-op', 'session T1') + kv('skull-stripped', r.skull_stripped ? 'yes (brainchop labels)' : '<b>no</b>: run segmentation on the MRI page first') + (D.hasAseg ? kv('QC structures', 'from the segmentation') : '');
}
export async function loadPre(file, brain = false) {
  const buf = new Uint8Array(await file.arrayBuffer());
  const r = await job('DBS pre-op T1', () => eng.json(brain ? 'dbs_load_preop_brain' : 'dbs_load_preop', [buf], null, [buf.buffer]));
  if (brain) { D.normStripped = true; D.norm = null; D.qc.norm = null; } else { D.pre = file.name; D.normStripped = false; D.hasAseg = false; resetResults(); }
  $('dbs-pre-out').innerHTML = (D.pre ? kv('pre-op', esc(D.pre)) : '') + (brain ? kv('skull-stripped', esc(file.name)) : '') + kv('grid', r.shape.join(' × '));
  refreshAll();
}
export async function loadAseg(file) {
  const buf = new Uint8Array(await file.arrayBuffer());
  const r = await job('DBS patient aseg', () => eng.json('dbs_load_preop_aseg', [buf], null, [buf.buffer]));
  D.hasAseg = true;
  $('dbs-pre-out').insertAdjacentHTML('beforeend', kv('aseg', `${esc(file.name)} · ${r.structures} structures`));
  D.qc.norm = null; refreshAll();
}
export async function loadPost(file) {
  const buf = new Uint8Array(await file.arrayBuffer());
  const mod = $('dbs-mod').value;
  let r = await job('DBS post-op image', () => eng.json('dbs_load_postop', [buf.slice(), mod !== 'mri'], null));
  const isCt = mod === 'ct' || (mod === 'auto' && r.looks_ct);
  if (mod === 'auto' && !isCt) r = await eng.json('dbs_load_postop', [buf, false]);
  D.post = file.name; D.isCt = isCt; D.coreg = null; D.leads = []; D.orient = {}; D.regions = null; D.qc.coreg = null;
  $('dbs-post-out').innerHTML = kv('post-op', esc(file.name)) + kv('modality', isCt ? 'CT' : 'MRI') + kv('grid', `${r.shape.join(' × ')} · ${r.spacing.map(v => v.toFixed(2)).join(' × ')} mm`);
  syncThreshold();
  document.dispatchEvent(new Event('inputs-changed'));
  refreshAll();
}

// ---------------------------------------------------------------- registration
async function installSynthMorph() {
  if (D.smReady) return;
  const buf = await job('SynthMorph model (51 MB)', () => getBytes('dbs/models/synthmorph_fp16.onnx'));
  await eng.json('dbs_install_synthmorph', [buf], null, [buf.buffer]);
  D.smReady = true;
}
export async function normalise(method = $('dbs-norm-m').value) {
  await ensureTemplate();
  if (method === 'synthmorph') await installSynthMorph();
  const r = await job(`DBS normalisation (${method})`, () => eng.json('dbs_normalize', [method, +$('dbs-grid').value || 48]));
  D.norm = r; D.normStripped = r.skull_stripped; D.qc.norm = null;
  if (!r.skull_stripped) toast('Normalised a T1 with the skull on: accuracy drops by several mm. Use a skull-stripped T1 (segment it on the MRI page).', true);
  if (D.leads.length) await refreshLeads();
  regOut(); markDone('dbs'); refreshAll();
  return r;
}
export async function coregister(method = $('dbs-coreg-m').value) {
  const r = await job(`DBS co-registration (${method})`, () => eng.json('dbs_coregister', [method, 40, $('dbs-bshift').checked]));
  D.coreg = r; D.leads = []; D.orient = {}; D.regions = null; D.qc.coreg = null; D.art = null;
  regOut(); refreshAll();
  return r;
}
function regOut() {
  const n = D.norm, c = D.coreg;
  $('dbs-reg-out').innerHTML = (c ? kv('post-op → pre-op', `${esc(c.method)} · NMI ${c.metric_before.toFixed(3)} → ${c.metric_after.toFixed(3)} · ${fmtMs(c.ms)}`) : '') +
    (n ? kv('pre-op → MNI', `${esc(n.method)} · ${fmtMs(n.ms)}${n.nonlinear ? ` · warp max ${n.max_disp_mm.toFixed(1)} mm` : ''}`) : '');
}
/** QC metrics of one registration (2 mm grid unless fine). */
export async function runQc(domain, fine = false) {
  if (domain === 'norm' && !D.norm) return null;
  if (domain === 'coreg' && !D.coreg) return null;
  await ensureQcAssets();
  const r = await job(`${domain === 'norm' ? 'Normalisation' : 'Co-registration'} QC`, () => eng.json('dbs_qc', [domain, 'mri', !!fine]));
  D.qc[domain] = r; renderQcCard(); renderFlow();
  return r;
}
export async function runAll() {
  if (!D.pre) await useSessionT1();
  if (D.post) await coregister();
  await normalise();
  if (D.post) {
    await detect();
    if (D.isCt) for (const l of D.leads) if (l.directional) { try { await orient(l.side, $('dbs-orm').value === 'xray' || $('dbs-orm').value === 'manual' ? 'template_ncc' : $('dbs-orm').value); } catch (e) { console.warn(e); } }
  }
  await Promise.all([runQc('coreg'), runQc('norm')].map(p => p.catch(e => console.warn(e))));
  focusLeads();
}
/** Run every engine, rank by QC, keep the current result until one is applied. */
export async function compareEngines() {
  await ensureTemplate(); await ensureQcAssets();
  const keep = await eng.json('dbs_export_state', []);
  const out = { coreg: [], norm: [] };
  if (D.post) for (const m of ['rigid', 'ants_syn', 'fireants', 'elastix']) {
    const r = await job(`co-registration ${m}`, () => eng.json('dbs_coregister', [m, 40, $('dbs-bshift').checked]));
    const q = await eng.json('dbs_qc', ['coreg', 'mri', false]);
    out.coreg.push({ id: m, ms: r.ms, nmi: q.nmi, residual: q.residual.magnitude_mm, status: q.status, q });
  }
  const nm = ['linear', 'ants_syn', 'fireants', 'elastix', ...(D.smReady ? ['synthmorph'] : [])];
  for (const m of nm) {
    const r = await job(`normalisation ${m}`, () => eng.json('dbs_normalize', [m, +$('dbs-grid').value || 48]));
    const q = await eng.json('dbs_qc', ['norm', 'mri', false]);
    out.norm.push({ id: m, ms: r.ms, dice: q.dice_mean, ncc: q.ncc_subcortex, residual: q.residual_subcortex.magnitude_mm, folding: q.jacobian.folding_pct, status: q.status, q, r });
  }
  out.coreg.sort((a, b) => b.nmi - a.nmi || a.residual - b.residual);
  out.norm.sort((a, b) => (b.dice ?? b.ncc) - (a.dice ?? a.ncc) || b.ncc - a.ncc);
  await eng.json('dbs_import_state', [JSON.stringify(keep)]);
  D.compare = out; renderCompare();
}
async function applyEngine(domain, id) {
  const row = D.compare?.[domain]?.find(r => r.id === id); if (!row) return;
  await eng.json('dbs_use_cached', [domain, id]);
  if (domain === 'norm') { D.norm = { ...row.r, method: id }; D.qc.norm = row.q; $('dbs-norm-m').value = id; }
  else { D.coreg = { method: id, metric_before: row.q.nmi_header, metric_after: row.q.nmi, ms: row.ms }; D.qc.coreg = row.q; $('dbs-coreg-m').value = id; }
  await refreshLeads(); regOut(); renderCompare(); refreshAll();
}
function renderCompare() {
  const C = D.compare, el = $('dbs-compare-out'); if (!C) { el.innerHTML = ''; return; }
  const mark = (dom, id) => (dom === 'norm' ? D.norm?.method : D.coreg?.method) === id ? ' class="cur"' : '';
  el.innerHTML = `<div class="dbs-cmp">
    ${C.coreg.length ? `<h5>Co-registration <small>ranked by NMI</small></h5><table><tr><th>engine</th><th>NMI</th><th>shift</th><th>ms</th><th></th></tr>${C.coreg.map((r, i) => `<tr data-d="coreg" data-id="${r.id}"${mark('coreg', r.id)}><td>${i === 0 ? '★ ' : ''}${r.id}</td><td>${r.nmi.toFixed(3)}</td><td>${r.residual.toFixed(2)}</td><td>${Math.round(r.ms)}</td><td>${qcBadge(r.status)}</td></tr>`).join('')}</table>` : ''}
    <h5>Normalisation <small>ranked by ${C.norm.some(r => r.dice != null) ? 'deep-structure Dice' : 'subcortical NCC'}</small></h5><table><tr><th>engine</th><th>Dice</th><th>NCC</th><th>shift</th><th>ms</th><th></th></tr>${C.norm.map((r, i) => `<tr data-d="norm" data-id="${r.id}"${mark('norm', r.id)}><td>${i === 0 ? '★ ' : ''}${r.id}</td><td>${r.dice != null ? r.dice.toFixed(3) : '–'}</td><td>${r.ncc.toFixed(3)}</td><td>${r.residual.toFixed(2)}</td><td>${Math.round(r.ms)}</td><td>${qcBadge(r.status)}</td></tr>`).join('')}</table>
    <button class="btn small primary wide" id="dbs-cmp-best">Apply the recommended pair</button><p class="hint">Click a row to use that engine. Shift = residual NMI shift (mm).</p></div>`;
  el.querySelectorAll('tr[data-id]').forEach(tr => tr.onclick = () => runBtn(null, () => applyEngine(tr.dataset.d, tr.dataset.id)));
  $('dbs-cmp-best').onclick = () => runBtn(null, async () => { if (C.coreg[0]) await applyEngine('coreg', C.coreg[0].id); await applyEngine('norm', C.norm[0].id); });
}

// ---------------------------------------------------------------- local refinement (Mini-WarpDrive)
function syncRefine() {
  const r = D.refine;
  [['dx', r.d[0], ' mm'], ['dy', r.d[1], ' mm'], ['dz', r.d[2], ' mm'], ['sig', r.sigma, ' mm']].forEach(([k, v, u]) => { const i = $('dbs-rf-' + k); i.value = v; i.nextElementSibling.textContent = (k === 'sig' ? v.toFixed(0) : v.toFixed(1)) + u; });
  $('dbs-rf-c').textContent = `centre: MNI ${r.c.map(v => v.toFixed(0)).join(', ')}`;
}
let refineTimer = null;
function refineChanged() {
  const r = D.refine;
  r.d = ['dx', 'dy', 'dz'].map(k => +$('dbs-rf-' + k).value); r.sigma = +$('dbs-rf-sig').value; syncRefine();
  clearTimeout(refineTimer);
  refineTimer = setTimeout(async () => {
    if (!D.norm) return;
    await eng.json('dbs_set_refine', [r.c, r.d, r.sigma]);
    D.qc.norm = null; await refreshLeads(); renderQcCard();
  }, 180);
}

// ---------------------------------------------------------------- electrodes
function syncThreshold() {
  const auto = $('dbs-thr-auto').checked, t = $('dbs-thr');
  if (D.isCt) { t.min = 1000; t.max = 3000; t.step = 50; if (+t.value < 1000) t.value = 2000; } else { t.min = 0.08; t.max = 0.5; t.step = 0.02; if (+t.value > 1) t.value = 0.25; }
  t.disabled = auto;
  $('dbs-thr-v').textContent = auto ? 'auto' : D.isCt ? `${t.value} HU` : (+t.value).toFixed(2);
}
export async function detect() {
  const thr = $('dbs-thr-auto').checked ? 0 : +$('dbs-thr').value;
  const r = await job('DBS electrodes', () => eng.json('dbs_detect_leads', [$('dbs-model').value, thr]));
  D.orient = {}; D.leads = r.leads; D.thr = r.threshold; D.enabled = { left: true, right: true };
  $('dbs-lead-out').innerHTML = kv('found', r.leads.length ? r.leads.map(l => `${l.side} (${l.length_mm.toFixed(0)} mm, ${l.robust ? 'straight run' : 'all points'})`).join(', ') : '<b>none</b>: check the threshold') + kv('artefact voxels', r.n_artifact) + kv('threshold', D.isCt ? `${r.threshold} HU` : r.threshold.toFixed(2)) + kv('time', fmtMs(r.ms));
  D.art = $('dbs-show-art').checked ? await eng.call('dbs_artifact_mni', []) : null;
  defaultStim();
  await labelContacts(); refreshAll();
}
export async function orient(side, method = $('dbs-orm').value) {
  const mk = +$('dbs-mk').value || 0;
  const o = await job(`DBS orientation (${side})`, () => eng.json('dbs_orientation_marker', [side, method, mk]));
  D.orient[side] = o; D.orSide = side;
  await refreshLeads();
  return o;
}
async function setRotation(side, deg) {
  deg = ((deg + 180) % 360 + 360) % 360 - 180;
  await eng.json('dbs_set_rotation', [side, deg]);
  await refreshLeads();
}
export async function refreshLeads() { D.leads = (await eng.json('dbs_leads', [])).leads; await labelContacts(); refreshAll(); }
async function labelContacts() {
  if (!D.leads.length || !D.norm) { D.regions = null; D.vta = null; return; }
  const id = atlasId();
  await ensurePrimary();
  if (isLib(id)) D.regions = primary().structs.length ? (await eng.json('dbs_mesh_regions', [id.slice(4), 2, 0])).contacts : null;
  else D.regions = (await eng.json('dbs_contact_regions', [id])).contacts.map(r => ({ ...r, inside: r.value ? [String(r.value)] : [], nearest: r.nearest ? { id: String(r.nearest), dist_mm: r.dist_mm } : null, near: [] }));
  await computeVta();
}
const leadOf = (side) => D.leads.find(l => l.side === side);
const modelOf = (name) => D.models.find(m => m.name === name);
const sub3 = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add3 = (a, b, s = 1) => [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s];
const norm3 = (a) => { const l = Math.hypot(...a) || 1; return a.map(x => x / l); };
const dist3 = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
/** ring/arc (FixeLead's trajectory angles) from a unit direction and back. */
const ringArc = (d) => [Math.atan2(d[2], d[1]) * 180 / Math.PI, Math.asin(Math.max(-1, Math.min(1, d[0]))) * 180 / Math.PI];
const dirOf = (ring, arc) => { const r = ring * Math.PI / 180, a = arc * Math.PI / 180; return norm3([Math.sin(a), Math.cos(r) * Math.cos(a), Math.sin(r) * Math.cos(a)]); };
/** Set a lead from an MNI tip and trajectory (mapped into pre-op space by the engine). */
async function setLeadMni(side, tipMni, dirMni, model, rotation) {
  const ent = add3(tipMni, dirMni, 40);
  const pre = (await eng.json('dbs_map_points', [[...tipMni, ...ent], 'mni', 'preop'])).points;
  await eng.json('dbs_set_lead_rot', [side, pre[0], pre[1], model, rotation ?? NaN]);
  await refreshLeads();
}
async function addManualLead(side) {
  if (!D.norm) return toast('Normalise the pre-op T1 first: manual leads are placed in MNI space.', true);
  const P = PRESETS[D.preset], m = D.models.find(x => x.name.startsWith(P.model)) || D.models[0];
  const [ring, arc] = P.ang;
  await setLeadMni(side, P.tips[side], dirOf(ring, side === 'left' ? arc : -arc), m.name, m.directional ? 0 : NaN);
  D.enabled[side] = true; D.editSide = side;
  const st = D.stim[side]; st.active = new Set(P.act.filter(n => leadOf(side)?.contacts.some(c => c.name === n))); st.amp = P.amp;
  await computeVta(); refreshAll();
}
function defaultStim() {
  for (const l of D.leads) {
    const st = D.stim[l.side];
    if (![...st.active].every(n => l.contacts.some(c => c.name === n)) || !st.active.size) {
      const lev1 = l.contacts.filter(c => c.level === 1).map(c => c.name);
      st.active = new Set(lev1.length ? lev1.slice(0, l.directional ? 2 : 1) : [l.contacts[0]?.name].filter(Boolean));
    }
  }
}

// ---------------------------------------------------------------- stimulation / VTA
/** VTA radius (mm) from amplitude: E-field point source, Kuncel 2008, Mädler & Coenen 2012 (as in Lead-DBS). */
export function vtaRadius(st, model = D.vtaModel, eThr = D.eThr) {
  if (model === 'fixed') return st.r;
  const R = Math.max(100, st.z || 1000);
  const I = st.unit === 'mA' ? st.amp / 1000 : st.amp / R; // A
  const U = st.unit === 'V' ? st.amp : st.amp / 1000 * R;  // V
  if (model === 'efield') return Math.sqrt(I / (4 * Math.PI * 0.2 * (eThr * 1000))) * 1000; // sigma 0.2 S/m, E in V/m
  if (model === 'kuncel') return U > 0.1 ? Math.sqrt((U - 0.1) / 0.22) : 0;
  const k1 = -1.0473, k3 = 0.2786, k4 = 0.0009856;
  const r = -(k4 * R - Math.sqrt(k4 * k4 * R * R + 2 * k1 * k4 * R + k1 * k1 + 4 * k3 * U) + k1) / (2 * k3);
  return Math.max(0, r);
}
function spheres() {
  const out = [];
  for (const l of D.leads) {
    if (!D.enabled[l.side]) continue;
    const st = D.stim[l.side]; if (!st.on) continue;
    const r = vtaRadius(st);
    for (const c of l.contacts) if (st.active.has(c.name) && c.mni && r > 0) out.push({ side: l.side, c: c.mni, r, contact: c.name });
  }
  return out;
}
async function computeVta() {
  const sp = spheres(), id = atlasId();
  D.vta = { spheres: sp, sides: [] };
  if (sp.length && isLib(id) && primary()?.structs.length) D.vta.sides = (await eng.json('dbs_vta', [id.slice(4), JSON.stringify(sp)])).sides;
  else if (sp.length) for (const s of SIDES) { const ss = sp.filter(x => x.side === s); if (ss.length) D.vta.sides.push({ side: s, volume_mm3: ss.reduce((a, x) => a + 4 / 3 * Math.PI * x.r ** 3, 0), hits: [] }); }
}

// ---------------------------------------------------------------- 3D: shaders and materials
const GLASS_VS = /* glsl */`
varying vec3 vN; varying vec3 vW;
void main() { vec4 w = modelMatrix * vec4(position, 1.0); vW = w.xyz; vN = normalize(mat3(modelMatrix) * normal); gl_Position = projectionMatrix * viewMatrix * w; }`;
const GLASS_FS = /* glsl */`
layout(location = 0) out highp vec4 pc_fragColor;
#define gl_FragColor pc_fragColor
uniform vec3 uColor; uniform vec3 uRim; uniform float uAlpha, uTime, uSel, uHov, uDim, uGrid, uGlow;
varying vec3 vN; varying vec3 vW;
void main() {
  vec3 N = normalize(vN); if (!gl_FrontFacing) N = -N;
  vec3 V = normalize(cameraPosition - vW);
  float ndv = clamp(dot(N, V), 0.0, 1.0), fres = pow(1.0 - ndv, 2.4);
  vec3 H = normalize(V + normalize(vec3(-0.35, 0.45, 0.85)));
  float dif = 0.4 + 0.6 * max(dot(N, normalize(V + vec3(0.0, 0.0, 0.5))), 0.0), spec = pow(max(dot(N, H), 0.0), 64.0);
  vec3 q = vW / max(uGrid, 1e-3); vec3 gw = abs(fract(q - 0.5) - 0.5) / max(fwidth(q), vec3(1e-4));
  float grid = uGrid > 0.0 ? 1.0 - min(min(gw.x, gw.z), 1.0) : 0.0;
  vec3 col = uColor * dif * 0.85 + uRim * fres * 0.55 + vec3(spec) * 0.35 + uColor * grid * 0.4 + uColor * uGlow;
  float a = uAlpha * (0.55 + 0.45 * dif) + fres * 0.32 * (0.4 + uAlpha) + grid * 0.1 + spec * 0.2;
  if (uHov > 0.5) { col += uColor * 0.5 + 0.06; a += 0.2; }
  if (uSel > 0.5) { float p = 0.75 + 0.25 * sin(uTime * 3.6); col = uColor * (0.55 + 0.55 * p) * dif + uRim * fres * 0.6 + vec3(spec) * 0.4; a = max(a, 0.9); }
  if (uDim > 0.5) { col *= 0.45; a *= 0.45; }
  gl_FragColor = vec4(col, clamp(a, 0.0, 1.0));
  #include <colorspace_fragment>
}`;
function glass(color, alpha, o = {}) {
  const c = new THREE.Color(color);
  return new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3, vertexShader: GLASS_VS, fragmentShader: GLASS_FS,
    uniforms: { uColor: { value: c }, uRim: { value: new THREE.Color(o.rim ?? 0x73b8ff) }, uAlpha: { value: alpha }, uTime: { value: 0 }, uSel: { value: 0 }, uHov: { value: 0 }, uDim: { value: 0 }, uGrid: { value: o.grid ?? 0 }, uGlow: { value: o.glow ?? 0 } },
    transparent: true, depthWrite: !!o.depthWrite, side: o.side ?? THREE.DoubleSide,
  });
}
const TRACT_VS = /* glsl */`
attribute float aT; varying float vT;
void main() { vT = aT; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`;
const TRACT_FS = /* glsl */`
uniform vec3 uColor; uniform float uTime, uOn, uFlow, uAlpha;
varying float vT;
void main() {
  float pulse = uFlow > 0.5 ? smoothstep(0.86, 1.0, fract(vT * 2.0 - uTime * 0.35)) : 0.0;
  vec3 col = uColor * (0.55 + 0.5 * uOn) + uColor * pulse * 1.6 * uOn;
  gl_FragColor = vec4(col, clamp(uAlpha * (0.25 + 0.6 * uOn) + pulse * 0.5 * uOn, 0.0, 1.0));
  #include <colorspace_fragment>
}`;

// ---------------------------------------------------------------- 3D: figure, bloom, animation
let scene = null, composer = null, bloom = null, OV = {};
const G = { structs: [], leadObjs: [], contactObjs: [], tractObjs: [], vtaObjs: [], handles: [], shell: null, slices: {} };
const f3d = fig3d($('f-dbs-3d'), {
  id: 'dbs-3d', section: 'dbs', title: 'DBS Studio', subtitle: 'glass brain in MNI152 space · click a lead, contact, structure or pathway', height: 760,
  ready: () => true,
  empty: '',
  hover(px, py) {
    const h = pickAt(px, py);
    setHover(h);
    if (!h) return null;
    return { html: tipHtml(h), text: entityName(h), anchor: { space: '3d', p: h.point } };
  },
  click(px, py, hit, fig, e) { if (D.adjust && dragging) return; select(pickAt(px, py), true); },
  leave() { setHover(null); },
  csv: () => contactsCsv(),
  json: () => exportData(),
});
scene = f3d.scene;
f3d.host.classList.add('explorer-fig', 'dbs-fig');
scene.camera.near = 0.5; scene.camera.far = 3000; scene.camera.updateProjectionMatrix();
scene.controls.autoRotateSpeed = 0.7;
(function setupComposer() {
  const r = scene.renderer;
  composer = new EffectComposer(r);
  composer.addPass(new RenderPass(scene.scene, scene.camera));
  bloom = new UnrealBloomPass(new THREE.Vector2(512, 512), 0.55, 0.45, 0.62);
  composer.addPass(bloom); composer.addPass(new OutputPass());
  const base = scene.draw.bind(scene);
  scene.draw = () => { if (D.fx && scene.el.clientWidth) composer.render(); else base(); };
  const rs = scene.resize.bind(scene);
  scene.resize = () => { rs(); const w = scene.el.clientWidth || 400, h = scene.el.clientHeight || 300; composer.setPixelRatio(r.getPixelRatio()); composer.setSize(w, h); };
  scene.resize();
  const c = document.createElement('canvas'); c.width = 16; c.height = 512;
  const g = c.getContext('2d'), gr = g.createLinearGradient(0, 0, 0, 512);
  gr.addColorStop(0, '#0d1a46'); gr.addColorStop(0.55, '#060b22'); gr.addColorStop(1, '#02040c');
  g.fillStyle = gr; g.fillRect(0, 0, 16, 512);
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; scene.scene.background = t;
})();
let flight = null; const t0 = performance.now();
function tick(now) {
  requestAnimationFrame(tick);
  if (!f3d.body.offsetParent) return;
  const t = (now - t0) / 1000;
  let live = !!D.sel || D.fx;
  const setT = (m) => { if (m.material?.uniforms?.uTime) m.material.uniforms.uTime.value = t; };
  if (live) { G.structs.forEach(setT); G.tractObjs.forEach(setT); G.vtaObjs.forEach(setT); if (G.shell) setT(G.shell); }
  if (D.fx) for (const o of G.contactObjs) if (o.userData.active) { const p = 0.8 + 0.6 * (0.5 + 0.5 * Math.sin(t * 4 + o.userData.phase)); o.material.emissiveIntensity = p; }
  for (const o of G.vtaObjs) o.material.uniforms.uGlow.value = D.fx ? 0.08 + 0.06 * Math.sin(t * 2.2 + o.userData.phase) : 0.05;
  if (flight) {
    const u = Math.min(1, (now - flight.t0) / flight.ms), e = u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
    scene.camera.position.lerpVectors(flight.p0, flight.p1, e); scene.controls.target.lerpVectors(flight.c0, flight.c1, e);
    if (u >= 1) flight = null; live = true;
  }
  if (scene.controls.autoRotate) live = true;
  if (live) scene.dirty = true;
}
requestAnimationFrame(tick);
function flyTo(target, pos, ms = 900) {
  const c1 = new THREE.Vector3(...target), p1 = pos ? new THREE.Vector3(...pos) : c1.clone().add(scene.camera.position.clone().sub(scene.controls.target).setLength(Math.min(160, scene.camera.position.distanceTo(scene.controls.target))));
  flight = { t0: performance.now(), ms: reduced ? 1 : ms, p0: scene.camera.position.clone(), c0: scene.controls.target.clone(), c1, p1 };
}
const CAMS = { ant: [0, 1, 0.15], post: [0, -1, 0.15], left: [-1, 0, 0.1], right: [1, 0, 0.1], sup: [0, -0.02, 1], inf: [0, 0.02, -1], obl: [-0.75, -0.55, 0.42] };
function camView(k) {
  const tgt = PRESETS[D.preset].target, d = 190, v = CAMS[k];
  if (k === 'focus') return focusLeads();
  const n = norm3(v);
  flyTo(tgt, add3(tgt, n, d));
}
function focusLeads() {
  const tips = D.leads.filter(l => D.enabled[l.side] && l.tip.mni).map(l => l.tip.mni);
  const sel = D.sel?.kind === 'contact' ? D.sel.p : null;
  const c = sel || (tips.length ? tips.reduce((a, p) => add3(a, p, 1 / tips.length), [0, 0, 0]) : PRESETS[D.preset].target);
  const dir = norm3(sub3([scene.camera.position.x, scene.camera.position.y, scene.camera.position.z], [scene.controls.target.x, scene.controls.target.y, scene.controls.target.z]));
  flyTo(c, add3(c, dir, sel ? 110 : 250));
}

// ---------------------------------------------------------------- 3D: building the scene
function visibleSet(A, slug) {
  const near = new Set();
  for (const r of D.regions || []) { r.inside?.forEach(i => near.add(i)); r.near?.forEach(i => near.add(i)); if (r.nearest) near.add(r.nearest.id); }
  for (const s of D.vta?.sides || []) s.hits?.forEach(h => near.add(h.id));
  const P = PRESETS[D.preset], codes = new Set(P.codes), anyCode = A.structs.some(s => codes.has(s.code));
  const hemiOk = (s) => s.hemi === 'lh' ? D.hemi.lh : s.hemi === 'rh' ? D.hemi.rh : D.hemi.mid;
  const vis = new Set();
  for (const s of A.structs) {
    if (!hemiOk(s)) continue;
    const key = structKey(slug, s);
    const on = D.visMode === 'all' ? true : D.visMode === 'custom' ? D.custom.has(key) : (near.has(s.id) || (anyCode ? codes.has(s.code) : s.defaultVisible));
    if (on) vis.add(s.id);
  }
  return { vis, near };
}
function buildStructs(root) {
  G.structs = [];
  const id = atlasId(), A = primary(); if (!A) return;
  const slug = isLib(id) ? id.slice(4) : id;
  const { vis, near } = visibleSet(A, slug);
  const addSet = (A2, slug2, visIds, overlay) => {
    for (const s of A2.structs) {
      if (!visIds.has(s.id)) continue;
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.BufferAttribute(s.pos, 3)); g.setIndex(new THREE.BufferAttribute(s.idx, 1));
      if (s.nrm) g.setAttribute('normal', new THREE.BufferAttribute(s.nrm, 3)); else g.computeVertexNormals();
      const big = (s.volumeMm3 || 0) > 3000;
      const alpha = D.op.atlas * (big ? 0.35 : near.has(s.id) && !overlay ? 1.05 : 0.75) * (overlay ? 0.7 : 1);
      const m = new THREE.Mesh(g, glass(s.color || '#9ab', alpha, { depthWrite: false }));
      m.renderOrder = big ? 1 : 2;
      m.userData = { kind: 'struct', slug: slug2, id: s.id, s, overlay };
      root.add(m); G.structs.push(m);
    }
  };
  addSet(A, slug, vis, false);
  for (const ov of D.overlays) {
    const L = D.lib[ov]; if (!L || ov === slug) continue;
    const v2 = visibleSet(L, ov).vis; addSet(L, ov, D.visMode === 'targets' ? new Set(L.structs.filter(s => s.defaultVisible || v2.has(s.id)).map(s => s.id)) : v2, true);
  }
}
function segArc(center, dir, sdir, r, len, color, width = 100) {
  const g = new THREE.CylinderGeometry(r, r, len, 24, 1, false, 0, width * Math.PI / 180);
  const q = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), new THREE.Vector3(...dir));
  const sl = new THREE.Vector3(...sdir).applyQuaternion(q.clone().invert());
  const th = Math.atan2(sl.x, sl.z) - width / 2 * Math.PI / 180;
  g.rotateY(th);
  const m = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ color, metalness: 0.6, roughness: 0.28, emissive: color, emissiveIntensity: 0.15, side: THREE.DoubleSide }));
  m.quaternion.copy(q); m.position.set(...center);
  return m;
}
function cyl(a, b, r, mat) {
  const A = new THREE.Vector3(...a), B = new THREE.Vector3(...b), len = A.distanceTo(B);
  const m = new THREE.Mesh(new THREE.CylinderGeometry(r, r, len, 24, 1, false), mat);
  m.position.copy(A.clone().add(B).multiplyScalar(0.5));
  m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), B.clone().sub(A).normalize());
  return m;
}
function buildLeads(root) {
  G.leadObjs = []; G.contactObjs = [];
  for (const l of D.leads) {
    if (!D.enabled[l.side] || !l.tip.mni) continue;
    const model = modelOf(l.model) || { radius: 0.65, contact_len: 1.5, levels: ['r', 'r', 'r', 'r'], offsets: [2.25, 4.25, 6.25, 8.25], marker_mm: 0 };
    const tip = l.tip.mni, ent = l.entry.mni, dir = norm3(sub3(ent, tip)), col = SIDE_COL[l.side];
    const shaftMat = new THREE.MeshStandardMaterial({ color: 0xc9d3e6, metalness: 0.35, roughness: 0.35, transparent: true, opacity: 0.92 });
    const shaft = cyl(add3(tip, dir, 0.6), ent, model.radius * 0.97, shaftMat);
    shaft.userData = { kind: 'lead', side: l.side }; root.add(shaft); G.leadObjs.push(shaft);
    const cap = new THREE.Mesh(new THREE.SphereGeometry(model.radius * 0.97, 20, 12), shaftMat); cap.position.set(...add3(tip, dir, 0.6)); cap.userData = { kind: 'lead', side: l.side }; root.add(cap); G.leadObjs.push(cap);
    const st = D.stim[l.side];
    l.contacts.forEach((c, k) => {
      if (!c.mni) return;
      const act = st.on && st.active.has(c.name);
      const base = act ? col : new THREE.Color(0xe7c46a);
      let o;
      const levC = add3(tip, dir, model.offsets[c.level]);
      if (model.levels[c.level] === 's') {
        const sd = norm3(sub3(c.mni, levC));
        const pdir = norm3(sub3(sd, dir.map(x => x * (sd[0] * dir[0] + sd[1] * dir[1] + sd[2] * dir[2]))));
        o = segArc(levC, dir, pdir, model.radius * 1.04, model.contact_len, base);
      } else {
        o = cyl(add3(levC, dir, -model.contact_len / 2), add3(levC, dir, model.contact_len / 2), model.radius * 1.05,
          new THREE.MeshStandardMaterial({ color: base, metalness: 0.65, roughness: 0.25, emissive: base, emissiveIntensity: 0.15 }));
      }
      if (act) o.material.emissiveIntensity = 1.0;
      o.userData = { kind: 'contact', side: l.side, name: c.name, active: act, phase: k * 0.7 };
      root.add(o); G.contactObjs.push(o);
    });
    // orientation marker band (directional leads): a C-shaped band opening opposite segment A
    if (l.directional && model.marker_mm > 0 && l.rotation_deg != null) {
      const seg = l.contacts.find(c => c.name === '1a');
      if (seg?.mni) {
        const lev = add3(tip, dir, model.offsets[1]);
        const sd = norm3(sub3(seg.mni, lev));
        const mc = add3(tip, dir, model.marker_mm);
        const m = segArc(mc, dir, sd, model.radius * 1.03, 1.2, new THREE.Color(0xffd24a), 220);
        m.userData = { kind: 'lead', side: l.side, marker: true }; root.add(m); G.leadObjs.push(m);
      }
    }
    if (D.adjust && D.editSide === l.side) buildHandles(root, l);
  }
}
function buildVta(root) {
  G.vtaObjs = [];
  if (!D.layers.vta) return;
  (D.vta?.spheres || []).forEach((s, i) => {
    const m = new THREE.Mesh(new THREE.SphereGeometry(s.r, 40, 28), glass(SIDE_HEX[s.side], 0.12, { rim: SIDE_HEX[s.side], glow: 0.08 }));
    m.position.set(...s.c); m.renderOrder = 4; m.userData = { kind: 'vta', side: s.side, contact: s.contact, phase: i };
    root.add(m); G.vtaObjs.push(m);
  });
}
function tractHits(T) {
  const sp = D.vta?.spheres || [];
  const out = [];
  for (const t of T) {
    const n = t.nPts, lines = [];
    for (let i = 0; i < t.nLines; i++) {
      let hit = false;
      for (let j = 0; j < n && !hit; j++) {
        const a = (i * n + j) * 3, x = t.xyz[a], y = t.xyz[a + 1], z = t.xyz[a + 2];
        for (const s of sp) if ((x - s.c[0]) ** 2 + (y - s.c[1]) ** 2 + (z - s.c[2]) ** 2 <= s.r * s.r) { hit = true; break; }
      }
      if (hit) lines.push(i);
    }
    out.push({ t, lines, pct: 100 * lines.length / t.nLines });
  }
  return out;
}
function buildTracts(root) {
  G.tractObjs = [];
  const A = primary(); if (!A?.tracts?.length || D.tractMode === 'off' || !D.layers.tracts) return;
  D.tractGroups ??= new Set(A.tracts.map(t => t.group));
  const T = A.tracts.filter(t => D.tractGroups.has(t.group) && (t.hemi === 'lh' ? D.hemi.lh : t.hemi === 'rh' ? D.hemi.rh : D.hemi.mid));
  D.tractHits = tractHits(A.tracts);
  const hitOf = new Map(D.tractHits.map(h => [h.t.id, h]));
  for (const t of T) {
    const h = hitOf.get(t.id), act = new Set(h?.lines || []);
    const lines = D.tractMode === 'all' ? [...Array(t.nLines).keys()] : [...act];
    if (!lines.length) continue;
    const n = t.nPts, segs = new Float32Array(lines.length * (n - 1) * 6), tt = new Float32Array(lines.length * (n - 1) * 2), on = new Float32Array(lines.length * (n - 1) * 2);
    let o = 0, q = 0;
    for (const i of lines) for (let j = 0; j < n - 1; j++) {
      const a = (i * n + j) * 3;
      for (let k = 0; k < 6; k++) segs[o++] = t.xyz[a + k];
      tt[q] = j / (n - 1); tt[q + 1] = (j + 1) / (n - 1); on[q] = on[q + 1] = act.has(i) ? 1 : 0; q += 2;
    }
    const geo = new THREE.BufferGeometry(); geo.setAttribute('position', new THREE.BufferAttribute(segs, 3)); geo.setAttribute('aT', new THREE.BufferAttribute(tt, 1));
    const anyAct = act.size > 0;
    const mat = new THREE.ShaderMaterial({ vertexShader: TRACT_VS, fragmentShader: TRACT_FS, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
      uniforms: { uColor: { value: new THREE.Color(t.color || '#88ccff') }, uTime: { value: 0 }, uOn: { value: anyAct ? 1 : 0 }, uFlow: { value: D.fx ? 1 : 0 }, uAlpha: { value: anyAct ? 0.75 : 0.28 } } });
    const ls = new THREE.LineSegments(geo, mat); ls.renderOrder = 5;
    ls.userData = { kind: 'tract', t, pct: h?.pct || 0 };
    root.add(ls); G.tractObjs.push(ls);
  }
}
function buildArtifact(root) {
  if (!D.art || !D.layers.art || !$('dbs-show-art').checked) return;
  const geo = new THREE.BufferGeometry(); geo.setAttribute('position', new THREE.BufferAttribute(D.art, 3));
  root.add(new THREE.Points(geo, new THREE.PointsMaterial({ color: 0xfff2a8, size: 0.5, transparent: true, opacity: 0.32, depthWrite: false })));
}
function buildShell(root) {
  G.shell = null;
  if (!shell || !D.layers.brain || D.op.brain <= 0) return;
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(shell.pos, 3)); g.setIndex(new THREE.BufferAttribute(shell.idx, 1)); g.setAttribute('normal', new THREE.BufferAttribute(shell.nrm, 3));
  const m = new THREE.Mesh(g, glass('#7ea7ff', D.op.brain * 0.8, { grid: 7, side: THREE.FrontSide }));
  m.renderOrder = 6; m.userData = { kind: 'shell' };
  root.add(m); G.shell = m;
}
/** Orthogonal slice planes of the 1 mm template through the selection (or the target). */
function buildSlices(root) {
  G.slices = {};
  if (!D.tpl || !(D.layers.ax || D.layers.cor || D.layers.sag)) return;
  const V = D.tpl, [nx, ny, nz] = V.dims, a = V.affine, tips = D.leads.filter(l => l.tip.mni).map(l => l.tip.mni);
  const p = selPoint() || (tips.length ? tips.reduce((s, q) => add3(s, q, 1 / tips.length), [0, 0, 0]) : PRESETS[D.preset].target);
  const ijk = [(p[0] - a[0][3]) / a[0][0], (p[1] - a[1][3]) / a[1][1], (p[2] - a[2][3]) / a[2][2]].map(Math.round);
  const mk = (w, h, f, plane) => {
    const data = new Uint8Array(w * h * 4);
    for (let v = 0; v < h; v++) for (let u = 0; u < w; u++) { const g = f(u, v), o = (v * w + u) * 4; data[o] = data[o + 1] = data[o + 2] = g * 0.62; data[o + 3] = g > 6 ? 255 : 0; }
    const tex = new THREE.DataTexture(data, w, h, THREE.RGBAFormat); tex.needsUpdate = true; tex.magFilter = THREE.LinearFilter; tex.colorSpace = THREE.SRGBColorSpace;
    const m = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), new THREE.MeshBasicMaterial({ map: tex, side: THREE.DoubleSide, alphaTest: 0.5 }));
    m.renderOrder = 0; m.userData = { kind: 'slice', plane }; return m;
  };
  const at = (i, j, k) => (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz) ? 0 : V.data[i + nx * (j + ny * k)];
  const x0 = a[0][3], y0 = a[1][3], z0 = a[2][3];
  if (D.layers.ax) { const m = mk(nx, ny, (u, v) => at(u, v, ijk[2]), 'ax'); m.scale.set(nx, ny, 1); m.position.set(x0 + nx / 2, y0 + ny / 2, p[2]); root.add(m); G.slices.ax = m; }
  if (D.layers.cor) { const m = mk(nx, nz, (u, v) => at(u, ijk[1], v), 'cor'); m.scale.set(nx, nz, 1); m.rotation.x = Math.PI / 2; m.position.set(x0 + nx / 2, p[1], z0 + nz / 2); root.add(m); G.slices.cor = m; }
  if (D.layers.sag) { const m = mk(ny, nz, (u, v) => at(ijk[0], u, v), 'sag'); m.scale.set(ny, nz, 1); m.rotation.set(Math.PI / 2, Math.PI / 2, 0); m.position.set(p[0], y0 + ny / 2, z0 + nz / 2); root.add(m); G.slices.sag = m; }
}
function selPoint() {
  const s = D.sel; if (!s) return null;
  if (s.kind === 'contact' || s.kind === 'lead') return s.p;
  if (s.kind === 'struct') return s.s.centroid || s.point;
  return s.point || null;
}
function redraw3d() {
  const root = new THREE.Group();
  buildShell(root);
  if (D.layers.atlas) buildStructs(root); else G.structs = [];
  buildTracts(root);
  if (D.layers.leads) buildLeads(root); else { G.leadObjs = []; G.contactObjs = []; G.handles = []; }
  buildVta(root);
  buildArtifact(root);
  buildSlices(root);
  scene.set('dbs', root);
  applySelectionUniforms();
  if (!f3d._framed) { const P = PRESETS[D.preset]; scene.camera.position.set(P.target[0] - 160, P.target[1] - 130, P.target[2] + 95); scene.controls.target.set(...P.target); scene.controls.update(); f3d._framed = true; }
  drawLegend(); refreshOverlayState();
  scene.dirty = true;
}

// ---------------------------------------------------------------- 3D: picking, hover, selection, info
function pickAt(px, py) {
  const small = [...G.contactObjs, ...G.leadObjs, ...G.handles];
  if (small.length) { const h = scene.pick(px, py, small); if (h) return entityFromObj(h.object, h.point); }
  if (G.structs.length) { const h = scene.pick(px, py, G.structs); if (h) return entityFromObj(h.object, h.point); }
  if (G.vtaObjs.length) { const h = scene.pick(px, py, G.vtaObjs); if (h) return entityFromObj(h.object, h.point); }
  if (G.tractObjs.length) {
    const w = scene.el.clientWidth, hh = scene.el.clientHeight, ray = new THREE.Raycaster();
    ray.params.Line.threshold = 0.9;
    ray.setFromCamera(new THREE.Vector2(px / w * 2 - 1, -(py / hh) * 2 + 1), scene.camera);
    const hit = ray.intersectObjects(G.tractObjs, false)[0];
    if (hit) return entityFromObj(hit.object, [hit.point.x, hit.point.y, hit.point.z]);
  }
  return null;
}
function entityFromObj(o, point) {
  const u = o.userData;
  if (u.kind === 'contact') { const c = leadOf(u.side)?.contacts.find(x => x.name === u.name); return { kind: 'contact', side: u.side, name: u.name, p: c?.mni || point, point, obj: o }; }
  if (u.kind === 'lead') return { kind: 'lead', side: u.side, p: leadOf(u.side)?.tip.mni || point, point, obj: o };
  if (u.kind === 'handle') return { kind: 'handle', side: u.side, which: u.which, point, obj: o };
  if (u.kind === 'struct') return { kind: 'struct', slug: u.slug, id: u.id, s: u.s, overlay: u.overlay, point, obj: o };
  if (u.kind === 'vta') return { kind: 'vta', side: u.side, contact: u.contact, point, obj: o };
  if (u.kind === 'tract') return { kind: 'tract', t: u.t, pct: u.pct, point, obj: o };
  return null;
}
const sideName = (s) => s === 'left' ? 'Left' : 'Right';
function entityName(h) {
  if (!h) return '';
  if (h.kind === 'contact') return `${sideName(h.side)} lead · contact ${h.name}`;
  if (h.kind === 'lead') return `${sideName(h.side)} lead`;
  if (h.kind === 'struct') return structName(h.s);
  if (h.kind === 'vta') return `${sideName(h.side)} VTA`;
  if (h.kind === 'tract') return h.t.name;
  if (h.kind === 'handle') return h.which === 'tip' ? 'drag: move the lead' : 'drag: tilt the trajectory';
  return '';
}
function tipHtml(h) {
  const n = esc(entityName(h));
  if (h.kind === 'contact') { const reg = regionOf(h.side, h.name); return `<b>${n}</b><br>MNI ${h.p.map(v => v.toFixed(1)).join(', ')}${reg ? '<br>' + esc(regionText(reg)) : ''}`; }
  if (h.kind === 'struct') return `<span class="sw" style="background:${esc(h.s.color || '#9ab')}"></span><b>${n}</b><br>${esc(h.s.zone || '')}${h.overlay ? ' · overlay' : ''}`;
  if (h.kind === 'tract') return `<b>${n}</b><br>${esc(h.t.group || '')} · ${h.pct.toFixed(0)}% recruited`;
  return `<b>${n}</b>`;
}
function setHover(h) {
  const prev = D.hov?.obj; D.hov = h;
  if (prev && prev.material?.uniforms?.uHov) prev.material.uniforms.uHov.value = 0;
  if (h?.obj?.material?.uniforms?.uHov) h.obj.material.uniforms.uHov.value = 1;
  scene.dirty = true;
}
function applySelectionUniforms() {
  const s = D.sel;
  for (const m of G.structs) {
    const on = s?.kind === 'struct' && m.userData.id === s.id && m.userData.slug === s.slug;
    m.material.uniforms.uSel.value = on ? 1 : 0;
    m.material.uniforms.uDim.value = s?.kind === 'struct' && !on ? 1 : 0;
  }
  for (const o of G.contactObjs) { const on = s?.kind === 'contact' && o.userData.side === s.side && o.userData.name === s.name; o.scale.setScalar(on ? 1.25 : 1); if (on && !o.userData.active) o.material.emissiveIntensity = 0.6; }
}
function select(h, fly = false) {
  if (h?.kind === 'handle') return;
  D.sel = h && h.kind !== 'shell' ? { ...h, obj: undefined } : null;
  if (D.sel?.kind === 'contact' || D.sel?.kind === 'lead') { D.editSide = D.sel.side; D.stimSide = D.sel.side; D.orSide = D.sel.side; }
  applySelectionUniforms();
  if (fly && D.sel) { const p = selPoint(); if (p) flyTo(p, null, 700); }
  if (D.layers.ax || D.layers.cor || D.layers.sag) redraw3d();
  renderInfo(); renderLeadEditor(); renderStim(); renderOrient();
  scene.dirty = true;
}
function regionOf(side, name) { return D.regions?.find(r => r.side === side && r.contact === name); }
function regionText(reg) {
  if (!reg) return '';
  if (reg.inside?.length) return reg.inside.map(i => structName(findStruct(i)) || i).join(' / ');
  return reg.nearest ? `near ${structName(findStruct(reg.nearest.id)) || reg.nearest.id} (${reg.nearest.dist_mm.toFixed(1)} mm)` : 'outside the atlas structures';
}
/** Nearest surface points of the k closest structures to p (mesh vertices). */
function nearestStructs(p, k = 5) {
  const A = primary(); if (!A) return [];
  const best = [];
  for (const s of A.structs) {
    if (s.bbox) { const b = s.bbox; const dx = Math.max(b[0][0] - p[0], 0, p[0] - b[1][0]), dy = Math.max(b[0][1] - p[1], 0, p[1] - b[1][1]), dz = Math.max(b[0][2] - p[2], 0, p[2] - b[1][2]); if (best.length >= k && dx * dx + dy * dy + dz * dz >= best[best.length - 1].d2) continue; }
    const a = s.pos, step = a.length > 9000 ? 6 : 3;
    let m = Infinity, q = null;
    for (let i = 0; i < a.length; i += step) { const d = (a[i] - p[0]) ** 2 + (a[i + 1] - p[1]) ** 2 + (a[i + 2] - p[2]) ** 2; if (d < m) { m = d; q = [a[i], a[i + 1], a[i + 2]]; } }
    if (best.length < k || m < best[best.length - 1].d2) { best.push({ s, d2: m, q }); best.sort((x, y) => x.d2 - y.d2); if (best.length > k) best.length = k; }
  }
  return best.map(b => ({ ...b, d: Math.sqrt(b.d2) }));
}
const row = (k, v) => `<div class="ex-kv"><span>${k}</span><b>${v}</b></div>`;
const mm = (p) => p ? p.map(x => x.toFixed(1)).join(', ') : '–';
function head(title, sub, color, kind) {
  return `<div class="ex-head"><span class="ex-dot" style="color:${color};background:${color}"></span><div><div class="ex-kind">${kind}</div><h3>${esc(title)}</h3><p>${sub}</p></div><button class="ex-x" data-act="close" title="Close">×</button></div>`;
}
function renderInfo() {
  const el = OV.info; if (!el) return;
  const s = D.sel;
  el.classList.toggle('on', !!s);
  if (!s) { el.innerHTML = ''; return; }
  if (s.kind === 'contact') el.innerHTML = contactInfo(s);
  else if (s.kind === 'lead') el.innerHTML = leadInfo(s.side);
  else if (s.kind === 'struct') el.innerHTML = structInfo(s);
  else if (s.kind === 'vta') el.innerHTML = vtaInfo(s.side);
  else if (s.kind === 'tract') el.innerHTML = tractInfo(s);
}
function contactInfo(s) {
  const l = leadOf(s.side), c = l?.contacts.find(x => x.name === s.name); if (!c) return '';
  const reg = regionOf(s.side, s.name), st = D.stim[s.side], act = st.active.has(c.name);
  const near = c.mni ? nearestStructs(c.mni, 6) : [];
  const vt = D.vta?.sides.find(x => x.side === s.side);
  return head(`Contact ${c.name}`, `${sideName(s.side)} lead · ${esc(l.model)} · level ${c.level}`, SIDE_HEX[s.side], act ? 'active contact' : 'contact') +
    `<section><h4>Position</h4>${row('MNI (mm)', mm(c.mni))}${row('pre-op (mm)', mm(c.preop))}${c.postop ? row('post-op (mm)', mm(c.postop)) : ''}${row('atlas', esc(regionText(reg)))}</section>
     <section><h4>Nearest structures <small>${esc(D.atlasName)}</small></h4><ul class="ex-links">${near.map(n => `<li data-go="struct:${esc(n.s.id)}"><span class="sw" style="background:${esc(n.s.color || '#9ab')}"></span><span class="nm">${esc(structName(n.s))}</span><em>${reg?.inside?.includes(n.s.id) ? 'inside' : n.d.toFixed(1) + ' mm'}</em></li>`).join('')}</ul></section>
     <section><h4>Stimulation</h4>${row('state', act ? `<span class="ex-tag ok">active</span>` : '<span class="ex-tag">off</span>')}${act ? row('VTA radius', vtaRadius(st).toFixed(2) + ' mm') + row('lead VTA', vt ? vt.volume_mm3.toFixed(0) + ' mm³' : '–') : ''}
     <div class="ex-btns"><button data-act="toggle-contact">${act ? 'Deactivate' : 'Activate'}</button><button data-act="focus">Focus</button><button data-act="refine-here">WarpDrive centre</button></div></section>`;
}
function leadInfo(side) {
  const l = leadOf(side); if (!l) return '';
  const o = D.orient[side];
  return head(`${sideName(side)} lead`, esc(l.model), SIDE_HEX[side], 'electrode') +
    `<section><h4>Trajectory</h4>${row('tip MNI', mm(l.tip.mni))}${row('tip pre-op', mm(l.tip.preop))}${row('ring / arc', `${l.ring_deg.toFixed(1)}° / ${l.arc_deg.toFixed(1)}°`)}${row('artefact', l.n_points ? `${l.length_mm.toFixed(0)} mm · ${l.robust ? 'straight run (RANSAC)' : 'all points (PCA)'}` : 'placed manually')}</section>
     <section><h4>Orientation</h4>${l.directional ? row('segment A', l.rotation_deg != null ? `${l.rotation_deg.toFixed(1)}°` : 'not estimated') + (o ? row('method', esc(o.method)) + row('confidence', `${o.confidence} · ±${o.uncertainty_deg.toFixed(1)}°`) : '') : '<p class="ex-note">Ring contacts only.</p>'}</section>
     <section><h4>Contacts</h4><ul class="ex-links">${l.contacts.map(c => `<li data-go="contact:${side}:${esc(c.name)}"><span class="sw" style="background:${D.stim[side].active.has(c.name) ? SIDE_HEX[side] : '#e7c46a'}"></span><span class="nm">${esc(c.name)} · ${esc(regionText(regionOf(side, c.name)))}</span></li>`).join('')}</ul>
     <div class="ex-btns"><button data-act="edit">Edit lead</button><button data-act="adjust">${D.adjust ? 'Stop adjusting' : 'Adjust in 3D'}</button><button data-act="focus">Focus</button></div></section>`;
}
function structInfo(s) {
  const st = s.s;
  const rows = [];
  for (const l of D.leads) for (const c of l.contacts) {
    if (!c.mni) continue;
    const reg = regionOf(l.side, c.name);
    const inside = reg?.inside?.includes(st.id);
    let d = null;
    if (!inside) { const a = st.pos, step = a.length > 9000 ? 6 : 3; let m = Infinity; for (let i = 0; i < a.length; i += step) m = Math.min(m, (a[i] - c.mni[0]) ** 2 + (a[i + 1] - c.mni[1]) ** 2 + (a[i + 2] - c.mni[2]) ** 2); d = Math.sqrt(m); }
    rows.push({ l, c, inside, d });
  }
  rows.sort((a, b) => (a.inside ? -1 : a.d) - (b.inside ? -1 : b.d));
  const ov = D.vta?.sides.flatMap(x => x.hits.filter(h => h.id === st.id).map(h => ({ side: x.side, ...h }))) || [];
  return head(structName(st), `${esc(st.zone || '')}${s.overlay ? ' · overlay ' + esc(cleanName(D.lib[s.slug]?.meta.name)) : ' · ' + esc(D.atlasName)}`, st.color || '#9ab', 'structure') +
    `<section><h4>Anatomy</h4>${row('code', esc(st.code || st.id))}${st.volumeMm3 ? row('volume', st.volumeMm3.toFixed(0) + ' mm³') : ''}${st.centroid ? row('centroid MNI', mm(st.centroid)) : ''}${row('hemisphere', st.hemi === 'lh' ? 'left' : st.hemi === 'rh' ? 'right' : 'midline')}</section>
     ${ov.length ? `<section><h4>Stimulation overlap</h4>${ov.map(o => row(sideName(o.side) + ' VTA', `${o.mm3.toFixed(1)} mm³ · ${o.pct_structure.toFixed(1)}% of structure`)).join('')}</section>` : ''}
     ${rows.length ? `<section><h4>Contacts</h4><ul class="ex-links">${rows.slice(0, 8).map(r => `<li data-go="contact:${r.l.side}:${esc(r.c.name)}"><span class="sw" style="background:${SIDE_HEX[r.l.side]}"></span><span class="nm">${sideName(r.l.side)} ${esc(r.c.name)}</span><em>${r.inside ? 'inside' : r.d.toFixed(1) + ' mm'}</em></li>`).join('')}</ul></section>` : ''}
     <div class="ex-btns"><button data-act="hide-struct">Hide</button><button data-act="focus">Focus</button><button data-act="refine-here">WarpDrive centre</button></div>`;
}
function vtaInfo(side) {
  const v = D.vta?.sides.find(x => x.side === side), st = D.stim[side];
  return head(`${sideName(side)} VTA`, `${[...st.active].join(', ') || 'no active contact'} · ${st.amp} ${st.unit}`, SIDE_HEX[side], 'volume of tissue activated') +
    `<section>${row('model', esc($('dbs-vta-model').selectedOptions[0]?.text || D.vtaModel))}${row('radius', vtaRadius(st).toFixed(2) + ' mm')}${row('volume (union)', v ? v.volume_mm3.toFixed(0) + ' mm³' : '–')}</section>
     <section><h4>Structures reached</h4><ul class="ex-links">${(v?.hits || []).slice(0, 12).map(h => { const s = findStruct(h.id); return `<li data-go="struct:${esc(h.id)}"><span class="sw" style="background:${esc(s?.color || '#9ab')}"></span><span class="nm">${esc(structName(s) || h.id)}</span><i style="width:${Math.min(60, h.pct_vta * 0.6).toFixed(0)}px"></i><em>${h.pct_vta.toFixed(0)}%</em></li>`; }).join('') || '<li class="ex-empty">none</li>'}</ul></section>`;
}
function tractInfo(s) {
  const t = s.t;
  return head(t.name, `${esc(t.group || '')} · ${t.hemi === 'lh' ? 'left' : t.hemi === 'rh' ? 'right' : 'bilateral'}`, t.color || '#8cf', 'pathway') +
    `<section>${row('streamlines', t.nLines)}${row('recruited by the VTA', `${s.pct.toFixed(1)}%`)}</section>`;
}
async function infoAction(act) {
  const s = D.sel; if (!s && act !== 'close') return;
  if (act === 'close') return select(null);
  if (act === 'focus') { const p = selPoint(); if (p) flyTo(p, null, 700); return; }
  if (act === 'toggle-contact' && s.kind === 'contact') { const st = D.stim[s.side]; st.active.has(s.name) ? st.active.delete(s.name) : st.active.add(s.name); await computeVta(); refreshAll(); return; }
  if (act === 'refine-here') { const p = selPoint(); if (p) { D.refine.c = p.map(v => +v.toFixed(1)); syncRefine(); refineChanged(); toast('Mini-WarpDrive centred on the selection'); } return; }
  if (act === 'edit') { openTab('lead'); return; }
  if (act === 'adjust') { setAdjust(!D.adjust); return; }
  if (act === 'hide-struct' && s.kind === 'struct') {
    if (D.visMode !== 'custom') { D.custom = new Set(G.structs.filter(m => !m.userData.overlay).map(m => structKey(m.userData.slug, m.userData.s))); D.visMode = 'custom'; syncVisMode(); }
    D.custom.delete(structKey(s.slug, s.s)); select(null); redraw3d(); renderStructList();
  }
}

// ---------------------------------------------------------------- 3D: overlay bar, legend, handles
function buildOverlay() {
  const body = f3d.body;
  const stop = (el) => ['pointerdown', 'pointerup', 'pointermove', 'click', 'dblclick', 'wheel'].forEach(ev => el.addEventListener(ev, e => e.stopPropagation()));
  const bar = document.createElement('div'); bar.className = 'ex-bar dbs-bar';
  bar.innerHTML = `
    <div class="ex-chips seg" id="dbs-cams">${[['obl', 'Oblique'], ['ant', 'Ant'], ['post', 'Post'], ['left', 'L'], ['right', 'R'], ['sup', 'Sup'], ['inf', 'Inf'], ['focus', '◎ Focus']].map(([k, l]) => `<button data-cam="${k}">${l}</button>`).join('')}</div>
    <div class="ex-chips" id="dbs-layers">${[['brain', 'Glass brain'], ['atlas', 'Structures'], ['tracts', 'Pathways'], ['leads', 'Leads'], ['vta', 'VTA'], ['art', 'Artefact']].map(([k, l]) => `<button data-l="${k}" class="${D.layers[k] ? 'on' : ''}">${l}</button>`).join('')}</div>
    <div class="ex-chips" id="dbs-slices" title="Template slices through the selection">${[['ax', 'Ax'], ['cor', 'Cor'], ['sag', 'Sag']].map(([k, l]) => `<button data-l="${k}">${l}</button>`).join('')}</div>
    <div class="ex-chips"><button id="dbs-adjust" title="Drag the orange tip handle to move a lead, the blue handle to tilt it">✥ Adjust lead</button><button id="dbs-fx" class="${D.fx ? 'on' : ''}" title="Glow, pulsing contacts and signal flow along recruited pathways">✺ FX</button><button id="dbs-spin" title="Orbit">⟳</button><button id="dbs-qc-open" title="Registration QC inspector">QC</button></div>`;
  const info = document.createElement('aside'); info.className = 'ex-info'; info.id = 'dbs-info';
  const legend = document.createElement('div'); legend.className = 'ex-legend'; legend.id = 'dbs-legend';
  const gizmo = document.createElement('div'); gizmo.className = 'dbs-gizmo'; gizmo.id = 'dbs-gizmo';
  gizmo.innerHTML = `<b id="dbs-gz-l">Lead</b><span>drag <i style="color:#ff8a3d">●</i> tip to move · <i style="color:#4fc3ff">●</i> top to tilt</span><button data-spin="-15">⟲ −15°</button><button data-spin="15">⟳ +15°</button><button data-spin="done">Done</button>`;
  const empty = document.createElement('div'); empty.className = 'dbs-empty'; empty.id = 'dbs-empty';
  [bar, info, legend, gizmo, empty].forEach(el => { stop(el); body.appendChild(el); });
  OV = { bar, info, legend, gizmo, empty };
  bar.querySelectorAll('[data-cam]').forEach(b => b.onclick = () => camView(b.dataset.cam));
  bar.querySelectorAll('[data-l]').forEach(b => b.onclick = () => {
    const k = b.dataset.l; D.layers[k] = !D.layers[k]; b.classList.toggle('on', D.layers[k]);
    if ((k === 'ax' || k === 'cor' || k === 'sag') && D.layers[k] && !D.tpl) ensureQcAssets().then(redraw3d); else redraw3d();
  });
  $('dbs-adjust').onclick = () => setAdjust(!D.adjust);
  $('dbs-fx').onclick = () => { D.fx = !D.fx; $('dbs-fx').classList.toggle('on', D.fx); G.tractObjs.forEach(o => o.material.uniforms.uFlow.value = D.fx ? 1 : 0); scene.dirty = true; };
  $('dbs-spin').onclick = () => { scene.controls.autoRotate = !scene.controls.autoRotate; $('dbs-spin').classList.toggle('on', scene.controls.autoRotate); };
  $('dbs-qc-open').onclick = () => openInspector(D.coreg && !D.norm ? 'coreg' : 'norm');
  info.addEventListener('click', (e) => {
    const go = e.target.closest('[data-go]');
    if (go) {
      const [k, a, b] = go.dataset.go.split(':');
      if (k === 'struct') { const s = findStruct(a); if (s) select({ kind: 'struct', slug: isLib(atlasId()) ? atlasId().slice(4) : atlasId(), id: a, s, point: s.centroid }, true); }
      if (k === 'contact') { const c = leadOf(a)?.contacts.find(x => x.name === b); if (c) select({ kind: 'contact', side: a, name: b, p: c.mni }, true); }
      return;
    }
    const act = e.target.closest('[data-act]'); if (act) infoAction(act.dataset.act).catch(err => toast(String(err.message || err), true));
  });
  gizmo.addEventListener('click', (e) => {
    const b = e.target.closest('[data-spin]'); if (!b) return;
    if (b.dataset.spin === 'done') return setAdjust(false);
    const l = leadOf(D.editSide); if (!l?.directional) return toast('Only directional leads have a rotation');
    runBtn(null, () => setRotation(l.side, (l.rotation_deg || 0) + +b.dataset.spin));
  });
  setupDrag();
}
function refreshOverlayState() {
  if (!OV.bar) return;
  const has = { tracts: !!primary()?.tracts?.length, leads: D.leads.length > 0, vta: !!D.vta?.spheres?.length, art: !!D.art };
  OV.bar.querySelectorAll('#dbs-layers [data-l]').forEach(b => { const k = b.dataset.l; if (k in has) b.disabled = !has[k]; });
  $('dbs-adjust').disabled = !D.leads.length; $('dbs-adjust').classList.toggle('on', D.adjust);
  OV.gizmo.classList.toggle('on', D.adjust && !!leadOf(D.editSide));
  $('dbs-gz-l').textContent = `${sideName(D.editSide)} lead`;
  const steps = [];
  if (!D.pre) steps.push('Load the pre-op T1 (or use the session T1)');
  if (!D.post) steps.push('Load the post-op CT or MRI');
  if (!D.norm || (D.post && !D.leads.length)) steps.push('Press <b>Run the full pipeline</b> — or place leads by hand on the Leads tab after normalising');
  OV.empty.innerHTML = D.leads.length ? '' : `<b>DBS Studio</b><ol>${steps.map(s => `<li>${s}</li>`).join('')}</ol><p>The atlas, pathways and glass brain are live already: pick a target preset on the Atlas tab and explore.</p>`;
  OV.empty.classList.toggle('on', !D.leads.length);
  f3d.host.querySelector('.fig-title small').textContent = `${D.atlasName || ''}${D.leads.length ? ` · ${D.leads.length} lead${D.leads.length > 1 ? 's' : ''}` : ''}${D.norm ? ` · ${D.norm.method}` : ''}`;
}
function drawLegend() {
  if (!OV.legend) return;
  const sides = D.leads.filter(l => D.enabled[l.side]);
  const vt = D.vta?.sides || [];
  OV.legend.innerHTML = `${sides.map(l => `<div class="dbs-lg"><i style="background:${SIDE_HEX[l.side]}"></i>${sideName(l.side)} · ${esc(l.model.split(' (')[0].split(' / ')[0])}${l.rotation_deg != null ? ` · A ${l.rotation_deg.toFixed(0)}°` : ''}</div>`).join('')}
    ${vt.length ? `<div class="ex-sub">VTA ${vt.map(v => `${sideName(v.side)} ${v.volume_mm3.toFixed(0)} mm³`).join(' · ')}</div>` : ''}
    <div class="ex-sub"><i style="color:#e7c46a">■</i> contact · <i style="color:#fff">■</i> active (side colour, glowing) · <i style="color:#ffd24a">◖</i> marker</div>`;
}
function buildHandles(root, l) {
  G.handles = [];
  const tip = l.tip.mni, dir = norm3(sub3(l.entry.mni, tip)), top = add3(tip, dir, 28);
  const mk = (p, col, which) => { const m = new THREE.Mesh(new THREE.SphereGeometry(1.5, 24, 16), new THREE.MeshStandardMaterial({ color: col, emissive: col, emissiveIntensity: 0.9, transparent: true, opacity: 0.9 })); m.position.set(...p); m.userData = { kind: 'handle', side: l.side, which }; root.add(m); G.handles.push(m); };
  mk(tip, 0xff8a3d, 'tip'); mk(top, 0x4fc3ff, 'top');
  const g = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(...tip), new THREE.Vector3(...top)]);
  root.add(new THREE.Line(g, new THREE.LineDashedMaterial({ color: 0x9fd8ff, dashSize: 1.2, gapSize: 0.8 })).computeLineDistances());
}
function setAdjust(on) {
  if (on && !leadOf(D.editSide)) D.editSide = D.leads[0]?.side || 'left';
  D.adjust = on && !!leadOf(D.editSide);
  redraw3d(); renderInfo();
}
let dragging = null;
function setupDrag() {
  const el = scene.renderer.domElement;
  el.addEventListener('pointerdown', (e) => {
    if (!D.adjust || !G.handles.length) return;
    const r = el.getBoundingClientRect(), h = scene.pick(e.clientX - r.left, e.clientY - r.top, G.handles);
    if (!h) return;
    const l = leadOf(h.object.userData.side); if (!l) return;
    const n = new THREE.Vector3(); scene.camera.getWorldDirection(n);
    dragging = { which: h.object.userData.which, l, plane: new THREE.Plane().setFromNormalAndCoplanarPoint(n, h.object.position.clone()), obj: h.object,
      tip: [...l.tip.mni], top: add3(l.tip.mni, norm3(sub3(l.entry.mni, l.tip.mni)), 28) };
    scene.controls.enabled = false; el.setPointerCapture(e.pointerId); e.stopPropagation();
  }, true);
  el.addEventListener('pointermove', (e) => {
    if (!dragging) return;
    const r = el.getBoundingClientRect(), ray = new THREE.Raycaster();
    ray.setFromCamera(new THREE.Vector2((e.clientX - r.left) / r.width * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1), scene.camera);
    const p = new THREE.Vector3(); if (!ray.ray.intersectPlane(dragging.plane, p)) return;
    const P = [p.x, p.y, p.z];
    if (dragging.which === 'tip') { const d = sub3(P, dragging.tip); dragging.tip = P; dragging.top = add3(dragging.top, d); }
    else dragging.top = P;
    // live preview: move the handles and the lead group
    G.handles[0].position.set(...dragging.tip); G.handles[1].position.set(...dragging.top);
    scene.dirty = true;
  });
  const end = async (e) => {
    if (!dragging) return;
    const d = dragging; dragging = null; scene.controls.enabled = true;
    try { el.releasePointerCapture(e.pointerId); } catch (_) { }
    const dir = norm3(sub3(d.top, d.tip));
    await runBtn(null, () => setLeadMni(d.l.side, d.tip, dir, d.l.model, d.l.rotation_deg));
  };
  el.addEventListener('pointerup', end); el.addEventListener('pointercancel', end);
}

// ---------------------------------------------------------------- drawer: tabs, lead editor, orientation, stimulation, atlas
function openTab(t) {
  document.querySelectorAll('#dbs-tabs button').forEach(b => b.classList.toggle('on', b.dataset.t === t));
  document.querySelectorAll('.dbs-tab').forEach(d => d.classList.toggle('on', d.dataset.t === t));
}
function sideButtons(host, cur, onPick, extra = () => '') {
  host.innerHTML = SIDES.map(s => `<button class="btn small ${s === cur ? 'on' : ''}" data-s="${s}"><i class="dbs-sw" style="background:${SIDE_HEX[s]}"></i>${sideName(s)}${extra(s)}</button>`).join('');
  host.querySelectorAll('[data-s]').forEach(b => b.onclick = () => onPick(b.dataset.s));
}
function slider(id, label, min, max, step, val, unit = '', digits = 1) {
  return `<label><span>${label}</span><input type="range" id="${id}" min="${min}" max="${max}" step="${step}" value="${val}"><b>${(+val).toFixed(digits)}${unit}</b></label>`;
}
function renderLeadEditor() {
  sideButtons($('dbs-lead-sel'), D.editSide, (s) => { D.editSide = s; renderLeadEditor(); if (D.adjust) redraw3d(); }, (s) => leadOf(s) ? '' : ' <small>none</small>');
  const host = $('dbs-lead-edit'), l = leadOf(D.editSide);
  if (!l) {
    host.innerHTML = `<p class="hint">No ${D.editSide} lead. ${D.norm ? 'Place one at the preset target and adjust it.' : 'Normalise the pre-op T1 first.'}</p><button class="btn small primary" id="dbs-add-lead" ${D.norm ? '' : 'disabled'}>Place a ${D.editSide} lead (${esc(D.preset)})</button>`;
    $('dbs-add-lead').onclick = () => runBtn('dbs-add-lead', () => addManualLead(D.editSide));
    return;
  }
  const t = l.tip.mni || [0, 0, 0], d = norm3(sub3(l.entry.mni || add3(t, [0, 0, 1]), t)), [ring, arc] = ringArc(d);
  host.innerHTML = `
    <label class="check"><input type="checkbox" id="dbs-le-en" ${D.enabled[l.side] ? 'checked' : ''}> show and use this lead</label>
    <div class="form"><label>model<select id="dbs-le-model">${D.models.map(m => `<option ${m.name === l.model ? 'selected' : ''}>${esc(m.name)}</option>`).join('')}</select></label></div>
    <div class="sliders" id="dbs-le-sl">
      ${slider('dbs-le-x', 'x<sub>tip</sub>', -40, 40, 0.1, t[0], ' mm')}${slider('dbs-le-y', 'y<sub>tip</sub>', -75, 30, 0.1, t[1], ' mm')}${slider('dbs-le-z', 'z<sub>tip</sub>', -50, 30, 0.1, t[2], ' mm')}
      ${slider('dbs-le-ring', 'θ ring', 20, 90, 0.5, ring, '°')}${slider('dbs-le-arc', 'φ arc', -45, 45, 0.5, arc, '°')}
      ${l.directional ? slider('dbs-le-rot', 'α rotation', -180, 180, 1, l.rotation_deg ?? 0, '°', 0) : ''}
    </div>
    <p class="hint">Tip and trajectory in MNI mm (FixeLead's ring/arc angles). Changes are mapped back to the pre-op scan, so contacts, labels, VTA and QC overlays update.</p>
    <div class="row"><button class="btn ghost small" id="dbs-le-adjust">${D.adjust ? 'Stop 3D adjust' : 'Adjust in 3D'}</button><button class="btn ghost small" id="dbs-le-reset" ${D.post && D.coreg ? '' : 'disabled'}>Re-detect</button></div>
    <h5>Contact distances <small>${esc(D.atlasName)}</small></h5>
    <div class="dbs-cdist">${l.contacts.map(c => { const n = c.mni ? nearestStructs(c.mni, 2) : []; const reg = regionOf(l.side, c.name); return `<div data-c="${esc(c.name)}"><b>${esc(c.name)}</b><span>${reg?.inside?.length ? esc(regionText(reg)) : n.map(x => `${esc(structName(x.s))} ${x.d.toFixed(1)} mm`).join(' · ')}</span></div>`; }).join('')}</div>`;
  $('dbs-le-en').onchange = (e) => { D.enabled[l.side] = e.target.checked; computeVta().then(refreshAll); };
  $('dbs-le-model').onchange = (e) => runBtn(null, () => setLeadMni(l.side, t, d, e.target.value, l.rotation_deg));
  let tm = null;
  host.querySelectorAll('#dbs-le-sl input').forEach(inp => inp.addEventListener('input', () => {
    const b = inp.nextElementSibling, digits = inp.id === 'dbs-le-rot' ? 0 : 1; b.textContent = (+inp.value).toFixed(digits) + (inp.id.includes('ring') || inp.id.includes('arc') || inp.id.includes('rot') ? '°' : ' mm');
    clearTimeout(tm);
    tm = setTimeout(() => runBtn(null, async () => {
      if (inp.id === 'dbs-le-rot') return setRotation(l.side, +inp.value);
      const tip = ['x', 'y', 'z'].map(k => +$('dbs-le-' + k).value), dir = dirOf(+$('dbs-le-ring').value, +$('dbs-le-arc').value);
      await setLeadMni(l.side, tip, dir, l.model, l.rotation_deg);
    }), 220);
  }));
  $('dbs-le-adjust').onclick = () => setAdjust(!D.adjust);
  $('dbs-le-reset').onclick = () => runBtn('dbs-le-reset', detect);
  host.querySelectorAll('.dbs-cdist [data-c]').forEach(r => r.onclick = () => { const c = l.contacts.find(x => x.name === r.dataset.c); if (c) select({ kind: 'contact', side: l.side, name: c.name, p: c.mni }, true); });
}
// orientation: polar dial for manual / X-ray, method actions
function renderOrient() {
  sideButtons($('dbs-or-sel'), D.orSide, (s) => { D.orSide = s; renderOrient(); fOr.redraw(); });
  const m = $('dbs-orm').value, l = leadOf(D.orSide), host = $('dbs-or-body');
  $('dbs-mk-v').textContent = +$('dbs-mk').value > 0 ? `${(+$('dbs-mk').value).toFixed(2)} mm` : 'model';
  if (!l) { host.innerHTML = '<p class="hint">Detect or place a lead first.</p>'; return; }
  if (!l.directional) { host.innerHTML = `<p class="hint">${esc(l.model)} has ring contacts only: no orientation to estimate.</p>`; return; }
  const ctAvail = D.isCt && D.coreg && D.post;
  const rot = l.rotation_deg ?? 0;
  let body = '';
  if (m === 'xray') {
    const [ap, lat] = D.xray[l.side];
    body = `<p class="hint">Read where the marker's open side points on the AP and lateral fluoroscopy: AP offset −1 (patient left) … +1 (right), lateral −1 (posterior) … +1 (anterior).</p>
      <div class="sliders">${slider('dbs-xr-ap', 'AP (L↔R)', -1, 1, 0.05, ap, '', 2)}${slider('dbs-xr-lat', 'Lat (P↔A)', -1, 1, 0.05, lat, '', 2)}</div>
      <div class="row"><button class="btn small primary" id="dbs-xr-solve">Solve from AP + lateral</button><button class="btn small ghost" id="dbs-or-flip">Flip 180°</button></div>`;
  } else if (m === 'manual') {
    body = `<p class="hint">Drag on the dial (segment A direction) or use the slider, e.g. from the intra-operative marker position.</p>`;
  } else {
    body = `<div class="row"><button class="btn small primary" id="dbs-or-one" ${ctAvail ? '' : 'disabled'}>Detect ${sideName(l.side)}</button><button class="btn small" id="dbs-or-both" ${ctAvail ? '' : 'disabled'}>Detect both</button><button class="btn small ghost" id="dbs-or-flip" title="Resolve the 180° ambiguity of the CT marker">Flip 180°</button></div>${ctAvail ? '' : '<p class="hint">Needs a co-registered post-op CT.</p>'}`;
  }
  host.innerHTML = body + `<canvas id="dbs-dial" class="dbs-dial" width="220" height="220" title="Drag to rotate segment A"></canvas>
    <div class="sliders">${slider('dbs-or-fine', 'segment A', -180, 180, 1, rot, '°', 0)}</div>`;
  drawDial(l);
  const setR = (deg) => runBtn(null, () => setRotation(l.side, deg));
  $('dbs-or-fine').oninput = (e) => { e.target.nextElementSibling.textContent = `${e.target.value}°`; drawDial(l, +e.target.value); };
  $('dbs-or-fine').onchange = (e) => setR(+e.target.value);
  $('dbs-or-flip') && ($('dbs-or-flip').onclick = () => setR(rot + 180));
  $('dbs-or-one') && ($('dbs-or-one').onclick = () => runBtn('dbs-or-one', () => orient(l.side, m)));
  $('dbs-or-both') && ($('dbs-or-both').onclick = () => runBtn('dbs-or-both', async () => { for (const x of D.leads) if (x.directional) await orient(x.side, m); }));
  if (m === 'xray') {
    ['ap', 'lat'].forEach((k, i) => $('dbs-xr-' + k).oninput = (e) => { D.xray[l.side][i] = +e.target.value; e.target.nextElementSibling.textContent = (+e.target.value).toFixed(2); });
    $('dbs-xr-solve').onclick = () => {
      const [ap, lat] = D.xray[l.side], len = Math.hypot(ap, lat);
      if (len < 1e-3) return toast('Set the AP and/or lateral marker offset first');
      const { u0, v0 } = basisOf(l.ring_deg, l.arc_deg);
      const v = [ap, lat, 0], a = Math.atan2(v[0] * v0[0] + v[1] * v0[1] + v[2] * v0[2], v[0] * u0[0] + v[1] * u0[1] + v[2] * u0[2]) * 180 / Math.PI;
      setR(a);
      $('dbs-or-out').innerHTML = kv('X-ray solution', `${a.toFixed(1)}° (confidence ${Math.min(99, Math.round(70 + Math.min(1, len) * 28))})`);
    };
  }
  const cv = $('dbs-dial');
  const angAt = (e) => { const r = cv.getBoundingClientRect(), x = e.clientX - r.left - r.width / 2, y = -(e.clientY - r.top - r.height / 2); return Math.atan2(y, x) * 180 / Math.PI; };
  let down = false;
  cv.onpointerdown = (e) => { down = true; cv.setPointerCapture(e.pointerId); drawDial(l, angAt(e)); };
  cv.onpointermove = (e) => { if (down) { const a = angAt(e); drawDial(l, a); $('dbs-or-fine').value = Math.round(a); $('dbs-or-fine').nextElementSibling.textContent = `${Math.round(a)}°`; } };
  cv.onpointerup = (e) => { if (!down) return; down = false; setR(angAt(e)); };
  const o = D.orient[l.side];
  $('dbs-or-out').innerHTML = o ? kv(`${sideName(l.side)} segment A`, `${l.rotation_deg?.toFixed(1)}° · ${esc(o.method)} · confidence ${o.confidence} · ±${o.uncertainty_deg.toFixed(1)}°${o.alt_angle_deg != null ? ` · alternative ${o.alt_angle_deg.toFixed(0)}°` : ''}`) : (l.rotation_deg != null ? kv('segment A', `${l.rotation_deg.toFixed(1)}° (set by hand)`) : '');
}
/** FixeLead's lead basis (orientation::lead_orthonormal_basis): dir plus u0, v0 perpendicular. */
function basisOf(ring, arc) {
  const d = dirOf(ring, arc);
  const q = d[1] < -0.999999 ? [1, 0, 0, 0] : (() => { const x = d[2], y = 0, z = -d[0], w = 1 + d[1], L = Math.hypot(x, y, z, w); return [x / L, y / L, z / L, w / L]; })();
  const [qx, qy, qz, qw] = q;
  const rv = ([vx, vy, vz]) => { const tx = 2 * (qy * vz - qz * vy), ty = 2 * (qz * vx - qx * vz), tz = 2 * (qx * vy - qy * vx); return [vx + qw * tx + (qy * tz - qz * ty), vy + qw * ty + (qz * tx - qx * tz), vz + qw * tz + (qx * ty - qy * tx)]; };
  return { d, u0: rv([0, 0, 1]), v0: rv([1, 0, 0]) };
}
function drawDial(l, preview) {
  const cv = $('dbs-dial'); if (!cv) return;
  const g = cv.getContext('2d'), W = cv.width, c = W / 2, R = W / 2 - 16;
  g.clearRect(0, 0, W, W);
  const o = D.orient[l.side];
  g.strokeStyle = 'rgba(140,170,230,.35)'; g.lineWidth = 1;
  for (const k of [0.33, 0.66, 1]) { g.beginPath(); g.arc(c, c, R * k, 0, 2 * Math.PI); g.stroke(); }
  for (let a = 0; a < 360; a += 30) { const t = a * Math.PI / 180; g.beginPath(); g.moveTo(c + Math.cos(t) * R * 0.92, c - Math.sin(t) * R * 0.92); g.lineTo(c + Math.cos(t) * R, c - Math.sin(t) * R); g.stroke(); }
  if (o?.polar?.length) {
    const pr = o.polar, mx = Math.max(...pr), mn = Math.min(...pr), sc = (v) => R * (0.2 + 0.8 * (v - mn) / ((mx - mn) || 1));
    g.beginPath(); for (let i = 0; i <= pr.length; i++) { const t = (i % pr.length) / pr.length * 2 * Math.PI, r = sc(pr[i % pr.length]); const X = c + Math.cos(t) * r, Y = c - Math.sin(t) * r; i ? g.lineTo(X, Y) : g.moveTo(X, Y); }
    g.fillStyle = 'rgba(80,170,255,.16)'; g.fill(); g.strokeStyle = 'rgba(110,190,255,.85)'; g.lineWidth = 1.5; g.stroke();
  }
  const rot = preview ?? l.rotation_deg ?? 0;
  [['A', '#fbbf24', 0], ['B', '#38bdf8', 120], ['C', '#a78bfa', 240]].forEach(([n, col, off]) => {
    const t = (rot + off) * Math.PI / 180;
    g.strokeStyle = col; g.lineWidth = n === 'A' ? 3 : 2; g.beginPath(); g.moveTo(c, c); g.lineTo(c + Math.cos(t) * R * 0.8, c - Math.sin(t) * R * 0.8); g.stroke();
    g.fillStyle = col; g.font = '700 12px system-ui'; g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillText(n, c + Math.cos(t) * (R + 8), c - Math.sin(t) * (R + 8));
  });
  g.fillStyle = '#e8eefc'; g.font = '700 13px system-ui'; g.fillText(`${rot >= 0 ? '+' : ''}${rot.toFixed(0)}°`, c, c);
}
function renderStim() {
  sideButtons($('dbs-stim-sel'), D.stimSide, (s) => { D.stimSide = s; renderStim(); });
  const host = $('dbs-stim-body'), l = leadOf(D.stimSide), st = D.stim[D.stimSide];
  $('dbs-ethr').closest('label').style.display = D.vtaModel === 'efield' ? '' : 'none';
  if (!l) { host.innerHTML = '<p class="hint">No lead on this side.</p>'; return; }
  const model = modelOf(l.model);
  const levels = [3, 2, 1, 0].map(lev => {
    const cs = l.contacts.filter(c => c.level === lev);
    return `<div class="dbs-level">${cs.map(c => `<button class="dbs-pill ${st.active.has(c.name) ? 'on' : ''}" data-c="${esc(c.name)}" style="--side:${SIDE_HEX[l.side]}">${esc(c.name)}${model?.levels[lev] === 'r' ? ' <small>ring</small>' : ''}</button>`).join('')}</div>`;
  }).join('');
  const r = vtaRadius(st), v = D.vta?.sides.find(x => x.side === l.side);
  host.innerHTML = `<label class="check"><input type="checkbox" id="dbs-st-on" ${st.on ? 'checked' : ''}> stimulation on</label>
    <div class="dbs-contacts">${levels}<p class="hint">Click contacts to activate them (cathodes). Directional segments steer the VTA towards their side.</p></div>
    <div class="form"><label>unit<select id="dbs-st-unit"><option value="mA" ${st.unit === 'mA' ? 'selected' : ''}>current (mA)</option><option value="V" ${st.unit === 'V' ? 'selected' : ''}>voltage (V)</option></select></label>
      <label>impedance (Ω)<input id="dbs-st-z" type="number" value="${st.z}" step="100" min="100"></label></div>
    <div class="sliders">${D.vtaModel === 'fixed' ? slider('dbs-st-r', 'radius', 0.5, 6, 0.1, st.r, ' mm') : slider('dbs-st-amp', 'amplitude', 0, st.unit === 'mA' ? 8 : 8, 0.1, st.amp, ' ' + st.unit)}</div>
    <div class="dbs-vtares">${kv('VTA radius', r.toFixed(2) + ' mm')}${v ? kv('union volume', v.volume_mm3.toFixed(0) + ' mm³') : ''}</div>`;
  $('dbs-st-on').onchange = (e) => { st.on = e.target.checked; stimChanged(); };
  host.querySelectorAll('.dbs-pill').forEach(b => b.onclick = () => { const n = b.dataset.c; st.active.has(n) ? st.active.delete(n) : st.active.add(n); stimChanged(); });
  $('dbs-st-unit').onchange = (e) => { st.unit = e.target.value; stimChanged(); };
  $('dbs-st-z').onchange = (e) => { st.z = Math.max(100, +e.target.value || 1000); stimChanged(); };
  const a = $('dbs-st-amp') || $('dbs-st-r');
  let tm = null;
  a.oninput = (e) => { const k = e.target.id === 'dbs-st-r' ? 'r' : 'amp'; st[k] = +e.target.value; e.target.nextElementSibling.textContent = (+e.target.value).toFixed(1) + (k === 'r' ? ' mm' : ' ' + st.unit); host.querySelector('.dbs-vtares').innerHTML = kv('VTA radius', vtaRadius(st).toFixed(2) + ' mm'); clearTimeout(tm); tm = setTimeout(stimChanged, 160); };
}
let stimBusy = false, stimAgain = false;
async function stimChanged() {
  if (stimBusy) { stimAgain = true; return; }
  stimBusy = true;
  try { do { stimAgain = false; await computeVta(); } while (stimAgain); } catch (e) { console.warn(e); } finally { stimBusy = false; }
  refreshAll();
}
function syncVisMode() { document.querySelectorAll('#dbs-vis-mode [data-m]').forEach(b => b.classList.toggle('on', b.dataset.m === D.visMode)); }
function renderStructList() {
  const A = primary(), host = $('dbs-struct-list'); if (!A) { host.innerHTML = ''; return; }
  const slug = isLib(atlasId()) ? atlasId().slice(4) : atlasId();
  const q = ($('dbs-struct-find').value || '').toLowerCase();
  const shown = new Set(G.structs.filter(m => !m.userData.overlay).map(m => m.userData.id));
  const list = A.structs.filter(s => !q || (s.name + ' ' + s.code + ' ' + (s.zone || '')).toLowerCase().includes(q)).sort((x, y) => shown.has(y.id) - shown.has(x.id)).slice(0, 400);
  host.innerHTML = list.map(s => `<label class="${shown.has(s.id) ? 'on' : ''}"><input type="checkbox" data-id="${esc(s.id)}" ${shown.has(s.id) ? 'checked' : ''}><span class="sw" style="background:${esc(s.color || '#9ab')}"></span><span class="nm">${esc(structName(s))}</span><small>${esc(s.zone || '')}</small></label>`).join('') || '<p class="hint">No structures.</p>';
  host.querySelectorAll('input[data-id]').forEach(i => i.onchange = () => {
    if (D.visMode !== 'custom') { D.custom = new Set([...shown].map(id => `${slug}|${id}`)); D.visMode = 'custom'; syncVisMode(); }
    const k = `${slug}|${i.dataset.id}`; i.checked ? D.custom.add(k) : D.custom.delete(k);
    redraw3d(); renderStructList();
  });
}
function renderTractGroups() {
  const A = primary(), host = $('dbs-tract-groups');
  if (!A?.tracts?.length) { host.innerHTML = '<p class="hint">This atlas has no pathways (FOCUS and several connectome atlases do).</p>'; return; }
  const groups = [...new Set(A.tracts.map(t => t.group))];
  D.tractGroups ??= new Set(groups);
  const hits = D.tractHits || [];
  host.innerHTML = groups.map(g => { const h = hits.filter(x => x.t.group === g && x.lines.length); return `<label><input type="checkbox" data-g="${esc(g)}" ${D.tractGroups.has(g) ? 'checked' : ''}> ${esc(g)} ${h.length ? `<small class="dbs-hit">${h.length} recruited</small>` : ''}</label>`; }).join('');
  host.querySelectorAll('[data-g]').forEach(i => i.onchange = () => { i.checked ? D.tractGroups.add(i.dataset.g) : D.tractGroups.delete(i.dataset.g); redraw3d(); });
}
function presetChanged(name) {
  D.preset = name; const P = PRESETS[name];
  if (D.visMode === 'custom') { D.visMode = 'targets'; syncVisMode(); }
  flyTo(P.target, P.cam, 1100);
  redraw3d(); renderStructList(); renderLeadEditor();
}

// ---------------------------------------------------------------- dashboard: flow, QC card, orientation figure, tables
function renderFlow() {
  const qc = (d) => D.qc[d] ? qcBadge(D.qc[d].status) : '';
  const st = [
    ['pat', 'Inputs', D.pre && D.post ? 'done' : D.pre || D.post ? 'part' : '', `${D.pre ? 'T1' : '–'} · ${D.post ? (D.isCt ? 'CT' : 'MRI') : '–'}`],
    ['pat', 'Co-registration', D.coreg ? 'done' : '', D.coreg ? `${D.coreg.method} ${qc('coreg')}` : 'post-op → pre-op', 'coreg'],
    ['pat', 'Normalisation', D.norm ? 'done' : '', D.norm ? `${D.norm.method}${D.refine.d.some(Math.abs) ? ' + refine' : ''} ${qc('norm')}` : 'pre-op → MNI', 'norm'],
    ['lead', 'Electrodes', D.leads.length ? 'done' : '', D.leads.length ? D.leads.map(l => sideName(l.side)[0]).join(' + ') + ' · ' + esc(D.leads[0].model.split(' (')[0]) : 'detect or place'],
    ['ori', 'Orientation', D.leads.some(l => l.directional) ? (D.leads.filter(l => l.directional).every(l => l.rotation_deg != null) ? 'done' : 'part') : D.leads.length ? 'na' : '', D.leads.filter(l => l.directional && l.rotation_deg != null).map(l => `${sideName(l.side)[0]} ${l.rotation_deg.toFixed(0)}°`).join(' · ') || (D.leads.length && !D.leads.some(l => l.directional) ? 'ring leads' : 'segment A')],
    ['stim', 'Stimulation', D.vta?.spheres?.length ? 'done' : '', D.vta?.sides?.length ? D.vta.sides.map(s => `${sideName(s.side)[0]} ${s.volume_mm3.toFixed(0)} mm³`).join(' · ') : 'contacts & amplitude'],
  ];
  $('dbs-flow').innerHTML = st.map(([t, n, s, sub, qd], i) => `<button class="dbs-step ${s}" data-t="${t}" ${qd ? `data-qc="${qd}"` : ''}><i>${s === 'done' ? '✓' : i + 1}</i><span><b>${n}</b><small>${sub}</small></span></button>`).join('<span class="dbs-arrow"></span>');
  $('dbs-flow').querySelectorAll('.dbs-step').forEach(b => b.onclick = (e) => { if (e.target.closest('.qc-badge') && b.dataset.qc) return openInspector(b.dataset.qc); openTab(b.dataset.t); document.body.classList.add('drawer-open'); });
}
function qcSummary(d) {
  const q = D.qc[d];
  const have = d === 'coreg' ? D.coreg : D.norm;
  const title = d === 'coreg' ? 'Co-registration' : 'Normalisation';
  if (!have) return `<div class="dbs-qcbox off"><h4>${title}</h4><p class="ex-note">${d === 'coreg' ? 'Co-register a post-op image first.' : 'Normalise the pre-op T1 first.'}</p></div>`;
  if (!q) return `<div class="dbs-qcbox"><h4>${title} <span class="qc-badge">not checked</span></h4><button class="btn small" data-qc-run="${d}">Measure</button> <button class="btn small ghost" data-qc-open="${d}">Inspector</button></div>`;
  const r = d === 'norm' ? q.residual_subcortex : q.residual;
  const rows = d === 'coreg'
    ? [['NMI', `${q.nmi_header.toFixed(3)} → ${q.nmi.toFixed(3)}`], ['residual shift', `${r.magnitude_mm.toFixed(2)} mm`], ['edge distance', `${q.edges.mean_mm.toFixed(2)} mm`], ['rotation', q.rotation_deg.map(v => v.toFixed(1)).join(', ') + '°']]
    : [['subcortical NCC', q.ncc_subcortex.toFixed(3)], ['residual shift', `${r.magnitude_mm.toFixed(2)} mm`], ['deep-structure Dice', q.dice_mean != null ? q.dice_mean.toFixed(3) : 'needs a segmentation'], ['folding', `${q.jacobian.folding_pct.toFixed(3)}%`], ['warp max', `${q.warp_max_mm.toFixed(1)} mm`]];
  return `<div class="dbs-qcbox ${q.status}"><h4>${title} ${qcBadge(q.status)}</h4>${rows.map(([k, v]) => `<div class="ex-kv"><span>${k}</span><b>${v}</b></div>`).join('')}<div class="row"><button class="btn small primary" data-qc-open="${d}">Open inspector</button><small class="note">${esc(q.method || '')} · ${q.grid.sp} mm grid</small></div></div>`;
}
function renderQcCard() {
  const el = $('dbs-qc-card');
  el.innerHTML = `<div class="card-head"><h3>Registration QC</h3><span class="note">residual shift = translation that would still improve NMI</span></div><div class="dbs-qcgrid">${qcSummary('coreg')}${qcSummary('norm')}</div>`;
  el.querySelectorAll('[data-qc-run]').forEach(b => b.onclick = () => runBtn(b, () => runQc(b.dataset.qcRun)));
  el.querySelectorAll('[data-qc-open]').forEach(b => b.onclick = () => openInspector(b.dataset.qcOpen));
}
async function openInspector(domain) {
  if (domain === 'coreg' && !D.coreg) return toast('Co-register a post-op image first', true);
  if (domain === 'norm' && !D.norm) return toast('Normalise the pre-op T1 first', true);
  await ensureQcAssets();
  openQC({ domain, D, atlas: () => ({ A: primary(), shown: new Set(G.structs.filter(m => !m.userData.overlay).map(m => m.userData.id)) }), onMetrics: (d, q) => { D.qc[d] = q; renderQcCard(); renderFlow(); }, canCt: !!(D.coreg && D.post) });
}
const fOr = new Figure($('f-dbs-orient'), {
  id: 'dbs-orient', section: 'dbs', title: 'Directional orientation', subtitle: 'CT slice through the marker and its polar intensity profile',
  ready: () => [D.orSide, 'left', 'right'].some(sd => D.orient[sd]?.slice),
  empty: '<p>Detect a directional lead on a post-op CT and estimate its orientation (Orient tab).</p>',
  render(ctx, w, h, f, pal) {
    const side = [D.orSide, 'left', 'right'].find(sd => D.orient[sd]?.slice), o = D.orient[side]; const n = o.slice_size;
    const sz = Math.min(w / 2 - 24, h - 60), x0 = 16, y0 = 34;
    const img = ctx.createImageData(n, n);
    for (let i = 0; i < n * n; i++) { const v = o.slice[i]; img.data[4 * i] = img.data[4 * i + 1] = img.data[4 * i + 2] = v; img.data[4 * i + 3] = 255; }
    const c = document.createElement('canvas'); c.width = n; c.height = n; c.getContext('2d').putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = true; ctx.drawImage(c, x0, y0, sz, sz);
    const cx = x0 + sz / 2, cy = y0 + sz / 2, rot = leadOf(side)?.rotation_deg ?? o.angle_deg;
    [['A', '#fbbf24', 0], ['B', '#38bdf8', 120], ['C', '#a78bfa', 240]].forEach(([nm, col, off]) => { const a = (rot + off) * Math.PI / 180; ctx.strokeStyle = col; ctx.lineWidth = nm === 'A' ? 2.5 : 1.5; ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(cx + Math.cos(a) * sz * 0.45, cy - Math.sin(a) * sz * 0.45); ctx.stroke(); ctx.fillStyle = col; ctx.font = `700 11px ${pal.font || 'sans-serif'}`; ctx.fillText(nm, cx + Math.cos(a) * sz * 0.49 - 3, cy - Math.sin(a) * sz * 0.49 + 4); });
    ctx.fillStyle = pal.fg; ctx.font = `600 12px ${pal.font || 'sans-serif'}`; ctx.textAlign = 'left';
    ctx.fillText(`${sideName(side)} lead · segment A at ${rot.toFixed(1)}°`, x0, 20);
    ctx.font = `11px ${pal.font || 'sans-serif'}`; ctx.fillStyle = pal.dim;
    ctx.fillText(`${o.method} · confidence ${o.confidence} · ±${o.uncertainty_deg.toFixed(1)}° · marker ${o.marker_dist_mm.toFixed(2)} mm · FOV ${o.slice_fov_mm.toFixed(0)} mm`, x0, y0 + sz + 18);
    const pr = o.polar, m = pr.length, R = Math.min(w / 2 - 30, h - 70) / 2, px = w * 0.75, py = y0 + sz / 2;
    const mx = Math.max(...pr), mn = Math.min(...pr), sc = (v) => R * (0.15 + 0.85 * (v - mn) / ((mx - mn) || 1));
    ctx.strokeStyle = pal.grid || pal.dim; ctx.lineWidth = 1;
    for (const k of [0.33, 0.66, 1]) { ctx.beginPath(); ctx.arc(px, py, R * k, 0, 2 * Math.PI); ctx.stroke(); }
    ctx.strokeStyle = pal.acc; ctx.lineWidth = 2; ctx.beginPath();
    for (let i = 0; i <= m; i++) { const t = (i % m) / m * 2 * Math.PI, r = sc(pr[i % m]); const X = px + Math.cos(t) * r, Y = py - Math.sin(t) * r; i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y); }
    ctx.stroke();
    const a = rot * Math.PI / 180;
    ctx.strokeStyle = pal.fg; ctx.setLineDash([4, 3]); ctx.beginPath(); ctx.moveTo(px, py); ctx.lineTo(px + Math.cos(a) * R, py - Math.sin(a) * R); ctx.stroke(); ctx.setLineDash([]);
    return null;
  },
  csv() { const o = D.orient[D.orSide] || D.orient.left || D.orient.right; return o ? csvRows(['angle_deg', 'intensity'], o.polar.map((v, i) => [(i * 360 / o.polar.length).toFixed(2), v])) : null; },
});
function contactRows() {
  const rows = [];
  for (const l of D.leads) for (const c of l.contacts) {
    const reg = regionOf(l.side, c.name);
    rows.push([l.side, c.name, D.stim[l.side].on && D.stim[l.side].active.has(c.name) ? 'active' : '', ...(c.mni || [NaN, NaN, NaN]).map(v => v.toFixed(1)), ...c.preop.map(v => v.toFixed(1)), regionText(reg)]);
  }
  return rows;
}
const HEAD = ['side', 'contact', 'stim', 'MNI x', 'MNI y', 'MNI z', 'pre-op x', 'pre-op y', 'pre-op z', 'atlas region'];
function contactsCsv() { return D.leads.length ? csvRows(HEAD, contactRows()) : null; }
function renderTable() {
  $('dbs-table').innerHTML = D.leads.length ? table(HEAD, contactRows().map(r => r.map(esc)), { num: [3, 4, 5, 6, 7, 8] }) : '<p class="note">No electrodes yet.</p>';
  $('dbs-table').querySelectorAll('tbody tr').forEach((tr, i) => { const r = contactRows()[i]; if (!r) return; tr.style.cursor = 'pointer'; tr.onclick = () => { const c = leadOf(r[0])?.contacts.find(x => x.name === r[1]); if (c) select({ kind: 'contact', side: r[0], name: r[1], p: c.mni }, true); }; });
  $('dbs-note').textContent = D.leads.length ? `${D.leads.map(l => l.model.split(' (')[0]).filter((v, i, a) => a.indexOf(v) === i).join(', ')}${D.atlasName ? ' · ' + D.atlasName : ''}` : '';
  // stimulation table: VTA per side, structures reached, pathways recruited
  const V = D.vta?.sides || [], hits = (D.tractHits || []).filter(h => h.lines.length).sort((a, b) => b.pct - a.pct);
  const model = $('dbs-vta-model').selectedOptions[0]?.text || D.vtaModel;
  $('dbs-vta-note').textContent = V.length ? model : '';
  $('dbs-vta-table').innerHTML = V.length ? `${V.map(v => `<h5 class="dbs-h5"><i class="dbs-sw" style="background:${SIDE_HEX[v.side]}"></i>${sideName(v.side)}: ${v.volume_mm3.toFixed(0)} mm³ · ${[...D.stim[v.side].active].join(', ')} · ${D.stim[v.side].amp} ${D.stim[v.side].unit} · r ${vtaRadius(D.stim[v.side]).toFixed(2)} mm</h5>
    ${v.hits.length ? table(['structure', 'mm³', '% of VTA', '% of structure'], v.hits.slice(0, 10).map(h => [esc(structName(findStruct(h.id)) || h.id), h.mm3.toFixed(1), h.pct_vta.toFixed(1), h.pct_structure.toFixed(1)]), { num: [1, 2, 3] }) : '<p class="note">No atlas structure inside the VTA.</p>'}`).join('')}
    ${hits.length ? `<h5 class="dbs-h5">Pathways recruited (share of streamlines inside the VTA)</h5>${table(['pathway', 'group', '%'], hits.slice(0, 12).map(h => [esc(h.t.name), esc(h.t.group || ''), h.pct.toFixed(1)]), { num: [2] })}` : ''}` : '<p class="note">Activate contacts on the Stim tab.</p>';
}
function refreshAll() {
  redraw3d(); f3d.redraw(); fOr.redraw(); renderTable(); renderFlow(); renderQcCard(); renderInfo();
  renderLeadEditor(); renderOrient(); renderStim(); renderStructList(); renderTractGroups();
}

// ---------------------------------------------------------------- session, export
function uiState() {
  const st = Object.fromEntries(SIDES.map(s => [s, { ...D.stim[s], active: [...D.stim[s].active] }]));
  return {
    atlas: atlasId(), overlays: D.overlays, visMode: D.visMode, custom: [...D.custom], hemi: D.hemi, op: D.op, layers: D.layers, tractMode: D.tractMode, tractGroups: D.tractGroups ? [...D.tractGroups] : null,
    stim: st, vtaModel: D.vtaModel, eThr: D.eThr, enabled: D.enabled, preset: D.preset, refine: D.refine, orm: $('dbs-orm').value, marker: +$('dbs-mk').value,
    normMethod: $('dbs-norm-m').value, coregMethod: $('dbs-coreg-m').value, model: $('dbs-model').value, xray: D.xray,
    files: { pre: D.pre, post: D.post, isCt: D.isCt }, meta: { norm: D.norm, coreg: D.coreg, orient: Object.fromEntries(Object.entries(D.orient).map(([k, o]) => [k, { ...o, slice: undefined }])), qc: D.qc },
    camera: { p: scene.camera.position.toArray(), t: scene.controls.target.toArray() },
  };
}
export async function exportSession() {
  if (!D.norm && !D.coreg && !D.leads.length) return null;
  return { engine: await eng.json('dbs_export_state', []), ui: uiState() };
}
export async function importSession(s) {
  if (!s?.engine) return;
  const u = s.ui || {};
  await loadCatalog();
  if (u.atlas) $('dbs-atlas').value = u.atlas;
  Object.assign(D, { overlays: u.overlays || [], visMode: u.visMode || 'targets', custom: new Set(u.custom || []), hemi: u.hemi || D.hemi, op: u.op || D.op, layers: { ...D.layers, ...(u.layers || {}) }, tractMode: u.tractMode || 'activated', tractGroups: u.tractGroups ? new Set(u.tractGroups) : null, vtaModel: u.vtaModel || 'efield', eThr: u.eThr ?? 0.2, enabled: u.enabled || D.enabled, preset: u.preset in PRESETS ? u.preset : D.preset, xray: u.xray || D.xray });
  for (const sd of SIDES) if (u.stim?.[sd]) D.stim[sd] = { ...u.stim[sd], active: new Set(u.stim[sd].active || []) };
  if (u.refine) D.refine = u.refine;
  if (u.orm) $('dbs-orm').value = u.orm; if (u.marker != null) $('dbs-mk').value = u.marker;
  if (u.normMethod) $('dbs-norm-m').value = u.normMethod; if (u.coregMethod) $('dbs-coreg-m').value = u.coregMethod;
  $('dbs-vta-model').value = D.vtaModel; $('dbs-ethr').value = D.eThr; $('dbs-preset').value = D.preset;
  const r = await eng.json('dbs_import_state', [JSON.stringify(s.engine)]);
  D.leads = r.leads; D.norm = u.meta?.norm || (s.engine.norm ? { method: s.engine.norm_method, ms: 0, nonlinear: !!s.engine.norm.warp, max_disp_mm: s.engine.norm.max_disp_mm } : null);
  D.coreg = u.meta?.coreg || (s.engine.coreg ? { method: s.engine.coreg_method, metric_before: s.engine.coreg.metric_before, metric_after: s.engine.coreg.metric_after, ms: 0 } : null);
  D.orient = u.meta?.orient || {}; D.qc = u.meta?.qc || { coreg: null, norm: null };
  D.pre = D.pre || (u.files?.pre ? u.files.pre + ' (session)' : null); D.post = D.post || (u.files?.post ? u.files.post + ' (session)' : null); D.isCt = u.files?.isCt ?? D.isCt;
  for (const ov of D.overlays) await ensureLib(ov).catch(() => { });
  syncRefine(); syncVisMode(); syncThreshold();
  await labelContacts(); regOut(); refreshAll(); renderOverlays();
  if (u.camera) { scene.camera.position.fromArray(u.camera.p); scene.controls.target.fromArray(u.camera.t); scene.controls.update(); f3d._framed = true; }
  toast(`DBS session restored (${D.leads.length} leads${D.norm ? ', normalisation' : ''}${D.coreg ? ', co-registration' : ''}). Load the images again for QC.`, 'ok');
}
function exportData() {
  return { leads: D.leads, orientation: Object.fromEntries(Object.entries(D.orient).map(([k, o]) => [k, { ...o, slice: undefined }])), regions: D.regions, atlas: D.atlasName,
    stimulation: Object.fromEntries(SIDES.map(s => [s, { ...D.stim[s], active: [...D.stim[s].active], radius_mm: vtaRadius(D.stim[s]) }])), vta_model: D.vtaModel, vta: D.vta?.sides,
    pathways: (D.tractHits || []).filter(h => h.lines.length).map(h => ({ name: h.t.name, group: h.t.group, pct: h.pct })), qc: D.qc, normalisation: D.norm, coregistration: D.coreg, refine: D.refine };
}
function renderOverlays() {
  $('dbs-overlays').innerHTML = D.overlays.map(o => `<span class="dbs-chip">${esc(cleanName(D.lib[o]?.meta.name || o))}<button data-o="${esc(o)}" title="Remove">×</button></span>`).join('');
  $('dbs-overlays').querySelectorAll('[data-o]').forEach(b => b.onclick = () => { D.overlays = D.overlays.filter(x => x !== b.dataset.o); renderOverlays(); redraw3d(); });
}

// ---------------------------------------------------------------- wiring
async function runBtn(id, fn) {
  const b = typeof id === 'string' ? $(id) : id; busy(b, true);
  try { await fn(); } catch (e) { if (!String(e?.message || e).includes('engine')) toast(String(e.message || e), true); console.warn(e); } finally { busy(b, false); }
}
$('dbs-tabs').querySelectorAll('button').forEach(b => b.onclick = () => openTab(b.dataset.t));
$('dbs-use-t1').onclick = () => runBtn('dbs-use-t1', useSessionT1);
const onFile = (id, fn) => $(id).addEventListener('change', (e) => { const f = e.target.files[0]; e.target.value = ''; if (f) fn(f).catch(err => toast(String(err.message || err), true)); });
onFile('in-dbs-pre', (f) => loadPre(f)); onFile('in-dbs-brain', (f) => loadPre(f, true)); onFile('in-dbs-post', loadPost); onFile('in-dbs-aseg', loadAseg);
onFile('in-dbs-session', async (f) => importSession(JSON.parse(await f.text())));
$('dbs-save').onclick = () => runBtn('dbs-save', async () => { const s = await exportSession(); if (!s) return toast('Nothing to save yet', true); download(`fixelmeg-dbs-${new Date().toISOString().slice(0, 10)}.json`, JSON.stringify({ format: 'fixelmeg-dbs-session', version: 1, ...s }), 'application/json'); });
$('dbs-norm').onclick = () => runBtn('dbs-norm', () => normalise());
$('dbs-coreg').onclick = () => runBtn('dbs-coreg', () => coregister());
$('dbs-run-all').onclick = () => runBtn('dbs-run-all', runAll);
$('dbs-compare').onclick = () => runBtn('dbs-compare', compareEngines);
$('dbs-qc-coreg').onclick = () => openInspector('coreg');
$('dbs-qc-norm').onclick = () => openInspector('norm');
['dx', 'dy', 'dz', 'sig'].forEach(k => $('dbs-rf-' + k).addEventListener('input', refineChanged));
$('dbs-rf-reset').onclick = () => { D.refine = { c: [...DEF_REFINE.c], d: [0, 0, 0], sigma: DEF_REFINE.sigma }; syncRefine(); refineChanged(); };
$('dbs-rf-here').onclick = () => { const p = selPoint(); if (!p) return toast('Select a contact or structure in the 3D view first'); D.refine.c = p.map(v => +v.toFixed(1)); syncRefine(); refineChanged(); };
$('dbs-detect').onclick = () => runBtn('dbs-detect', detect);
$('dbs-thr-auto').onchange = syncThreshold; $('dbs-thr').oninput = syncThreshold;
$('dbs-orm').onchange = () => renderOrient();
$('dbs-mk').oninput = () => renderOrient();
$('dbs-vta-model').onchange = (e) => { D.vtaModel = e.target.value; renderStim(); stimChanged(); };
$('dbs-ethr').onchange = (e) => { D.eThr = Math.max(0.05, +e.target.value || 0.2); stimChanged(); };
$('dbs-atlas').onchange = () => runBtn(null, async () => { $('dbs-atlas-out').innerHTML = kv('atlas', 'loading…'); D.tractGroups = null; await ensurePrimary(); await labelContacts(); refreshAll(); });
$('dbs-overlay').onchange = (e) => { const v = e.target.value; e.target.value = ''; if (!v) return; const slug = v.slice(4); if (D.overlays.includes(slug)) return; runBtn(null, async () => { await ensureLib(slug); D.overlays.push(slug); renderOverlays(); redraw3d(); }); };
$('dbs-show-art').onchange = async () => { if ($('dbs-show-art').checked && D.leads.length && !D.art) D.art = await eng.call('dbs_artifact_mni', []); redraw3d(); };
document.querySelectorAll('#dbs-vis-mode [data-m]').forEach(b => b.onclick = () => { if (b.dataset.m === 'custom' && D.visMode !== 'custom') { const slug = isLib(atlasId()) ? atlasId().slice(4) : atlasId(); D.custom = new Set(G.structs.filter(m => !m.userData.overlay).map(m => `${slug}|${m.userData.id}`)); } D.visMode = b.dataset.m; syncVisMode(); redraw3d(); renderStructList(); });
[['lh', 'dbs-h-lh'], ['rh', 'dbs-h-rh'], ['mid', 'dbs-h-mid']].forEach(([k, id]) => $(id).onchange = (e) => { D.hemi[k] = e.target.checked; redraw3d(); renderStructList(); });
$('dbs-struct-find').oninput = () => renderStructList();
[['brain', 'dbs-op-brain'], ['atlas', 'dbs-op-atlas']].forEach(([k, id]) => $(id).oninput = (e) => { D.op[k] = +e.target.value; e.target.nextElementSibling.textContent = (+e.target.value).toFixed(2); redraw3d(); });
document.querySelectorAll('#dbs-tract-mode [data-m]').forEach(b => b.onclick = () => { D.tractMode = b.dataset.m; document.querySelectorAll('#dbs-tract-mode [data-m]').forEach(x => x.classList.toggle('on', x === b)); redraw3d(); });
$('dbs-preset').innerHTML = Object.keys(PRESETS).map(n => `<option>${esc(n)}</option>`).join('');
$('dbs-preset').onchange = (e) => presetChanged(e.target.value);
buildOverlay();
syncRefine(); syncThreshold();
eng.ready.then(async () => {
  D.models = JSON.parse(await eng.call('dbs_lead_models', []));
  $('dbs-model').innerHTML = D.models.map(m => `<option>${esc(m.name)}</option>`).join('');
  refreshAll();
});
// atlas, pathways and the glass brain show as soon as the page is opened
let opened = false;
document.querySelector('nav#steps button[data-view=dbs]')?.addEventListener('click', () => {
  if (opened) return; opened = true;
  Promise.all([loadCatalog().then(ensurePrimary), ensureShell()]).then(() => { refreshAll(); }).catch((e) => console.warn('DBS atlas', e));
});

export const API = { useSessionT1, loadPre, loadPost, loadAseg, normalise, coregister, detect, orient, runAll, runQc, compareEngines, applyEngine, loadCatalog, ensurePrimary, ensureShell, ensureQcAssets, exportSession, importSession, openInspector, select, camView, presetChanged, setAdjust, addManualLead, refreshAll, vtaRadius, stimChanged, openTab, D, scene: () => scene, G };
window.DBS = API;
