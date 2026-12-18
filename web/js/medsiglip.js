// Medical image–text models on the T1 MRI (MRI step), run in Rust:
// Microsoft BiomedCLIP (MIT, ungated, the default: no account or token; CPU
// threads, ~0.5 s per slice) or Google MedSigLIP (google/medsiglip-448,
// Health AI Developer Foundations terms, gated: the user's own Hugging Face
// token or local files; WebGPU when available, CPU threads otherwise). Slices of the conformed T1 are embedded and scored
// for left–right asymmetry and for how much each differs from its
// neighbours; with the text encoder, zero-shot prompts and free-text search.
// A research tool, not a diagnosis.

import { $, S, eng, toast, fmtMs, esc, job, busy, csvRows, table, kv, record } from './core.js';
import { Figure } from './fig.js';
import { gotoVoxel } from './anat.js';

const M = { loaded: null, models: {}, r: null, thumbs: null, sel: -1 };
const TOKEN_KEY = 'fixelmeg-hf-token';
export const DEFAULT_PROMPTS = [
  'a T1-weighted brain MRI with no abnormality',
  'a brain MRI showing a tumor',
  'a brain MRI showing a stroke',
  'a brain MRI showing white matter lesions',
  'a brain MRI showing brain atrophy',
  'a brain MRI showing a hemorrhage',
  'a brain MRI with motion artifacts',
];

function setupControls() {
  const tok = $('msl-token');
  if (!tok) return;
  const saved = localStorage.getItem(TOKEN_KEY);
  if (saved) { tok.value = saved; $('msl-remember').checked = true; }
  if (!$('msl-prompts').value.trim()) $('msl-prompts').value = DEFAULT_PROMPTS.join('\n');
  $('msl-src').onchange = () => {
    const local = $('msl-src').value === 'local';
    document.querySelectorAll('.msl-hub').forEach(e => { e.style.display = local ? 'none' : ''; });
    document.querySelectorAll('.msl-local').forEach(e => { e.style.display = local ? '' : 'none'; });
  };
  $('msl-src').onchange();
  $('msl-model').onchange = () => {
    const g = $('msl-model').value === 'medsiglip';
    document.querySelectorAll('.msl-g').forEach(e => { e.style.display = g ? '' : 'none'; });
    if (g) $('msl-src').onchange(); else document.querySelectorAll('.msl-hub, .msl-local').forEach(e => { e.style.display = 'none'; });
    $('msl-run').disabled = !M.models[$('msl-model').value];
  };
  $('msl-model').onchange();
}

const BMC = { kind: 'biomedclip', repo: 'microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224', revision: '9f341de24bfb00180f1b847274256e9b65a3a32e', file: 'open_clip_pytorch_model.bin', config: 'tokenizer.json', size: 783705670 };

export async function loadBiomedClip() {
  const bar = $('msl-bar');
  const r = await job('BiomedCLIP download and install', () => eng.json('bo_load', [JSON.stringify(BMC)], (m, f) => {
    if (f >= 0) { bar.style.width = `${(100 * f).toFixed(1)}%`; $('msl-out').textContent = m; }
  }));
  M.models.biomedclip = r; M.loaded = r;
  $('msl-out').innerHTML = kv('model', 'BiomedCLIP') + kv('parameters', `${(r.params / 1e6).toFixed(0)} M`) + kv('weights', `${(r.bytes / 1e9).toFixed(2)} GB${r.cached ? ' (cached)' : ''}`);
  $('msl-run').disabled = false;
  toast('BiomedCLIP loaded', 'ok');
  return r;
}

export async function loadModel(opts = {}) {
  return (opts.model || $('msl-model').value) === 'medsiglip' ? loadMedSiglip(opts) : loadBiomedClip();
}

export async function loadMedSiglip(opts = {}) {
  const src = opts.source || $('msl-src').value;
  const text = opts.text ?? $('msl-text').checked;
  if (!(opts.agree ?? $('msl-agree').checked)) throw new Error('please confirm the Health AI Developer Foundations terms first');
  let files = [];
  const spec = { text };
  if (src === 'local') {
    files = [...($('msl-files').files || [])];
    if (!files.length) throw new Error('choose the downloaded MedSigLIP files (model.safetensors, config.json, tokenizer.json)');
  } else {
    spec.token = (opts.token ?? $('msl-token').value).trim();
    if (!spec.token) throw new Error('enter your Hugging Face token (the MedSigLIP repository is gated)');
    if ($('msl-remember').checked) localStorage.setItem(TOKEN_KEY, spec.token); else localStorage.removeItem(TOKEN_KEY);
  }
  const bar = $('msl-bar');
  const r = await job('MedSigLIP download and install', () => eng.json('msl_load', [JSON.stringify(spec), files], (m, f) => {
    if (f >= 0) { bar.style.width = `${(100 * f).toFixed(1)}%`; $('msl-out').textContent = m; }
  }));
  M.loaded = r; M.models.medsiglip = r;
  $('msl-out').innerHTML = kv('model', 'MedSigLIP') + kv('source', esc(r.source)) + kv('encoders', [r.vision && 'image', r.text && 'text'].filter(Boolean).join(' + ')) +
    kv('parameters', `${(r.params / 1e6).toFixed(0)} M`) + kv('weights', `${(r.bytes / 1e9).toFixed(2)} GB${r.cached ? ' (cached)' : ''}`);
  $('msl-run').disabled = false;
  toast(`MedSigLIP loaded (${[r.vision && 'image', r.text && 'text'].filter(Boolean).join(' + ')} encoder)`, 'ok');
  return r;
}

function request() {
  const model = $('msl-model').value;
  const planes = [...document.querySelectorAll('[data-msl-plane]:checked')].map(e => e.dataset.mslPlane);
  return {
    planes: planes.length ? planes : ['axial'], per_plane: +$('msl-n').value || 16, mirror: $('msl-mirror').checked,
    brain_only: $('msl-brain').checked, coverage: +$('msl-cov').value || 0.7,
    model, size: model === 'medsiglip' ? 448 : 224, norm: model === 'medsiglip' ? 'siglip' : 'clip',
    prompts: $('msl-prompts').value.split('\n').map(s => s.trim()).filter(Boolean), query: $('msl-query').value.trim(), z: +$('msl-z').value || 3,
  };
}

export async function runMedSiglip(opts = {}) {
  if (!S.hasMri) throw new Error('load a T1 MRI first (Data step)');
  const req = { ...request(), ...opts };
  if (!M.models[req.model]) throw new Error(`load ${req.model === 'medsiglip' ? 'MedSigLIP' : 'BiomedCLIP'} first`);
  const bar = $('msl-bar');
  const r = await job(`${req.model === 'medsiglip' ? 'MedSigLIP' : 'BiomedCLIP'} slices`, () => eng.json('msl_run', [JSON.stringify(req), opts.device || $('msl-dev').value], (m, f) => {
    if (f >= 0) { bar.style.width = `${(100 * f).toFixed(1)}%`; $('msl-run-out').textContent = m; }
    else if (f === -2) toast(m);
  }));
  M.thumbs = await eng.call('msl_thumbs');
  show(r);
  record('msl_run', req);
  const per = r.embed_ms / r.n_images;
  $('msl-run-out').innerHTML = `${r.n_images} images (${r.slices.length} slices${r.n_images > r.slices.length ? ' + mirrors' : ''}) on ${r.device === 'webgpu' ? 'WebGPU' : 'CPU threads'} in ${fmtMs(r.embed_ms)} (${fmtMs(per)} per image)` +
    ` · ${r.unusual.length} flagged` + (r.text_encoder ? '' : '<div class="hint">Load the text encoder for zero-shot labels and search.</div>');
  return r;
}

export async function searchMedSiglip(query) {
  if (!M.r) throw new Error('embed the slices first');
  const req = { ...request(), query: query ?? $('msl-query').value.trim() };
  const r = await job('Slice search', () => eng.json('msl_analyze', [JSON.stringify(req)]));
  r.device = M.r.device; r.n_images = M.r.n_images; r.embed_ms = M.r.embed_ms;
  show(r);
  return r;
}

function show(r) {
  M.r = r; S.msl = r; M.sel = -1;
  fGrid.redraw();
  renderTable();
}

const fmt = (v, d = 3) => v == null || !isFinite(v) ? '–' : (+v).toFixed(d);

function renderTable() {
  const r = M.r, el = $('msl-table');
  if (!r) return;
  const order = r.ranking.length ? r.ranking : r.slices.map((_, i) => i);
  const head = ['#', 'plane', 'slice', 'asym.', 'asym. z', 'novelty z', r.text_encoder ? 'top prompt' : '', r.query ? 'query p' : ''].filter((h, i) => h || i < 6);
  const rows = order.map(i => {
    const s = r.slices[i];
    const row = [i + 1, s.plane, s.index, fmt(s.asymmetry, 4), fmt(s.asymmetry_z, 1), fmt(s.novelty_z, 1)];
    if (r.text_encoder) row.push(s.top ? `${esc(s.top.prompt)} <span class="dim">${(100 * s.top.p).toFixed(1)}%</span>` : '–');
    if (r.query) row.push(s.query_p != null ? `${(100 * s.query_p).toFixed(1)}%` : '–');
    return row;
  });
  let html = '';
  if (r.text_encoder && r.prompts.length) {
    html += `<div class="pad">${table(['prompt', 'mean probability'], r.prompts.map((p, k) => [esc(p), `${(100 * r.mean_probs[k]).toFixed(1)}%`]), { num: [1] })}</div>`;
  }
  html += table(head, rows, { num: [0, 2, 3, 4, 5], rowAttr: k => `data-msl="${order[k]}" class="${r.slices[order[k]].unusual ? 'flag' : ''}"` });
  el.innerHTML = html;
  $('msl-note').textContent = `${r.slices.length} slices · ${r.unusual.length} flagged`;
  $('msl-note').title = `robust z ≥ ${r.z}${r.query ? ` · ranked by “${r.query}”` : ''}`;
  el.querySelectorAll('tr[data-msl]').forEach(tr => tr.onclick = () => select(+tr.dataset.msl));
}

function select(i) {
  const s = M.r?.slices[i]; if (!s) return;
  M.sel = i;
  const v = [128, 128, 128];
  v[{ axial: 1, coronal: 2, sagittal: 0 }[s.plane]] = s.index;
  gotoVoxel(v);
  fGrid.redraw();
  document.querySelectorAll('#msl-table tr[data-msl]').forEach(tr => tr.classList.toggle('sel', +tr.dataset.msl === i));
}

/** Colour value of slice i under the current colour mode, in [0, 1]. */
function score(i) {
  const r = M.r, s = r.slices[i], mode = $('msl-color')?.value || 'auto';
  const zc = z => z == null || !isFinite(z) ? 0 : Math.max(0, Math.min(1, z / (2 * r.z)));
  if ((mode === 'auto' && r.query) || mode === 'query') return s.query_p ?? 0;
  if (mode === 'asymmetry') return zc(s.asymmetry_z);
  if (mode === 'novelty') return zc(s.novelty_z);
  return Math.max(zc(s.asymmetry_z), zc(s.novelty_z));
}

const fGrid = new Figure($('f-msl'), {
  id: 'medsiglip', section: 'mri', title: 'Medical-model slice screen', zoom: null,
  subtitle: 'T1 slices embedded by BiomedCLIP or MedSigLIP · bar = asymmetry / novelty z or query match · red = flagged · click a slice to open it in the viewer · research use only',
  empty: 'Load a medical image model and embed slices (Medical image model, left panel).',
  ready: () => !!M.r && !!M.thumbs,
  render(ctx, w, h, f, pal) {
    const r = M.r, n = r.slices.length, T = 96;
    const order = r.ranking.length ? r.ranking : r.slices.map((_, i) => i);
    const cols = Math.max(1, Math.floor((w - 16) / 118)), cell = (w - 16) / cols;
    const sz = Math.min(cell - 10, 140), rowH = sz + 34;
    const tmp = f._tmp || (f._tmp = document.createElement('canvas')); tmp.width = T; tmp.height = T;
    const tctx = tmp.getContext('2d'), img = tctx.createImageData(T, T);
    ctx.font = `10px ${pal.font}`; ctx.textBaseline = 'top'; ctx.textAlign = 'left';
    const boxes = [];
    order.forEach((i, k) => {
      const cx = 8 + (k % cols) * cell, cy = 8 + Math.floor(k / cols) * rowH;
      if (cy > h) return;
      const off = i * T * T;
      for (let p = 0; p < T * T; p++) { const v = M.thumbs[off + p]; img.data[4 * p] = img.data[4 * p + 1] = img.data[4 * p + 2] = v; img.data[4 * p + 3] = 255; }
      tctx.putImageData(img, 0, 0);
      ctx.imageSmoothingEnabled = true; ctx.drawImage(tmp, cx, cy, sz, sz);
      const s = r.slices[i];
      if (s.unusual) { ctx.strokeStyle = pal.bad; ctx.lineWidth = 2.5; ctx.strokeRect(cx - 1, cy - 1, sz + 2, sz + 2); }
      if (M.sel === i) { ctx.strokeStyle = pal.acc; ctx.lineWidth = 3; ctx.strokeRect(cx - 3, cy - 3, sz + 6, sz + 6); }
      const v = score(i);
      ctx.fillStyle = pal.grid; ctx.fillRect(cx, cy + sz + 3, sz, 5);
      ctx.fillStyle = s.unusual ? pal.bad : pal.acc; ctx.fillRect(cx, cy + sz + 3, sz * v, 5);
      ctx.fillStyle = pal.dim;
      const lab = `${s.plane[0].toUpperCase()}${s.index}` + (r.query && s.query_p != null ? ` · ${(100 * s.query_p).toFixed(0)}%` : s.asymmetry_z != null ? ` · z ${fmt(Math.max(s.asymmetry_z ?? -9, s.novelty_z ?? -9), 1)}` : '');
      ctx.fillText(lab, cx, cy + sz + 11);
      if (s.top) { ctx.fillStyle = pal.fg; const t = s.top.prompt.replace(/^an? (t1-weighted )?brain mri (showing |with )?/i, ''); ctx.fillText(t.length > 22 ? t.slice(0, 21) + '…' : t, cx, cy + sz + 22); }
      boxes.push([cx, cy, sz, i]);
    });
    ctx.textBaseline = 'alphabetic';
    return { boxes };
  },
  hover(px, py, f) {
    const b = f.L?.boxes?.find(([x, y, s]) => px >= x && px <= x + s && py >= y && py <= y + s); if (!b) return null;
    const s = M.r.slices[b[3]];
    const lines = [`asymmetry ${fmt(s.asymmetry, 4)} (z ${fmt(s.asymmetry_z, 1)})`, `novelty ${fmt(s.novelty, 4)} (z ${fmt(s.novelty_z, 1)})`];
    if (s.top) lines.push(`top prompt: ${esc(s.top.prompt)} (${(100 * s.top.p).toFixed(1)}%)`);
    if (s.query_p != null) lines.push(`“${esc(M.r.query)}”: ${(100 * s.query_p).toFixed(1)}%`);
    return { html: `<b>${s.plane} slice ${s.index}</b>${s.unusual ? ' · <b>flagged</b>' : ''}<br>${lines.join('<br>')}`, text: `${s.plane} ${s.index}`, anchor: { space: 'px', x: px, y: py } };
  },
  click(px, py, hit, f) { const b = f.L?.boxes?.find(([x, y, s]) => px >= x && px <= x + s && py >= y && py <= y + s); if (b) select(b[3]); },
  csv() {
    const r = M.r;
    return csvRows(['plane', 'index', 'ras_x', 'ras_y', 'ras_z', 'asymmetry', 'asymmetry_z', 'novelty', 'novelty_z', 'unusual', ...r.prompts.map(p => `p: ${p}`), ...(r.query ? [`p: ${r.query}`] : [])],
      r.slices.map((s, i) => [s.plane, s.index, ...s.ras.map(v => v.toFixed(1)), fmt(s.asymmetry, 5), fmt(s.asymmetry_z, 2), fmt(s.novelty, 5), fmt(s.novelty_z, 2), s.unusual ? 1 : 0, ...(r.probs[i] || []).map(v => v.toFixed(5)), ...(r.query ? [fmt(s.query_p, 5)] : [])]));
  },
  json() { const r = M.r; return { model: r.model === 'medsiglip' ? 'google/medsiglip-448' : BMC.repo, device: r.device, z: r.z, prompts: r.prompts, mean_probs: r.mean_probs, query: r.query, slices: r.slices }; },
});

window.addEventListener('fx-mri-loaded', () => { M.r = null; M.thumbs = null; fGrid.redraw(); $('msl-table').innerHTML = ''; });

function wire() {
  setupControls();
  const on = (id, f) => { const b = $(id); if (!b) return; b.onclick = async () => { busy(b, true); try { await f(); } catch (e) { toast(String(e.message || e), true); } finally { busy(b, false); } }; };
  on('msl-load', () => loadModel());
  on('msl-run', () => runMedSiglip());
  on('msl-search', () => searchMedSiglip());
  $('msl-query')?.addEventListener('keydown', e => { if (e.key === 'Enter' && M.r) $('msl-search').click(); });
  $('msl-color')?.addEventListener('change', () => fGrid.redraw());
}
wire();

export const figs = { fGrid };
export const state = M;
