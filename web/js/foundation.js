// Foundation models: Meta's Universal Brain Model (MEG, EEG and fMRI encoders) run
// in Rust (fxcore fm/ubm.rs, validated against facebookresearch/universal-brain
// in validation/val_ubm.py). Weights download on demand from the Hugging Face
// Hub (only the tensors of one device, by HTTP Range requests) and stay in the
// browser cache. Analyses on the embeddings: 2-D maps (PCA, exact t-SNE),
// decoding (ridge, as scikit-learn RidgeClassifierCV), few-shot prototype
// curves, representational similarity, unusual segments and embedding states.
import { $, S, eng, toast, fmtMs, kv, esc, job, busy, markDone, record, table, csvRows } from './core.js';
import * as P from './plots.js';
import { Figure, bus } from './fig.js';
import { cmaps, css } from './theme.js';
import { fig3d } from './anat.js';
import { meshFrom, convexity } from './brain3d.js';

export const MODELS = {
  'ubm-xtiny': { repo: 'facebook/universal-brain-xtiny', label: 'Universal Brain Model · XTiny (1.6M)', license: 'CC BY-NC 4.0' },
  'ubm-tiny': { repo: 'facebook/universal-brain-tiny', label: 'Universal Brain Model · Tiny (5.3M)', license: 'CC BY-NC 4.0' },
  'ubm-small': { repo: 'facebook/universal-brain-small', label: 'Universal Brain Model · Small (21M)', license: 'CC BY-NC 4.0' },
  'ubm-base': { repo: 'facebook/universal-brain-base', label: 'Universal Brain Model · Base (85M)', license: 'CC BY-NC 4.0' },
  'bo-tiny': { kind: 'brainomni', repo: 'OpenTSLab/BrainOmni', file: 'tiny/BrainOmni.pt', config: 'tiny/model_cfg.json', label: 'BrainOmni · Tiny (11M)', license: 'MIT' },
  'bo-base': { kind: 'brainomni', repo: 'OpenTSLab/BrainOmni', file: 'base/BrainOmni.pt', config: 'base/model_cfg.json', label: 'BrainOmni · Base (33M)', license: 'MIT' },
  // EEG foundation models (braindecode re-hosts, BSD-3-Clause; fxcore fm/eegfm.rs, validation/val_eegfm.py)
  'labram': { kind: 'eeg', eeg: 'labram', repo: 'braindecode/labram-pretrained', file: 'model.safetensors', label: 'LaBraM (5.8M)', license: 'BSD-3-Clause', win: 4, maxWin: 16,
    pre: 'LaBraM pipeline: EEG channels matched to its 128-name 10-05 vocabulary (by name, else by position), notch 50/60 Hz, 200 Hz, 0.1–75 Hz, unit 0.1 mV; tokens are 1 s of one channel (temporal conv), windows up to 16 s.' },
  'cbramod': { kind: 'eeg', eeg: 'cbramod', repo: 'braindecode/cbramod-pretrained', file: 'model.safetensors', label: 'CBraMod (4.9M)', license: 'BSD-3-Clause', win: 10, maxWin: 30,
    pre: 'CBraMod pipeline: all EEG channels, ordered front to back like its 19 pretraining channels, notch 50/60 Hz, 200 Hz, 0.3–75 Hz, unit 100 µV; tokens are 1 s of one channel (conv + spectrum), criss-cross attention over channels and time.' },
  'eegpt': { kind: 'eeg', eeg: 'eegpt', repo: 'braindecode/eegpt-pretrained', file: 'model.safetensors', label: 'EEGPT (25M)', license: 'BSD-3-Clause', win: 4, maxWin: 30,
    pre: 'EEGPT pipeline: EEG channels matched to its 62 10-10 channels, average reference, notch 50/60 Hz, 256 Hz, unit mV; every 250 ms patch (125 ms step) is summarized by 4 summary tokens across channels.' },
  'biot': { kind: 'eeg', eeg: 'biot', repo: 'braindecode/biot-pretrained-six-datasets-18chs', file: 'model.safetensors', label: 'BIOT (3.4M)', license: 'BSD-3-Clause', win: 10, maxWin: 30,
    pre: 'BIOT pipeline: 18 bipolar channels (banana montage + C3-A2, C4-A1) built from matched electrodes, notch 50/60 Hz, 200 Hz, 0.1–75 Hz, each channel divided by its 95th percentile; tokens are 1 s spectra (0.5 s step).' },
  // UBM fMRI encoder: CIFTI 91k grayordinates, 407 surface patches (fxcore fm/fslr.rs, session_fmrifm.rs, validation/val_ubm_fmri.py)
  'ubm-fmri-xtiny': { kind: 'fmri', repo: 'facebook/universal-brain-xtiny', label: 'UBM fMRI · XTiny', license: 'CC BY-NC 4.0' },
  'ubm-fmri-tiny': { kind: 'fmri', repo: 'facebook/universal-brain-tiny', label: 'UBM fMRI · Tiny', license: 'CC BY-NC 4.0' },
  'ubm-fmri-small': { kind: 'fmri', repo: 'facebook/universal-brain-small', label: 'UBM fMRI · Small', license: 'CC BY-NC 4.0' },
  'ubm-fmri-base': { kind: 'fmri', repo: 'facebook/universal-brain-base', label: 'UBM fMRI · Base', license: 'CC BY-NC 4.0' },
};
const FMRI_PREFIXES = ['tokenizers.fmri.input_proj.', 'tokenizers.fmri.encoder_', 'encoder.', 'register_tokens'];
const FMRI_PRE = 'UBM fMRI pipeline: BOLD on the CIFTI 91k grayordinates (a .dtseries.nii as is, or the step 11 series sampled at each grayordinate’s MNI position), linear detrend and z-score per grayordinate, 1 Hz; a window starting at t reads the BOLD from t + 5 s; tokens are 2 s of one HCP-MMP1.0 area or subcortical part (360 + 47 patches). Epochs come from the fMRI events.';
const TOKEN_NAMES = { 'ubm-fmri': 'UBM fMRI area tokens', ubm: 'Universal Brain Model tokens', brainomni: 'BrainOmni source tokens', labram: 'LaBraM tokens', cbramod: 'CBraMod tokens', eegpt: 'EEGPT summary tokens', biot: 'BIOT tokens' };
const UBM_PRE = 'The model’s own preprocessing is applied to the current data: notch at 50/60 Hz harmonics, 0.1–75 Hz, 200 Hz, per-channel robust scaling, ±20 clipping; tokens are 0.5 s of one channel. Epochs come from step 3.';
const BO_PRE = 'BrainOmni pipeline: notch 50/60 Hz, 256 Hz, 0.1–96 Hz, per-window normalization per sensor type; MEG and EEG channels are tokenized per 2 s and mapped onto 16 latent sources. Epochs come from step 3.';
const TOKENIZER = { repo: 'OpenTSLab/BrainOmni', file: 'braintokenizer/BrainTokenizer.pt', config: 'braintokenizer/model_cfg.json', label: 'BrainOmni tokenizer (6.1M)' };
const prefixes = (dev) => [`tokenizers.${dev}.`, 'encoder.', 'register_tokens'];

const FM = { model: null, emb: null, res: null, rec: null, trace: null, tok: false, map: null, history: [], fslr: null, align: null, cifti: null };
S.fm = FM;

async function runBtn(id, fn) {
  const b = $(id); busy(b, true);
  try { await fn(); } catch (e) { toast(String(e.message || e), true); } finally { busy(b, false); }
}
const progressTo = (el) => (msg, f) => { if (typeof f === 'number' && f >= 0) el.innerHTML = `<span class="kv">${esc(msg)}</span><div class="pbar"><i style="width:${(100 * Math.min(1, f)).toFixed(1)}%"></i></div>`; };

// ----------------------------------------------------------------- model
export async function loadModel(req) {
  const m = MODELS[req.model]; if (!m) throw new Error('unknown model');
  if (m.kind === 'fmri') return loadFmri(req, m);
  if (!S.info) throw new Error('load a MEG or EEG recording first');
  if (m.kind === 'eeg') {
    const spec = { id: req.model, repo: m.repo, file: m.file, config: 'config.json', kind: m.eeg };
    const r = await job(m.label, () => eng.json('bo_load', [JSON.stringify(spec)], progressTo($('fm-model-out'))));
    FM.model = { ...r, key: req.model, label: m.label, license: m.license, device: 'eeg' }; FM.emb = null; FM.res = null;
    record('fm_model', { req });
    let map = null;
    try { map = await eng.json('eeg_channel_map', []); } catch (e) { map = { error: String(e.message || e) }; }
    FM.map = map;
    const byPos = map.rows ? map.rows.filter(x => x.how.startsWith('position')).length : 0;
    $('fm-model-out').innerHTML = kv('model', esc(m.label)) + kv('reads', 'EEG') + kv('encoder', `${r.layers} transformer blocks × ${r.dim}, ${(r.params / 1e6).toFixed(2)}M parameters`) +
      kv('channels', map.error ? `<span class="bad">${esc(map.error)}</span>` : `${map.rows.length} model channels${byPos ? ` (${byPos} matched by position)` : ''}${map.unmapped.length ? `, ${map.unmapped.length} EEG channels without a place` : ''}`) +
      kv('weights', `${(r.bytes / 1e6).toFixed(1)} MB${r.cached ? ' (browser cache)' : ' (downloaded from Hugging Face)'}`) + kv('license', esc(m.license)) + kv('time', fmtMs(r.ms)) +
      (map.rows ? `<details class="fm-map"><summary>channel mapping</summary>${table(['model', 'recording', 'matched by'], map.rows.map(x => [esc(x.model), esc(x.recording) + (x.bad ? ' · bad' : ''), esc(x.how)]))}</details>` : '');
    if (m.win) { $('fm-win').value = m.win; $('fm-win').max = m.maxWin; }
    redraw();
    return r;
  }
  if (m.kind === 'brainomni') {
    const spec = { id: req.model, repo: m.repo, file: m.file, config: m.config, role: 'omni' };
    const r = await job(m.label, () => eng.json('bo_load', [JSON.stringify(spec)], progressTo($('fm-model-out'))));
    FM.model = { ...r, key: req.model, label: m.label, license: m.license, device: 'meg+eeg' }; FM.emb = null; FM.res = null;
    record('fm_model', { req });
    $('fm-model-out').innerHTML = kv('model', esc(m.label)) + kv('reads', 'MEG and EEG together (16 latent sources)') + kv('encoder', `tokenizer + ${r.layers} transformer blocks × ${r.dim}, ${(r.params / 1e6).toFixed(2)}M parameters`) +
      kv('weights', `${(r.bytes / 1e6).toFixed(1)} MB${r.cached ? ' (browser cache)' : ' (downloaded from Hugging Face)'}`) + kv('license', esc(m.license)) + kv('time', fmtMs(r.ms));
    redraw();
    return r;
  }
  const device = req.device && req.device !== 'auto' ? req.device : await eng.call('fm_device', []);
  const spec = { id: req.model, repo: m.repo, revision: 'main', device, prefixes: prefixes(device) };
  const r = await job(`${m.label} (${device.toUpperCase()})`, () => eng.json('fm_load', [JSON.stringify(spec)], progressTo($('fm-model-out'))));
  FM.model = { ...r, key: req.model, label: m.label, license: m.license }; FM.emb = null; FM.res = null;
  record('fm_model', { req });
  $('fm-model-out').innerHTML = kv('model', esc(m.label)) + kv('device', device.toUpperCase()) + kv('encoder', `${r.layers} layers × ${r.dim}, ${r.heads} heads, ${(r.params / 1e6).toFixed(2)}M parameters`) +
    kv('weights', `${(r.bytes / 1e6).toFixed(1)} MB${r.cached ? ' (browser cache)' : ' (downloaded from Hugging Face)'}`) + kv('license', esc(m.license) + ', non-commercial use') + kv('time', fmtMs(r.ms));
  redraw();
  return r;
}
async function loadFmri(req, m) {
  const out = $('fm-model-out');
  let lay = FM.fslr;
  if (!lay) {
    const r = await job('grayordinate layout (HCP template, HCP-MMP1.0, fs_LR 32k)', () => eng.json('fslr_load', [], progressTo(out)));
    const mesh = [];
    for (const h of [0, 1]) {
      const [pos, tri, patch] = await Promise.all([eng.call('fslr_mesh_pos', [h]), eng.call('fslr_mesh_tri', [h]), eng.call('fslr_vertex_patch', [h])]);
      mesh.push({ pos, tri, patch, conv: convexity(pos, tri) });
    }
    lay = FM.fslr = { ...r, mesh };
  }
  const spec = { id: req.model, repo: m.repo, revision: 'main', device: 'fmri', prefixes: FMRI_PREFIXES };
  const r = await job(`${m.label}`, () => eng.json('fm_load', [JSON.stringify(spec)], progressTo(out)));
  FM.model = { ...r, key: req.model, label: m.label, license: m.license, device: 'fmri' }; FM.emb = null;
  record('fm_model', { req });
  out.innerHTML = kv('model', esc(m.label)) + kv('reads', `fMRI on ${lay.patches} surface patches (${lay.areas} HCP-MMP1.0 areas + ${lay.subcortical} subcortical parts)`) +
    kv('encoder', `${r.layers} layers × ${r.dim}, ${r.heads} heads, ${(r.params / 1e6).toFixed(1)}M parameters (with the per-area readout)`) +
    kv('weights', `${(r.bytes / 1e6).toFixed(1)} MB${r.cached ? ' (browser cache)' : ' (downloaded from Hugging Face)'}`) + kv('layout files', `${(lay.bytes / 1e6).toFixed(1)} MB${lay.cached ? ' (browser cache)' : ' (HCP Pipelines, hcp-utils, TemplateFlow)'}`) +
    kv('license', esc(m.license) + ', non-commercial use') + kv('time', fmtMs(r.ms));
  $('fm-win').value = 16; $('fm-win').max = 16; $('fm-step').value = 8; $('fm-dur').value = 16; $('fm-dur').step = 2;
  syncSource();
  redraw();
  return r;
}

async function loadChosen() {
  const kd = MODELS[$('fm-model').value]?.kind;
  if ((!kd || kd === 'fmri') && !$('fm-agree').checked) throw new Error('Tick the licence box first: the Universal Brain Model weights are licensed CC BY-NC 4.0 (non-commercial use).');
  return loadModel({ model: $('fm-model').value, device: $('fm-dev').value });
}
$('fm-load').onclick = () => runBtn('fm-load', async () => {
  const r = await loadChosen();
  // the model's own filtering of the recording runs now, while the settings below are being read
  if (!MODELS[$('fm-model').value]?.kind) eng.call('fm_warm', []).catch(() => { });
  return r;
});

function syncModel() {
  const m = MODELS[$('fm-model').value] || {}, kind = m.kind || 'ubm';
  document.querySelectorAll('.fm-ubm').forEach(e => e.style.display = kind === 'ubm' || kind === 'fmri' ? '' : 'none');
  document.querySelectorAll('.fm-fmri').forEach(e => e.style.display = kind === 'fmri' ? '' : 'none');
  document.querySelectorAll('.fm-meeg').forEach(e => e.style.display = kind === 'fmri' ? 'none' : '');
  document.querySelectorAll('.fm-bo').forEach(e => e.style.display = kind === 'brainomni' ? '' : 'none');
  document.querySelectorAll('.fm-eeg').forEach(e => e.style.display = kind === 'eeg' ? '' : 'none');
  $('fm-dev').disabled = kind !== 'ubm';
  if (kind === 'fmri') syncSource();
  $('fm-pre-hint').textContent = kind === 'fmri' ? FMRI_PRE : kind === 'eeg' ? m.pre + ' Epochs come from step 3.' : kind === 'brainomni' ? BO_PRE : UBM_PRE;
}
$('fm-model').addEventListener('change', syncModel);
syncModel();

// ----------------------------------------------------------------- embed
export async function embed(req) {
  if (!FM.model) throw new Error('load a model first');
  const r = await job('foundation-model embeddings', () => eng.json('fm_embed', [JSON.stringify(req)], progressTo($('fm-emb-out'))));
  FM.emb = r; FM.embReq = req; FM.res = null;
  record('fm_embed', { req });
  if (r.device === 'fmri') {
    $('fm-emb-out').innerHTML = kv('windows', `${r.n_windows} × ${r.window_s} s (${esc(r.mode)}; BOLD read ${r.bold_delay_s} s later)`) + kv('source', esc(r.source)) +
      kv('grayordinates with signal', pct(r.coverage)) + kv('tokens per window', `${r.tokens_per_window} (${r.n_valid} patches × ${r.tokens_per_window / Math.max(1, r.n_valid)} time tokens)`) +
      (r.conditions.length ? kv('conditions', r.conditions.map(esc).join(', ')) : '') + kv('time', `${fmtMs(r.ms)} (${fmtMs(r.ms_per_window)} per window)`);
    return analyze(areq());
  }
  $('fm-emb-out').innerHTML = kv('windows', `${r.n_windows} × ${r.window_s} s (${esc(r.mode)})`) + kv('tokens per window', r.model === 'eegpt' ? `${r.tokens_per_window} (4 summary tokens × ${r.tokens_per_window / 4} patches, from ${r.n_channels} channels)` : MODELS[FM.model?.key]?.kind === 'eeg' ? `${r.tokens_per_window} (${r.rows} channels × ${r.tokens_per_window / r.rows} patches${r.n_dropped ? `, ${r.n_dropped} bad left out` : ''})` : r.model === 'brainomni' ? `${r.tokens_per_window} (${r.sources} sources from ${r.n_channels} channels${r.n_dropped ? `, ${r.n_dropped} bad left out` : ''})` : `${r.tokens_per_window} (${r.n_channels} channels${r.n_dropped ? `, ${r.n_dropped} without position dropped` : ''})`) +
    (r.conditions.length ? kv('conditions', r.conditions.map(esc).join(', ')) : '') + kv('time', `${fmtMs(r.ms)}${r.n_reused < r.n_windows || r.n_reused == null ? ` (${fmtMs(r.ms_per_window)} per window)` : ''}`) +
    (r.backend ? kv('computed on', `${r.backend === 'webgpu' ? 'graphics card' : 'CPU'}${r.n_reused ? `, ${r.n_reused} of ${r.n_windows} windows reused` : ''}${r.gpu_error ? ' (the graphics card could not be used)' : ''}`) : '');
  return analyze(areq());
}
const ereq = () => ({ mode: $('fm-mode').value, win: +$('fm-win').value || 8, step: +$('fm-step').value || 4, duration: +$('fm-dur').value || 1, offset: +$('fm-off').value || 0, source: $('fm-src').value, space: $('fm-space').value, compute: $('fm-compute').value });
$('fm-embed').onclick = () => runBtn('fm-embed', async () => {
  if (FM.model?.key !== $('fm-model').value) await loadChosen(); // one click is enough
  return embed(ereq());
});
$('fm-mode').addEventListener('change', syncMode);
function syncMode() { const ep = $('fm-mode').value === 'epochs'; document.querySelectorAll('.fm-cont').forEach(e => e.style.display = ep ? 'none' : ''); document.querySelectorAll('.fm-ep').forEach(e => e.style.display = ep ? '' : 'none'); }
syncMode();

// --------------------------------------------------------------- analyse
const areq = () => ({ perplexity: +$('fm-perp').value || 30, folds: +$('fm-folds').value || 5, states: +$('fm-k').value || 3, z_thresh: +$('fm-z').value || 3.5, seed: 0 });
export async function analyze(req) {
  const r = await job('foundation-model analyses', () => eng.json('fm_analyze', [JSON.stringify(req)]));
  FM.res = r; FM.req = req;
  record('fm_analyze', { req });
  if (r.decode && FM.model) {
    const h = { model: FM.model.label, win: FM.emb?.window_s, acc: r.decode.model.acc, sd: r.decode.model.sd, signal: r.decode.signal.acc };
    FM.history = FM.history.filter(x => x.model !== h.model).concat([h]);
  }
  const o = [];
  if (r.decode) o.push(kv('decoding', `model ${pct(r.decode.model.acc)} vs signal ${pct(r.decode.signal.acc)} (chance ${pct(r.decode.chance)})`));
  if (r.rsa?.rho != null) o.push(kv('RSA model ↔ signal', `ρ = ${r.rsa.rho.toFixed(3)}`));
  if (r.outliers) o.push(kv('unusual segments', `${r.outliers.segments.length} (z > ${r.outliers.threshold})`));
  if (r.channels) o.push(kv(r.channels.fmri ? 'area geometry ↔ functional connectivity' : 'channel geometry ↔ signal correlation', `ρ = ${r.channels.rho.toFixed(3)}, p = ${fmtP(r.channels.p)}`));
  if (r.areas) o.push(kv('best areas (decoding)', r.areas.top.slice(0, 5).map(a => `${esc(a.name)} ${pct(a.acc)}`).join(' · ') + ` · ${r.areas.n_above} of ${r.areas.n_tested} above the corrected threshold ${pct(r.areas.threshold)}`));
  o.push(kv('time', fmtMs(r.ms)));
  $('fm-an-out').innerHTML = o.join('');
  $('fm-bad').disabled = !(r.outliers?.segments?.length);
  markDone('fm'); redraw();
  return r;
}
$('fm-analyze').onclick = () => runBtn('fm-analyze', () => analyze(areq()));
$('fm-bad').onclick = () => runBtn('fm-bad', async () => {
  const segs = FM.res?.outliers?.segments || [];
  const r = await eng.json('fm_annotate', [JSON.stringify(segs), 'BAD_fm_unusual']);
  record('fm_annotate', { segs });
  toast(`${r.added} BAD_fm_unusual annotations added`, 'ok');
});
['fm-map-kind', 'fm-color'].forEach(id => $(id).addEventListener('change', () => fMap.redraw()));
document.querySelector('nav#steps button[data-view=fm]')?.addEventListener('click', () => redraw());

// ------------------------------------------------------- fMRI inputs
function syncSource() {
  const src = $('fm-src').value;
  document.querySelectorAll('.fm-cifti').forEach(e => e.style.display = src === 'cifti' ? '' : 'none');
  document.querySelectorAll('.fm-vol').forEach(e => e.style.display = src === 'volume' ? '' : 'none');
}
$('fm-src').addEventListener('change', syncSource);
export async function loadCifti(file, tr = 0) {
  if (!FM.fslr) throw new Error('load a UBM fMRI model first (it fetches the grayordinate template)');
  const buf = new Uint8Array(await file.arrayBuffer());
  const r = await job('CIFTI series', () => eng.json('fm_load_cifti', [buf, file.name, tr]));
  FM.cifti = r;
  $('fm-src').value = 'cifti'; syncSource();
  $('fm-cifti-out').innerHTML = kv('series', `${esc(r.name)}: ${r.nt} × ${r.tr} s (${(r.duration / 60).toFixed(1)} min)`) + kv('grayordinates', `${r.grayordinates} of 91,282 with signal`);
  return r;
}
export function parseEventsTsv(text) {
  const lines = text.split(/\r?\n/).filter(l => l.trim());
  const head = lines.shift().split('\t').map(x => x.trim());
  const io = head.indexOf('onset'), idur = head.indexOf('duration'), it = head.indexOf('trial_type');
  if (io < 0) throw new Error('events.tsv needs an onset column');
  return lines.map(l => { const c = l.split('\t'); return { onset: +c[io], duration: idur >= 0 ? +c[idur] || 0 : 0, trial_type: it >= 0 ? c[it].trim() : 'task' }; }).filter(e => isFinite(e.onset));
}
export async function loadCiftiEvents(text) {
  const ev = parseEventsTsv(text);
  const r = await eng.json('fm_cifti_events', [JSON.stringify(ev)]);
  $('fm-cifti-out').innerHTML += kv('events', `${r.n} (${r.conditions.map(esc).join(', ')})`);
  return r;
}
$('fm-cifti').addEventListener('change', (e) => { const f = e.target.files[0]; if (f) runBtn('fm-embed', () => loadCifti(f, +$('fm-cifti-tr').value || 0)); });
$('fm-cifti-ev').addEventListener('change', async (e) => { const f = e.target.files[0]; if (f) runBtn('fm-embed', async () => loadCiftiEvents(await f.text())); });

// ------------------------------------------- MEG/EEG ↔ fMRI alignment
export async function align(req) {
  const r = await job('MEG/EEG ↔ fMRI alignment', () => eng.json('fm_align', [JSON.stringify(req)]));
  FM.align = r;
  record('fm_align', { req });
  const o = [kv('pair', `${esc(r.meg_model)} ${esc(r.meg_device.toUpperCase())} (${esc(r.meg_mode)}) ↔ UBM fMRI (${esc(r.fmri_mode)})`)];
  if (r.fusion) {
    const f = r.fusion, wb = Math.max(...f.whole);
    o.push(kv('shared conditions', r.conditions.map(esc).join(', ') + ` (${f.n_pairs} condition pairs)`));
    o.push(kv('whole-brain fusion', `peak ρ = ${wb.toFixed(2)}${f.time_resolved ? ` at ${f.times[f.whole.indexOf(wb)].toFixed(2)} s` : ''}`));
    o.push(kv('best areas', f.top.slice(0, 5).map(a => `${esc(a.name)} ρ ${a.rho.toFixed(2)}${f.time_resolved ? ` (${a.time.toFixed(2)} s)` : ''}`).join(' · ')));
    o.push(kv('significance', `${f.n_fwe} areas above the family-wise threshold ρ ${f.fwe_threshold.toFixed(2)} (${f.n_perm} condition relabelings${r.conditions.length < 6 ? '; with this few conditions only very consistent effects can pass' : ''})`));
  }
  if (r.shared) o.push(kv('shared UBM space', `${r.shared.matched} of ${r.shared.n} conditions closest to their own counterpart · CKA ${r.shared.cka.toFixed(2)}`));
  if (r.temporal) o.push(kv('MEG/EEG → fMRI prediction', `mean r = ${r.temporal.mean_r.toFixed(3)} over ${r.temporal.components} components (time-shift null ${r.temporal.null_mean.toFixed(3)}, p = ${fmtP(r.temporal.p)}) · ${r.n_pairs} windows`));
  o.push(kv('time', fmtMs(r.ms)));
  $('fm-align-out').innerHTML = o.join('');
  if ($('fm-area-val').value !== 'fusion' && r.fusion) $('fm-area-val').value = 'fusion';
  redraw();
  return r;
}
$('fm-align-run').onclick = () => runBtn('fm-align-run', () => align({ lag_s: +$('fm-lag').value || 0, seed: 0 }));

// -------------------------------------------------------- reconstruction
async function loadTokenizer() {
  if (FM.tok) return;
  const spec = { id: 'bo-tokenizer', repo: TOKENIZER.repo, file: TOKENIZER.file, config: TOKENIZER.config, role: 'tokenizer' };
  await job(TOKENIZER.label, () => eng.json('bo_load', [JSON.stringify(spec)], progressTo($('fm-rec-out'))));
  FM.tok = true;
}
const rreq = () => ({ model: $('fm-rec-model').value, tmin: +$('fm-rec-t0').value || 0, tmax: $('fm-rec-t1').value === '' ? null : +$('fm-rec-t1').value, folds: +$('fm-rec-folds').value || 4, z_chan: +$('fm-rec-zc').value || 3, z_seg: +$('fm-rec-zs').value || 3, seed: 0 });
const recModel = (req) => req.model || $('fm-rec-model').value;
async function ensureCbramod() {
  if (FM.model?.key === 'cbramod') return;
  $('fm-model').value = 'cbramod'; syncModel();
  await loadModel({ model: 'cbramod' });
}
export async function recon(req) {
  if (!S.info) throw new Error('load a MEG or EEG recording first');
  const cb = recModel(req) === 'cbramod';
  if (cb) await ensureCbramod(); else await loadTokenizer();
  const r = await job(cb ? 'CBraMod reconstruction' : 'BrainOmni reconstruction', () => eng.json(cb ? 'eeg_recon' : 'bo_recon', [JSON.stringify(req)], progressTo($('fm-rec-out'))));
  r.model = cb ? 'cbramod' : 'brainomni';
  FM.rec = r; FM.recReq = req;
  record('fm_recon', { req });
  const med = Object.entries(r.median_score).map(([k, v]) => `${k} ${v.toFixed(2)}`).join(' · ');
  $('fm-rec-out').innerHTML = kv('flagged channels', r.flagged.length ? r.flagged.map(esc).join(', ') : 'none') + kv('flagged segments', r.segments.length ? r.segments.map(([a, b]) => `${a.toFixed(0)}–${b.toFixed(0)} s`).join(', ') : 'none') +
    kv('median score', med) + kv('analyzed', `${r.seconds.toFixed(0)} s · ${r.n_ch} channels · ${r.folds} groups`) + kv('time', fmtMs(r.ms));
  $('fm-rec-bads').disabled = !r.flagged.filter(n => !r.channels.find(c => c.name === n)?.bad).length;
  $('fm-rec-segs').disabled = !r.segments.length;
  const order = r.channels.map((c, i) => i).sort((a, b) => (r.channels[a].z ?? 0) - (r.channels[b].z ?? 0));
  $('fm-rec-ch').innerHTML = order.map(i => { const c = r.channels[i]; return `<option value="${esc(c.name)}">${esc(c.name)}${c.flag ? ' · flagged' : ''}${c.bad ? ' · bad' : ''} (z ${(c.z ?? 0).toFixed(1)})</option>`; }).join('');
  markDone('fm'); redraw();
  return r;
}
$('fm-rec-run').onclick = () => runBtn('fm-rec-run', () => recon(rreq()));
$('fm-rec-bads').onclick = () => runBtn('fm-rec-bads', async () => {
  const bads = [...new Set([...(S.info.bads || []), ...FM.rec.flagged])];
  await eng.call('set_bads', [JSON.stringify(bads)]);
  S.info.bads = bads; bads.forEach(b => { const c = S.info.channels?.find(x => x.name === b); if (c) c.bad = true; });
  record('set_bads', { bads });
  toast(`${FM.rec.flagged.length} channels marked bad (${bads.length} in total)`, 'ok');
  $('fm-rec-bads').disabled = true;
});
$('fm-rec-segs').onclick = () => runBtn('fm-rec-segs', async () => {
  const segs = FM.rec?.segments || [];
  const r = await eng.json('fm_annotate', [JSON.stringify(segs), 'BAD_fm_recon']);
  record('fm_annotate', { segs, label: 'BAD_fm_recon' });
  toast(`${r.added} BAD_fm_recon annotations added`, 'ok');
});
export async function trace(req) {
  const cb = (req.model || FM.rec?.model) === 'cbramod';
  if (cb) await ensureCbramod(); else await loadTokenizer();
  const r = await eng.json(cb ? 'eeg_trace' : 'bo_trace', [JSON.stringify(req)]);
  r.model = cb ? 'cbramod' : 'brainomni';
  FM.trace = r;
  const m = (v) => v.reduce((a, b) => a + b, 0) / v.length;
  $('fm-rec-tr-out').innerHTML = kv('channel', `${esc(r.channel)} (${r.type}${r.bad ? ', bad' : ''})`) + kv('r imputed', m(r.r_imputed).toFixed(3)) + kv('r denoised', m(r.r_denoised).toFixed(3)) + kv('time', fmtMs(r.ms));
  fTr.redraw();
  return r;
}
$('fm-rec-show').onclick = () => runBtn('fm-rec-show', () => trace({ model: FM.rec?.model || $('fm-rec-model').value, channel: $('fm-rec-ch').value, t0: +$('fm-rec-tt').value || 0, dur: 10 }));

const pct = (v) => `${(100 * v).toFixed(1)}%`;
const fmtP = (p) => p < 1e-3 ? p.toExponential(1) : p.toFixed(3);
const range = (v) => { let lo = Infinity, hi = -Infinity; for (const a of v) if (isFinite(a)) { lo = Math.min(lo, a); hi = Math.max(hi, a); } const p = (hi - lo) * 0.06 || 1; return [lo - p, hi + p]; };

// --------------------------------------------------------------- figures
function pointColor(r, i, pal) {
  const by = $('fm-color').value;
  if (by === 'state' && r.states) return pal.series[r.states.labels[i] % pal.series.length];
  if (by === 'condition' && r.labels[i] != null) return pal.series[r.labels[i] % pal.series.length];
  const t = r.times, f = (t[i] - t[0]) / ((t[t.length - 1] - t[0]) || 1);
  return css(cmaps.viridis(f));
}
const fMap = new Figure($('f-fm-map'), {
  id: 'fm-map', section: 'fm', title: 'Embedding map', subtitle: 'each dot is one window (mean of its tokens)', zoom: 'xy',
  empty: 'Load a model, then embed the recording or the epochs.',
  ready: () => !!(FM.res && (FM.res.tsne || FM.res.pca)),
  render(ctx, w, h, f, pal) {
    const r = FM.res, kind = $('fm-map-kind').value === 'pca' || !r.tsne ? 'pca' : 'tsne', Y = r[kind];
    const xs = Y.map(p => p[0]), ys = Y.map(p => p[1]), k = P.K(pal);
    const xr = f.view?.x || range(xs), yr = f.view?.y || range(ys);
    const L = { x: 50 * k, y: 10 * k, w: w - 62 * k, h: h - 54 * k, xr, yr, yw: 34 * k };
    const X = v => L.x + L.w * (v - xr[0]) / (xr[1] - xr[0]), Yp = v => L.y + L.h - L.h * (v - yr[0]) / (yr[1] - yr[0]);
    Object.assign(L, { X, Y: Yp, iX: px => xr[0] + (px - L.x) / L.w * (xr[1] - xr[0]), iY: py => yr[0] + (L.y + L.h - py) / L.h * (yr[1] - yr[0]), full: { x: range(xs), y: range(ys) } });
    const lab = kind === 'pca' ? [`PC1 (${pct(r.pca_ratio[0])})`, `PC2 (${pct(r.pca_ratio[1] || 0)})`] : ['t-SNE 1', 't-SNE 2'];
    P.axes(ctx, L, pal, { xlabel: lab[0], ylabel: lab[1] });
    ctx.save(); ctx.beginPath(); ctx.rect(L.x, L.y, L.w, L.h); ctx.clip();
    if (r.mode === 'continuous') { ctx.strokeStyle = pal.grid; ctx.lineWidth = 1; ctx.beginPath(); xs.forEach((x, i) => i ? ctx.lineTo(X(x), Yp(ys[i])) : ctx.moveTo(X(x), Yp(ys[i]))); ctx.stroke(); }
    const out = r.outliers ? new Set(r.outliers.z.map((z, i) => z > r.outliers.threshold ? i : -1)) : new Set();
    for (let i = 0; i < xs.length; i++) {
      ctx.fillStyle = pointColor(r, i, pal); ctx.beginPath(); ctx.arc(X(xs[i]), Yp(ys[i]), 3.6 * k, 0, 7); ctx.fill();
      if (out.has(i)) { ctx.strokeStyle = pal.bad; ctx.lineWidth = 1.6 * k; ctx.beginPath(); ctx.arc(X(xs[i]), Yp(ys[i]), 6 * k, 0, 7); ctx.stroke(); }
    }
    ctx.restore();
    // legend
    const by = $('fm-color').value;
    const items = by === 'condition' && r.conditions.length ? r.conditions.map((c, i) => [c, pal.series[i % pal.series.length]]) : by === 'state' && r.states ? Array.from({ length: r.states.k }, (_, i) => [`state ${i + 1}`, pal.series[i % pal.series.length]]) : [];
    ctx.font = `${10.5 * k}px ${pal.font}`; ctx.textBaseline = 'middle'; ctx.textAlign = 'left';
    items.forEach(([t, c], i) => { ctx.fillStyle = c; ctx.beginPath(); ctx.arc(L.x + 10 * k, L.y + (10 + 15 * i) * k, 4 * k, 0, 7); ctx.fill(); ctx.fillStyle = pal.fg; ctx.fillText(t, L.x + 18 * k, L.y + (10 + 15 * i) * k); });
    if (by === 'time' || (by === 'condition' && !r.conditions.length)) P.colorbar(ctx, L.x + L.w - 150 * k, L.y + 6 * k, 140 * k, 6 * k, cmaps.viridis, r.times[0], r.times[r.times.length - 1], 'time (s)', pal);
    L.pts = { xs, ys };
    return L;
  },
  hover(px, py, f) {
    const L = f.L, r = FM.res; if (!L?.pts) return null;
    let best = -1, bd = 64;
    for (let i = 0; i < L.pts.xs.length; i++) { const d = (L.X(L.pts.xs[i]) - px) ** 2 + (L.Y(L.pts.ys[i]) - py) ** 2; if (d < bd) { bd = d; best = i; } }
    if (best < 0) return null;
    const c = r.labels[best] != null ? r.conditions[r.labels[best]] : null;
    return { html: `window at <b>${r.times[best].toFixed(2)} s</b>${c ? ` · ${esc(c)}` : ''}${r.states ? ` · state ${r.states.labels[best] + 1}` : ''}${r.outliers ? ` · z ${r.outliers.z[best].toFixed(1)}` : ''}`, text: '', anchor: { space: 'px', x: px, y: py } };
  },
  csv() { const r = FM.res; if (!r) return null; return csvRows(['t_s', 'condition', 'pc1', 'pc2', 'tsne1', 'tsne2', 'state', 'outlier_z'], r.times.map((t, i) => [t, r.labels[i] != null ? r.conditions[r.labels[i]] : '', r.pca?.[i]?.[0], r.pca?.[i]?.[1], r.tsne?.[i]?.[0] ?? '', r.tsne?.[i]?.[1] ?? '', r.states ? r.states.labels[i] + 1 : '', r.outliers ? r.outliers.z[i] : ''])); },
});

const fDec = new Figure($('f-fm-dec'), {
  id: 'fm-decode', section: 'fm', title: 'Decoding the conditions', subtitle: 'ridge classifier on all tokens vs on the preprocessed signal (stratified k-fold)',
  empty: 'Embed epochs (two or more conditions) to decode them.',
  ready: () => !!FM.res?.decode,
  render(ctx, w, h, f, pal) {
    const d = FM.res.decode, k = P.K(pal);
    const L = { x: 54 * k, y: 14 * k, w: w - 70 * k, h: h - 60 * k, xr: [0, 2], yr: [0, 1], yw: 36 * k };
    Object.assign(L, { X: v => L.x + L.w * v / 2, Y: v => L.y + L.h - L.h * v });
    P.axes(ctx, L, pal, { ylabel: 'accuracy', yfmt: v => `${Math.round(v * 100)}%`, xfmt: () => '' });
    const groups = [[TOKEN_NAMES[FM.res.model] || 'model tokens', d.model, pal.acc], ['preprocessed signal', d.signal, pal.acc2]];
    groups.forEach(([name, g, c], i) => {
      const x0 = L.X(i + 0.25), x1 = L.X(i + 0.75);
      ctx.fillStyle = c; ctx.globalAlpha = 0.85; ctx.fillRect(x0, L.Y(g.acc), x1 - x0, L.Y(0) - L.Y(g.acc)); ctx.globalAlpha = 1;
      ctx.strokeStyle = pal.fg; ctx.lineWidth = 1.2 * k; const xm = (x0 + x1) / 2;
      ctx.beginPath(); ctx.moveTo(xm, L.Y(Math.max(0, g.acc - g.sd))); ctx.lineTo(xm, L.Y(Math.min(1, g.acc + g.sd))); ctx.stroke();
      ctx.fillStyle = pal.fg; ctx.textAlign = 'center'; ctx.textBaseline = 'top'; ctx.font = `${11 * k}px ${pal.font}`;
      ctx.fillText(name, xm, L.Y(0) + 6 * k); ctx.textBaseline = 'bottom'; ctx.fillText(pct(g.acc), xm, L.Y(g.acc) - 3 * k);
      g.per_fold.forEach((a, j) => { ctx.fillStyle = pal.dim; ctx.beginPath(); ctx.arc(xm + (j - (g.per_fold.length - 1) / 2) * 7 * k, L.Y(a), 2.4 * k, 0, 7); ctx.fill(); });
    });
    ctx.setLineDash([5 * k, 4 * k]); ctx.strokeStyle = pal.dim; ctx.beginPath(); ctx.moveTo(L.x, L.Y(d.chance)); ctx.lineTo(L.x + L.w, L.Y(d.chance)); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = pal.dim; ctx.textAlign = 'right'; ctx.textBaseline = 'bottom'; ctx.fillText(`chance ${pct(d.chance)}`, L.x + L.w, L.Y(d.chance) - 2);
    return L;
  },
  csv() { const d = FM.res?.decode; if (!d) return null; return csvRows(['features', 'fold', 'accuracy', 'alpha'], [...d.model.per_fold.map((a, i) => ['model', i + 1, a, d.model.alphas[i]]), ...d.signal.per_fold.map((a, i) => ['signal', i + 1, a, d.signal.alphas[i]])]); },
});

const fFew = new Figure($('f-fm-few'), {
  id: 'fm-fewshot', section: 'fm', title: 'Few-shot decoding', subtitle: 'k training epochs per condition, nearest class prototype (cosine), 30 random draws', zoom: 'x',
  empty: 'Embed epochs with at least three per condition.',
  ready: () => !!FM.res?.fewshot?.k?.length,
  render(ctx, w, h, f, pal) {
    const s = FM.res.fewshot;
    const L = P.lines(ctx, w, h, pal, { xs: s.k, ys: [s.model.map(v => v[0]), s.signal.map(v => v[0]), s.k.map(() => s.chance)], colors: [pal.acc, pal.acc2, pal.dim], dash: [null, null, [5, 4]], lws: [2.2, 2, 1],
      legend: ['model tokens', 'signal', 'chance'], view: f.view, xlabel: 'training epochs per condition (k)', ylabel: 'accuracy', ylim: [0, 1], yfmt: v => `${Math.round(v * 100)}%` });
    const k = P.K(pal);
    [[s.model, pal.acc], [s.signal, pal.acc2]].forEach(([v, c]) => { ctx.strokeStyle = c; ctx.lineWidth = 1 * k; v.forEach(([m, sd], i) => { const x = L.X(s.k[i]); ctx.beginPath(); ctx.moveTo(x, L.Y(Math.max(0, m - sd))); ctx.lineTo(x, L.Y(Math.min(1, m + sd))); ctx.stroke(); }); });
    return L;
  },
  csv() { const s = FM.res?.fewshot; if (!s) return null; return csvRows(['k', 'model_acc', 'model_sd', 'signal_acc', 'signal_sd'], s.k.map((k, i) => [k, ...s.model[i], ...s.signal[i]])); },
});

function rsaMatrix() {
  const r = FM.res.rsa, n = r.model.length, M = new Float32Array(n * n);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) M[i * n + j] = i < j ? r.model[i][j] : i > j ? r.signal[i][j] : NaN;
  return M;
}
const fRsa = new Figure($('f-fm-rsa'), {
  id: 'fm-rsa', section: 'fm', title: 'Representational dissimilarity', subtitle: 'between condition means (1 − Pearson r): upper model tokens, lower signal', zoom: 'px',
  empty: 'Embed epochs with two or more conditions.',
  ready: () => !!FM.res?.rsa,
  render(ctx, w, h, f, pal) {
    const r = FM.res, n = r.conditions.length;
    const colors = r.conditions.map((_, i) => { const c = pal.series[i % pal.series.length]; return [parseInt(c.slice(1, 3), 16), parseInt(c.slice(3, 5), 16), parseInt(c.slice(5, 7), 16)]; });
    return P.matrix(ctx, w, h, pal, { M: rsaMatrix(), n, labels: r.conditions, colors, view: f.view, cmap: 'viridis', caption: `${n} conditions${r.rsa.rho != null ? ` · model ↔ signal ρ = ${r.rsa.rho.toFixed(3)}` : ''}` });
  },
  hover(px, py, f) {
    const L = f.L, r = FM.res; if (!L || !r?.rsa) return null;
    const n = r.conditions.length, s = L.w, j = Math.floor((px - L.x) / s * (L.c1 - L.c0)) + L.c0, i = Math.floor((py - L.y) / s * (L.r1 - L.r0)) + L.r0;
    if (i < 0 || j < 0 || i >= n || j >= n || i === j) return null;
    return { html: `${esc(r.conditions[i])} ↔ ${esc(r.conditions[j])}<br>model <b>${r.rsa.model[i][j].toFixed(3)}</b> · signal <b>${r.rsa.signal[i][j].toFixed(3)}</b>`, text: '', anchor: { space: 'px', x: px, y: py } };
  },
  csv() { const r = FM.res; if (!r?.rsa) return null; const rows = []; const n = r.conditions.length; for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) rows.push([r.conditions[i], r.conditions[j], r.rsa.model[i][j], r.rsa.signal[i][j]]); return csvRows(['cond_a', 'cond_b', 'model_rdm', 'signal_rdm'], rows); },
});

const fOut = new Figure($('f-fm-out'), {
  id: 'fm-outliers', section: 'fm', title: 'Unusual segments', subtitle: 'robust z of each window’s distance to the median embedding', zoom: 'x',
  empty: 'Embed the recording in continuous windows.',
  ready: () => !!FM.res?.outliers,
  render(ctx, w, h, f, pal) {
    const r = FM.res, o = r.outliers, xs = r.times.map(t => t + r.window_s / 2);
    const L = P.lines(ctx, w, h, pal, { xs, ys: [o.z, xs.map(() => o.threshold)], colors: [pal.acc2, pal.bad], dash: [null, [5, 4]], lws: [1.8, 1.2], legend: ['window z', 'threshold'], view: f.view, xlabel: 'window centre (s)', ylabel: 'robust z' });
    ctx.save(); ctx.fillStyle = pal.bad; ctx.globalAlpha = 0.14;
    for (const [a, b] of o.segments) { const x0 = Math.max(L.x, L.X(a)), x1 = Math.min(L.x + L.w, L.X(b)); if (x1 > x0) ctx.fillRect(x0, L.y, x1 - x0, L.h); }
    ctx.restore();
    return L;
  },
  csv() { const r = FM.res; if (!r?.outliers) return null; return csvRows(['window_start_s', 'z', 'flagged'], r.times.map((t, i) => [t, r.outliers.z[i], r.outliers.z[i] > r.outliers.threshold ? 1 : 0])); },
});

const fSim = new Figure($('f-fm-sim'), {
  id: 'fm-similarity', section: 'fm', title: 'Embedding similarity over time', subtitle: 'cosine similarity between windows (centered); strip: k-means embedding states', zoom: 'xy',
  empty: 'Embed the recording in continuous windows.',
  ready: () => !!FM.res?.similarity,
  render(ctx, w, h, f, pal) {
    const r = FM.res, t = r.times.map(x => x + r.window_s / 2), S2 = r.similarity, k = P.K(pal);
    const L = P.heatmap(ctx, w, h - 14 * k, pal, { xs: t, ys: t, Z: S2, lo: -1, hi: 1, cmap: 'ufdiv', view: f.view, xlabel: 'time (s)', ylabel: 'time (s)', unit: 'cosine similarity' });
    if (r.states && L) {
      const dx = t.length > 1 ? t[1] - t[0] : 1;
      t.forEach((x, i) => { const a = L.X(x - dx / 2), b = L.X(x + dx / 2); if (b < L.x || a > L.x + L.w) return; ctx.fillStyle = pal.series[r.states.labels[i] % pal.series.length]; ctx.fillRect(Math.max(L.x, a), L.y + L.h + 2 * k, Math.min(L.x + L.w, b) - Math.max(L.x, a) + 0.5, 6 * k); });
    }
    return L;
  },
  csv() { const r = FM.res; if (!r?.states) return null; return csvRows(['window_start_s', 'state'], r.times.map((t, i) => [t, r.states.labels[i] + 1])); },
});

function chMatrix() {
  const c = FM.res.channels, n = c.names.length, M = new Float32Array(n * n);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) M[i * n + j] = i < j ? c.emb_sim[i][j] : i > j ? c.sig_corr[i][j] : NaN;
  return M;
}
const fCh = new Figure($('f-fm-ch'), {
  id: 'fm-channels', section: 'fm', title: 'Sensor geometry of the embeddings', subtitle: 'upper: channel-embedding similarity · lower: signal correlation', zoom: 'px',
  empty: 'Embed the recording or the epochs.',
  ready: () => !!FM.res?.channels,
  render(ctx, w, h, f, pal) {
    const c = FM.res.channels, n = c.names.length;
    const colors = c.names.map(nm => /[23]$/.test(nm) && /^MEG/.test(nm) ? [79, 123, 255] : /^MEG/.test(nm) ? [250, 70, 22] : [43, 182, 115]);
    return P.matrix(ctx, w, h, pal, { M: chMatrix(), n, labels: c.names, colors, view: f.view, cmap: 'ufdiv', caption: `${n} ${c.fmri ? 'areas · upper: area-embedding similarity · lower: BOLD connectivity' : 'channels'} · ρ = ${c.rho.toFixed(3)} (Mantel p = ${fmtP(c.p)}) · ρ with ${c.fmri ? 'centroid' : 'sensor'} distance = ${c.rho_distance.toFixed(3)}` });
  },
  hover(px, py, f) {
    const L = f.L, c = FM.res?.channels; if (!L || !c) return null;
    const n = c.names.length, s = L.w, j = Math.floor((px - L.x) / s * (L.c1 - L.c0)) + L.c0, i = Math.floor((py - L.y) / s * (L.r1 - L.r0)) + L.r0;
    if (i < 0 || j < 0 || i >= n || j >= n || i === j) return null;
    return { html: `${esc(c.names[i])} ↔ ${esc(c.names[j])}<br>embedding <b>${c.emb_sim[i][j].toFixed(3)}</b> · signal <b>${c.sig_corr[i][j].toFixed(3)}</b>`, text: '', anchor: { space: 'px', x: px, y: py } };
  },
});

const TYPE_COL = (pal, t) => t === 'grad' ? pal.acc2 : t === 'mag' ? pal.acc : pal.series[2 % pal.series.length];
const fRch = new Figure($('f-fm-rch'), {
  id: 'fm-recon-channels', section: 'fm', title: 'Channel reconstruction score', subtitle: 'median correlation of each channel with its leave-out reconstruction, sorted per type', zoom: 'x',
  empty: 'Run “Score channels and segments”.',
  ready: () => !!FM.rec,
  render(ctx, w, h, f, pal) {
    const r = FM.rec, k = P.K(pal);
    const order = r.channels.map((c, i) => i).sort((a, b) => (r.channels[a].type > r.channels[b].type) - (r.channels[a].type < r.channels[b].type) || (r.channels[a].score ?? 0) - (r.channels[b].score ?? 0));
    const n = order.length, xr = f.view?.x || [-0.5, n - 0.5];
    const ys = order.map(i => r.channels[i].score ?? 0), yr = range([...ys, 0, 1]);
    const L = { x: 54 * k, y: 12 * k, w: w - 66 * k, h: h - 50 * k, xr, yr, yw: 36 * k };
    Object.assign(L, { X: v => L.x + L.w * (v - xr[0]) / (xr[1] - xr[0]), Y: v => L.y + L.h - L.h * (v - yr[0]) / (yr[1] - yr[0]), iX: px => xr[0] + (px - L.x) / L.w * (xr[1] - xr[0]), full: { x: [-0.5, n - 0.5], y: yr } });
    P.axes(ctx, L, pal, { ylabel: 'reconstruction r', xlabel: 'channels (sorted within type)', xfmt: () => '' });
    ctx.save(); ctx.beginPath(); ctx.rect(L.x, L.y, L.w, L.h); ctx.clip();
    const bw = Math.max(1, L.w / (xr[1] - xr[0]) * 0.8);
    order.forEach((ci, j) => {
      const c = r.channels[ci], x = L.X(j);
      ctx.fillStyle = c.flag ? pal.bad : TYPE_COL(pal, c.type); ctx.globalAlpha = c.bad ? 0.45 : 0.9;
      const y0 = L.Y(0), y1 = L.Y(c.score ?? 0); ctx.fillRect(x - bw / 2, Math.min(y0, y1), bw, Math.abs(y1 - y0));
    });
    ctx.globalAlpha = 1; ctx.restore();
    ctx.font = `${10.5 * k}px ${pal.font}`; ctx.textBaseline = 'middle'; ctx.textAlign = 'left';
    const types = [...new Set(r.channels.map(c => c.type))];
    [...types.map(t => [t, TYPE_COL(pal, t)]), ['flagged', pal.bad]].forEach(([t, c], i) => { ctx.fillStyle = c; ctx.fillRect(L.x + 8 * k, L.y + (8 + 14 * i) * k - 4 * k, 8 * k, 8 * k); ctx.fillStyle = pal.fg; ctx.fillText(t, L.x + 20 * k, L.y + (8 + 14 * i) * k); });
    L.order = order;
    return L;
  },
  hover(px, py, f) {
    const L = f.L, r = FM.rec; if (!L?.order) return null;
    const j = Math.round(L.iX(px)); if (j < 0 || j >= L.order.length) return null;
    const c = r.channels[L.order[j]];
    return { html: `<b>${esc(c.name)}</b> (${c.type}${c.bad ? ', bad' : ''})<br>r ${(c.score ?? NaN).toFixed(3)} · z ${(c.z ?? NaN).toFixed(2)}${c.flag ? ' · <b>flagged</b>' : ''}`, text: c.name, anchor: { space: 'px', x: px, y: py } };
  },
  csv() { const r = FM.rec; if (!r) return null; return csvRows(['channel', 'type', 'bad', 'score', 'z', 'flagged'], r.channels.map(c => [c.name, c.type, c.bad ? 1 : 0, c.score, c.z, c.flag ? 1 : 0])); },
});

const fRseg = new Figure($('f-fm-rseg'), {
  id: 'fm-recon-segments', section: 'fm', title: 'Artifact segments', subtitle: 'robust z of how far the worst-predicted tenth of channels drop below their own typical score (2 s windows)', zoom: 'x',
  empty: 'Run “Score channels and segments”.',
  ready: () => !!FM.rec,
  render(ctx, w, h, f, pal) {
    const r = FM.rec, wd = r.windows, xs = wd.t0.map(t => t + wd.len / 2), th = -(FM.recReq?.z_seg ?? 3);
    const L = P.lines(ctx, w, h, pal, { xs, ys: [wd.z.map(v => v ?? 0), xs.map(() => th)], colors: [pal.acc2, pal.bad], dash: [null, [5, 4]], lws: [1.8, 1.2], legend: ['window z', 'threshold'], view: f.view, xlabel: 'time (s)', ylabel: 'robust z' });
    ctx.save(); ctx.fillStyle = pal.bad; ctx.globalAlpha = 0.14;
    for (const [a, b] of r.segments) { const x0 = Math.max(L.x, L.X(a)), x1 = Math.min(L.x + L.w, L.X(b)); if (x1 > x0) ctx.fillRect(x0, L.y, x1 - x0, L.h); }
    ctx.restore();
    return L;
  },
  csv() { const r = FM.rec; if (!r) return null; return csvRows(['window_start_s', 'score', 'z'], r.windows.t0.map((t, i) => [t, r.windows.score[i], r.windows.z[i]])); },
});

const fRmat = new Figure($('f-fm-rmat'), {
  id: 'fm-recon-matrix', section: 'fm', title: 'Reconstruction over time', subtitle: 'leave-out reconstruction r per channel and 2 s window', zoom: 'xy',
  empty: 'Run “Score channels and segments”.',
  ready: () => !!FM.rec,
  render(ctx, w, h, f, pal) {
    const r = FM.rec, nw = r.n_win, nc = r.n_ch, xs = r.windows.t0.map(t => t + r.windows.len / 2), ys = Array.from({ length: nc }, (_, i) => i);
    const Z = xs.map((_, wi) => ys.map(c => r.matrix[c * nw + wi]));
    return P.heatmap(ctx, w, h, pal, { xs, ys, Z, lo: -0.2, hi: 1, cmap: 'viridis', view: f.view, xlabel: 'time (s)', ylabel: 'channel', unit: 'reconstruction r', yfmt: v => r.channels[Math.round(v)]?.name ?? '' });
  },
  hover(px, py, f) {
    const L = f.L, r = FM.rec; if (!L?.iX) return null;
    const t = L.iX(px), c = Math.round(L.iY(py)); if (c < 0 || c >= r.n_ch) return null;
    const wi = r.windows.t0.findIndex(t0 => t >= t0 && t < t0 + r.windows.len); if (wi < 0) return null;
    return { html: `<b>${esc(r.channels[c].name)}</b> at ${r.windows.t0[wi].toFixed(0)}–${(r.windows.t0[wi] + r.windows.len).toFixed(0)} s<br>r ${r.matrix[c * r.n_win + wi].toFixed(3)}`, text: '', anchor: { space: 'px', x: px, y: py } };
  },
});

const fTr = new Figure($('f-fm-rtr'), {
  id: 'fm-recon-trace', section: 'fm', title: 'Imputed and denoised signal', subtitle: 'the channel predicted from the other channels (imputed); BrainOmni: z per 2 s window, denoised through the codebook · CBraMod: 100 µV, own 1 s patches hidden in turn', zoom: 'x',
  empty: 'Pick a channel and “Show imputed and denoised signal”.',
  ready: () => !!FM.trace,
  render(ctx, w, h, f, pal) {
    const r = FM.trace, n = r.signal.length, xs = Array.from({ length: n }, (_, i) => r.t0 + i / r.sfreq);
    return P.lines(ctx, w, h, pal, { xs, ys: [r.signal, r.imputed, r.denoised], colors: [pal.dim, pal.acc, pal.acc2], lws: [1.2, 1.5, 1.2], legend: [`${r.channel} (signal)`, 'imputed (leave-out)', r.model === 'cbramod' ? 'patch-wise (own patches hidden in turn)' : 'denoised'], view: f.view, xlabel: 'time (s)', ylabel: r.model === 'cbramod' ? '100 µV' : 'z' });
  },
  csv() { const r = FM.trace; if (!r) return null; return csvRows(['t_s', 'signal_z', 'imputed', 'denoised'], r.signal.map((v, i) => [r.t0 + i / r.sfreq, v, r.imputed[i], r.denoised[i]])); },
});

// per-area values on the fs_LR mid-thickness surface
function areaValues() {
  const by = $('fm-area-val').value, r = FM.res, a = FM.align;
  const fus = () => { const f = a.fusion, v = f.peak_rho.map((x, i) => x != null && f.p[i] < 0.05 ? x : null);
    return { v, lo: 0, hi: Math.max(0.2, ...f.peak_rho.filter(x => x != null)), unit: 'peak fusion ρ', names: f.names, note: `areas with permutation p < 0.05 (uncorrected); ${f.n_fwe} above the family-wise threshold ρ ${f.fwe_threshold.toFixed(2)}`, raw: f.peak_rho }; };
  if (by === 'fusion' && a?.fusion) return fus();
  if (r?.areas) return { v: r.areas.acc, lo: r.areas.chance, hi: Math.max(r.areas.chance + 0.05, ...r.areas.acc.filter(x => x != null)), thr: r.areas.threshold, unit: 'decoding accuracy', names: r.areas.names, note: `${r.areas.n_above} of ${r.areas.n_tested} areas above the Bonferroni-corrected threshold ${pct(r.areas.threshold)}` };
  if (a?.fusion) return fus();
  return null;
}
const fAreas = fig3d($('f-fm-areas'), {
  id: 'fm-areas', section: 'fm', title: 'Area map (UBM fMRI)', subtitle: 'per HCP-MMP1.0 area on the fs_LR mid-thickness surface', quad: true,
  empty: 'Load a UBM fMRI model, embed epochs (decoding per area) or align with MEG/EEG (fusion).',
  ready: () => !!(FM.fslr && areaValues()),
  hover(px, py, fig) {
    const av = areaValues(); if (!av || !FM.areaMeshes) return null;
    const hit = fig.scene.pick(px, py, FM.areaMeshes); if (!hit) return null;
    const h = FM.areaMeshes.indexOf(hit.object), p = FM.fslr.mesh[h].patch[hit.vertex];
    if (p < 0) return { html: 'medial wall', text: '', anchor: { space: '3d', p: hit.point } };
    const v = (av.raw || av.v)[p];
    return { html: `<b>${esc(av.names[p])}</b><br>${esc(av.unit)} ${v == null ? '–' : v.toFixed(3)}`, text: av.names[p], anchor: { space: '3d', p: hit.point } };
  },
});
function drawAreas() {
  const sc = fAreas.scene, av = areaValues(); if (!sc || !av || !FM.fslr) return;
  {
    FM.areaMeshes = [];
    for (const h of [0, 1]) {
      const m = FM.fslr.mesh[h], n = m.patch.length, col = new Float32Array(n * 3);
      for (let i = 0; i < n; i++) {
        const g = 0.78 - 0.16 * m.conv[i], p = m.patch[i], v = p >= 0 ? av.v[p] : null, cut = av.thr ?? av.lo;
        if (v == null || !isFinite(v) || v <= cut) { col[i * 3] = col[i * 3 + 1] = col[i * 3 + 2] = p >= 0 ? g : g * 0.72; continue; }
        const fr = Math.min(1, (v - cut) / ((av.hi - cut) || 1)), c = cmaps.ufheat(0.4 + 0.6 * fr), wt = 0.85 + 0.15 * fr;
        for (let d = 0; d < 3; d++) col[i * 3 + d] = (1 - wt) * g + wt * c[d] / 255;
      }
      const mesh = meshFrom(m.pos, null, m.tri, { colors: col });
      FM.areaMeshes.push(mesh);
      sc.set(`fslr${h}`, mesh);
    }
    if (!FM.areaViewed) { sc.view('lat-l'); FM.areaViewed = true; }
    const sub = fAreas.host.querySelector('.fig-title small');
    if (sub) sub.textContent = `${av.unit}: ${av.note} · scale ${av.lo.toFixed(2)}–${av.hi.toFixed(2)}`;
  }
}
fAreas.spec.csv = () => { const av = areaValues(); if (!av) return null; return csvRows(['area', av.unit], av.names.map((nm, i) => [nm, (av.raw || av.v)[i] ?? ''])); };
$('fm-area-val').addEventListener('change', () => { drawAreas(); fAreas.redraw(); });

const fFus = new Figure($('f-fm-fus'), {
  id: 'fm-fusion', section: 'fm', title: 'MEG/EEG ↔ fMRI fusion', subtitle: 'Spearman ρ between condition RDMs: MEG/EEG tokens at each time × fMRI tokens of each area', zoom: 'xy',
  empty: 'Embed epochs of MEG/EEG and of fMRI with ≥ 3 shared condition names, then run the alignment.',
  ready: () => !!FM.align?.fusion,
  render(ctx, w, h, f, pal) {
    const fu = FM.align.fusion, top = fu.top.slice(0, 20);
    const rows = [{ name: 'whole brain', v: fu.whole }, ...top.map(t => ({ name: t.name, v: fu.areas[t.patch] }))];
    if (!fu.time_resolved) return P.bars(ctx, w, h, pal, { labels: rows.map(r => r.name), values: rows.map(r => Math.max(0, r.v[0])), xlabel: 'fusion ρ (whole window)', colors: rows.map((r, i) => i ? pal.acc2 : pal.acc) });
    const ys = rows.map((_, i) => i), Z = fu.times.map((_, t) => rows.map(r => r.v[t]));
    return P.heatmap(ctx, w, h, pal, { xs: fu.times, ys, Z, lo: -1, hi: 1, cmap: 'ufdiv', view: f.view, xlabel: 'MEG/EEG token time (s)', yfmt: (y) => rows[Math.round(y)]?.name ?? '', unit: 'Spearman ρ' });
  },
  csv() { const fu = FM.align?.fusion; if (!fu) return null; const rows = [['whole brain', ...fu.whole]]; fu.areas.forEach((v, p) => v && rows.push([fu.names[p], ...v])); return csvRows(['area', ...fu.times.map(t => `t_${t.toFixed(2)}s`)], rows); },
});
const fShared = new Figure($('f-fm-shared'), {
  id: 'fm-shared', section: 'fm', title: 'Conditions in the shared UBM space', subtitle: 'cosine similarity of centered condition means, MEG/EEG vs fMRI', zoom: 'xy',
  empty: 'Align UBM MEG/EEG epochs with UBM fMRI epochs (same condition names).',
  ready: () => !!FM.align?.shared,
  render(ctx, w, h, f, pal) {
    const s2 = FM.align.shared, n = s2.n, c = FM.align.conditions, ix = c.map((_, k) => k);
    const L = P.heatmap(ctx, w, h - 16 * P.K(pal), pal, { xs: ix, ys: ix, Z: ix.map(jj => ix.map(ii => s2.similarity[ii][jj])), signed: true, cmap: 'ufdiv', view: f.view, xlabel: 'fMRI condition', ylabel: 'MEG/EEG condition', xfmt: (v) => c[Math.round(v)] ?? '', yfmt: (v) => c[Math.round(v)] ?? '', unit: 'cosine' });
    const sub = f.host.querySelector('.fig-title small'); if (sub) sub.textContent = `${s2.matched} of ${n} conditions closest to their own counterpart · linear CKA ${s2.cka.toFixed(2)}`;
    return L;
  },
  csv() { const a = FM.align; if (!a?.shared) return null; const rows = []; a.conditions.forEach((c, i) => a.conditions.forEach((d, j) => rows.push([c, d, a.shared.similarity[i][j]]))); return csvRows(['meg_condition', 'fmri_condition', 'cosine'], rows); },
});

function renderTable() {
  const rows = [], m = FM.model, e = FM.emb, r = FM.res;
  if (m) rows.push(['model', esc(m.label)], ['device', esc(m.device.toUpperCase())], ['licence', m.license.startsWith('CC') ? `${esc(m.license)} (non-commercial)` : esc(m.license)]);
  if (e) rows.push(['windows', `${e.n_windows} × ${e.window_s} s · ${esc(e.mode)}`], ['encoding time', `${fmtMs(e.ms)} (${fmtMs(e.ms_per_window)} / window)`]);
  if (r?.decode) rows.push(['accuracy, model tokens', `${pct(r.decode.model.acc)} ± ${pct(r.decode.model.sd)}`], ['accuracy, signal', `${pct(r.decode.signal.acc)} ± ${pct(r.decode.signal.sd)}`], ['chance', pct(r.decode.chance)]);
  if (r?.fewshot?.k?.length) { const i = r.fewshot.k.length - 1; rows.push([`few-shot, k = ${r.fewshot.k[i]}`, `model ${pct(r.fewshot.model[i][0])} · signal ${pct(r.fewshot.signal[i][0])}`]); }
  if (r?.rsa?.rho != null) rows.push(['RSA model ↔ signal', `ρ = ${r.rsa.rho.toFixed(3)}`]);
  if (r?.outliers) rows.push(['unusual segments', r.outliers.segments.map(([a, b]) => `${a.toFixed(1)}–${b.toFixed(1)} s`).join(', ') || 'none']);
  if (r?.states) rows.push(['embedding states', r.states.occupancy.map((o, i) => `${i + 1}: ${pct(o)}`).join(' · ')]);
  if (r?.channels) rows.push([r.channels.fmri ? 'area geometry ↔ connectivity' : 'channel geometry ↔ signal', `ρ = ${r.channels.rho.toFixed(3)} (p = ${fmtP(r.channels.p)})`]);
  if (r?.areas) rows.push(['best areas (decoding)', r.areas.top.slice(0, 5).map(a => `${esc(a.name)} ${pct(a.acc)}`).join(' · ')]);
  const al = FM.align;
  if (al?.fusion) rows.push(['MEG/EEG ↔ fMRI fusion', `whole brain ρ ${Math.max(...al.fusion.whole).toFixed(2)} · ${al.fusion.top.slice(0, 3).map(a => `${esc(a.name)} ${a.rho.toFixed(2)}`).join(' · ')} · ${al.fusion.n_fwe} areas pass FWE`]);
  if (al?.shared) rows.push(['shared UBM space', `${al.shared.matched}/${al.shared.n} matched · CKA ${al.shared.cka.toFixed(2)}`]);
  if (al?.temporal) rows.push(['MEG/EEG → fMRI prediction', `r = ${al.temporal.mean_r.toFixed(3)} (null ${al.temporal.null_mean.toFixed(3)}, p = ${fmtP(al.temporal.p)})`]);
  if (FM.history.length > 1) rows.push(['decoding by model', FM.history.map(h => `${esc(h.model)} ${pct(h.acc)}`).join(' · ')]);
  const q = FM.rec;
  if (q) rows.push(['reconstruction model', q.model === 'cbramod' ? 'CBraMod (masked patches)' : 'BrainOmni tokenizer'], ['reconstruction-flagged channels', q.flagged.map(esc).join(', ') || 'none'], ['reconstruction-flagged segments', q.segments.map(([a, b]) => `${a.toFixed(0)}–${b.toFixed(0)} s`).join(', ') || 'none'],
    ['median reconstruction r', Object.entries(q.median_score).map(([k, v]) => `${k} ${v.toFixed(2)}`).join(' · ')]);
  $('fdn-table').innerHTML = rows.length ? table(['', ''], rows) : '';
  $('fdn-note').textContent = m ? `${m.label} · ${m.device.toUpperCase()}` : '';
}

function redraw() {
  const t = fCh.host.querySelector('.fig-title span'); if (t) t.textContent = FM.res?.channels?.fmri ? 'Area geometry of the embeddings' : 'Sensor geometry of the embeddings';
  drawAreas(); [fMap, fDec, fFew, fRsa, fOut, fSim, fCh, fRch, fRseg, fRmat, fTr, fAreas, fFus, fShared].forEach(f => f.redraw()); renderTable(); }
export const figs = { fMap, fDec, fFew, fRsa, fOut, fSim, fCh, fRch, fRseg, fRmat, fTr, fAreas, fFus, fShared };
export function results() {
  const m = FM.model, r = FM.res; if (!m && !FM.rec) return null;
  if (!m) return { recon: { flagged: FM.rec.flagged, segments: FM.rec.segments, median: FM.rec.median_score } };
  return { model: m.label, device: m.device, by_model: FM.history.length > 1 ? FM.history : undefined, decode: r?.decode && { model: r.decode.model.acc, signal: r.decode.signal.acc, chance: r.decode.chance }, rsa_rho: r?.rsa?.rho, segments: r?.outliers?.segments,
    areas: r?.areas?.top?.slice(0, 10), align: FM.align && { fusion_whole: FM.align.fusion?.whole, fusion_top: FM.align.fusion?.top?.slice(0, 10), shared: FM.align.shared, temporal: FM.align.temporal && { r: FM.align.temporal.mean_r, p: FM.align.temporal.p } },
    recon: FM.rec && { model: FM.rec.model, flagged: FM.rec.flagged, segments: FM.rec.segments, median: FM.rec.median_score } };
}
