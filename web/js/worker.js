// fixelMEG engine worker: owns the WebAssembly engine, its rayon thread pool
// and the WebGPU device. The UI talks to it through js/rpc.js.
import init, { initThreadPool, Engine, segment_gpu, hmm_fit_gpu, threads } from '../pkg/fxwasm.js';

let eng = null;
const ready = (async () => {
  await init();
  const n = Math.max(1, Math.min(navigator.hardwareConcurrency || 4, 16));
  await initThreadPool(n);
  eng = new Engine();
  let gpu = null;
  if (navigator.gpu) {
    try { const a = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }); gpu = a ? (a.info?.description || a.info?.vendor || 'available') : null; } catch (e) { gpu = null; }
  }
  postMessage({ ready: true, threads: threads(), gpu });
})().catch(e => { console.error('engine init error', e, e && e.stack); postMessage({ ready: false, error: String(e) }); });

const isTyped = r => r && ArrayBuffer.isView(r);

async function segment(model, device, progress) {
  const t0 = performance.now();
  const bin = new Uint8Array(await (await fetch(`../models/${model}.bin`)).arrayBuffer());
  const cmap = await (await fetch(`../models/${model}.colormap.json`)).text();
  eng.set_colormap(cmap);
  if (device !== 'cpu' && navigator.gpu) {
    try {
      const t1 = eng.t1();
      let adapter = '';
      const lab = await segment_gpu(model, bin, t1, (a, b) => { if (b === -1) adapter = a; else progress(a, b); });
      eng.set_labels(lab, true);
      return JSON.stringify({ device: 'webgpu', adapter, ms: performance.now() - t0, colormap: JSON.parse(cmap) });
    } catch (e) {
      progress('WebGPU unavailable (' + e + '), using CPU threads', -2);
    }
  }
  const r = JSON.parse(eng.segment_cpu(model, bin, progress));
  r.device = 'cpu'; r.ms = performance.now() - t0; r.colormap = JSON.parse(cmap);
  return JSON.stringify(r);
}

// HMM fit: WebGPU for the likelihoods and scatter matrices when available,
// otherwise (or on any GPU error) the multithreaded CPU path.
async function hmmFit(opts, device, progress) {
  const o = JSON.parse(opts);
  if (device !== 'cpu' && navigator.gpu) {
    try {
      const t0 = performance.now();
      const ser = eng.hmm_series();
      const r = JSON.parse(await hmm_fit_gpu(ser, JSON.stringify(o), progress));
      r.ms = performance.now() - t0;
      return eng.hmm_install(JSON.stringify(r));
    } catch (e) {
      progress('WebGPU unavailable (' + e + '), using CPU threads', -2);
    }
  }
  return eng.hmm_fit(JSON.stringify(o), progress);
}

// Labels saved in a session file (gzip, post-cleanup) -> engine.
async function restoreLabels(gz, model) {
  const t0 = performance.now();
  const ds = new Blob([gz]).stream().pipeThrough(new DecompressionStream('gzip'));
  const lab = new Uint8Array(await new Response(ds).arrayBuffer());
  const cmap = await (await fetch(`../models/${model}.colormap.json`)).text();
  eng.set_colormap(cmap);
  eng.set_labels(lab, false);
  return JSON.stringify({ device: 'session', ms: performance.now() - t0 });
}

// Foundation-model weights: fetch only the tensors one device needs from the
// Hugging Face Hub (HTTP Range requests on the checkpoint's safetensors file),
// repack them as a small safetensors buffer, keep it in Cache Storage and
// install it in the engine. Nothing is redistributed by fixelMEG.
async function fetchBytes(url, a, b, onBytes) {
  const r = await fetch(url, { headers: { Range: `bytes=${a}-${b}` } });
  if (r.status !== 206 && r.status !== 200) throw new Error(`download failed (${r.status}) for ${url}`);
  const total = b - a + 1;
  const out = new Uint8Array(total);
  let off = 0, skip = r.status === 200 ? a : 0; // a server that ignores Range sends the whole file
  const rd = r.body.getReader();
  for (;;) {
    const { done, value } = await rd.read();
    if (done) break;
    let v = value;
    if (skip > 0) { const k = Math.min(skip, v.length); v = v.subarray(k); skip -= k; }
    const n = Math.min(v.length, total - off);
    if (n > 0) { out.set(v.subarray(0, n), off); off += n; onBytes && onBytes(n); }
    if (off >= total) { try { rd.cancel(); } catch (e) { } break; }
  }
  if (off < total) throw new Error(`download truncated for ${url}`);
  return out;
}

async function fmLoad(spec, progress) {
  const o = JSON.parse(spec);
  const base = `https://huggingface.co/${o.repo}/resolve/${o.revision || 'main'}`;
  const key = `${base}/${o.file || 'model.safetensors'}?tensors=${encodeURIComponent(o.prefixes.join(','))}`;
  const cache = (self.caches && await caches.open('fixelmeg-models-v1').catch(() => null)) || null;
  let cfg = null, mini = null, cached = false;
  if (cache) {
    const [h, c] = await Promise.all([cache.match(key), cache.match(`${base}/config.json`)]);
    if (h && c) { mini = new Uint8Array(await h.arrayBuffer()); cfg = await c.text(); cached = true; }
  }
  if (!mini) {
    progress('reading the model configuration', 0);
    const cr = await fetch(`${base}/config.json`);
    if (!cr.ok) throw new Error(`model configuration not found (${cr.status})`);
    cfg = await cr.text();
    const url = `${base}/${o.file || 'model.safetensors'}`;
    const h8 = await fetchBytes(url, 0, 7);
    const n = Number(new DataView(h8.buffer).getBigUint64(0, true));
    const hdr = JSON.parse(new TextDecoder().decode(await fetchBytes(url, 8, 8 + n - 1)));
    const base0 = 8 + n;
    const names = Object.keys(hdr).filter(k => k !== '__metadata__' && o.prefixes.some(p => k.startsWith(p)))
      .sort((a, b) => hdr[a].data_offsets[0] - hdr[b].data_offsets[0]);
    if (!names.length) throw new Error('no matching tensors in the checkpoint');
    // coalesce byte ranges that are close together
    const spans = [];
    for (const k of names) {
      const [s, e] = hdr[k].data_offsets;
      const last = spans[spans.length - 1];
      if (last && s - last[1] < (1 << 20)) last[1] = Math.max(last[1], e); else spans.push([s, e]);
    }
    const total = spans.reduce((a, [s, e]) => a + e - s, 0);
    let got = 0;
    const chunks = [];
    for (const [s, e] of spans) {
      chunks.push([s, await fetchBytes(url, base0 + s, base0 + e - 1, (k) => { got += k; progress(`downloading weights ${(got / 1e6).toFixed(1)} / ${(total / 1e6).toFixed(1)} MB`, got / total); })]);
    }
    // repack: new header with offsets into the concatenated tensors
    const outHdr = {}; let off = 0;
    for (const k of names) {
      const [s, e] = hdr[k].data_offsets;
      outHdr[k] = { dtype: hdr[k].dtype, shape: hdr[k].shape, data_offsets: [off, off + e - s] };
      off += e - s;
    }
    let hb = new TextEncoder().encode(JSON.stringify(outHdr));
    const pad = (8 - (hb.length % 8)) % 8;
    if (pad) hb = new TextEncoder().encode(JSON.stringify(outHdr) + ' '.repeat(pad));
    mini = new Uint8Array(8 + hb.length + off);
    new DataView(mini.buffer).setBigUint64(0, BigInt(hb.length), true);
    mini.set(hb, 8);
    let w = 8 + hb.length;
    for (const k of names) {
      const [s, e] = hdr[k].data_offsets;
      const ch = chunks.find(([cs, b]) => s >= cs && e <= cs + b.length);
      mini.set(ch[1].subarray(s - ch[0], e - ch[0]), w); w += e - s;
    }
    if (cache) { try { await cache.put(key, new Response(mini)); await cache.put(`${base}/config.json`, new Response(cfg)); } catch (e) { } }
  }
  progress('building the model', 1);
  const r = JSON.parse(eng.fm_install(o.id, cfg, mini, o.device));
  r.cached = cached; r.bytes = mini.length;
  return JSON.stringify(r);
}

// UBM fMRI grayordinate layout: the public source files the reference
// (neuraltrain FsLRPatches) reads, fetched once, checked against their
// SHA-256 and parsed in Rust (CIFTI-2, NumPy .npz, GIFTI).
const TF = 'https://templateflow.s3.amazonaws.com/tpl-fsLR/';
const FSLR_FILES = [
  ['https://raw.githubusercontent.com/Washington-University/HCPpipelines/6b33da5a22d302c8f1c236b84d3121f7844f798b/global/templates/91282_Greyordinates/91282_Greyordinates.dscalar.nii', '46a61fff09392e1f3216debaf6c859b4d024e3d7633be72cc9b71478e3de9552'],
  ['https://raw.githubusercontent.com/rmldj/hcp-utils/41a3f1567dd1fa95da09113acc0a62dad4516fb2/hcp_utils/data/mmp_1.0.npz', 'b1e6545bbb6c992d4cddfbe16d1bd40e4e6ce741caa6c675a7de5e070c26f0d6'],
  [TF + 'tpl-fsLR_hemi-L_den-32k_desc-nomedialwall_dparc.label.gii', '34fd152d654402a36b48fb3f1fa26d53722447f9b8817a86b616a53ff1b01b87'],
  [TF + 'tpl-fsLR_hemi-R_den-32k_desc-nomedialwall_dparc.label.gii', 'fe644de10a84f1f2e693aa51c394610a389db452cf51035550c6dfcb434710b8'],
  [TF + 'tpl-fsLR_den-32k_hemi-L_midthickness.surf.gii', '036a8b6c84fa4b581b7ad7b36d99190b57ad6755c9d7ef7adc3e9ffc6448f1af'],
  [TF + 'tpl-fsLR_den-32k_hemi-R_midthickness.surf.gii', '9d2cef05096c433b134870456abebe7ff201cdda60ce5741d7b794018eeccda7'],
];
async function fslrLoad(progress) {
  const cache = (self.caches && await caches.open('fixelmeg-models-v1').catch(() => null)) || null;
  const bufs = []; let cached = true;
  for (let i = 0; i < FSLR_FILES.length; i++) {
    const [url, sha] = FSLR_FILES[i];
    progress(`grayordinate layout: file ${i + 1} of ${FSLR_FILES.length}`, i / FSLR_FILES.length);
    let b = null;
    if (cache) { const h = await cache.match(url); if (h) b = new Uint8Array(await h.arrayBuffer()); }
    if (!b) {
      cached = false;
      const r = await fetch(url);
      if (!r.ok) throw new Error(`download failed (${r.status}) for ${url}`);
      b = new Uint8Array(await r.arrayBuffer());
      if (self.crypto?.subtle) {
        const d = new Uint8Array(await crypto.subtle.digest('SHA-256', b));
        const hex = [...d].map(x => x.toString(16).padStart(2, '0')).join('');
        if (hex !== sha) throw new Error(`checksum mismatch for ${url.split('/').pop()}`);
      }
      if (cache) { try { await cache.put(url, new Response(b)); } catch (e) { } }
    }
    bufs.push(b);
  }
  progress('building the 407 surface patches', 1);
  const r = JSON.parse(eng.fslr_install(...bufs));
  r.cached = cached; r.bytes = bufs.reduce((a, b) => a + b.length, 0);
  return JSON.stringify(r);
}

// Whole-file model download with its config, cached in Cache Storage:
// BrainOmni checkpoints are torch .pt files (a zip of raw storages, parsed in
// Rust; no pickle code runs) installed with bo_install; with spec.kind set,
// a braindecode EEG model's safetensors, installed with eeg_install.
async function boLoad(spec, progress) {
  const o = JSON.parse(spec);
  const base = `https://huggingface.co/${o.repo}/resolve/${o.revision || 'main'}`;
  const url = `${base}/${o.file}`, curl = `${base}/${o.config || 'config.json'}`;
  const cache = (self.caches && await caches.open('fixelmeg-models-v1').catch(() => null)) || null;
  let cfg = null, buf = null, cached = false;
  if (cache) {
    const [h, c] = await Promise.all([cache.match(url), cache.match(curl)]);
    if (h && c) { buf = new Uint8Array(await h.arrayBuffer()); cfg = await c.text(); cached = true; }
  }
  if (!buf) {
    progress('reading the model configuration', 0);
    const cr = await fetch(curl);
    if (!cr.ok) throw new Error(`model configuration not found (${cr.status})`);
    cfg = await cr.text();
    const r = await fetch(url);
    if (!r.ok) throw new Error(`download failed (${r.status}) for ${url}`);
    const total = Number(r.headers.get('content-length')) || o.size || 0;
    const parts = []; let got = 0;
    const rd = r.body.getReader();
    for (;;) {
      const { done, value } = await rd.read();
      if (done) break;
      parts.push(value); got += value.length;
      progress(`downloading weights ${(got / 1e6).toFixed(1)}${total ? ' / ' + (total / 1e6).toFixed(1) : ''} MB`, total ? got / total : 0);
    }
    buf = new Uint8Array(got); let off = 0;
    for (const p of parts) { buf.set(p, off); off += p.length; }
    if (cache) { try { await cache.put(url, new Response(buf)); await cache.put(curl, new Response(cfg)); } catch (e) { } }
  }
  progress('building the model', 1);
  const r = JSON.parse(o.kind === 'sleepfm' ? eng.sleepfm_install(buf) : o.kind ? eng.eeg_install(o.id, o.kind, buf) : eng.bo_install(o.id, o.role, cfg, buf));
  r.cached = cached; r.bytes = buf.length;
  return JSON.stringify(r);
}

onmessage = async (e) => {
  const { id, method, args } = e.data;
  await ready;
  const progress = (a, b) => postMessage({ id, progress: [a, b] });
  try {
    const t0 = performance.now();
    let result;
    if (method === 'segment') result = await segment(args[0], args[1], progress);
    else if (method === 'hmm_fit') result = await hmmFit(args[0], args[1], progress);
    else if (method === 'fm_load') result = await fmLoad(args[0], progress);
    else if (method === 'fslr_load') result = await fslrLoad(progress);
    else if (method === 'fm_embed') result = eng.fm_embed(args[0], progress);
    else if (method === 'bo_load') result = await boLoad(args[0], progress);
    else if (method === 'bo_recon') result = eng.bo_recon(args[0], progress);
    else if (method === 'sleepfm_stage') result = eng.sleepfm_stage(args[0], progress);
    else if (method === 'eeg_recon') result = eng.eeg_recon(args[0], progress);
    else if (method === 'build_anatomy') result = eng.build_anatomy(args[0], progress);
    else if (method === 'restore_labels') result = await restoreLabels(args[0], args[1]);
    else if (method === 'dicom_add_many') { for (const [name, buf] of args[0]) eng.dicom_add(name, buf); result = eng.dicom_series(); }
    else if (method === 'memory') result = (performance.memory ? performance.memory.usedJSHeapSize : 0);
    else result = eng[method](...args);
    const ms = performance.now() - t0;
    postMessage({ id, result, ms }, isTyped(result) ? [result.buffer] : []);
  } catch (err) {
    postMessage({ id, error: String(err && err.message ? err.message : err) });
  }
};
