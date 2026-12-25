// FixelFellow engine worker: owns the WebAssembly engine, its rayon thread pool
// and the WebGPU device. The UI talks to it through js/rpc.js.
import init, { initThreadPool, Engine, segment_gpu, hmm_fit_gpu, msl_embed_gpu, ubm_gpu_open, ubm_gpu_run, threads } from '../pkg/fxwasm.js';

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
// install it in the engine. Nothing is redistributed by FixelFellow.
async function fetchBytes(url, a, b, onBytes, headers = {}) {
  const r = await fetch(url, { headers: { ...headers, Range: `bytes=${a}-${b}` } });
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

// UBM embeddings: the transformer runs on the graphics card when there is a real one (software adapters are slower
// than the CPU kernels), and the CPU prepares the next windows meanwhile. Any GPU error continues on the CPU.
const softGpu = (a) => !a || a.info?.isFallbackAdapter || a.isFallbackAdapter || /swiftshader|llvmpipe|software|basic render/i.test(`${a.info?.vendor} ${a.info?.architecture} ${a.info?.device} ${a.info?.description}`);
let realGpu = null;
const hasRealGpu = () => realGpu ??= (async () => { try { return !!navigator.gpu && !softGpu(await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })); } catch { return false; } })();
async function fmEmbed(json, progress) {
  const o = JSON.parse(json);
  if (eng.fm_active() !== 'ubm') return eng.fm_embed(json, progress);
  const todo = eng.fm_plan(json, progress), n = todo.length;
  let done = 0, backend = 'cpu', why = '';
  if (n && o.compute !== 'cpu' && (o.compute === 'gpu' || await hasRealGpu())) {
    try {
      eng.fm_gpu_model();
      const [name, cap, dim] = await ubm_gpu_open();
      const label = `graphics card${name ? ` (${name})` : ''}`;
      let next = 0, per = 1;
      const send = () => {
        if (next >= n) return null;
        const ws = todo.slice(next, next + per), t = eng.fm_tokens(ws); next += ws.length;
        if (next === ws.length && ws.length === 1) { const rows = t.length / dim; if (rows > cap) throw new Error('window too long for the graphics memory'); per = Math.max(1, Math.floor(Math.min(cap, 8192) / rows)); }
        return { ws, out: ubm_gpu_run(t, ws.length) };
      };
      let cur = send();
      while (cur) {
        await 0; await 0;            // let the pass start before the CPU works on the next one
        let ahead = null, bad = null;
        try { ahead = send(); } catch (e) { bad = e; }
        ahead?.out.catch(() => {});
        eng.fm_store(cur.ws, await cur.out); done += cur.ws.length; if (bad) throw bad; cur = ahead;
        progress(`encoding window ${done}/${n} on the ${label}`, done / n);
      }
      backend = 'webgpu';
    } catch (e) { why = String(e?.message || e); }
  }
  for (; done < n; done++) { eng.fm_encode(todo[done]); progress(`encoding window ${done + 1}/${n}`, (done + 1) / n); }
  const r = JSON.parse(eng.fm_finish(backend));
  if (why) r.gpu_error = why;
  return JSON.stringify(r);
}

/** Run fn over the items, at most `k` at a time. */
async function pool(items, k, fn) {
  let next = 0;
  await Promise.all(Array.from({ length: Math.min(k, items.length) }, async () => { while (next < items.length) await fn(items[next++]); }));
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
    const url = `${base}/${o.file || 'model.safetensors'}`, HEAD = 1 << 17;
    // the configuration and the start of the file, which nearly always holds the whole header, in one round trip
    const [cr, head] = await Promise.all([fetch(`${base}/config.json`), fetchBytes(url, 0, HEAD - 1)]);
    if (!cr.ok) throw new Error(`model configuration not found (${cr.status})`);
    cfg = await cr.text();
    const n = Number(new DataView(head.buffer).getBigUint64(0, true));
    const hdr = JSON.parse(new TextDecoder().decode(8 + n <= HEAD ? head.subarray(8, 8 + n) : await fetchBytes(url, 8, 8 + n - 1)));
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
    const chunks = spans.map(([s, e]) => [s, new Uint8Array(e - s)]);
    // several connections at once: one stream rarely fills the line
    const PART = 4 << 20, parts = spans.flatMap(([s, e], i) => Array.from({ length: Math.ceil((e - s) / PART) }, (_, k) => [i, s + k * PART, Math.min(e, s + (k + 1) * PART)]));
    await pool(parts, 6, async ([i, a, b]) => {
      chunks[i][1].set(await fetchBytes(url, base0 + a, base0 + b - 1, (k) => { got += k; progress(`downloading weights ${(got / 1e6).toFixed(1)} / ${(total / 1e6).toFixed(1)} MB`, got / total); }), a - spans[i][0]);
    });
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
    // keep it for the next visit without holding up the model
    if (cache) Promise.all([cache.put(key, new Response(mini.slice())), cache.put(`${base}/config.json`, new Response(cfg))]).catch(() => { });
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
  let cached = true, got = 0;
  progress('grayordinate layout', 0);
  const bufs = await Promise.all(FSLR_FILES.map(async ([url, sha]) => {
    const h = cache && await cache.match(url);
    let b = h ? new Uint8Array(await h.arrayBuffer()) : null;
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
    progress(`grayordinate layout: ${++got} of ${FSLR_FILES.length} files`, got / FSLR_FILES.length);
    return b;
  }));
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
  const r = JSON.parse(o.kind === 'biomedclip' ? eng.bmc_install(buf, cfg) : o.kind === 'sleepfm' ? eng.sleepfm_install(buf) : o.kind ? eng.eeg_install(o.id, o.kind, buf) : eng.bo_install(o.id, o.role, cfg, buf));
  r.cached = cached; r.bytes = buf.length;
  return JSON.stringify(r);
}

// MedSigLIP (google/medsiglip-448, Health AI Developer Foundations terms).
// The Hub repo is gated: the user's own Hugging Face token (sent only to
// huggingface.co) or a local download of the files. Only the needed towers
// are read (HTTP Range or File.slice), streamed tensor by tensor into the
// engine (stored as f16) and, for the Hub, kept per tensor in Cache Storage.
const MSL_REPO = 'google/medsiglip-448';
async function mslLoad(spec, files, progress) {
  const o = JSON.parse(spec);
  const prefixes = ['vision_model.', 'logit_scale', 'logit_bias'].concat(o.text ? ['text_model.'] : []);
  let readRange, cfgText, tokText = '', srcId, cache = null;
  if (files && files.length) {
    const by = n => files.find(f => f.name === n);
    const st = by('model.safetensors'), cf = by('config.json'), tk = by('tokenizer.json');
    if (!st || !cf) throw new Error('choose model.safetensors and config.json (and tokenizer.json for text) from your MedSigLIP download');
    if (o.text && !tk) throw new Error('the text encoder needs tokenizer.json too');
    cfgText = await cf.text(); if (tk) tokText = await tk.text();
    readRange = async (a, b, onBytes) => { const u = new Uint8Array(await st.slice(a, b + 1).arrayBuffer()); onBytes && onBytes(u.length); return u; };
    srcId = 'local';
  } else {
    const rev = o.revision || 'main';
    const base = `https://huggingface.co/${o.repo || MSL_REPO}/resolve/${rev}`;
    const headers = o.token ? { Authorization: `Bearer ${o.token}` } : {};
    const denied = (r) => new Error(r.status === 401 || r.status === 403
      ? `Hugging Face refused access (${r.status}): accept the Health AI Developer Foundations terms on huggingface.co/${o.repo || MSL_REPO} and use a token with read access`
      : `download failed (${r.status})`);
    cache = (self.caches && await caches.open('fixelmeg-models-v1').catch(() => null)) || null;
    const getText = async (name) => {
      const key = `${base}/${name}`;
      if (cache) { const h = await cache.match(key); if (h) return h.text(); }
      const r = await fetch(key, { headers });
      if (!r.ok) throw denied(r);
      const t = await r.text();
      if (cache) { try { await cache.put(key, new Response(t)); } catch (e) { } }
      return t;
    };
    progress('reading the model configuration', 0);
    cfgText = await getText('config.json');
    if (o.text) tokText = await getText('tokenizer.json');
    const url = `${base}/model.safetensors`;
    readRange = async (a, b, onBytes) => {
      try { return await fetchBytes(url, a, b, onBytes, headers); }
      catch (e) { if (/\((401|403)\)/.test(String(e))) throw denied({ status: +String(e).match(/\((\d+)\)/)[1] }); throw e; }
    };
    srcId = `${base}/model.safetensors`;
  }
  const tkey = (name) => `${srcId}#tensor=${encodeURIComponent(name)}`;
  // header (cached for the Hub)
  let hdr = null;
  if (cache) { const h = await cache.match(`${srcId}#header`); if (h) hdr = await h.json(); }
  if (!hdr) {
    const h8 = await readRange(0, 7);
    const n = Number(new DataView(h8.buffer, h8.byteOffset, 8).getBigUint64(0, true));
    hdr = JSON.parse(new TextDecoder().decode(await readRange(8, 8 + n - 1)));
    hdr.__base = 8 + n;
    if (cache) { try { await cache.put(`${srcId}#header`, new Response(JSON.stringify(hdr))); } catch (e) { } }
  }
  const base0 = hdr.__base;
  const names = Object.keys(hdr).filter(k => !k.startsWith('__') && prefixes.some(p => k.startsWith(p)))
    .sort((a, b) => hdr[a].data_offsets[0] - hdr[b].data_offsets[0]);
  if (!names.length) throw new Error('no MedSigLIP tensors in this checkpoint');
  eng.msl_begin(cfgText, o.text ? tokText : '');
  const total = names.reduce((a, k) => a + hdr[k].data_offsets[1] - hdr[k].data_offsets[0], 0);
  let got = 0, fromCache = 0;
  const tick = (k) => { got += k; progress(`MedSigLIP weights ${(got / 1e9).toFixed(2)} / ${(total / 1e9).toFixed(2)} GB${fromCache ? ' (cached)' : ''}`, got / total); };
  // spans of neighbouring tensors, at most 64 MB each
  let i = 0;
  while (i < names.length) {
    const k0 = names[i];
    if (cache) {
      const h = await cache.match(tkey(k0));
      if (h) {
        const b = new Uint8Array(await h.arrayBuffer());
        eng.msl_put(k0, hdr[k0].dtype, JSON.stringify(hdr[k0].shape), b);
        fromCache += b.length; tick(b.length); i++; continue;
      }
    }
    let j = i + 1;
    const s0 = hdr[k0].data_offsets[0];
    while (j < names.length && hdr[names[j]].data_offsets[1] - s0 < (64 << 20) && hdr[names[j]].data_offsets[0] - hdr[names[j - 1]].data_offsets[1] < (1 << 20)) j++;
    const s1 = hdr[names[j - 1]].data_offsets[1];
    const buf = await readRange(base0 + s0, base0 + s1 - 1, tick);
    for (let q = i; q < j; q++) {
      const k = names[q], [a, b] = hdr[k].data_offsets;
      const t = buf.subarray(a - s0, b - s0);
      eng.msl_put(k, hdr[k].dtype, JSON.stringify(hdr[k].shape), t);
      if (cache) { try { await cache.put(tkey(k), new Response(t.slice())); } catch (e) { cache = null; } }
    }
    i = j;
  }
  progress('building MedSigLIP', 1);
  const r = JSON.parse(eng.msl_finish());
  r.bytes = total; r.cached = fromCache >= total; r.source = files && files.length ? 'local files' : (o.repo || MSL_REPO);
  return JSON.stringify(r);
}

// Render the T1 slices, embed them (WebGPU, else CPU threads) and analyse.
async function mslRun(req, device, progress) {
  const t0 = performance.now();
  const model = JSON.parse(req).model || 'biomedclip';
  eng.msl_use(model);
  const pix = eng.msl_slices(req);
  const n = eng.msl_n_images();
  let dev = 'cpu';
  // BiomedCLIP (~17 GFLOP per slice) runs on the CPU threads; MedSigLIP (~1 TFLOP) on WebGPU when available
  if (model === 'medsiglip' && device !== 'cpu' && navigator.gpu) {
    try {
      const emb = await msl_embed_gpu(pix, n, progress);
      eng.msl_set_embeddings(emb);
      dev = 'webgpu';
    } catch (e) {
      progress('WebGPU unavailable (' + e + '), using CPU threads', -2);
    }
  }
  if (dev === 'cpu') eng.msl_embed_cpu(pix, progress);
  const tEmb = performance.now() - t0;
  const r = JSON.parse(eng.msl_analyze(req));
  r.device = dev; r.n_images = n; r.embed_ms = tEmb; r.ms = performance.now() - t0;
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
    else if (method === 'msl_load') result = await mslLoad(args[0], args[1], progress);
    else if (method === 'msl_run') result = await mslRun(args[0], args[1], progress);
    else if (method === 'fslr_load') result = await fslrLoad(progress);
    else if (method === 'fm_embed') result = await fmEmbed(args[0], progress);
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
