// fixelMEG engine worker: owns the WebAssembly engine, its rayon thread pool
// and the WebGPU device. The UI talks to it through js/rpc.js.
import init, { initThreadPool, Engine, segment_gpu, threads } from '../pkg/fxwasm.js';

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

onmessage = async (e) => {
  const { id, method, args } = e.data;
  await ready;
  const progress = (a, b) => postMessage({ id, progress: [a, b] });
  try {
    const t0 = performance.now();
    let result;
    if (method === 'segment') result = await segment(args[0], args[1], progress);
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
