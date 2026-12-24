// Typst → PDF compiler worker (separate single-threaded WASM, loaded on demand).
import init, { Report } from '../pkg-report/fxreport.js';

const FONTS = ['IBMPlexSans-Regular.ttf', 'IBMPlexSans-Italic.ttf', 'IBMPlexSans-Medium.ttf', 'IBMPlexSans-SemiBold.ttf', 'IBMPlexMono-Regular.ttf', 'IBMPlexMono-Medium.ttf',
  'FixelDisplay.ttf', 'Arimo-Regular.ttf', 'Arimo-Italic.ttf', 'Arimo-SemiBold.ttf', 'Arimo-Bold.ttf', 'NewCMMath-Regular.otf'];
let rep = null;
async function ready() {
  if (rep) return rep;
  await init();
  rep = new Report();
  const bufs = await Promise.all(FONTS.map(f => fetch(new URL(`../fonts/${f}`, import.meta.url)).then(r => { if (!r.ok) throw new Error('font ' + f); return r.arrayBuffer(); })));
  for (const b of bufs) rep.add_font(new Uint8Array(b));
  return rep;
}
const enc = new TextEncoder();
self.onmessage = async (e) => {
  const { id, files, today } = e.data;
  try {
    const t0 = performance.now();
    const r = await ready();
    r.clear();
    for (const [path, data] of Object.entries(files)) r.add_file(path, typeof data === 'string' ? enc.encode(data) : data);
    const pdf = r.compile_pdf(today);
    self.postMessage({ id, pdf, ms: performance.now() - t0 }, [pdf.buffer]);
  } catch (err) { self.postMessage({ id, error: String(err?.message || err) }); }
};
