// Publication export: journal column widths, print resolution, font size in
// points and line weights, written as PNG (with DPI metadata), TIFF, SVG or PDF.
import { hooks, download } from './fig.js';
import { modalIn, modalOut } from './motion.js';
import { palette, printPalette, PUB_FONT } from './theme.js';

const PRESETS = [['89', 'Single column · 89 mm'], ['120', '1.5 columns · 120 mm'], ['183', 'Double column · 183 mm'], ['custom', 'Custom width']];
const PX_PER_MM = 96 / 25.4;
const BASE_PX = 11; // figure base font size on screen (px)
let last = { width: '89', custom: 140, height: 0, dpi: 600, pt: 7, lw: 1, bg: 'white', fmt: 'png' };

/** Palette + pixel size for the chosen settings. */
export function pubSetup(fig, o) {
  const wmm = o.width === 'custom' ? +o.custom : +o.width;
  const [w0, h0] = fig.size();
  const w = Math.round(wmm * PX_PER_MM), h = Math.round(o.height > 0 ? o.height * PX_PER_MM : w * Math.min(1.4, h0 / w0));
  const base = o.bg === 'dark' ? { ...palette('dark'), bg: '#141415' } : { ...printPalette(), bg: o.bg === 'transparent' ? 'rgba(255,255,255,0)' : '#ffffff' };
  const pal = { ...base, font: PUB_FONT, transparent: o.bg === 'transparent', fscale: (o.pt * 96 / 72) / BASE_PX, lwscale: o.lw, print: true };
  return { w, h, pal, scale: o.dpi / 96, wmm, hmm: h / PX_PER_MM };
}

function crc32(buf) {
  let c, crc = 0xffffffff;
  for (let n = 0; n < buf.length; n++) { c = (crc ^ buf[n]) & 0xff; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; crc = (crc >>> 8) ^ c; }
  return (crc ^ 0xffffffff) >>> 0;
}
/** Insert a pHYs chunk (pixels per metre) after IHDR so viewers and journals read the DPI. */
export function pngWithDpi(bytes, dpi) {
  const ppm = Math.round(dpi / 0.0254);
  const chunk = new Uint8Array(4 + 4 + 9 + 4), dv = new DataView(chunk.buffer);
  dv.setUint32(0, 9); chunk.set([0x70, 0x48, 0x59, 0x73], 4); dv.setUint32(8, ppm); dv.setUint32(12, ppm); chunk[16] = 1;
  dv.setUint32(17, crc32(chunk.subarray(4, 17)));
  const at = 8 + 25; // signature + IHDR
  const out = new Uint8Array(bytes.length + chunk.length);
  out.set(bytes.subarray(0, at)); out.set(chunk, at); out.set(bytes.subarray(at), at + chunk.length);
  return out;
}
/** Baseline uncompressed RGB(A) TIFF with resolution tags. */
export function tiffFromCanvas(c, dpi, alpha = false) {
  const w = c.width, h = c.height, px = c.getContext('2d').getImageData(0, 0, w, h).data, spp = alpha ? 4 : 3;
  const nTags = alpha ? 14 : 13, ifdLen = 2 + nTags * 12 + 4, extra = 8 * spp / 4 * 0 + 16 + 2 * spp;
  const dataOff = 8 + ifdLen + extra, size = dataOff + w * h * spp;
  const buf = new ArrayBuffer(size), dv = new DataView(buf), u8 = new Uint8Array(buf);
  u8.set([0x49, 0x49]); dv.setUint16(2, 42, true); dv.setUint32(4, 8, true);
  const xres = 8 + ifdLen, yres = xres + 8, bps = yres + 8;
  let p = 8; dv.setUint16(p, nTags, true); p += 2;
  const tag = (id, type, count, val) => { dv.setUint16(p, id, true); dv.setUint16(p + 2, type, true); dv.setUint32(p + 4, count, true); if (type === 3 && count === 1) dv.setUint16(p + 8, val, true); else dv.setUint32(p + 8, val, true); p += 12; };
  tag(256, 4, 1, w); tag(257, 4, 1, h); tag(258, 3, spp, bps); tag(259, 3, 1, 1); tag(262, 3, 1, 2); tag(273, 4, 1, dataOff);
  tag(277, 3, 1, spp); tag(278, 4, 1, h); tag(279, 4, 1, w * h * spp); tag(282, 5, 1, xres); tag(283, 5, 1, yres); tag(284, 3, 1, 1); tag(296, 3, 1, 2);
  if (alpha) tag(338, 3, 1, 2);
  dv.setUint32(p, 0, true);
  dv.setUint32(xres, Math.round(dpi), true); dv.setUint32(xres + 4, 1, true); dv.setUint32(yres, Math.round(dpi), true); dv.setUint32(yres + 4, 1, true);
  for (let k = 0; k < spp; k++) dv.setUint16(bps + 2 * k, 8, true);
  let o = dataOff;
  for (let i = 0; i < w * h; i++) { u8[o++] = px[i * 4]; u8[o++] = px[i * 4 + 1]; u8[o++] = px[i * 4 + 2]; if (alpha) u8[o++] = px[i * 4 + 3]; }
  return u8;
}
async function urlToCanvas(url) {
  const img = new Image(); img.src = url; await img.decode();
  const c = document.createElement('canvas'); c.width = img.naturalWidth; c.height = img.naturalHeight; c.getContext('2d').drawImage(img, 0, 0); return c;
}
function renderPng(fig, s) {
  fig._sizeOverride = [s.w, s.h];
  try { return fig.toPNG(s.scale, s.pal); } finally { fig._sizeOverride = null; }
}

export async function exportPublication(fig, o) {
  const s = pubSetup(fig, o), base = `fixelfellow-${fig.id}-${Math.round(s.wmm)}mm`;
  if (o.fmt === 'svg' || o.fmt === 'pdf') {
    fig._sizeOverride = [s.w, s.h];
    try {
      if (o.fmt === 'svg') download(base + '.svg', fig.toSVG(s.pal, [s.w, s.h]), 'image/svg+xml');
      else await hooks.pdfSized?.(fig, s);
    } finally { fig._sizeOverride = null; }
    return;
  }
  const url = renderPng(fig, s);
  if (o.fmt === 'png') {
    const bytes = new Uint8Array(await (await fetch(url)).arrayBuffer());
    download(`${base}-${o.dpi}dpi.png`, new Blob([pngWithDpi(bytes, o.dpi)], { type: 'image/png' }));
  } else {
    const c = await urlToCanvas(url);
    download(`${base}-${o.dpi}dpi.tif`, new Blob([tiffFromCanvas(c, o.dpi, s.pal.transparent)], { type: 'image/tiff' }));
  }
}

/** Dialog. */
export function openPublication(fig) {
  let dlg = document.getElementById('pub-dlg');
  if (!dlg) {
    dlg = document.createElement('div'); dlg.id = 'pub-dlg'; dlg.className = 'pub-dlg';
    document.body.appendChild(dlg);
  }
  const o = { ...last };
  dlg.innerHTML = `<div class="pub-card card">
    <div class="card-head"><h3>Publication export</h3><span class="note">${fig.spec.title}</span><button class="btn small" data-a="close">✕</button></div>
    <div class="pub-body">
      <div class="pub-form form col">
        <label>Width<select data-k="width">${PRESETS.map(([v, l]) => `<option value="${v}"${v === o.width ? ' selected' : ''}>${l}</option>`).join('')}</select></label>
        <label>Custom width (mm)<input data-k="custom" type="number" min="30" max="500" step="1" value="${o.custom}"></label>
        <label>Height (mm, 0 = keep aspect)<input data-k="height" type="number" min="0" max="400" step="1" value="${o.height}"></label>
        <label>Resolution<select data-k="dpi">${[300, 600, 1200].map(d => `<option value="${d}"${d === o.dpi ? ' selected' : ''}>${d} dpi${d === 300 ? ' (photos)' : d === 600 ? ' (combination art)' : ' (line art)'}</option>`).join('')}</select></label>
        <label>Base font size (pt)<select data-k="pt">${[5, 6, 7, 8, 9, 10, 11, 12].map(p => `<option value="${p}"${p === o.pt ? ' selected' : ''}>${p} pt${p === 7 ? ' (Nature, Cell)' : p === 8 ? ' (Science, J Neurosci)' : ''}</option>`).join('')}</select></label>
        <label>Line weight<select data-k="lw">${[[0.75, 'Thin'], [1, 'Normal'], [1.5, 'Bold'], [2, 'Heavy']].map(([v, l]) => `<option value="${v}"${v === o.lw ? ' selected' : ''}>${l}</option>`).join('')}</select></label>
        <label>Background<select data-k="bg"><option value="white">White</option><option value="transparent">Transparent</option><option value="dark">Dark</option></select></label>
        <label>Format<select data-k="fmt"><option value="png">PNG (with DPI)</option><option value="tiff">TIFF (uncompressed)</option><option value="svg">SVG (vector)</option><option value="pdf">PDF (vector, Typst)</option></select></label>
        <p class="hint pub-info"></p>
        <button class="btn primary wide" data-a="go">Export</button>
      </div>
      <div class="pub-prev"><img alt="preview"></div>
    </div></div>`;
  dlg.querySelector('[data-k=bg]').value = o.bg; dlg.querySelector('[data-k=fmt]').value = o.fmt;
  dlg.classList.add('show'); modalIn(dlg);
  const read = () => { dlg.querySelectorAll('[data-k]').forEach(el => { const v = el.value; o[el.dataset.k] = ['custom', 'height', 'dpi', 'pt', 'lw'].includes(el.dataset.k) ? +v : v; }); last = { ...o }; };
  let t = 0;
  const preview = () => {
    read();
    const s = pubSetup(fig, o);
    dlg.querySelector('.pub-info').textContent = `${s.wmm.toFixed(0)} × ${s.hmm.toFixed(0)} mm · ${Math.round(s.w * s.scale)} × ${Math.round(s.h * s.scale)} px at ${o.dpi} dpi · text ${o.pt} pt`;
    clearTimeout(t);
    t = setTimeout(() => {
      // preview at true physical proportions (2x css px)
      const url = renderPng(fig, { ...s, scale: 2 });
      const img = dlg.querySelector('.pub-prev img'); img.src = url; img.style.width = `${s.w}px`;
    }, 60);
  };
  dlg.querySelectorAll('[data-k]').forEach(el => el.addEventListener('change', preview));
  const close = () => modalOut(dlg, () => dlg.classList.remove('show'));
  dlg.querySelector('[data-a=close]').onclick = close;
  dlg.onclick = (e) => { if (e.target === dlg) close(); };
  dlg.querySelector('[data-a=go]').onclick = async (e) => {
    read(); const b = e.currentTarget; b.disabled = true; b.textContent = 'Rendering…';
    try { await exportPublication(fig, o); } catch (err) { console.error(err); alert('Export failed: ' + (err.message || err)); }
    finally { b.disabled = false; b.textContent = 'Export'; }
  };
  preview();
}
hooks.pub = openPublication;
