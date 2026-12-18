// Per-section and whole-session exports: SVG (vector, print palette), PDF (Typst),
// CSV (figure data + tables) and JSON (figure data, annotations, results).
import { $, S, toast, esc, csvRows } from './core.js';
import { figures, download, icon } from './fig.js';
import { printPalette } from './theme.js';
import * as REP from './report.js';
import { sessionResults } from './session.js';

export const SECTION_NAMES = { data: 'Data', pre: 'Preprocessing', evoked: 'Evoked', mri: 'Anatomy', coreg: 'Coregistration', source: 'Source imaging', conn: 'Connectivity', hmm: 'Brain states', sleep: 'Sleep', ana: 'Analyses', fmri: 'fMRI', mm: 'Multimodal', fm: 'Foundation models', report: 'Report' };

let UI = {};
export function init(ui) {
  UI = ui;
  $('exp-all-json').onclick = () => download('fixelmeg-results.json', JSON.stringify(allJson(), null, 1), 'application/json');
  $('exp-all-csv').onclick = () => zipDownload('fixelmeg-tables.zip', Object.keys(SECTION_NAMES).flatMap(s => sectionCsv(s).map(([n, t]) => [`${s}/${n}`, t])));
  $('exp-all-svg').onclick = () => zipDownload('fixelmeg-figures-svg.zip', Object.keys(SECTION_NAMES).flatMap(s => sectionSvg(s).map(([n, t]) => [`${s}/${n}`, t])));
}

export function sectionFigures(sec) { return [...figures.values()].filter(f => f.section === sec && f.ready()); }

/** HTML tables in a section's main panel → CSV files. */
export function domTables(sec) {
  const root = document.getElementById('view-' + sec); if (!root) return [];
  const out = [];
  root.querySelectorAll('table').forEach((t, i) => {
    const card = t.closest('.glass-card'); const title = card?.querySelector('h3')?.textContent || t.closest('[id]')?.id || `table-${i + 1}`;
    const head = [...t.querySelectorAll('thead th')].map(th => th.textContent.trim());
    const trs = [...t.querySelectorAll('tbody tr')];
    const rows = trs.map(tr => [...tr.children].map(td => td.textContent.trim()));
    // ROI colours: the first swatch (or colour picker) in each row, and the column it sits in
    let swcol = null;
    const colors = trs.map(tr => {
      const tds = [...tr.children];
      for (let c = 0; c < tds.length; c++) {
        const sw = tds[c].querySelector('.swatch, .sw, [data-color], input[type=color]'); if (!sw) continue;
        const col = toHex(sw.dataset.color || (sw.type === 'color' ? sw.value : '') || sw.style.background || sw.style.backgroundColor || getComputedStyle(sw).backgroundColor);
        if (col) { if (swcol == null) swcol = c; return c === swcol ? col : ''; }
      }
      return '';
    });
    if (rows.length) out.push({ name: slug(title), title, head, rows, colors: colors.some(Boolean) ? colors : null, swcol });
  });
  return out;
}
function toHex(c) {
  if (!c) return '';
  if (/^#[0-9a-f]{6}$/i.test(c)) return c.toLowerCase();
  const m = String(c).match(/rgba?\(\s*([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)/i);
  return m ? '#' + [m[1], m[2], m[3]].map(v => Math.round(+v).toString(16).padStart(2, '0')).join('') : '';
}
const slug = (s) => String(s).toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '').slice(0, 48) || 'table';

function sectionCsv(sec) {
  const files = [];
  for (const t of domTables(sec)) files.push([`${t.name}.csv`, t.colors ? csvRows([...t.head, 'roi_color'], t.rows.map((r, i) => [...r, t.colors[i]])) : csvRows(t.head, t.rows)]);
  for (const f of sectionFigures(sec)) {
    let c = null; try { c = f.csv(); } catch (e) { console.warn(e); }
    if (typeof c === 'string') files.push([`${f.id}.csv`, c]);
    else if (c) for (const [k, v] of Object.entries(c)) files.push([`${f.id}-${k}.csv`, v]);
    if (f.annos.length) files.push([`${f.id}-annotations.csv`, csvRows(['text', 'x', 'y', 'label'], f.annos.map(a => [a.text, a.x, a.y, a.label || '']))]);
  }
  return files;
}
function sectionSvg(sec) {
  const pal = printPalette();
  return sectionFigures(sec).map(f => { try { return [`${f.id}.svg`, f.toSVG(pal)]; } catch (e) { console.warn(e); return null; } }).filter(Boolean);
}
function sectionJson(sec) {
  return {
    app: 'fixelMEG', section: sec, title: SECTION_NAMES[sec], exported: new Date().toISOString(), dataset: S.dataset,
    figures: sectionFigures(sec).map(f => { let d = null; try { d = f.json(); } catch (e) { } return { id: f.id, title: f.spec.title, view: f.view, annotations: f.annos, data: d }; }),
    tables: domTables(sec).map(t => ({ title: t.title, columns: t.head, rows: t.rows })),
    recipe: S.recipe.filter(r => opSection(r.op) === sec),
  };
}
function allJson() { return { app: 'fixelMEG', exported: new Date().toISOString(), dataset: S.dataset, recipe: S.recipe, results: sessionResults(), sections: Object.fromEntries(Object.keys(SECTION_NAMES).map(s => [s, sectionJson(s)])) }; }
const opSection = (op) => ({ load_meg: 'data', load_bids: 'data', set_bads: 'data', set_events: 'data', psd: 'data', filter: 'pre', ica_fit: 'pre', ica_apply: 'pre', epochs: 'evoked', load_mri: 'mri', load_dicom: 'mri', load_bids_t1: 'mri', segment: 'mri', build_anatomy: 'mri', set_trans: 'coreg', inverse: 'source', region_psd: 'source', band_map: 'source', load_atlas: 'mri', combine_atlases: 'mri', connectivity: 'conn' })[op];

export function renderSectionExport(sec) {
  const name = SECTION_NAMES[sec] || sec;
  const html = `<span class="lbl">${esc(name)}</span>
    <button class="btn small" data-x="pdf" title="Typst PDF of this section">${icon('pdf')} PDF</button>
    <button class="btn small" data-x="svg" title="All figures as vector SVG">${icon('svg')} SVG</button>
    <button class="btn small" data-x="csv" title="Figure data and tables">${icon('csv')} CSV</button>
    <button class="btn small" data-x="json" title="Data, annotations and steps">${icon('json')} JSON</button>`;
  const bar = document.querySelector(`.sec-tools[data-section="${sec}"]`);
  if (bar && !bar.dataset.ready) { bar.innerHTML = html; bar.dataset.ready = 1; bind(bar, sec); }
  const pane = $('exp-section');
  pane.innerHTML = `<p class="note">Export the <b>${esc(name)}</b> section: every figure (with your zoom and pinned annotations) and every table.</p><div class="row wrap">${html}</div>
    <div class="exp-list">${sectionFigures(sec).map(f => `<div class="exp-item"><span>${esc(f.spec.title)}</span>${['svg', 'png', 'pdf', 'csv', 'json'].map(k => `<button class="btn tiny" data-f="${f.id}" data-k="${k}">${k}</button>`).join('')}</div>`).join('') || '<p class="hint">No figures with data in this section yet.</p>'}</div>`;
  bind(pane, sec);
  pane.querySelectorAll('[data-f]').forEach(b => b.onclick = () => figures.get(b.dataset.f)?.export(b.dataset.k));
}
function bind(root, sec) {
  root.querySelectorAll('[data-x]').forEach(b => b.onclick = () => exportSection(sec, b.dataset.x));
}
export async function exportSection(sec, kind) {
  const base = `fixelmeg-${sec}`;
  if (kind === 'json') return download(base + '.json', JSON.stringify(sectionJson(sec), null, 1), 'application/json');
  if (kind === 'csv') { const f = sectionCsv(sec); if (!f.length) return toast('Nothing to export in this section yet', true); return f.length === 1 ? download(`${base}-${f[0][0]}`, f[0][1], 'text/csv') : zipDownload(base + '-csv.zip', f); }
  if (kind === 'svg') { const f = sectionSvg(sec); if (!f.length) return toast('No figures with data in this section yet', true); return f.length === 1 ? download(`${base}-${f[0][0]}`, f[0][1], 'image/svg+xml') : zipDownload(base + '-svg.zip', f); }
  if (kind === 'pdf') return REP.sectionPdf(sec);
}

// ------------------------------------------------------------ ZIP (store)
const CRC = (() => { const t = new Uint32Array(256); for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; t[n] = c >>> 0; } return t; })();
function crc32(u8) { let c = 0xffffffff; for (let i = 0; i < u8.length; i++) c = CRC[(c ^ u8[i]) & 255] ^ (c >>> 8); return (c ^ 0xffffffff) >>> 0; }
export function zip(files) {
  const enc = new TextEncoder(), parts = [], central = []; let off = 0;
  const d = new Date(), dt = ((d.getHours() << 11) | (d.getMinutes() << 5) | (d.getSeconds() >> 1)), dd = (((d.getFullYear() - 1980) << 9) | ((d.getMonth() + 1) << 5) | d.getDate());
  for (const [name, data] of files) {
    const nb = enc.encode(name), body = typeof data === 'string' ? enc.encode(data) : data, crc = crc32(body);
    const h = new DataView(new ArrayBuffer(30));
    h.setUint32(0, 0x04034b50, true); h.setUint16(4, 20, true); h.setUint16(6, 0x0800, true); h.setUint16(8, 0, true);
    h.setUint16(10, dt, true); h.setUint16(12, dd, true); h.setUint32(14, crc, true); h.setUint32(18, body.length, true); h.setUint32(22, body.length, true);
    h.setUint16(26, nb.length, true); h.setUint16(28, 0, true);
    parts.push(new Uint8Array(h.buffer), nb, body);
    const c = new DataView(new ArrayBuffer(46));
    c.setUint32(0, 0x02014b50, true); c.setUint16(4, 20, true); c.setUint16(6, 20, true); c.setUint16(8, 0x0800, true); c.setUint16(10, 0, true);
    c.setUint16(12, dt, true); c.setUint16(14, dd, true); c.setUint32(16, crc, true); c.setUint32(20, body.length, true); c.setUint32(24, body.length, true);
    c.setUint16(28, nb.length, true); c.setUint32(42, off, true);
    central.push(new Uint8Array(c.buffer), nb);
    off += 30 + nb.length + body.length;
  }
  const csize = central.reduce((s, p) => s + p.length, 0);
  const e = new DataView(new ArrayBuffer(22));
  e.setUint32(0, 0x06054b50, true); e.setUint16(8, files.length, true); e.setUint16(10, files.length, true); e.setUint32(12, csize, true); e.setUint32(16, off, true);
  return new Blob([...parts, ...central, new Uint8Array(e.buffer)], { type: 'application/zip' });
}
function zipDownload(name, files) {
  if (!files.length) return toast('Nothing to export yet', true);
  download(name, zip(files), 'application/zip');
  toast(`${files.length} files exported`, 'ok');
}
