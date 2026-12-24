// Comprehensive PDF report, typeset with Typst compiled to WebAssembly.
// Figures are exported as vector SVG with the print palette (3D views as
// high-resolution PNG), tables and text go through data.json so no user text
// ever needs Typst escaping, and formulas come from the same source as the UI.
import { $, S, eng, toast, esc, fmtMs } from './core.js';
import { figures, hooks, download, icon } from './fig.js';
import { printPalette } from './theme.js';
import { FORMULAS } from './math.js';
import { domTables, sectionFigures } from './exporter.js';
import { lockupSVG, markSVG } from './brand.js';
import { citationsFor } from './references.js';

const ORDER = ['data', 'pre', 'evoked', 'mri', 'coreg', 'source', 'conn', 'hmm', 'sleep', 'ana', 'fmri', 'mm', 'fm'];
const TITLES = { data: 'Recording and data quality', pre: 'Preprocessing', evoked: 'Epochs and evoked responses', mri: 'Anatomy, segmentation and atlases', coreg: 'MEG–MRI coregistration', source: 'Source imaging', conn: 'Functional connectivity', hmm: 'Brain-state dynamics (HMM)', sleep: 'Sleep architecture, spindles and slow waves', ana: 'Time-frequency, cluster statistics, decoding and group analysis', fmri: 'Functional MRI', mm: 'Multimodal MEG + fMRI', fm: 'Brain foundation models' };
const EQS = { data: ['welch'], pre: ['fir', 'ica'], evoked: ['evoked'], mri: ['meshnet'], coreg: ['icp'], source: ['mne', 'dspm', 'lcmv', 'dics', 'eegbem'], conn: ['wpli', 'coh', 'aec', 'graph'], hmm: ['hmm'], sleep: ['spindle'], ana: ['morlet', 'cluster', 'decoding'], fmri: ['glm', 'fclean'], mm: ['fmriprior', 'mantel'], fm: ['ridgegcv', 'fusion', 'borecon'] };

let worker = null, seq = 0, lastPdf = null;
const pending = new Map();
function compile(files) {
  if (!worker) {
    worker = new Worker(new URL('./report-worker.js', import.meta.url), { type: 'module' });
    worker.onmessage = (e) => { const p = pending.get(e.data.id); if (!p) return; pending.delete(e.data.id); e.data.error ? p.rej(new Error(e.data.error)) : p.res(e.data); };
    worker.onerror = (e) => { for (const p of pending.values()) p.rej(new Error(e.message || 'report worker failed to load')); pending.clear(); worker = null; };
  }
  return new Promise((res, rej) => { const id = ++seq; pending.set(id, { res, rej }); worker.postMessage({ id, files, today: new Date().toISOString().slice(0, 10) }); });
}

// ------------------------------------------------------- report selection
// Every figure has an "in report" toggle in its title bar (Figure.inReport), every
// table card one in its header, and every section one next to its title. The
// Report page lists them all; the PDF contains only what is switched on.
S.reportSel = S.reportSel || {};
const tabKey = (sec, title) => `tab:${sec}:${String(title).toLowerCase().replace(/[^a-z0-9]+/g, '-')}`;
const secOn = (sec) => S.reportSel['sec:' + sec] !== false;
const tabOn = (sec, title) => S.reportSel[tabKey(sec, title)] !== false;
function tableCards(sec) {
  const root = document.getElementById('view-' + sec); if (!root) return [];
  return [...root.querySelectorAll('.tablecard')].filter(c => !c.classList.contains('inputs-card') && !c.classList.contains('pdfcard') && !c.classList.contains('repcard')).map(c => ({ card: c, title: c.querySelector('h3')?.textContent.trim() || 'table', has: !!c.querySelector('tbody tr') }));
}
function syncToggles() {
  for (const sec of ORDER) {
    for (const t of tableCards(sec)) {
      const b = t.card.querySelector('.card-head .rep-tog'); if (!b) continue;
      const on = tabOn(sec, t.title); b.classList.toggle('on', on); t.card.classList.toggle('no-report', !on);
      b.title = on ? 'Included in the PDF report (click to leave it out)' : 'Left out of the PDF report (click to include it)';
    }
    const sb = document.querySelector(`.rep-sec[data-sec="${sec}"]`);
    if (sb) { sb.classList.toggle('on', secOn(sec)); sb.querySelector('span').textContent = secOn(sec) ? 'In report' : 'Not in report'; }
  }
  renderComposer();
}
function initToggles() {
  for (const sec of ORDER) {
    for (const t of tableCards(sec)) {
      const head = t.card.querySelector('.card-head'); if (!head || head.querySelector('.rep-tog')) continue;
      const b = document.createElement('button'); b.className = 'tool rep-tog on'; b.innerHTML = icon('report');
      b.onclick = (e) => { e.stopPropagation(); const k = tabKey(sec, t.title); S.reportSel[k] = !tabOn(sec, t.title); syncToggles(); };
      head.appendChild(b);
    }
    const sh = document.querySelector(`#view-${sec} .sec-head`);
    if (sh && !sh.querySelector('.rep-sec')) {
      const b = document.createElement('button'); b.className = 'rep-sec on'; b.dataset.sec = sec;
      b.innerHTML = `${icon('report')}<span>In report</span>`;
      b.dataset.tip = 'Include this whole section in the PDF report. Each figure and table also has its own report toggle in its title bar.';
      b.onclick = () => { S.reportSel['sec:' + sec] = !secOn(sec); syncToggles(); };
      sh.querySelector('.sec-tools')?.before(b);
    }
  }
  syncToggles();
}

/** The Report page's contents list: sections → figures and tables, each with a checkbox. */
export function renderComposer() {
  const el = $('rep-compose'); if (!el) return;
  let nf = 0, nt = 0;
  const html = ORDER.map(sec => {
    const figs = [...figures.values()].filter(f => f.section === sec && f.ready());
    const tabs = tableCards(sec).filter(t => t.has);
    if (!figs.length && !tabs.length) return '';
    const on = secOn(sec);
    if (on) { nf += figs.filter(f => f.inReport).length; nt += tabs.filter(t => tabOn(sec, t.title)).length; }
    return `<div class="rc-sec${on ? '' : ' off'}"><label class="rc-h"><input type="checkbox" data-sec="${sec}" ${on ? 'checked' : ''}> ${esc(TITLES[sec])}</label>
      <div class="rc-items">${figs.map(f => `<label class="rc-i" title="${esc(f.spec.title)}"><input type="checkbox" data-fig="${f.id}" ${f.inReport ? 'checked' : ''}><i class="k">fig</i>${esc(f.spec.title)}${f.spec.quad && f.scene?.quad ? ' <small>2×2</small>' : ''}${f.annos.length ? ` <small>${f.annos.length} note${f.annos.length > 1 ? 's' : ''}</small>` : ''}</label>`).join('')}
      ${tabs.map(t => `<label class="rc-i"><input type="checkbox" data-tab="${esc(t.title)}" data-tsec="${sec}" ${tabOn(sec, t.title) ? 'checked' : ''}><i class="k tab">table</i>${esc(t.title)}${t.card.querySelector('.swatch, .sw, input[type=color]') ? ' <small>ROI colors</small>' : ''}</label>`).join('')}</div></div>`;
  }).join('');
  el.innerHTML = html || '<p class="hint pad">Nothing to report yet: run some steps first. Every figure and table you produce appears here.</p>';
  $('rep-count') && ($('rep-count').textContent = `${nf} figures · ${nt} tables selected`);
  el.querySelectorAll('[data-sec]').forEach(i => i.onchange = () => { S.reportSel['sec:' + i.dataset.sec] = i.checked; syncToggles(); });
  el.querySelectorAll('[data-fig]').forEach(i => i.onchange = () => figures.get(i.dataset.fig)?.setInReport(i.checked));
  el.querySelectorAll('[data-tab]').forEach(i => i.onchange = () => { S.reportSel[tabKey(i.dataset.tsec, i.dataset.tab)] = i.checked; syncToggles(); });
}

export function init() {
  $('rep-build').onclick = () => build();
  $('rep-build2') && ($('rep-build2').onclick = () => build());
  $('rep-all').onclick = () => { S.reportSel = {}; figures.forEach(f => f.setInReport(true, true)); syncToggles(); };
  $('rep-none').onclick = () => { ORDER.forEach(s => { S.reportSel['sec:' + s] = true; tableCards(s).forEach(t => { S.reportSel[tabKey(s, t.title)] = false; }); }); figures.forEach(f => f.setInReport(false, true)); syncToggles(); };
  hooks.reportChanged = () => renderComposer();
  document.addEventListener('report-sel-restored', syncToggles);
  setTimeout(initToggles, 0);
  $('rep-download').onclick = () => lastPdf && download(lastPdf.name, new Blob([lastPdf.bytes], { type: 'application/pdf' }));
  hooks.pdf = (f) => figurePdf(f);
  hooks.pdfSized = (f, s) => figurePdfSized(f, s);
}

export function renderOptions() {
  initToggles();
  const box = $('rep-sections'); const prev = Object.fromEntries([...box.querySelectorAll('input')].map(i => [i.value, i.checked]));
  box.innerHTML = `<label><input type="checkbox" value="methods" ${prev.methods ?? true ? 'checked' : ''}> Methods and formulas</label><label><input type="checkbox" value="appendix" ${prev.appendix ?? true ? 'checked' : ''}> Processing log and parameters</label>
    <label><input type="checkbox" value="quad" ${prev.quad ?? true ? 'checked' : ''}> Brain views as 2×2</label><label><input type="checkbox" value="annos" ${prev.annos ?? true ? 'checked' : ''}> Pinned notes</label>`;
}
const chosen = () => {
  const m = Object.fromEntries([...$('rep-sections').querySelectorAll('input')].map(i => [i.value, i.checked && !i.disabled]));
  for (const s of ORDER) m[s] = secOn(s) && (sectionFigures(s).some(f => f.inReport) || domTables(s).some(t => tabOn(s, t.title)));
  return m;
};

// ---------------------------------------------------------------- content
const num = (v, d = 3) => v == null || !isFinite(v) ? '–' : (+v).toPrecision(d);
function stats() {
  const st = [];
  if (S.info) {
    st.push({ label: 'channels', value: String(S.info.n_channels ?? S.info.channels?.length) });
    st.push({ label: 'sampling rate', value: `${+(+S.info.sfreq).toFixed(2)} Hz` });
    st.push({ label: 'duration', value: `${(+S.info.duration).toFixed(1)} s` });
  }
  if (S.conds?.length) st.push({ label: 'trials kept', value: String(S.conds.reduce((s, c) => s + c.nave, 0)) });
  if (S.ica) st.push({ label: 'ICA removed', value: `${S.icaEx.size} / ${S.ica.n_comp}` });
  if (S.coreg?.median_mm != null) st.push({ label: 'coreg median', value: `${num(S.coreg.median_mm, 2)} mm` });
  if (S.stc) st.push({ label: 'sources', value: String(S.stc.n_src ?? S.stc.nsrc ?? '–') });
  if (S.conn) st.push({ label: 'network regions', value: String(S.conn.n) });
  return st.slice(0, 8);
}
function findings() {
  const f = [];
  if (S.info) f.push(`Recording ${S.fileName || ''}: ${S.info.n_channels ?? S.info.channels?.length} channels, ${+(+S.info.sfreq).toFixed(2)} Hz, ${(+S.info.duration).toFixed(1)} s${S.info.bads?.length ? `, ${S.info.bads.length} bad channels (${S.info.bads.slice(0, 6).join(', ')}${S.info.bads.length > 6 ? ', …' : ''})` : ''}.`);
  if (S.filterDesc) f.push(`Filtering: ${S.filterDesc}.`);
  if (S.ica) f.push(`ICA with ${S.ica.n_comp} components; ${S.icaEx.size} artifact components removed (${[...S.icaEx].map(c => 'IC' + c).join(', ') || 'none'}).`);
  if (S.conds?.length) f.push(`Conditions: ${S.conds.map(c => `${c.name} (n = ${c.nave}, ${c.rejected} rejected)`).join('; ')}.`);
  if (S.segModel) f.push(`Brain parcellation with brainchop model ${S.segModel}; atlases: ${(S.atlases || []).map(a => a.name).join(', ')}.`);
  if (S.coreg?.method) f.push(`Coregistration by ${S.coreg.method}${S.coreg.median_mm != null ? `, median head-shape distance ${num(S.coreg.median_mm, 2)} mm` : ''}${S.coreg.fiducial_error_mm != null ? `, fiducial error ${num(S.coreg.fiducial_error_mm, 2)} mm` : ''}.`);
  if (S.stc?.req) f.push(`Source estimate: ${S.stc.req.method}${S.stc.req.snr ? `, SNR ${S.stc.req.snr}` : ''}.` + (S.activeRois?.length ? ` Most active regions: ${S.activeRois.slice(0, 5).map(r => `${r.label}${r.latency != null ? ` (${(r.latency * 1000).toFixed(0)} ms)` : ''}`).join(', ')}.` : ''));
  if (S.conn?.graph) { const g = S.conn.graph, top = [...Array(S.conn.n).keys()].sort((a, b) => g.strength[b] - g.strength[a]).slice(0, 4); f.push(`Connectivity (${S.conn.req.method}, ${S.conn.req.fmin}–${S.conn.req.fmax} Hz): global efficiency ${num(g.global_efficiency)}, modularity Q ${num(g.modularity)}; hubs ${top.map(i => S.conn.labels[i]).join(', ')}.`); }
  return f;
}
function lead(sec) {
  const r = S.recipe;
  const p = (op) => r.find(x => x.op === op)?.params;
  switch (sec) {
    case 'data': return S.info ? `The recording was read in the browser by FixelMEG (${(S.info.format || 'FIF').toUpperCase()}). Power spectra use Welch's method; events come from ${S.events?.channel || 'the stimulus channel or events file'}.` : '';
    case 'pre': { const f = p('filter'), ica = p('ica_fit'); return [f ? `Zero-phase FIR filtering (${S.filterDesc || 'see parameters'}).` : '', ica ? `FastICA (${ica.n} components, seed ${ica.seed}) fitted on 1 Hz high-passed data; components flagged by ECG/EOG correlation or kurtosis were reviewed and removed.` : ''].join(' ').trim(); }
    case 'evoked': { const e = p('epochs'); return e ? `Epochs from ${e.tmin} to ${e.tmax} s with baseline correction ${e.baseline?.join(' to ')} s${e.reject_grad ? `, rejection at ${(e.reject_grad * 1e13).toFixed(0)} fT/cm (grad)` : ''}${e.reject_mag ? ` and ${(e.reject_mag * 1e15).toFixed(0)} fT (mag)` : ''}. The noise covariance was estimated from the pre-stimulus baseline.` : ''; }
    case 'mri': return (S.segModel ? `The T1 image was conformed to 256³ 1 mm and segmented with the brainchop MeshNet model ${S.segModel} (no FreeSurfer). Surfaces and the source space were built from the segmentation; ggseg-style maps show each atlas on flattened lateral and medial views.` : (S.anatInfo || S.mri ? 'T1 image loaded and conformed to 256³ 1 mm.' : '')) +
      (S.msl ? ` ${S.msl.slices.length} T1 slices were embedded with ${S.msl.model === 'medsiglip' ? 'Google MedSigLIP (google/medsiglip-448, Health AI Developer Foundations)' : 'Microsoft BiomedCLIP (PubMedBERT + ViT-B/16, MIT)'} (research use, not a diagnosis) and scored for left–right asymmetry (1 − cosine to the mirrored slice) and novelty relative to neighbouring slices (robust z ≥ ${S.msl.z} flagged: ${S.msl.unusual.length})${S.msl.text_encoder ? (S.msl.prob_kind === 'sigmoid' ? '; zero-shot prompt probabilities use the model\'s sigmoid calibration' : '; zero-shot probabilities are a softmax over the prompts') : ''}.` : '');
    case 'coreg': return S.coreg ? `MEG head coordinates were aligned with MRI coordinates by ${S.coreg.method || 'the chosen method'}.` : '';
    case 'source': { const q = S.stc?.req; return q ? `Single-layer BEM forward model and ${q.method} inverse solution${q.snr ? ` (SNR = ${q.snr}, λ² = ${(1 / (q.snr * q.snr)).toFixed(3)})` : ''}${q.loose != null ? `, loose orientation ${q.loose}` : ''}${q.depth != null ? `, depth weighting ${q.depth}` : ''}. Region values are summarized with the selected atlas.` : ''; }
    case 'conn': { const q = S.conn?.req; return q ? `Atlas-region time courses (${q.atlas != null ? (S.atlases?.[q.atlas]?.name || 'atlas ' + q.atlas) : ''}) were extracted from the source estimate and ${q.method} was computed in ${q.fmin}–${q.fmax} Hz. Graph measures use the thresholded weighted network.` : ''; }
    case 'fmri': { const F = S.fmri || {}; return F.info ? [`BOLD series ${F.info.name} (${F.info.dims.join(' × ')} voxels, ${F.info.nt} volumes, TR ${F.info.tr} s).`, F.glm ? `First-level GLM with the SPM canonical HRF, cosine drift (${F.glm.names.filter(n => n.startsWith('drift')).length} terms) and ${F.glm.noise_model.toUpperCase()} noise model; data were mean-scaled to percent signal change.` : '', F.rest ? `Region time series were detrended, band-pass filtered (Butterworth), cleaned of ${F.rest.confounds.length} confounds and correlated (${F.rest.kind}, Ledoit–Wolf).` : ''].join(' ').trim() : ''; }
    case 'mm': { const M = S.mm || {}; return [M.prior ? `An fMRI-weighted minimum-norm prior (Liu et al. 1998) was built from the fMRI map "${M.prior.map}": sources within ${M.prior.radius_mm} mm of voxels with ${M.prior.two_sided ? '|z|' : 'z'} ≥ ${M.prior.thr} kept unit source variance and all others were down-weighted to ${M.prior.off} (${M.prior.n_active} of ${M.prior.n_src} sources active).` : '',
      M.cmp ? `With the prior, the share of ${M.cmp.method} source power in fMRI-active sources at ${(M.cmp.peak_t * 1000).toFixed(0)} ms changed from ${(100 * M.cmp.fraction_in_active[0]).toFixed(1)}% to ${(100 * M.cmp.fraction_in_active[1]).toFixed(1)}%.` : '',
      M.net ? `MEG and fMRI connectivity were compared on ${M.net.n} shared ${M.net.atlas_name} regions: edge correlation r = ${M.net.pearson.toFixed(3)} (Spearman ρ = ${M.net.spearman.toFixed(3)}), Mantel permutation p = ${M.net.mantel_p.toPrecision(2)} (${M.net.n_perm} permutations).` : ''].join(' ').trim(); }
    case 'ana': { const A = S.analyses || {}; return [A.tf ? `Time-frequency power from complex Morlet wavelets (${A.tf.freqs[0].toFixed(1)}–${A.tf.freqs[A.tf.freqs.length - 1].toFixed(1)} Hz, ${A.tfReq.n_cycles > 0 ? A.tfReq.n_cycles + ' cycles' : 'f/2 cycles'}, ${A.tf.mode} baseline) averaged over ${A.tf.n_chan} channels, with inter-trial coherence.` : '',
      A.cl ? `Spatio-temporal cluster permutation test (${A.cl.test}, cluster-forming threshold ${A.cl.threshold.toFixed(2)}, ${A.cl.n_perm} permutations${A.cl.exact ? ', exact' : ''}).` : '',
      A.dc ? `Time-resolved decoding of ${A.dc.label} with standardized Ledoit–Wolf shrinkage LDA, ${A.dc.n_splits}-fold stratified cross-validation and ROC AUC (peak ${A.dc.peak.auc.toFixed(3)} at ${(A.dc.peak.t * 1000).toFixed(0)} ms).` : '',
      A.gr ? `Group analysis of ${A.gr.n_subjects} subjects: paired cluster permutation test of ${A.gr.cond_a}${A.gr.cond_b ? ' − ' + A.gr.cond_b : ' against zero'} across subjects.` : ''].join(' ').trim(); }
  }
  return '';
}
const isBusy = (t) => /^(running|computing|working)\b|…$/i.test(t);
function facts(sec) {
  const out = [];
  const ctl = document.querySelector(`.ctl[data-view="${sec}"]`);
  ctl?.querySelectorAll('.out').forEach(o => { const ks = [...o.querySelectorAll('.kv')], t = (ks.length ? ks.map(k => k.textContent.trim().replace(/\s+/g, ' ')).join(' · ') : o.textContent.trim()); if (t && !isBusy(t)) out.push(t); });
  document.getElementById('view-' + sec)?.querySelectorAll('.meta').forEach(o => { const t = [...o.querySelectorAll('.kv')].map(k => k.textContent.trim().replace(/\s+/g, ' ')).join(' · '); if (t) out.push(t); });
  return out.slice(0, 6);
}
function tableData(t0, max = 40) {
  // columns that only hold buttons or checkboxes on screen are empty here
  const keep = t0.head.map((h, i) => i).filter(i => String(t0.head[i]).trim() || t0.rows.some(r => String(r[i] ?? '').trim()));
  const t = keep.length === t0.head.length ? t0 : { ...t0, head: keep.map(i => t0.head[i]), rows: t0.rows.map(r => keep.map(i => r[i] ?? '')), swcol: t0.swcol == null ? t0.swcol : Math.max(0, keep.indexOf(t0.swcol)) };
  const n = t.head.length;
  const rows = t.rows.slice(0, max).map(r => { const a = r.slice(0, n).map(String); while (a.length < n) a.push(''); return a; });
  const numc = t.head.map((_, i) => i).filter(i => rows.length && rows.every(r => r[i] === '' || r[i] === '–' || /^[-+]?[\d.,]+(e[-+]?\d+)?\s*(%|ms|s|mm|Hz)?$/i.test(r[i])));
  const colors = t.colors ? t.colors.slice(0, max).map(c => c || '') : null;
  return { title: t.title, columns: t.head.map(String), rows, num: numc, more: Math.max(0, t.rows.length - max), colors: colors && colors.some(Boolean) ? colors : null, swcol: colors && colors.some(Boolean) ? (t.swcol ?? 0) : null };
}

// Figures are laid out at their printed size (A4 text width 174 mm = 658 px at 96 px/in), so the
// 11 px base font of every plot prints at 8 pt and lines keep their intended weight.
// on-screen instructions in a figure's subtitle do not belong in print
const HINT = /\b(click|drag|wheel|hover|cursor|zoom|decimated)\b/i;
const TEXT_W_PX = Math.round(174 / 25.4 * 96);
function figureFile(f, idx, files, o = {}) {
  let [w0, h0] = f.size();
  // brain views in the 2x2 layout print at a 4:3 aspect so each hemisphere view is large
  const quadOn = o.quad && f.spec.quad && f.scene && !f.scene.quad;
  if (quadOn) f.scene.setQuad(true);
  if (f.spec.quad && (quadOn || f.scene?.quad)) { w0 = 4; h0 = 3; }
  const keepAnnos = f.annos; if (o.annos === false) f.annos = [];
  const frac = h0 / w0 > 0.95 ? 0.72 : 1.0;
  const W = Math.round(TEXT_W_PX * frac), H = Math.round(Math.min(1.25, h0 / w0) * W);
  let path, svg = null;
  const pal = { ...printPalette(), fscale: 1, lwscale: 1, print: true };
  f._sizeOverride = [W, H];
  try { svg = f.toSVG(pal, [W, H]); } catch (e) { console.warn('svg export failed', f.id, e); } finally { f._sizeOverride = null; f.annos = keepAnnos; if (quadOn) f.scene.setQuad(false); }
  if (svg) { path = `fig/${String(idx).padStart(2, '0')}-${f.id}.svg`; files[path] = svg; }
  else return null;
  const sub = (f.host.querySelector('.fig-title small')?.textContent || f.spec.subtitle || '').split(' · ').filter(x => !HINT.test(x)).join(' · ').replace(/[^.]$/, '$&.');
  const cap = [sub, f.spec.quad && (quadOn || f.scene?.quad) ? 'Views: left and right hemisphere, lateral (top) and medial (bottom).' : '', o.annos !== false && f.annos.length ? `Pinned annotations: ${f.annos.map(a => `“${a.text.replace(/\n/g, ' · ')}”`).join(', ')}.` : ''].filter(Boolean).join(' ');
  return { path, title: f.spec.title, caption: cap, width: frac };
}

const TYP = String.raw`
#let D = json("data.json")
#let accent = rgb("#FA4616")
#let link-ink = rgb("#b92f08")
#let ink = rgb("#171717")
#let body-ink = rgb("#2b2b2e")
#let mute = rgb("#66666b")
#let rule = rgb("#dcdcdf")
#let hair = rgb("#ebebed")
#let panel = rgb("#f5f5f6")
#let dark = rgb("#141415")
#let display = "FixelLead Display"
#set document(title: D.title, author: if D.author != "" { D.author } else { () })
#set text(font: "IBM Plex Sans", size: 8.8pt, fill: body-ink, lang: "en")
#set par(justify: false, leading: 0.62em, spacing: 0.95em)
#set strong(delta: 200)
#set list(marker: box(width: 1mm, height: 1mm, fill: accent, baseline: -0.6mm), spacing: 0.75em, body-indent: 2.4mm)
#show math.equation: set text(font: "New Computer Modern Math", fill: ink)
#show raw: set text(font: "IBM Plex Mono", size: 7.4pt)
#show heading: set text(fill: ink, weight: 400)
#let sec = counter("section")
#show heading.where(level: 1): it => {
  sec.step()
  block(above: 0pt, below: 4mm, sticky: true)[
    #text(font: "IBM Plex Mono", size: 7.4pt, fill: mute)[#context sec.display("01")]
    #v(-1.6mm)
    #text(font: display, size: 19pt, it.body)
  ]
}
#show heading.where(level: 2): it => block(above: 7mm, below: 3mm, sticky: true, text(font: display, size: 13pt, it.body))
#show figure.caption: set text(size: 7.7pt, fill: mute)
#show figure.caption: it => align(left, it.body)
#set figure(gap: 2.4mm)
#show figure: set block(breakable: false, above: 5mm, below: 6mm)
#set page(paper: "a4", margin: (left: 18mm, right: 18mm, top: 22mm, bottom: 19mm),
  header: context { if here().page() > 1 {
    set text(size: 7.2pt, fill: mute)
    grid(columns: (auto, 1fr, auto), align: horizon, image("logo.svg", height: 6mm), align(center, D.title), D.dataset)
    v(-1.2mm); line(length: 100%, stroke: 0.5pt + hair)
  } },
  footer: context { if here().page() > 1 or not D.full {
    set text(size: 7.2pt, fill: mute)
    grid(columns: (1fr, auto), D.date, text(font: "IBM Plex Mono", counter(page).display("1 / 1", both: true)))
  } })

// Headline numbers: display numerals between vertical hairlines, no boxes.
#let stat-row(items) = grid(columns: (1fr,) * items.len(), ..items.enumerate().map(((i, s)) =>
  block(width: 100%, inset: (left: if i == 0 { 0mm } else { 4mm }, y: 0.6mm), stroke: if i > 0 { (left: 0.6pt + rule) })[
    #text(font: display, size: 15pt, fill: ink, s.value)
    #v(-2.2mm)
    #text(size: 7.4pt, fill: mute, s.label)
  ]))
#let dtable(t) = {
  let n = t.columns.len()
  set text(size: if n > 6 { 6.6pt } else { 7.6pt })
  // long narrow tables run in two columns
  let two = n <= 4 and t.rows.len() > 24 and t.colors != none
  let half = if two { calc.ceil(t.rows.len() / 2) } else { t.rows.len() }
  let part(from, to) = table(columns: n, inset: (x: 1.6mm, y: 1.25mm),
      stroke: (x, y) => if y == 0 { (bottom: 0.7pt + ink) } else { (bottom: 0.4pt + hair) },
      align: (x, y) => if t.num.contains(x) { right } else { left },
      table.header(..t.columns.map(c => text(fill: mute, c))),
      ..t.rows.enumerate().slice(from, to).map(((r, row)) => row.enumerate().map(((x, c)) =>
        if t.swcol != none and x == t.swcol and t.colors.at(r) != "" {
          [#box(circle(radius: 0.85mm, fill: rgb(t.colors.at(r))), baseline: 0.1mm) #h(1mm)#c]
        } else { c })).flatten())
  block(breakable: true, above: 5mm, below: 5mm)[
    #block(sticky: true, below: 2.4mm, text(size: 8.2pt, weight: 500, fill: ink, t.title))
    #if two { grid(columns: (auto, auto), column-gutter: 12mm, part(0, half), part(half, t.rows.len())) } else { part(0, half) }
    #if t.more > 0 { text(size: 7pt, fill: mute)[#t.more more rows are in the CSV export.] }
  ]
}
#let fig(f) = figure(image(f.path, width: f.width * 100%), caption: context [#text(fill: ink, weight: 500)[Figure #counter(figure).display(). #f.title.] #f.caption])
#let factbox(items) = if items.len() > 0 {
  block(width: 100%, inset: (y: 2.6mm), stroke: (top: 0.6pt + rule, bottom: 0.6pt + rule), above: 4mm, below: 5mm)[
    #set text(size: 7.8pt)
    #set par(spacing: 0.7em)
    #for x in items [#par(x)]
  ]
}
#let eqbox(label, body) = block(fill: panel, radius: 1.6mm, inset: (x: 4mm, y: 3mm), width: 100%, breakable: false, above: 2.4mm, below: 2.4mm)[
  #text(size: 7.4pt, fill: mute, label)
  #v(-0.6mm)
  #body
]
#let section(s) = {
  // the opening of a step stays with its first figure
  v(12mm, weak: true)
  block(breakable: false, sticky: true, width: 100%)[
    #heading(level: 1, s.title)
    #if s.lead != "" { par(s.lead) }
    #factbox(s.facts)
  ]
  for f in s.figures { fig(f) }
  if s.tables.len() > 0 {
    heading(level: 2, "Tables")
    for t in s.tables { dtable(t) }
  }
}
`;

/** The dark masthead: a huge faint mark, the lockup, the title and one row of facts. */
function cover(full) {
  const h = full ? 78 : 62;
  return String.raw`
#place(top + left, dx: -18mm, dy: -22mm, block(width: 210mm, height: ${h}mm, fill: dark, clip: true)[
  #place(top + right, dx: 14mm, dy: -14mm, image("mark-faint.svg", height: ${h + 32}mm))
  #place(top + left, dx: 18mm, dy: 12mm, image("logo-light.svg", height: 10mm))
  #place(top + right, dx: -18mm, dy: 14.5mm, text(font: "IBM Plex Mono", size: 8pt, fill: rgb("#a8a8ad"), D.stamp))
  #place(bottom + left, dx: 18mm, dy: -9mm, block(width: 174mm)[
    #set par(leading: 0.5em)
    #text(font: display, size: ${full ? 25 : 21}pt, fill: white, D.title)
    #v(${full ? 1 : 0}mm)
    #text(size: 9.6pt, fill: rgb("#c3c3c8"), D.subtitle)
  ])
])
#v(${h - 22 + 7}mm)
#grid(columns: (auto,) * D.facts.len(), column-gutter: 11mm, ..D.facts.map(f => [
  #stack(spacing: 1.6mm, text(size: 7.2pt, fill: mute, f.label), text(weight: 500, fill: ink, f.value))
]))
#v(1mm)
#line(length: 100%, stroke: 0.6pt + rule)
#v(3mm)
`;
}

/** Only the formulas of the methods that were actually run. */
function eqUsed(sec, k) {
  if (sec === 'source') {
    const m = String(S.stc?.req?.method || '').toLowerCase();
    return k === 'lcmv' || k === 'dics' ? m === k : k === 'eegbem' ? /eeg/i.test($('eeg-status')?.textContent.split('source imaging')[1] || '') : k === 'dspm' ? m === 'dspm' : m !== 'lcmv' && m !== 'dics';
  }
  if (sec === 'conn') {
    const m = String(S.conn?.req?.method || '').toLowerCase();
    return k === 'graph' || (k === 'wpli' ? /pli/.test(m) : k === 'aec' ? /aec|env/.test(m) : /coh|plv/.test(m));
  }
  return true;
}

function typFor(opts) {
  const { sections, methods, appendix, full } = opts;
  let t = TYP + cover(full);
  if (full) {
    t += String.raw`
#for row in D.stats.chunks(4) { stat-row(row); v(4mm) }
#if D.notes != "" [
  #block(above: 5mm, below: 3mm, text(font: display, size: 13pt, fill: ink)[Notes])
  #D.notes
]
#block(above: 6mm, below: 3mm, text(font: display, size: 13pt, fill: ink)[Findings])
#for f in D.findings [- #f]
#block(above: 7mm, below: 3mm, text(font: display, size: 13pt, fill: ink)[Contents])
#show outline.entry: it => link(it.element.location(), block(above: 0pt, below: 0pt, width: 100%, inset: (y: 1.5mm), stroke: (bottom: 0.4pt + hair))[#it.element.body #h(1fr) #text(font: "IBM Plex Mono", size: 7.6pt, fill: mute, it.page())])
#outline(title: none, depth: 1)
`;
  }
  if (full) t += '\n#pagebreak(weak: true)\n';
  sections.forEach((s, i) => {
    t += `\n#section(D.sections.at(${i}))\n`;
    const eqs = (EQS[s] || []).filter(k => eqUsed(s, k));
    if (methods && eqs.length) {
      t += `\n== Methods\n`;
      for (const k of eqs) { const F = FORMULAS[k]; if (!F) continue; t += `#eqbox(${JSON.stringify(F.label || k)})[$ ${F.typ} $]\n`; }
    }
  });
  if (appendix) {
    t += String.raw`
#pagebreak(weak: true)
= Processing log and parameters
#text(fill: mute)[Every step ran on this computer, in the browser. These are the parameters stored in the session file, so opening it in FixelMEG repeats the analysis.]
#dtable(D.log)
#dtable(D.recipe)
== References
#set text(size: 7.8pt)
#for r in D.refs [- #r]
`;
  }
  return t;
}

/** The lockup for light pages and for the dark masthead, and the faint mark behind the title. */
const brandFiles = () => ({
  'logo.svg': lockupSVG(40, { ink: '#171717', label: false }), 'logo-light.svg': lockupSVG(40, { ink: '#ffffff', label: false }),
  'mark-faint.svg': markSVG(400, { ink: '#212124', accent: '#212124' }),
});
function coverFacts() {
  const f = [{ label: 'Date', value: new Date().toLocaleDateString('en-GB', { day: 'numeric', month: 'long', year: 'numeric' }) }];
  if ($('rep-author').value) f.unshift({ label: 'Author', value: $('rep-author').value });
  if (S.info) f.push({ label: 'Recording', value: `${S.info.n_channels ?? S.info.channels?.length} channels, ${(+S.info.duration).toFixed(0)} s` });
  if (S.hasMri) f.push({ label: 'Anatomy', value: 'T1 MRI' });
  if (S.fmri?.info) f.push({ label: 'fMRI', value: `${S.fmri.info.nt} volumes` });
  return f;
}

/** Some figures fetch their data when first drawn. Draw them once and let the engine finish, so steps that were never opened still print. */
async function prefetch(figs) {
  for (const f of figs) if (!f.scene && !f.spec.toSVG) try { f.toSVG(printPalette(), [TEXT_W_PX, 300]); } catch { /* reported when it is drawn for the page */ }
  for (let quiet = 0, k = 0; quiet < 2 && k < 100; k++) { await new Promise(r => setTimeout(r, 50)); quiet = eng.pending.size ? 0 : quiet + 1; }
}

async function assemble(secs, opts) {
  const files = {};
  let k = 0;
  const pick = opts.full !== false || opts.selectedOnly;
  await prefetch(secs.flatMap(sectionFigures).filter(f => !pick || f.inReport));
  const sections = secs.map(s => ({
    id: s, title: TITLES[s], lead: lead(s), facts: facts(s),
    figures: sectionFigures(s).filter(f => !pick || f.inReport).map(f => figureFile(f, ++k, files, { quad: opts.quad ?? true, annos: opts.annos ?? true })).filter(Boolean),
    tables: domTables(s).filter(t => !(s === 'data' && /log/i.test(t.title))).filter(t => !pick || tabOn(s, t.title)).map(t => tableData(t, t.colors ? 240 : 40)),
  }));
  const D = {
    title: opts.full ? $('rep-title').value || 'MEG and EEG analysis' : TITLES[secs[0]], author: $('rep-author').value || '', notes: $('rep-notes').value || '',
    dataset: S.dataset || S.fileName || 'FixelMEG session', date: new Date().toLocaleDateString('en-GB', { day: 'numeric', month: 'long', year: 'numeric' }), 
    stats: stats(), findings: findings().length ? findings() : ['No analysis results yet.'], sections,
    log: tableData({ title: 'Processing log', head: ['step', 'duration', 'time (UTC)'], rows: S.log.map(j => [j.name, fmtMs(j.ms), j.at.slice(11, 19)]) }, 200),
    recipe: tableData({ title: 'Pipeline parameters (session recipe)', head: ['#', 'step', 'parameters'], rows: S.recipe.map((r, i) => [String(i + 1), r.op, JSON.stringify(r.params).replace(/"/g, '').replace(/-?\d+\.\d{5,}/g, x => String(+(+x).toPrecision(5))).replace(/,/g, ', ').replace(/:/g, ': ').slice(0, 260)]) }, 200),
    refs: citationsFor(secs), full: !!opts.full,
    stamp: opts.full ? 'Report' : 'Step report',
    subtitle: S.dataset || S.fileName || 'No recording loaded', facts: coverFacts(),
  };
  files['data.json'] = JSON.stringify(D);
  Object.assign(files, brandFiles());
  files['main.typ'] = typFor({ sections: secs, ...opts });
  return files;
}

async function run(files, name, status) {
  const t0 = performance.now();
  status(`typesetting ${Object.keys(files).length - 2} figures with Typst…`);
  const r = await compile(files);
  const ms = performance.now() - t0;
  status(`${name} · ${(r.pdf.length / 1e6).toFixed(2)} MB · ${fmtMs(ms)}`);
  return r.pdf;
}

export async function build() {
  if (!$('rep-sections').children.length) renderOptions();
  const c = chosen();
  const secs = ORDER.filter(s => c[s]);
  if (!secs.length) return toast('Nothing selected for the report: switch on figures or tables (report toggle in their title bars)', true);
  const st = (m) => { $('rep-status').textContent = m; $('rep-out').textContent = m; };
  const btn = $('rep-build'); btn.disabled = true;
  try {
    const files = await assemble(secs, { methods: c.methods, appendix: c.appendix, full: true, quad: c.quad, annos: c.annos });
    const pdf = await run(files, 'report ready', st);
    const name = `fixelmeg-report-${new Date().toISOString().slice(0, 10)}.pdf`;
    lastPdf = { name, bytes: pdf };
    const url = URL.createObjectURL(new Blob([pdf], { type: 'application/pdf' }));
    const fr = $('rep-frame'); if (fr.dataset.url) URL.revokeObjectURL(fr.dataset.url); fr.dataset.url = url; fr.src = url + '#navpanes=0&view=FitH';
    $('rep-download').disabled = false;
    toast('PDF report ready', 'ok');
  } catch (e) { console.error(e); st('report failed: ' + (e.message || e)); toast('Report failed: ' + (e.message || e), true); }
  finally { btn.disabled = false; }
}

export async function sectionPdf(sec) {
  if (!ORDER.includes(sec)) return build();
  const tid = 'Building PDF…'; toast(tid);
  try {
    const files = await assemble([sec], { methods: true, appendix: false, full: false });
    const pdf = await run(files, 'section PDF', () => { });
    download(`fixelmeg-${sec}.pdf`, new Blob([pdf], { type: 'application/pdf' }));
  } catch (e) { console.error(e); toast('PDF failed: ' + (e.message || e), true); }
}

/** Vector PDF of one figure at an exact physical size (publication export). */
async function figurePdfSized(f, s) {
  const files = {};
  files['fig.svg'] = f.toSVG(s.pal, [s.w, s.h]);
  files['data.json'] = JSON.stringify({ w: s.wmm, h: s.hmm });
  files['main.typ'] = String.raw`#let D = json("data.json")
#set page(width: D.w * 1mm, height: D.h * 1mm, margin: 0mm)
#image("fig.svg", width: 100%, height: 100%)
`;
  const r = await compile(files);
  download(`fixelmeg-${f.id}-${Math.round(s.wmm)}mm.pdf`, new Blob([r.pdf], { type: 'application/pdf' }));
}
async function figurePdf(f) {
  try {
    const files = {};
    const fd = figureFile(f, 1, files); if (!fd) return;
    files['data.json'] = JSON.stringify({ f: fd });
    files['main.typ'] = String.raw`#let D = json("data.json")
#set page(width: 190mm, height: auto, margin: 8mm)
#set text(font: "IBM Plex Sans", size: 8pt)
#image(D.f.path, width: 100%)
#v(-0.3em)
#text(weight: 500, fill: rgb("#171717"))[#D.f.title.] #text(fill: rgb("#66666b"), D.f.caption)
`;
    const r = await compile(files);
    download(`fixelmeg-${f.id}.pdf`, new Blob([r.pdf], { type: 'application/pdf' }));
  } catch (e) { console.error(e); toast('PDF failed: ' + (e.message || e), true); }
}
