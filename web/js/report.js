// Comprehensive PDF report, typeset with Typst compiled to WebAssembly.
// Figures are exported as vector SVG with the print palette (3D views as
// high-resolution PNG), tables and text go through data.json so no user text
// ever needs Typst escaping, and formulas come from the same source as the UI.
import { $, S, toast, esc, fmtMs } from './core.js';
import { figures, hooks, download, icon } from './fig.js';
import { printPalette } from './theme.js';
import { FORMULAS } from './math.js';
import { domTables, sectionFigures } from './exporter.js';

const ORDER = ['data', 'pre', 'evoked', 'mri', 'coreg', 'source', 'conn', 'hmm', 'sleep', 'ana', 'fmri', 'mm', 'dbs', 'fm'];
const TITLES = { data: 'Recording and data quality', pre: 'Preprocessing', evoked: 'Epochs and evoked responses', mri: 'Anatomy, segmentation and atlases', coreg: 'MEG–MRI coregistration', source: 'Source imaging', conn: 'Functional connectivity', hmm: 'Brain-state dynamics (HMM)', sleep: 'Sleep architecture, spindles and slow waves', ana: 'Time-frequency, cluster statistics, decoding and group analysis', fmri: 'Functional MRI', mm: 'Multimodal MEG + fMRI', dbs: 'DBS electrode localisation', fm: 'Brain foundation models' };
const EQS = { data: ['welch'], pre: ['fir', 'ica'], evoked: ['evoked'], mri: ['meshnet'], coreg: ['icp'], source: ['mne', 'dspm', 'lcmv', 'dics', 'eegbem'], conn: ['wpli', 'coh', 'aec', 'graph'], hmm: ['hmm'], sleep: ['spindle'], ana: ['morlet', 'cluster', 'decoding'], fmri: ['glm', 'fclean'], mm: ['fmriprior', 'mantel'], dbs: [], fm: ['ridgegcv', 'fusion', 'borecon'] };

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
    if (sb) { sb.classList.toggle('on', secOn(sec)); sb.querySelector('span').textContent = secOn(sec) ? 'in report' : 'not in report'; }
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
      b.innerHTML = `${icon('report')}<span>in report</span>`;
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
      ${tabs.map(t => `<label class="rc-i"><input type="checkbox" data-tab="${esc(t.title)}" data-tsec="${sec}" ${tabOn(sec, t.title) ? 'checked' : ''}><i class="k tab">table</i>${esc(t.title)}${t.card.querySelector('.swatch, .sw, input[type=color]') ? ' <small>ROI colours</small>' : ''}</label>`).join('')}</div></div>`;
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
  box.innerHTML = `<label><input type="checkbox" value="methods" ${prev.methods ?? true ? 'checked' : ''}> methods &amp; formulas</label><label><input type="checkbox" value="appendix" ${prev.appendix ?? true ? 'checked' : ''}> processing log &amp; parameters</label>
    <label><input type="checkbox" value="quad" ${prev.quad ?? true ? 'checked' : ''}> brain views as 2×2 (left/right · lateral/medial)</label><label><input type="checkbox" value="annos" ${prev.annos ?? true ? 'checked' : ''}> pinned annotations</label>`;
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
  if (S.ica) f.push(`ICA with ${S.ica.n_comp} components; ${S.icaEx.size} artefact components removed (${[...S.icaEx].map(c => 'IC' + c).join(', ') || 'none'}).`);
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
    case 'data': return S.info ? `The recording was read in the browser by the fixelMEG Rust engine (${(S.info.format || 'FIF').toUpperCase()}). Power spectra use Welch's method; events come from ${S.events?.channel || 'the stimulus channel or events file'}.` : '';
    case 'pre': { const f = p('filter'), ica = p('ica_fit'); return [f ? `Zero-phase FIR filtering (${S.filterDesc || 'see parameters'}).` : '', ica ? `FastICA (${ica.n} components, seed ${ica.seed}) fitted on 1 Hz high-passed data; components flagged by ECG/EOG correlation or kurtosis were reviewed and removed.` : ''].join(' ').trim(); }
    case 'evoked': { const e = p('epochs'); return e ? `Epochs from ${e.tmin} to ${e.tmax} s with baseline correction ${e.baseline?.join(' to ')} s${e.reject_grad ? `, rejection at ${(e.reject_grad * 1e13).toFixed(0)} fT/cm (grad)` : ''}${e.reject_mag ? ` and ${(e.reject_mag * 1e15).toFixed(0)} fT (mag)` : ''}. The noise covariance was estimated from the pre-stimulus baseline.` : ''; }
    case 'mri': return (S.segModel ? `The T1 image was conformed to 256³ 1 mm and segmented with the brainchop MeshNet model ${S.segModel} (no FreeSurfer). Surfaces and the source space were built from the segmentation; ggseg-style maps show each atlas on flattened lateral and medial views.` : (S.anatInfo || S.mri ? 'T1 image loaded and conformed to 256³ 1 mm.' : '')) +
      (S.msl ? ` ${S.msl.slices.length} T1 slices were embedded with ${S.msl.model === 'medsiglip' ? 'Google MedSigLIP (google/medsiglip-448, Health AI Developer Foundations)' : 'Microsoft BiomedCLIP (PubMedBERT + ViT-B/16, MIT)'} (research use, not a diagnosis) and scored for left–right asymmetry (1 − cosine to the mirrored slice) and novelty relative to neighbouring slices (robust z ≥ ${S.msl.z} flagged: ${S.msl.unusual.length})${S.msl.text_encoder ? (S.msl.prob_kind === 'sigmoid' ? '; zero-shot prompt probabilities use the model\'s sigmoid calibration' : '; zero-shot probabilities are a softmax over the prompts') : ''}.` : '');
    case 'coreg': return S.coreg ? `MEG head coordinates were aligned with MRI coordinates by ${S.coreg.method || 'the chosen method'}.` : '';
    case 'source': { const q = S.stc?.req; return q ? `Single-layer BEM forward model and ${q.method} inverse solution${q.snr ? ` (SNR = ${q.snr}, λ² = ${(1 / (q.snr * q.snr)).toFixed(3)})` : ''}${q.loose != null ? `, loose orientation ${q.loose}` : ''}${q.depth != null ? `, depth weighting ${q.depth}` : ''}. Region values are summarised with the selected atlas.` : ''; }
    case 'conn': { const q = S.conn?.req; return q ? `Atlas-region time courses (${q.atlas != null ? (S.atlases?.[q.atlas]?.name || 'atlas ' + q.atlas) : ''}) were extracted from the source estimate and ${q.method} was computed in ${q.fmin}–${q.fmax} Hz. Graph measures use the thresholded weighted network.` : ''; }
    case 'fmri': { const F = S.fmri || {}; return F.info ? [`BOLD series ${F.info.name} (${F.info.dims.join(' × ')} voxels, ${F.info.nt} volumes, TR ${F.info.tr} s).`, F.glm ? `First-level GLM with the SPM canonical HRF, cosine drift (${F.glm.names.filter(n => n.startsWith('drift')).length} terms) and ${F.glm.noise_model.toUpperCase()} noise model; data were mean-scaled to percent signal change.` : '', F.rest ? `Region time series were detrended, band-pass filtered (Butterworth), cleaned of ${F.rest.confounds.length} confounds and correlated (${F.rest.kind}, Ledoit–Wolf).` : ''].join(' ').trim() : ''; }
    case 'mm': { const M = S.mm || {}; return [M.prior ? `An fMRI-weighted minimum-norm prior (Liu et al. 1998) was built from the fMRI map "${M.prior.map}": sources within ${M.prior.radius_mm} mm of voxels with ${M.prior.two_sided ? '|z|' : 'z'} ≥ ${M.prior.thr} kept unit source variance and all others were down-weighted to ${M.prior.off} (${M.prior.n_active} of ${M.prior.n_src} sources active).` : '',
      M.cmp ? `With the prior, the share of ${M.cmp.method} source power in fMRI-active sources at ${(M.cmp.peak_t * 1000).toFixed(0)} ms changed from ${(100 * M.cmp.fraction_in_active[0]).toFixed(1)}% to ${(100 * M.cmp.fraction_in_active[1]).toFixed(1)}%.` : '',
      M.net ? `MEG and fMRI connectivity were compared on ${M.net.n} shared ${M.net.atlas_name} regions: edge correlation r = ${M.net.pearson.toFixed(3)} (Spearman ρ = ${M.net.spearman.toFixed(3)}), Mantel permutation p = ${M.net.mantel_p.toPrecision(2)} (${M.net.n_perm} permutations).` : ''].join(' ').trim(); }
    case 'dbs': { const D = S.dbs || {}; if (!D.norm && !D.leads?.length) return '';
      const nm = D.norm?.method, q = D.qc || {}, cq = q.coreg, nq = q.norm;
      const VTA = { efield: `a point-source electric-field model (homogeneous tissue, σ = 0.2 S/m, threshold ${D.eThr ?? 0.2} V/mm)`, kuncel: 'the Kuncel et al. (2008) voltage model', maedler: 'the Mädler and Coenen (2012) model', fixed: 'fixed-radius spheres' }[D.vtaModel] || 'spheres';
      return [D.norm ? `The pre-op T1${D.normStripped ? ' (skull-stripped)' : ''} was normalised to MNI152NLin2009cAsym with ${nm === 'linear' ? 'a 12-parameter affine' : nm === 'synthmorph' ? 'a 12-parameter affine and SynthMorph (Hoffmann et al. 2022) on a 2 mm grid over the basal ganglia' : 'a 12-parameter affine and a local ' + nm + ' refinement'} (ported from FixeLead)${D.refine?.d?.some(Math.abs) ? `, with a local Gaussian correction (σ ${D.refine.sigma} mm, shift ${D.refine.d.map(v => v.toFixed(1)).join(', ')} mm at MNI ${D.refine.c.map(v => v.toFixed(0)).join(', ')})` : ''}.` : '',
        D.coreg ? `The post-op ${D.isCt ? 'CT' : 'MRI'} was co-registered to the pre-op T1 (${D.coreg.method}, normalised mutual information).` : '',
        cq || nq ? `Registration quality was measured on a common grid: ${cq ? `co-registration NMI ${cq.nmi_header.toFixed(3)} → ${cq.nmi.toFixed(3)}, residual NMI shift ${cq.residual.magnitude_mm.toFixed(2)} mm (${cq.status})` : ''}${cq && nq ? '; ' : ''}${nq ? `normalisation subcortical NCC ${nq.ncc_subcortex.toFixed(3)}, residual shift ${nq.residual_subcortex.magnitude_mm.toFixed(2)} mm, ${nq.jacobian.folding_pct.toFixed(3)}% folding${nq.dice_mean != null ? `, mean deep-structure Dice with the template aseg ${nq.dice_mean.toFixed(3)}` : ''} (${nq.status})` : ''}.` : '',
        D.leads?.length ? `Electrodes (${[...new Set(D.leads.map(l => l.model))].join(', ')}) were ${D.leads.some(l => l.n_points) ? `reconstructed from the ${D.isCt ? 'metal artefact' : 'susceptibility void'} by RANSAC line search and PCA, with the tip at the half maximum of the axial intensity profile` : 'placed manually in MNI space'}${D.leads.some(l => l.rotation_deg != null) ? `; directional lead rotation (segment A: ${D.leads.filter(l => l.rotation_deg != null).map(l => `${l.side} ${l.rotation_deg.toFixed(0)}°`).join(', ')}) was ${Object.keys(D.orient || {}).length ? 'estimated from the marker artefact (' + Object.values(D.orient).map(o => o.method).filter((v, i, a) => a.indexOf(v) === i).join(', ') + ')' : 'set manually'}` : ''}. Contacts were labelled with ${D.atlasName || 'the atlas'}.` : '',
        D.vta?.sides?.length ? `Volumes of tissue activated were modelled with ${VTA} around the active contacts (${D.vta.sides.map(v => `${v.side} ${v.volume_mm3.toFixed(0)} mm³${v.hits?.[0] ? `, mostly ${v.hits[0].id}` : ''}`).join('; ')}).` : ''].join(' ').replace(/\s+/g, ' ').trim(); }
    case 'ana': { const A = S.analyses || {}; return [A.tf ? `Time-frequency power from complex Morlet wavelets (${A.tf.freqs[0].toFixed(1)}–${A.tf.freqs[A.tf.freqs.length - 1].toFixed(1)} Hz, ${A.tfReq.n_cycles > 0 ? A.tfReq.n_cycles + ' cycles' : 'f/2 cycles'}, ${A.tf.mode} baseline) averaged over ${A.tf.n_chan} channels, with inter-trial coherence.` : '',
      A.cl ? `Spatio-temporal cluster permutation test (${A.cl.test}, cluster-forming threshold ${A.cl.threshold.toFixed(2)}, ${A.cl.n_perm} permutations${A.cl.exact ? ', exact' : ''}).` : '',
      A.dc ? `Time-resolved decoding of ${A.dc.label} with standardised Ledoit–Wolf shrinkage LDA, ${A.dc.n_splits}-fold stratified cross-validation and ROC AUC (peak ${A.dc.peak.auc.toFixed(3)} at ${(A.dc.peak.t * 1000).toFixed(0)} ms).` : '',
      A.gr ? `Group analysis of ${A.gr.n_subjects} subjects: paired cluster permutation test of ${A.gr.cond_a}${A.gr.cond_b ? ' − ' + A.gr.cond_b : ' against zero'} across subjects.` : ''].join(' ').trim(); }
  }
  return '';
}
function facts(sec) {
  const out = [];
  const ctl = document.querySelector(`.ctl[data-view="${sec}"]`);
  ctl?.querySelectorAll('.out').forEach(o => { const t = o.textContent.trim(); if (t) out.push(t); });
  document.getElementById('view-' + sec)?.querySelectorAll('.meta').forEach(o => { const t = [...o.querySelectorAll('.kv')].map(k => k.textContent.trim().replace(/\s+/g, ' ')).join(' · '); if (t) out.push(t); });
  return out.slice(0, 6);
}
function tableData(t, max = 40) {
  const n = t.head.length;
  const rows = t.rows.slice(0, max).map(r => { const a = r.slice(0, n).map(String); while (a.length < n) a.push(''); return a; });
  const numc = t.head.map((_, i) => i).filter(i => rows.length && rows.every(r => r[i] === '' || r[i] === '–' || /^[-+]?[\d.,]+(e[-+]?\d+)?\s*(%|ms|s|mm|Hz)?$/i.test(r[i])));
  const colors = t.colors ? t.colors.slice(0, max).map(c => c || '') : null;
  return { title: t.title, columns: t.head.map(String), rows, num: numc, more: Math.max(0, t.rows.length - max), colors: colors && colors.some(Boolean) ? colors : null, swcol: colors && colors.some(Boolean) ? (t.swcol ?? 0) : null };
}

// Figures are laid out at their printed size (A4 text width 174 mm = 658 px at 96 px/in), so the
// 11 px base font of every plot prints at 8 pt and lines keep their intended weight.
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
  const cap = [f.host.querySelector('.fig-title small')?.textContent || f.spec.subtitle || '', f.spec.quad && (quadOn || f.scene?.quad) ? 'Views: left and right hemisphere, lateral (top) and medial (bottom).' : '', o.annos !== false && f.annos.length ? `Pinned annotations: ${f.annos.map(a => `“${a.text.replace(/\n/g, ' · ')}”`).join(', ')}.` : ''].filter(Boolean).join(' ');
  return { path, title: f.spec.title, caption: cap, width: frac };
}

const TYP = String.raw`
#let D = json("data.json")
#let ufo = rgb("#FA4616")
#let ufb = rgb("#0021A5")
#let ink = rgb("#14182b")
#let mute = rgb("#5a6380")
#let pale = rgb("#f1f4fb")
#let sans = "Arimo"
#set document(title: D.title, author: if D.author != "" { D.author } else { () })
#set text(font: "Libertinus Serif", size: 10pt, fill: ink, lang: "en")
#set par(justify: true, leading: 0.6em, spacing: 0.95em)
#show math.equation: set text(font: "New Computer Modern Math")
#show raw: set text(font: "DejaVu Sans Mono", size: 7.5pt)
#set heading(numbering: "1.1")
#show heading: set text(font: sans, fill: ufb)
#show heading.where(level: 1): it => {
  pagebreak(weak: true)
  block(width: 100%, below: 1.1em)[
    #text(size: 7.5pt, fill: ufo, weight: "bold", tracking: 0.14em)[SECTION #context counter(heading).display()]
    #v(-0.35em)
    #text(size: 19pt, weight: "bold", it.body)
    #v(-0.55em)
    #line(length: 100%, stroke: 1.4pt + ufo)
  ]
}
#show heading.where(level: 2): it => block(above: 1.2em, below: 0.6em, text(size: 11pt, weight: "bold", fill: ufb, it.body))
#show figure.caption: set text(font: sans, size: 7.6pt, fill: mute)
#show figure.caption: set par(justify: true)
#set figure(gap: 0.7em)
#show figure: set block(breakable: false, above: 1.2em, below: 1.4em)
#set page(paper: "a4", margin: (left: 18mm, right: 18mm, top: 21mm, bottom: 18mm),
  header: context { if here().page() > 1 {
    set text(font: sans, size: 7pt, fill: mute)
    grid(columns: (1fr, auto), D.title, [#text(fill: ufo, weight: "bold")[fixel]#text(fill: ufb, weight: "bold")[MEG]])
    v(-0.45em); line(length: 100%, stroke: 0.4pt + luma(205))
  } },
  footer: context { if here().page() > 1 {
    set text(font: sans, size: 7pt, fill: mute)
    grid(columns: (1fr, auto), D.dataset, counter(page).display("1 / 1", both: true))
  } })

#let tile(s) = block(fill: pale, radius: 4pt, inset: (x: 9pt, y: 8pt), width: 100%, stroke: (left: 2.5pt + ufo))[
  #set par(justify: false)
  #text(font: sans, size: 14pt, weight: "bold", fill: ufb, s.value) \
  #text(font: sans, size: 6.5pt, fill: mute, tracking: 0.06em, upper(s.label))
]
#let dtable(t) = {
  let n = t.columns.len()
  set text(font: sans, size: if n > 6 { 6.4pt } else { 7.4pt })
  set par(justify: false)
  block(breakable: true, above: 1em, below: 1.2em)[
    #text(size: 7.8pt, weight: "bold", fill: ufb, t.title)
    #v(-0.3em)
    #table(columns: n, stroke: (x, y) => if y == 0 { none } else { (bottom: 0.3pt + luma(220)) }, inset: (x: 4pt, y: 3.2pt),
      fill: (x, y) => if y == 0 { ufb } else if calc.even(y) { pale },
      align: (x, y) => if t.num.contains(x) { right } else { left },
      table.header(..t.columns.map(c => text(fill: white, weight: "bold", c))),
      ..t.rows.enumerate().map(((r, row)) => row.enumerate().map(((x, c)) =>
        if t.swcol != none and x == t.swcol and t.colors.at(r) != "" {
          [#box(width: 6.4pt, height: 6.4pt, radius: 1.6pt, fill: rgb(t.colors.at(r)), stroke: 0.35pt + luma(120), baseline: 0.8pt) #h(3pt)#c]
        } else { c })).flatten())
    #if t.more > 0 { text(size: 6.4pt, fill: mute)[… #t.more more rows in the CSV export.] }
  ]
}
#let fig(f) = figure(image(f.path, width: f.width * 100%), caption: [#text(fill: ufb, weight: "bold", f.title). #f.caption])
#let factbox(items) = if items.len() > 0 {
  block(fill: pale, radius: 4pt, inset: 9pt, width: 100%, below: 1.2em)[
    #set text(font: sans, size: 7.4pt, fill: ink)
    #set par(justify: false, spacing: 0.5em)
    #for x in items [#text(fill: ufo)[▪] #x \ ]
  ]
}
#let eqbox(label, body) = block(fill: pale, radius: 4pt, inset: (x: 10pt, y: 8pt), width: 100%, breakable: false)[
  #text(font: sans, size: 6.6pt, fill: mute, tracking: 0.08em, upper(label))
  #v(-0.2em)
  #body
]
#let section(s) = {
  heading(level: 1, s.title)
  if s.lead != "" { par(s.lead) }
  factbox(s.facts)
  for f in s.figures { fig(f) }
  if s.tables.len() > 0 {
    heading(level: 2, "Tables")
    for t in s.tables { dtable(t) }
  }
}
`;

function cover(D, full) {
  return String.raw`
#place(top + left, dx: -18mm, dy: -21mm, block(width: 210mm, height: ${full ? 88 : 58}mm, fill: gradient.linear(rgb("#00175f"), ufb, angle: 20deg), inset: (x: 18mm, top: 16mm))[
  #set text(font: sans, fill: white)
  #set par(justify: false)
  #text(size: 8pt, tracking: 0.22em, weight: "bold", fill: rgb("#FF8A5C"))[FIXELMEG · ${full ? 'ANALYSIS REPORT' : 'SECTION REPORT'}]
  #v(${full ? 8 : 4}mm)
  #text(size: ${full ? 25 : 20}pt, weight: "bold", D.title)
  #v(1mm)
  #text(size: 10.5pt, fill: rgb("#d6ddf7"), D.dataset)
  #v(${full ? 6 : 3}mm)
  #text(size: 8.5pt, fill: rgb("#d6ddf7"))[#if D.author != "" [#D.author #h(1.2em)] #D.date #h(1.2em) fixelMEG #D.version]
])
#place(top + left, dx: -18mm, dy: ${full ? 67 : 37}mm, block(width: 210mm, height: 2.4mm, fill: ufo))
#v(${full ? 76 : 44}mm)
`;
}

function typFor(opts) {
  const { sections, methods, appendix, full } = opts;
  let t = TYP + cover(null, full);
  if (full) {
    t += String.raw`
#if D.stats.len() > 0 { grid(columns: (1fr,) * calc.min(4, D.stats.len()), gutter: 3.5mm, row-gutter: 3.5mm, ..D.stats.map(tile)) }
#v(5mm)
#if D.notes != "" [
  #text(font: sans, size: 9pt, weight: "bold", fill: ufb)[Study notes] \
  #D.notes
  #v(3mm)
]
#text(font: sans, size: 9pt, weight: "bold", fill: ufb)[Key findings]
#set list(marker: text(fill: ufo)[▸], spacing: 0.7em)
#for f in D.findings [- #f]
#v(5mm)
#text(font: sans, size: 9pt, weight: "bold", fill: ufb)[Contents]
#show outline.entry.where(level: 1): set text(font: sans, size: 8.5pt)
#outline(title: none, depth: 1)
`;
  }
  sections.forEach((s, i) => {
    t += `\n#section(D.sections.at(${i}))\n`;
    if (methods && EQS[s]?.length) {
      t += `\n== Methods and equations\n`;
      for (const k of EQS[s]) { const F = FORMULAS[k]; if (!F) continue; t += `#eqbox(${JSON.stringify(F.label || k)})[$ ${F.typ} $]\n`; }
    }
  });
  if (appendix) {
    t += String.raw`
= Processing log and parameters
#text(font: sans, size: 8pt, fill: mute)[Every step below ran in the browser (Rust/WebAssembly). The parameters are exactly those stored in the session file, so the analysis can be reproduced by re-opening it in fixelMEG.]
#dtable(D.log)
#dtable(D.recipe)
== Software and references
#set text(size: 8.4pt)
#set par(justify: false)
#for r in D.refs [- #r]
`;
  }
  return t;
}
const REFS = [
  'fixelMEG: browser MEG/EEG analysis in Rust and WebAssembly; numerics validated against MNE-Python and MNE-Connectivity.',
  'Gramfort A. et al. (2013) MEG and EEG data analysis with MNE-Python. Front. Neurosci. 7:267.',
  'Masoud M. et al. (2023) Brainchop: in-browser MRI volumetric segmentation and rendering. J. Open Source Softw. 8(83):5098.',
  'Welch P. (1967) The use of fast Fourier transform for the estimation of power spectra. IEEE Trans. Audio Electroacoust. 15:70–73.',
  'Hyvärinen A. (1999) Fast and robust fixed-point algorithms for independent component analysis. IEEE Trans. Neural Netw. 10:626–634.',
  'Hämäläinen M.S., Ilmoniemi R.J. (1994) Interpreting magnetic fields of the brain: minimum norm estimates. Med. Biol. Eng. Comput. 32:35–42.',
  'Dale A.M. et al. (2000) Dynamic statistical parametric mapping. Neuron 26:55–67.',
  'Pascual-Marqui R.D. (2002) Standardized low-resolution brain electromagnetic tomography (sLORETA). Methods Find. Exp. Clin. Pharmacol. 24D:5–12.',
  'Van Veen B.D. et al. (1997) Localization of brain electrical activity via linearly constrained minimum variance spatial filtering. IEEE Trans. Biomed. Eng. 44:867–880.',
  'Vinck M. et al. (2011) An improved index of phase-synchronization for electrophysiological data in the presence of volume-conduction, noise and sample-size bias. NeuroImage 55:1548–1565.',
  'Hipp J.F. et al. (2012) Large-scale cortical correlation structure of spontaneous oscillatory activity. Nat. Neurosci. 15:884–890.',
  'Rubinov M., Sporns O. (2010) Complex network measures of brain connectivity: uses and interpretations. NeuroImage 52:1059–1069.',
  'Mowinckel A.M., Vidal-Piñeiro D. (2020) Visualization of brain statistics with R packages ggseg and ggseg3d. Adv. Methods Pract. Psychol. Sci. 3:466–483.',
  'Typst (2026) Typst typesetting system, compiled to WebAssembly for this report.',
];

async function assemble(secs, opts) {
  const files = {};
  let k = 0;
  const pick = opts.full !== false || opts.selectedOnly;
  const sections = secs.map(s => ({
    id: s, title: TITLES[s], lead: lead(s), facts: facts(s),
    figures: sectionFigures(s).filter(f => !pick || f.inReport).map(f => figureFile(f, ++k, files, { quad: opts.quad ?? true, annos: opts.annos ?? true })).filter(Boolean),
    tables: domTables(s).filter(t => !(s === 'data' && /log/i.test(t.title))).filter(t => !pick || tabOn(s, t.title)).map(t => tableData(t, t.colors ? 240 : 40)),
  }));
  const D = {
    title: $('rep-title').value || 'fixelMEG analysis report', author: $('rep-author').value || '', notes: $('rep-notes').value || '',
    dataset: S.dataset || S.fileName || 'fixelMEG session', date: new Date().toLocaleDateString('en-GB', { day: 'numeric', month: 'long', year: 'numeric' }), version: 'v0.2',
    stats: stats(), findings: findings().length ? findings() : ['No analysis results yet.'], sections,
    log: tableData({ title: 'Processing log', head: ['step', 'duration', 'time (UTC)'], rows: S.log.map(j => [j.name, fmtMs(j.ms), j.at.slice(11, 19)]) }, 200),
    recipe: tableData({ title: 'Pipeline parameters (session recipe)', head: ['#', 'step', 'parameters'], rows: S.recipe.map((r, i) => [String(i + 1), r.op, JSON.stringify(r.params).replace(/"/g, '').slice(0, 220)]) }, 200),
    refs: REFS,
  };
  files['data.json'] = JSON.stringify(D);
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
    const fr = $('rep-frame'); if (fr.dataset.url) URL.revokeObjectURL(fr.dataset.url); fr.dataset.url = url; fr.src = url;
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
#set text(font: "Arimo", size: 8pt)
#text(weight: "bold", fill: rgb("#0021A5"), D.f.title) #h(1fr) #text(fill: rgb("#FA4616"), weight: "bold")[fixelMEG]
#v(-0.3em)
#image(D.f.path, width: 100%)
#if D.f.caption != "" [#text(fill: rgb("#5a6380"), D.f.caption)]
`;
    const r = await compile(files);
    download(`fixelmeg-${f.id}.pdf`, new Blob([r.pdf], { type: 'application/pdf' }));
  } catch (e) { console.error(e); toast('PDF failed: ' + (e.message || e), true); }
}
