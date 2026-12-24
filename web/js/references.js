// The papers and software behind each step. The References window lists them all; the PDF report cites the ones
// for the steps it contains.
import { $, esc } from './core.js';
import * as MO from './motion.js';

const R = (name, text) => ({ name, text });
/** Reference groups; `steps` are the sections a group belongs to. */
export const GROUPS = [
  { id: 'core', title: 'Signal processing', steps: ['data', 'pre', 'evoked'], refs: [
    R('MNE-Python', 'Gramfort A. et al. (2013) MEG and EEG data analysis with MNE-Python. Front. Neurosci. 7:267.'),
    R('Power spectra', 'Welch P. (1967) The use of fast Fourier transform for the estimation of power spectra. IEEE Trans. Audio Electroacoust. 15:70–73.'),
    R('FastICA', 'Hyvärinen A. (1999) Fast and robust fixed-point algorithms for independent component analysis. IEEE Trans. Neural Netw. 10:626–634.'),
    R('ICLabel', 'Pion-Tonachini L., Kreutz-Delgado K., Makeig S. (2019) ICLabel: an automated electroencephalographic independent component classifier, dataset, and website. NeuroImage 198:181–197.'),
    R('MEGnet', 'Treacher A.H. et al. (2021) MEGnet: automatic ICA-based artifact removal for MEG using spatiotemporal convolutional neural networks. NeuroImage 241:118402.')] },
  { id: 'mri', title: 'Anatomy', steps: ['mri', 'coreg'], refs: [
    R('Brainchop', 'Masoud M. et al. (2023) Brainchop: in-browser MRI volumetric segmentation and rendering. J. Open Source Softw. 8(83):5098.'),
    R('ggseg', 'Mowinckel A.M., Vidal-Piñeiro D. (2020) Visualization of brain statistics with R packages ggseg and ggseg3d. Adv. Methods Pract. Psychol. Sci. 3:466–483.')] },
  { id: 'atlas', title: 'Atlases', steps: [], refs: [] },
  { id: 'source', title: 'Source imaging', steps: ['source'], refs: [
    R('Minimum norm', 'Hämäläinen M.S., Ilmoniemi R.J. (1994) Interpreting magnetic fields of the brain: minimum norm estimates. Med. Biol. Eng. Comput. 32:35–42.'),
    R('dSPM', 'Dale A.M. et al. (2000) Dynamic statistical parametric mapping. Neuron 26:55–67.'),
    R('sLORETA', 'Pascual-Marqui R.D. (2002) Standardized low-resolution brain electromagnetic tomography (sLORETA). Methods Find. Exp. Clin. Pharmacol. 24D:5–12.'),
    R('LCMV beamformer', 'Van Veen B.D. et al. (1997) Localization of brain electrical activity via linearly constrained minimum variance spatial filtering. IEEE Trans. Biomed. Eng. 44:867–880.'),
    R('DICS beamformer', 'Gross J. et al. (2001) Dynamic imaging of coherent sources: studying neural interactions in the human brain. Proc. Natl. Acad. Sci. USA 98:694–699.')] },
  { id: 'conn', title: 'Networks', steps: ['conn'], refs: [
    R('Weighted phase lag index', 'Vinck M. et al. (2011) An improved index of phase-synchronization for electrophysiological data in the presence of volume-conduction, noise and sample-size bias. NeuroImage 55:1548–1565.'),
    R('Amplitude envelope correlation', 'Hipp J.F. et al. (2012) Large-scale cortical correlation structure of spontaneous oscillatory activity. Nat. Neurosci. 15:884–890.'),
    R('Graph measures', 'Rubinov M., Sporns O. (2010) Complex network measures of brain connectivity: uses and interpretations. NeuroImage 52:1059–1069.')] },
  { id: 'hmm', title: 'Brain states', steps: ['hmm'], refs: [
    R('osl-dynamics', 'Gohil C. et al. (2024) osl-dynamics, a toolbox for modeling fast dynamic brain activity. eLife 12:RP91949.')] },
  { id: 'sleep', title: 'Sleep', steps: ['sleep'], refs: [
    R('SleepFM', 'Thapa R. et al. (2026) A multimodal sleep foundation model for disease prediction. Nat. Med. doi:10.1038/s41591-025-04133-4.'),
    R('YASA', 'Vallat R., Walker M.P. (2021) An open-source, high-performance tool for automated sleep staging. eLife 10:e70092.'),
    R('Spindles', 'Lacourse K. et al. (2019) A sleep spindle detection algorithm that emulates human expert spindle scoring. J. Neurosci. Methods 316:3–11.')] },
  { id: 'ana', title: 'Statistics', steps: ['ana'], refs: [
    R('Cluster permutation test', 'Maris E., Oostenveld R. (2007) Nonparametric statistical testing of EEG- and MEG-data. J. Neurosci. Methods 164:177–190.')] },
  { id: 'fmri', title: 'fMRI and multimodal', steps: ['fmri', 'mm'], refs: [
    R('Nilearn', 'Abraham A. et al. (2014) Machine learning for neuroimaging with scikit-learn. Front. Neuroinform. 8:14.'),
    R('fMRI-weighted minimum norm', 'Liu A.K., Belliveau J.W., Dale A.M. (1998) Spatiotemporal imaging of human brain activity using functional MRI constrained magnetoencephalography data: Monte Carlo simulations. Proc. Natl. Acad. Sci. USA 95:8945–8950.')] },
  { id: 'fm', title: 'Foundation models', steps: ['fm'], refs: [
    R('BrainOmni', 'Xiao Q. et al. (2025) BrainOmni: a brain foundation model for unified EEG and MEG signals. NeurIPS 2025, arXiv:2505.18185.'),
    R('LaBraM', 'Jiang W.-B. et al. (2024) Large brain model for learning generic representations with tremendous EEG data in BCI. ICLR 2024, arXiv:2405.18765.'),
    R('CBraMod', 'Wang J. et al. (2025) CBraMod: a criss-cross brain foundation model for EEG decoding. ICLR 2025, arXiv:2412.07236.'),
    R('EEGPT', 'Wang G. et al. (2024) EEGPT: pretrained transformer for universal and reliable representation of EEG signals. NeurIPS 2024.'),
    R('BIOT', 'Yang C. et al. (2023) BIOT: biosignal transformer for cross-data learning in the wild. NeurIPS 2023.'),
    R('Universal Brain Model', 'Meta. Weights on the Hugging Face Hub (facebook/universal-brain), CC BY-NC 4.0, for non-commercial use.')] },
  { id: 'soft', title: 'Software', steps: [], refs: [
    R('FixelMEG', 'MEG and EEG analysis in the browser, in Rust and WebAssembly. Results are validated against MNE-Python and MNE-Connectivity.'),
    R('Typst', 'Typesets the PDF report, compiled to WebAssembly.'),
    R('three.js', 'Draws the 3D views.')] },
];

/** Citations for the report: the groups of the included steps, then the software. */
export function citationsFor(steps) {
  const out = [];
  for (const g of GROUPS) if (g.steps.some(s => steps.includes(s))) g.refs.forEach(r => out.push(r.text));
  out.push('FixelMEG. ' + GROUPS.at(-1).refs[0].text);
  return out;
}

async function loadAtlases() {
  const g = GROUPS.find(x => x.id === 'atlas'); if (g.refs.length) return;
  try {
    const j = await (await fetch(new URL('../atlases/index.json', import.meta.url))).json(), seen = new Map();
    for (const a of Array.isArray(j) ? j : j.atlases) { const k = a.citation; if (!seen.has(k)) seen.set(k, { names: [], license: a.license }); seen.get(k).names.push(a.name.split(' · ')[0]); }
    g.refs = [...seen].map(([c, v]) => R([...new Set(v.names)].join(', '), `${c}${v.license ? ` (${v.license})` : ''}`));
  } catch (e) { console.warn('atlas citations', e); }
}

export function initReferences() {
  const m = $('refs'), card = m.firstElementChild;
  let q = '', back = null;
  card.innerHTML = `<div class="modal-head"><h3>References</h3><input type="search" placeholder="Search references" aria-label="Search references"><button class="btn small" type="button">Close</button></div>
    <div class="refs-main"><nav class="refs-nav" aria-label="Reference groups"></nav><div class="refs-body" tabindex="0"></div></div>`;
  const input = card.querySelector('input'), nav = card.querySelector('nav'), body = card.querySelector('.refs-body');
  const draw = () => {
    const hit = (r) => !q || `${r.name} ${r.text}`.toLowerCase().includes(q);
    const gs = GROUPS.map(g => ({ ...g, list: g.refs.filter(hit) })).filter(g => g.list.length);
    nav.innerHTML = gs.map((g, i) => `<button type="button" data-g="${g.id}" aria-current="${!i}">${esc(g.title)}<span class="mono">${g.list.length}</span></button>`).join('');
    body.innerHTML = gs.map(g => `<section id="ref-${g.id}"><h2>${esc(g.title)}</h2>${g.list.map(r => `<div class="ref"><div class="ref-name">${esc(r.name)}</div><p>${esc(r.text)}</p></div>`).join('')}</section>`).join('')
      || '<p class="hint pad">Nothing matches this search.</p>';
    body.scrollTop = 0;
  };
  const close = () => { MO.modalOut(m, () => m.classList.remove('show')); back?.focus(); };
  input.oninput = () => { q = input.value.trim().toLowerCase(); draw(); };
  nav.onclick = (e) => { const b = e.target.closest('[data-g]'); if (b) body.scrollTo({ top: $('ref-' + b.dataset.g).offsetTop - body.offsetTop, behavior: MO.reduced() ? 'auto' : 'smooth' }); };
  body.onscroll = () => {
    const secs = [...body.children].filter(s => s.id), end = body.scrollTop + body.clientHeight >= body.scrollHeight - 4;
    const cur = end ? secs.at(-1) : secs.filter(s => s.offsetTop - body.offsetTop <= body.scrollTop + 40).at(-1);
    nav.querySelectorAll('button').forEach(b => b.setAttribute('aria-current', String(cur?.id === 'ref-' + b.dataset.g)));
  };
  card.querySelector('.btn').onclick = close;
  m.addEventListener('click', (e) => { if (e.target === m) close(); });
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && m.classList.contains('show')) { e.stopPropagation(); close(); } }, true);
  $('btn-refs').onclick = async () => { back = document.activeElement; await loadAtlases(); draw(); m.classList.add('show'); MO.modalIn(m); input.focus(); };
}
