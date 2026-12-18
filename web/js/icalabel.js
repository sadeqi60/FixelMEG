// Automatic ICA component labelling (Preprocessing step): ICLabel for EEG and
// MEGnet for MEG decompositions, both from mne-icalabel (BSD-3-Clause), run by
// the Rust engine (its own ONNX interpreter; fxcore icalabel.rs). The two
// networks are served from web/models and fetched on first use.

import { $, S, eng, toast, fmtMs, esc, job, busy, csvRows } from './core.js';
import { Figure } from './fig.js';

const MODELS = {
  iclabel: { url: 'models/ICLabelNet.onnx', name: 'ICLabel', size: '11.6 MB' },
  megnet: { url: 'models/megnet.onnx', name: 'MEGnet', size: '29.5 MB' },
};
// colours per class (shared by both models' vocabularies)
const COLORS = {
  brain: '#2d9d78', 'brain/other': '#2d9d78', other: '#8c95a8',
  eye: '#e8590c', 'eye blink': '#e8590c', 'eye movement': '#f59f00',
  heart: '#d6336c', muscle: '#c79a00', 'line noise': '#7048e8', 'channel noise': '#1098ad',
};
const KEEP = new Set(['brain', 'brain/other', 'other']);
const installed = {};

async function install(kind) {
  if (installed[kind]) return;
  const m = MODELS[kind];
  const res = await fetch(new URL(`../${m.url}`, import.meta.url));
  if (!res.ok) throw new Error(`could not fetch ${m.name} (HTTP ${res.status})`);
  const bytes = new Uint8Array(await res.arrayBuffer());
  await eng.json('icalabel_install', [kind, bytes]);
  installed[kind] = true;
}

/** Components whose most likely class is an artifact with probability >= thr. */
export function artifactComponents(r, thr) {
  const out = [];
  r.probs.forEach((p, c) => { const l = r.labels[c]; if (!KEEP.has(l) && Math.max(...p) >= thr) out.push(c); });
  return out;
}

export async function runIcaLabel(opts = {}) {
  if (!S.ica) throw new Error('fit ICA first');
  const st = await eng.json('icalabel_status');
  let kind = opts.model || $('icl-model')?.value || 'auto';
  if (kind === 'auto') kind = st.auto;
  if (!kind) throw new Error('no classifier fits this ICA: it needs EEG channels (ICLabel) or magnetometers (MEGnet)');
  const thr = opts.threshold ?? +($('icl-thr')?.value || 0.8);
  const flag = opts.flag ?? ($('icl-flag')?.checked ?? true);
  await job(`${MODELS[kind].name} network (${MODELS[kind].size})`, () => install(kind));
  const r = await job(`${MODELS[kind].name} labels`, () => eng.json('icalabel_run', [kind]));
  r.threshold = thr;
  S.icaLabels = r;
  const art = artifactComponents(r, thr);
  if (flag) { art.forEach(c => S.icaEx.add(c)); window.dispatchEvent(new Event('fx-ica-ex')); }
  decorate();
  $('icl-out').innerHTML = `${esc(r.model)} · ${r.labels.length} components in ${fmtMs(r.ms)} · artifacts ≥ ${thr}: ${art.map(c => 'IC' + String(c).padStart(2, '0')).join(', ') || 'none'}` +
    (flag && art.length ? ' (marked for removal)' : '') + r.notes.map(n => `<div class="hint">${esc(n)}</div>`).join('');
  fLab.redraw();
  toast(`${r.model}: ${art.length} artifact component${art.length === 1 ? '' : 's'} found`, 'ok');
  return r;
}

/** Label badges on the ICA component cards. */
export function decorate() {
  const r = S.icaLabels;
  document.querySelectorAll('#ica-grid .icacomp').forEach((card, c) => {
    card.classList.toggle('ex', S.icaEx.has(c));
    let b = card.querySelector('.icl-badge');
    if (!r || !r.labels[c]) { b?.remove(); return; }
    if (!b) { b = document.createElement('div'); b.className = 'icl-badge'; card.appendChild(b); }
    const l = r.labels[c], p = Math.max(...r.probs[c]);
    b.innerHTML = `<i style="background:${COLORS[l] || '#888'}"></i>${esc(l)} <span>${Math.round(100 * p)}%</span>`;
    b.classList.toggle('art', !KEEP.has(l) && p >= r.threshold);
    b.title = r.classes.map((k, i) => `${k}: ${(100 * r.probs[c][i]).toFixed(1)}%`).join('\n');
  });
}

function toggle(c) {
  S.icaEx.has(c) ? S.icaEx.delete(c) : S.icaEx.add(c);
  window.dispatchEvent(new Event('fx-ica-ex'));
  decorate(); fLab.redraw();
}

const fLab = new Figure($('f-icl'), {
  id: 'ica-labels', section: 'pre', title: 'ICA component labels', subtitle: 'class probabilities per component (ICLabel for EEG, MEGnet for MEG) · outlined = marked for removal · click a bar to toggle', zoom: null,
  empty: 'Fit ICA, then label the components (ICA, left panel).',
  ready: () => !!S.icaLabels && !!S.ica,
  render(ctx, w, h, f, pal) {
    const r = S.icaLabels, n = r.probs.length;
    const padL = 40, padR = 12, padT = 30, padB = 26;
    const pw = w - padL - padR, ph = h - padT - padB, gap = pw / n, bw = Math.max(4, gap * 0.72);
    ctx.font = `11px ${pal.font}`; ctx.textBaseline = 'middle';
    let lx = padL;
    r.classes.forEach(k => {
      ctx.fillStyle = COLORS[k] || pal.acc; ctx.fillRect(lx, 9, 10, 10);
      ctx.fillStyle = pal.dim; ctx.fillText(k, lx + 14, 14); lx += ctx.measureText(k).width + 30;
    });
    ctx.strokeStyle = pal.grid; ctx.lineWidth = 1; ctx.fillStyle = pal.dim; ctx.textAlign = 'right';
    for (const v of [0, 0.5, 1]) { const y = padT + ph * (1 - v); ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + pw, y); ctx.stroke(); ctx.fillText(v.toFixed(1), padL - 6, y); }
    // threshold line
    const ty = padT + ph * (1 - r.threshold);
    ctx.setLineDash([4, 3]); ctx.strokeStyle = pal.bad; ctx.beginPath(); ctx.moveTo(padL, ty); ctx.lineTo(padL + pw, ty); ctx.stroke(); ctx.setLineDash([]);
    const hi = S.icaHi ?? -1;
    ctx.textAlign = 'center';
    r.probs.forEach((p, c) => {
      const x = padL + c * gap + (gap - bw) / 2;
      let y = padT + ph;
      p.forEach((v, i) => { const bh = v * ph; ctx.fillStyle = COLORS[r.classes[i]] || pal.acc; ctx.fillRect(x, y - bh, bw, bh); y -= bh; });
      if (S.icaEx.has(c)) { ctx.strokeStyle = pal.bad; ctx.lineWidth = 2; ctx.strokeRect(x - 1.5, padT - 1.5, bw + 3, ph + 3); }
      if (hi === c) { ctx.strokeStyle = pal.fg; ctx.lineWidth = 2; ctx.strokeRect(x - 3, padT - 3, bw + 6, ph + 6); }
      ctx.fillStyle = S.icaEx.has(c) ? pal.bad : pal.dim; ctx.font = `10px ${pal.font}`;
      if (gap > 16 || c % 2 === 0) ctx.fillText(String(c), x + bw / 2, h - padB / 2);
    });
    ctx.textAlign = 'left'; ctx.textBaseline = 'alphabetic';
    return { x: padL, y: padT, w: pw, h: ph, gap, n };
  },
  hover(px, py, f) {
    const L = f.L, r = S.icaLabels; if (!L || !r) return null;
    const c = Math.floor((px - L.x) / L.gap); if (c < 0 || c >= L.n) return null;
    const lines = r.classes.map((k, i) => `${esc(k)}: ${(100 * r.probs[c][i]).toFixed(1)}%`).join('<br>');
    return { html: `<b>IC${String(c).padStart(2, '0')} · ${esc(r.labels[c])}</b><br>${lines}${S.icaEx.has(c) ? '<br><b>marked for removal</b>' : ''}`,
      text: `IC${c}: ${r.labels[c]}`, anchor: { space: 'px', x: px, y: py }, onHover: () => { if (S.icaHi !== c) { S.icaHi = c; document.querySelectorAll('.icacomp').forEach((d, k) => d.classList.toggle('hl', k === c)); window.dispatchEvent(new Event('fx-ica-ex')); } } };
  },
  click(px, py, hit, f) { const L = f.L; if (!L) return; const c = Math.floor((px - L.x) / L.gap); if (c >= 0 && c < L.n) toggle(c); },
  csv() { const r = S.icaLabels; return csvRows(['component', 'label', 'marked', ...r.classes], r.probs.map((p, c) => [`IC${c}`, r.labels[c], S.icaEx.has(c) ? 1 : 0, ...p.map(v => v.toFixed(5))])); },
  json() { const r = S.icaLabels; return { model: r.model, classes: r.classes, labels: r.labels, probs: r.probs, threshold: r.threshold, exclude: [...S.icaEx] }; },
});

window.addEventListener('fx-ica-fitted', () => { S.icaLabels = null; $('icl-out').textContent = ''; fLab.redraw(); });
window.addEventListener('fx-ica-ex', () => fLab.redraw());

$('icl-run').onclick = async () => {
  const b = $('icl-run'); busy(b, true);
  try { await runIcaLabel(); } catch (e) { $('icl-out').textContent = String(e.message || e); toast(String(e.message || e), true); } finally { busy(b, false); }
};

export const figs = { fLab };
