// Shared application state, engine client and small UI helpers.
import { EngineClient } from './rpc.js';

export const $ = (id) => document.getElementById(id);
export const eng = new EngineClient();

/** Application state. Large arrays live in the Rust engine; this holds views of results. */
export const S = {
  info: null, topo: [], log: [], conds: [], atlases: [], surf: {}, stc: null, conn: null, trans: null, cmap: null,
  evSummary: [], evData: [], files: {}, recipe: [], bids: null, landmarks: null, ica: null, icaEx: new Set(),
  atlasCache: {}, ggseg: {}, psd: null, coreg: null, filterDesc: '', segModel: null, labelsEmbedded: null,
  dataset: '', restoring: false,
};

export function toast(msg, kind = '') {
  const d = document.createElement('div'); d.textContent = msg; if (kind) d.className = kind === true ? 'err' : kind;
  $('toast').appendChild(d); setTimeout(() => d.remove(), kind === true || kind === 'err' ? 9000 : 4800);
}
export const fmtMs = (ms) => ms >= 1000 ? (ms / 1000).toFixed(2) + ' s' : ms.toFixed(0) + ' ms';
export const kv = (k, v) => `<span class="kv">${k} <b>${v}</b></span>`;
export const esc = (s) => String(s ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

const logListeners = new Set();
export function onLog(f) { logListeners.add(f); }
export function logJob(name, ms, extra = '') {
  S.log.push({ name, ms, extra, at: new Date().toISOString() });
  $('joblog').textContent = S.log.slice(-10).map(j => `${j.name}\n ${fmtMs(j.ms)}`).join('\n');
  logListeners.forEach(f => f());
}
export async function job(name, fn) {
  const t0 = performance.now();
  try { const r = await fn(); logJob(name, performance.now() - t0); return r; }
  catch (e) {
    console.error(e);
    const msg = String(e?.message || e);
    const crashed = /unreachable|recursive use|null pointer|RuntimeError/.test(msg);
    toast(crashed ? `${name}: the engine crashed (${msg}). Please reload the page.` : `${name}: ${msg}`, true);
    logJob(name + ' ✗', performance.now() - t0); throw e;
  }
}
export function busy(btn, on) {
  if (!btn) return;
  btn.disabled = on; btn.dataset.label ??= btn.innerHTML;
  btn.innerHTML = on ? '<span class="spin"></span> working…' : btn.dataset.label;
}
export function markDone(view) { document.querySelector(`nav#steps button[data-view=${view}]`)?.classList.add('done'); }

/** Record a pipeline operation for session save/replay. */
export function record(op, params = {}) {
  if (S.restoring) return;
  // collapse repeated non-cumulative ops (keep the last one)
  const replaceable = new Set(['set_trans', 'psd', 'inverse', 'connectivity', 'set_bads', 'tfr', 'cluster', 'decode', 'fmri_preprocess', 'fmri_coreg', 'fmri_glm', 'mm_prior', 'mm_compare', 'mm_networks']);
  if (replaceable.has(op)) S.recipe = S.recipe.filter(r => r.op !== op);
  S.recipe.push({ op, params, at: new Date().toISOString() });
}
/** Reset recipe entries that depend on a step being redone. */
export function resetRecipeFrom(ops) { S.recipe = S.recipe.filter(r => !ops.includes(r.op)); }

export function table(head, rows, opts = {}) {
  return `<table${opts.id ? ` id="${opts.id}"` : ''}><thead><tr>${head.map((h, i) => `<th${opts.num?.includes(i) ? ' class="num"' : ''}>${h}</th>`).join('')}</tr></thead><tbody>${rows.map((r, k) =>
    `<tr${opts.rowAttr ? ' ' + opts.rowAttr(k) : ''}>${r.map((c, i) => `<td${opts.num?.includes(i) ? ' class="num"' : ''}>${c}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
}

export function csvRows(head, rows) {
  const q = (v) => { const s = String(v ?? ''); return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s; };
  return [head.map(q).join(','), ...rows.map(r => r.map(q).join(','))].join('\n');
}

export function modal(title, html) {
  $('modal-title').textContent = title; $('modal-body').innerHTML = html; $('modal').classList.add('show');
  return $('modal-body');
}
export function closeModal() { $('modal').classList.remove('show'); }
