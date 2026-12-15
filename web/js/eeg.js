// EEG controls: electrode montage, re-referencing and the source-imaging
// modality (MEG or EEG). All computation happens in the Rust engine.
import { $, S, eng, toast, job, record, esc, kv } from './core.js';

let UI = {};
export function init(ui) {
  UI = ui;
  $('eeg-montage-apply').onclick = () => applyMontage($('eeg-montage').value).catch(() => { });
  $('eeg-ref-apply').onclick = () => applyReference($('eeg-ref').value, $('eeg-ref-ch').value.split(',').map(s => s.trim()).filter(Boolean)).catch(() => { });
  $('eeg-ref').onchange = () => { $('eeg-ref-ch').parentElement.hidden = $('eeg-ref').value !== 'channels'; };
  $('eeg-modality').onchange = () => setModality($('eeg-modality').value).catch(() => { });
  $('in-elec').addEventListener('change', async (e) => { const f = e.target.files[0]; if (f) await loadElectrodes(f).catch(() => { }); e.target.value = ''; });
  fillMontages();
}

async function fillMontages() {
  const list = await eng.json('montage_list', []);
  $('eeg-montage').innerHTML = list.map(m => `<option value="${m.name}">${m.name} (${m.n})</option>`).join('');
  $('eeg-montage').value = 'standard_1005';
}

/** Called when a recording is loaded: show the EEG block when there are EEG channels. */
export function onRecording(r) {
  const has = (r.n_eeg || 0) > 0;
  $('eeg-block').hidden = !has;
  $('eeg-modality').value = 'auto';
  $('eeg-status').innerHTML = has ? kv('EEG', r.n_eeg) + kv('with positions', r.n_eeg_pos) + kv('source imaging', r.modality.toUpperCase()) : '';
  if (has && r.n_eeg_pos === 0 && !r.restoring) toast(`${r.n_eeg} EEG channels without positions: choose a montage in the Data controls for topographies and EEG source imaging.`);
}

async function afterChannels(msg) {
  S.topo = JSON.parse(await eng.call('topo_layout'));
  await UI.refreshSensors?.();
  if (msg) toast(msg, 'ok');
}

export async function applyMontage(name, custom = null, opts = {}) {
  const r = await job('montage', () => eng.json('set_montage', [name, custom ? JSON.stringify(custom) : null]));
  if (!opts.noRecord) record('set_montage', { name, custom });
  $('eeg-status').innerHTML = kv('montage', esc(r.montage)) + kv('matched', r.matched) + (r.unmatched.length ? kv('no position', r.unmatched.length) : '');
  if (r.unmatched.length) $('eeg-status').innerHTML += `<div class="note">No position for: ${esc(r.unmatched.slice(0, 12).join(', '))}${r.unmatched.length > 12 ? '…' : ''}. Mark them bad before EEG source imaging.</div>`;
  S.coreg = null;
  await afterChannels(`Montage ${r.montage}: ${r.matched} electrodes placed. Run coregistration again.`);
  return r;
}

/** BIDS electrodes.tsv (name x y z, metres or mm) or a 4-column .txt / .csv */
export async function loadElectrodes(file, opts = {}) {
  const rows = (await file.text()).trim().split(/\r?\n/).map(l => l.split(/[\t,; ]+/).filter(Boolean));
  const hdr = rows[0].map(h => h.toLowerCase());
  const hasHdr = hdr.includes('name') || isNaN(+rows[0][1]);
  const ix = hasHdr ? ['name', 'x', 'y', 'z'].map(k => hdr.indexOf(k)) : [0, 1, 2, 3];
  const pts = rows.slice(hasHdr ? 1 : 0).map(c => [c[ix[0]], +c[ix[1]], +c[ix[2]], +c[ix[3]]]).filter(p => p[0] && p.slice(1).every(isFinite));
  if (!pts.length) throw toast('No electrode positions found in ' + file.name, true);
  const rmax = Math.max(...pts.map(p => Math.hypot(p[1], p[2], p[3])));
  const s = { m: 1, cm: 1e-2, mm: 1e-3 }[opts.unit] ?? (rmax > 30 ? 1e-3 : rmax > 1.5 ? 1e-2 : 1);
  const F = opts.fiducials || {};
  const fid = (re, key) => F[key] ? [key, ...F[key]] : pts.find(p => re.test(p[0]));
  const nas = fid(/^(nas|nasion|nz)$/i, 'NAS'), lpa = fid(/^(lpa|lpf|a1|t9)$/i, 'LPA'), rpa = fid(/^(rpa|rpf|a2|t10)$/i, 'RPA');
  const xyz = (p) => p && [p[1] * s, p[2] * s, p[3] * s];
  const custom = { names: pts.map(p => p[0]), pos: pts.map(xyz), nasion: xyz(nas) || null, lpa: xyz(lpa) || null, rpa: xyz(rpa) || null };
  return applyMontage('custom', custom, opts);
}

export async function applyReference(kind, chans = [], opts = {}) {
  if (kind === 'none') return;
  const r = await job('re-reference', () => eng.json('set_reference', [kind, JSON.stringify(chans)]));
  if (!opts.noRecord) record('set_reference', { kind, chans });
  S.conds = []; S.evSummary = []; S.evData = [];
  await UI.refreshData?.();
  toast(`EEG re-referenced to ${r.reference} (${r.n_eeg} channels). Make epochs again.`, 'ok');
  return r;
}

export async function setModality(m, opts = {}) {
  const r = await job('modality', () => eng.json('set_modality', [m]));
  if (!opts.noRecord) record('set_modality', { modality: m });
  $('eeg-modality').value = m;
  $('eeg-status').innerHTML = kv('source imaging', r.modality.toUpperCase()) + kv('channels', r.n_picks);
  toast(`Source imaging uses ${r.modality.toUpperCase()} (${r.n_picks} channels)${r.modality === 'eeg' ? ' with a 3-layer BEM' : ''}.`, 'ok');
  return r;
}
