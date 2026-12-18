// Sleep: hypnogram, whole-night spectrogram, band power, spindles and slow
// waves (YASA algorithms in Rust), densities per stage and sleep statistics.
import { $, S, eng, toast, fmtMs, kv, esc, job, busy, markDone, record, table, csvRows } from './core.js';
import * as P from './plots.js';
import { bus, Figure } from './fig.js';
import { palette, cmaps } from './theme.js';

const SL = { r: null };
S.sleep = null;
const STAGES = ['W', 'N1', 'N2', 'N3', 'REM'];
const STAGE_Y = { 0: 4, 4: 3, 1: 2, 2: 1, 3: 0 }; // hypnogram rows: W top, then REM, N1, N2, N3
const chan = () => bus.get('sleepChan') ?? 0;

function request() {
  const pair = (a, b) => [+$(a).value, +$(b).value];
  return {
    channels: $('sl-ch').value.split(',').map(s => s.trim()).filter(Boolean), epoch: +$('sl-epoch').value || 30,
    include_sp: $('sl-sp-stages').value.split(',').map(Number), include_sw: $('sl-sw-stages').value.split(',').map(Number),
    spindles: { freq_sp: pair('sl-sp-lo', 'sl-sp-hi'), duration: pair('sl-sp-dmin', 'sl-sp-dmax'), thresh_rel_pow: +$('sl-sp-rel').value, thresh_corr: +$('sl-sp-corr').value, thresh_rms: +$('sl-sp-rms').value },
    sw: { freq_sw: pair('sl-sw-lo', 'sl-sw-hi'), amp_ptp: pair('sl-sw-pmin', 'sl-sw-pmax'), amp_neg: pair('sl-sw-nmin', 'sl-sw-nmax') },
  };
}

export async function loadHypnogram(file, opts = {}) {
  if (!S.info) throw toast('Load the recording first', true);
  const buf = new Uint8Array(await file.arrayBuffer());
  const r = await job('hypnogram', () => eng.json('sleep_load_hypnogram', [buf, +$('sl-epoch').value || 30], null, [buf.buffer]));
  $('sl-hyp-out').innerHTML = kv('hypnogram', esc(file.name)) + kv('epochs', r.n_epochs) + kv('scored', r.n_scored);
  if (!opts.noRecord) record('sleep_hypnogram', { file: { name: file.name, size: file.size }, epoch: r.epoch, hypnogram: r.hypnogram });
  toast(`Hypnogram: ${r.n_scored} scored epochs`, 'ok');
  return r;
}
$('in-hyp').addEventListener('change', (e) => { const f = e.target.files[0]; if (f) loadHypnogram(f).catch(() => { }); e.target.value = ''; });

export async function runSleep(req = request()) {
  if (!S.info) throw new Error('load an EEG recording first');
  const r = await job('sleep analysis', () => eng.json('sleep_analyze', [JSON.stringify(req)]));
  SL.r = r; SL.req = req; S.sleep = { req };
  record('sleep', { req });
  const nsp = r.channels.reduce((a, c) => a + c.spindles.length, 0), nsw = r.channels.reduce((a, c) => a + c.slow_waves.length, 0);
  $('sl-out').innerHTML = kv('channels', r.channels.map(c => esc(c.name)).join(', ')) + kv('spindles', nsp) + kv('slow waves', nsw) + kv('time', fmtMs(r.ms));
  $('sl-note').textContent = `${r.n_epochs} epochs of ${r.epoch} s${r.hypnogram ? ' · hypnogram' : ' · no hypnogram'}`;
  markDone('sleep');
  renderTable(); redrawAll();
  return r;
}
$('sl-run').onclick = async () => { const b = $('sl-run'); busy(b, true); try { await runSleep(); } catch (e) { toast(String(e.message || e), true); } finally { busy(b, false); } };

const hrs = (s) => s / 3600;
const tfmt = (v) => { const h = Math.floor(v), m = Math.round((v - h) * 60); return `${h}:${String(m).padStart(2, '0')}`; };

// --------------------------------------------------------------- table
function renderTable() {
  if (!SL.r) { $('sl-table').innerHTML = table(['', 'value'], fmRows()); return; }
  const r = SL.r, st = r.stats, rows = [];
  if (st) {
    rows.push(['time in bed', `${st.tib_min.toFixed(1)} min`], ['total sleep time', `${st.tst_min.toFixed(1)} min`], ['sleep efficiency', `${st.se_pct.toFixed(1)} %`],
      ['sleep onset latency', `${st.sol_min.toFixed(1)} min`], ['WASO', `${st.waso_min.toFixed(1)} min`]);
    STAGES.forEach((s, k) => rows.push([`${s}`, `${st.stage_min[k].toFixed(1)} min${k ? ` · ${st.stage_pct_tst[k].toFixed(1)} % TST` : ''}`]));
    rows.push(['REM latency', isFinite(st.lat_rem_min) ? `${st.lat_rem_min.toFixed(1)} min` : '–']);
  }
  for (const row of fmRows()) rows.push(row);
  for (const c of r.channels) {
    const d = (o) => Object.entries(o).map(([k, v]) => `${k} ${v.toFixed(2)}`).join(' · ');
    rows.push([`<b>${esc(c.name)}</b> spindles`, `${c.spindles.length} · density /min: ${d(c.spindle_density)}`]);
    if (c.spindles.length) {
      const m = (key) => c.spindles.reduce((a, s) => a + s[key], 0) / c.spindles.length;
      rows.push(['', `mean ${m('duration').toFixed(2)} s · ${m('frequency').toFixed(2)} Hz · ${m('amplitude').toFixed(1)} µV`]);
    }
    rows.push([`<b>${esc(c.name)}</b> slow waves`, `${c.slow_waves.length} · density /min: ${d(c.sw_density)}`]);
    if (c.slow_waves.length) {
      const m = (key) => c.slow_waves.reduce((a, s) => a + s[key], 0) / c.slow_waves.length;
      rows.push(['', `mean PTP ${m('ptp').toFixed(1)} µV · ${m('frequency').toFixed(2)} Hz · slope ${m('slope').toFixed(0)} µV/s`]);
    }
  }
  $('sl-table').innerHTML = table(['', 'value'], rows);
}

// ------------------------------------------------------------- figures
const chanSel = document.createElement('select');
chanSel.title = 'channel'; chanSel.addEventListener('change', () => bus.set('sleepChan', +chanSel.value, 'sel'));
bus.on('sleepChan', () => redrawAll());
function syncChanSel() { if (SL.r && chanSel.options.length !== SL.r.channels.length) chanSel.innerHTML = SL.r.channels.map((c, i) => `<option value="${i}">${esc(c.name)}</option>`).join(''); chanSel.value = String(chan()); }

const fHyp = new Figure($('f-sl-hyp'), {
  id: 'sleep-hyp', section: 'sleep', title: 'Hypnogram', subtitle: 'stages per epoch · spindles (orange) and slow waves (blue) above', zoom: 'x',
  empty: 'Load an EEG recording (EDF+ with sleep-stage annotations, or load a hypnogram) and run the analysis.',
  ready: () => !!SL.r,
  render(ctx, w, h, f, pal) {
    const r = SL.r, n = r.n_epochs, e = r.epoch;
    const xs = [0, hrs(n * e)];
    const L = P.lines(ctx, w, h, pal, { xs, ys: [[0, 5.2]], colors: ['rgba(0,0,0,0)'], view: f.view, ylim: [-0.5, 5.2], xlabel: 'time (h)', xfmt: tfmt, noy: true });
    if (!L) return null;
    ctx.save(); ctx.beginPath(); ctx.rect(L.x, L.y, L.w, L.h); ctx.clip();
    ctx.fillStyle = pal.dim; ctx.font = `${10 * P.K(pal)}px ${pal.font}`; ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
    [['W', 4], ['REM', 3], ['N1', 2], ['N2', 1], ['N3', 0]].forEach(([s, y]) => ctx.fillText(s, L.x + 3, L.Y(y) - 7));
    if (r.hypnogram) {
      ctx.strokeStyle = pal.fg; ctx.lineWidth = 1.6; ctx.beginPath();
      let started = false;
      r.hypnogram.forEach((c, i) => {
        if (c < 0) { started = false; return; }
        const y = L.Y(STAGE_Y[c]), x0 = L.X(hrs(i * e)), x1 = L.X(hrs((i + 1) * e));
        if (!started) { ctx.moveTo(x0, y); started = true; } else ctx.lineTo(x0, y);
        ctx.lineTo(x1, y);
      });
      ctx.stroke();
      r.hypnogram.forEach((c, i) => { if (c === 4) { ctx.fillStyle = 'rgba(250,70,22,0.18)'; ctx.fillRect(L.X(hrs(i * e)), L.Y(3.3), L.X(hrs((i + 1) * e)) - L.X(hrs(i * e)) + 0.5, L.Y(2.7) - L.Y(3.3)); } });
    } else {
      ctx.fillStyle = pal.dim; ctx.textAlign = 'center'; ctx.fillText('no hypnogram: detections run on the whole recording', L.x + L.w / 2, L.Y(2));
    }
    const c = r.channels[chan()];
    if (c) {
      ctx.fillStyle = pal.series[1] || '#FA4616';
      for (const s of c.spindles) ctx.fillRect(L.X(hrs(s.start)), L.Y(5.1), Math.max(1, L.X(hrs(s.end)) - L.X(hrs(s.start))), 5);
      ctx.fillStyle = pal.series[0] || '#0021A5';
      for (const s of c.slow_waves) ctx.fillRect(L.X(hrs(s.start)), L.Y(4.75), Math.max(1, L.X(hrs(s.end)) - L.X(hrs(s.start))), 5);
    }
    ctx.restore();
    return L;
  },
  hover(px, py, f) {
    const L = f.L, r = SL.r; if (!L || !r) return null;
    const t = L.iX(px) * 3600, i = Math.floor(t / r.epoch); if (i < 0 || i >= r.n_epochs) return null;
    const c = r.hypnogram?.[i];
    return { html: `epoch ${i + 1} · ${tfmt(t / 3600)}${c != null && c >= 0 ? ` · <b>${STAGES[c]}</b>` : ''}`, text: '', anchor: { space: 'px', x: px, y: py } };
  },
  csv() { const r = SL.r; return r?.hypnogram && csvRows(['epoch', 'onset_s', 'stage'], r.hypnogram.map((c, i) => [i + 1, i * r.epoch, c >= 0 ? STAGES[c] : 'unscored'])); },
});

const fSpec = new Figure($('f-sl-spec'), {
  id: 'sleep-spec', section: 'sleep', title: 'Spectrogram', subtitle: 'Welch PSD per epoch, mean over channels (dB µV²/Hz)', zoom: 'xy',
  ready: () => !!SL.r?.spectrogram?.length,
  render(ctx, w, h, f, pal) {
    const r = SL.r;
    return P.heatmap(ctx, w, h, pal, { xs: r.spectrogram.map((_, i) => hrs((i + 0.5) * r.epoch)), ys: r.freqs, Z: r.spectrogram, view: f.view, xlabel: 'time (h)', ylabel: 'frequency (Hz)', unit: 'dB', xfmt: tfmt, cmap: 'magma' });
  },
  hover(px, py, f) {
    const L = f.L, r = SL.r; if (!L || !r) return null;
    const i = Math.floor(L.iX(px) * 3600 / r.epoch), fq = L.iY(py);
    const j = r.freqs.findIndex(v => v >= fq); if (i < 0 || i >= r.n_epochs || j < 0) return null;
    return { html: `epoch ${i + 1} · ${r.freqs[j].toFixed(2)} Hz<br><b>${r.spectrogram[i][j].toFixed(1)} dB</b>`, text: '', anchor: { space: 'px', x: px, y: py } };
  },
  csv() { const r = SL.r; return r && csvRows(['epoch', ...r.freqs.map(v => v.toFixed(2))], r.spectrogram.map((row, i) => [i + 1, ...row])); },
});

const fBand = new Figure($('f-sl-band'), {
  id: 'sleep-band', section: 'sleep', title: 'Relative band power', subtitle: 'per epoch, 0.5–30 Hz total', zoom: 'x',
  ready: () => !!SL.r,
  render(ctx, w, h, f, pal) {
    const r = SL.r, xs = r.band_power[0].map((_, i) => hrs((i + 0.5) * r.epoch));
    return P.lines(ctx, w, h, pal, { xs, ys: r.band_power, colors: r.bands.map((_, k) => pal.series[k % pal.series.length]), legend: r.bands, view: f.view, ylim: [0, 1], xlabel: 'time (h)', ylabel: 'relative power', xfmt: tfmt });
  },
  csv() { const r = SL.r; return r && csvRows(['epoch', ...r.bands], r.band_power[0].map((_, i) => [i + 1, ...r.band_power.map(b => b[i])])); },
});

function avgFig(host, id, title, key, half, list) {
  const fig = new Figure(host, {
    id, section: 'sleep', title, subtitle: 'mean broadband EEG time-locked to the events', zoom: 'xy',
    ready: () => !!SL.r?.channels[chan()]?.[list]?.length,
    empty: 'No events detected yet.',
    render(ctx, w, h, f, pal) {
      syncChanSel();
      const c = SL.r.channels[chan()], y = c[key], n = y.length, xs = y.map((_, i) => -half + 2 * half * i / (n - 1));
      return P.lines(ctx, w, h, pal, { xs, ys: [y], colors: [pal.acc], legend: [`${c.name} · n=${c[list].length}`], view: f.view, xlabel: 'time (s)', ylabel: 'µV' });
    },
    csv() { const c = SL.r?.channels[chan()]; if (!c) return null; const y = c[key], n = y.length; return csvRows(['time_s', 'uV'], y.map((v, i) => [(-half + 2 * half * i / (n - 1)).toFixed(4), v])); },
    json() { const c = SL.r?.channels[chan()]; return c && { channel: c.name, events: c[list] }; },
  });
  return fig;
}
// ------------------------------------------------- SleepFM automatic staging
const SFM = { model: false, r: null, info: null };
const STAGE_COL = ['#E9B949', '#7FC8D6', '#3E7CC4', '#1B2F66', '#E4572E']; // W, N1, N2, N3, REM
const MOD = ['EEG/EOG', 'respiration', 'ECG', 'EMG'];
async function sfmChannels() {
  if (!S.info) { $('sfm-chans').innerHTML = ''; return; }
  if (SFM.info === S.info && $('sfm-chans').childElementCount) return;
  const r = await eng.json('sleepfm_channels', []);
  SFM.info = S.info;
  $('sfm-chans').innerHTML = r.channels.map((c, i) => `<span title="${esc(c.type)}${c.bad ? ' · bad' : ''}">${esc(c.name)}</span><select data-ch="${esc(c.name)}">` +
    ['not used', ...MOD].map((m, k) => `<option value="${k - 1}"${k - 1 === c.modality ? ' selected' : ''}>${m}</option>`).join('') + '</select>').join('');
}
document.querySelectorAll('nav#steps button[data-view=sleep]').forEach(b => b.addEventListener('click', () => sfmChannels().catch(() => { })));
function sfmRequest() {
  return {
    assign: [...$('sfm-chans').querySelectorAll('select')].map(s => [s.dataset.ch, +s.value]),
    use_as_hypnogram: $('sfm-use').checked, ablation: $('sfm-abl').checked,
    tmin: 3600 * (+$('sfm-tmin').value || 0), tmax: 3600 * (+$('sfm-tmax').value || 0),
  };
}
const sfmProgress = (msg, f) => { $('sfm-out').innerHTML = `<span class="kv">${esc(msg)}</span><div class="pbar"><i style="width:${(100 * Math.min(1, f || 0)).toFixed(1)}%"></i></div>`; };
export async function runSleepFm(req) {
  if (!S.info) throw new Error('load a sleep recording (EDF) first');
  await sfmChannels();
  if (!SFM.model) {
    const spec = { id: 'sleepfm', kind: 'sleepfm', repo: 'braindecode/SleepFMStager', revision: 'e75a1832d4b01131cf4b72e66b82d686f939a08e', file: 'model.safetensors', size: 26383332 };
    await job('SleepFM stager', () => eng.json('bo_load', [JSON.stringify(spec)], sfmProgress));
    SFM.model = true;
  }
  req = req || sfmRequest();
  const r = await job('SleepFM staging', () => eng.json('sleepfm_stage', [JSON.stringify(req)], sfmProgress));
  SFM.r = r; record('sleepfm', { req });
  const a = r.agreement;
  $('sfm-out').innerHTML = kv('staged', `${r.n_epochs} epochs (${((r.t1 - r.t0) / 3600).toFixed(1)} h)`) + kv('modalities', r.modalities.filter(m => m.channels.length).map(m => `${m.modality} ${m.channels.length}`).join(' · ')) +
    (a ? kv('vs scored', `κ ${a.kappa.toFixed(2)} · accuracy ${pct(a.accuracy)} · macro F1 ${a.macro_f1.toFixed(2)}`) : '') + kv('time', fmtMs(r.ms)) +
    r.notes.map(n => `<div class="hint">${esc(n)}</div>`).join('');
  toast(`SleepFM: ${r.n_epochs} epochs staged`, 'ok');
  if (req.use_as_hypnogram && SL.r) await runSleep(SL.req); else { renderTable(); redrawAll(); }
  return r;
}
const pct = (v) => `${(100 * v).toFixed(1)} %`;
$('sfm-run').onclick = async () => {
  if (!$('sfm-agree').checked) { toast('Confirm non-commercial research use of the SleepFM weights (CC BY-NC 4.0)', true); return; }
  const b = $('sfm-run'); busy(b, true);
  try { await runSleepFm(); } catch (e) { toast(String(e.message || e), true); $('sfm-out').textContent = String(e.message || e); } finally { busy(b, false); }
};
function fmRows() {
  const r = SFM.r; if (!r) return [];
  const rows = [['<b>SleepFM</b>', `${r.n_epochs} epochs · ${r.modalities.filter(m => m.channels.length).map(m => `${m.modality}: ${m.channels.map(esc).join(', ')}`).join(' · ')}`]];
  const a = r.agreement;
  if (a) {
    rows.push(['agreement with scored', `κ ${a.kappa.toFixed(3)} · accuracy ${pct(a.accuracy)} · macro F1 ${a.macro_f1.toFixed(3)} (${a.n} epochs)`]);
    rows.push(['F1 per stage', STAGES.map((s, k) => `${s} ${a.f1[k] == null ? '–' : a.f1[k].toFixed(2)}`).join(' · ')]);
  }
  const st = r.stats;
  rows.push(['predicted TST · SE', `${st.tst_min.toFixed(1)} min · ${st.se_pct.toFixed(1)} %`], ['predicted stages', STAGES.map((s, k) => `${s} ${st.stage_min[k].toFixed(0)} min`).join(' · ')]);
  for (const x of r.ablation) rows.push([`without ${esc(x.modality)}`, `${pct(x.agreement_with_full)} of epochs unchanged${x.vs_reference ? ` · κ vs scored ${x.vs_reference.kappa.toFixed(3)}` : ''}`]);
  return rows;
}
const fmTime = (r, i) => hrs(r.t0 + i * 30);
const fHd = new Figure($('f-sl-fmhd'), {
  id: 'sleep-fm-hd', section: 'sleep', title: 'SleepFM hypnodensity', subtitle: 'stage probabilities per 30 s epoch · predicted (black) and scored (orange) hypnograms', zoom: 'x',
  empty: 'Stage the night with SleepFM (Automatic staging, left).',
  ready: () => !!SFM.r,
  render(ctx, w, h, f, pal) {
    const r = SFM.r, n = r.n_epochs;
    const L = P.lines(ctx, w, h, pal, { xs: [fmTime(r, 0), fmTime(r, n)], ys: [[0, 1]], colors: ['rgba(0,0,0,0)'], view: f.view, ylim: [0, 2.15], xlabel: 'time (h)', xfmt: tfmt, noy: true });
    if (!L) return null;
    ctx.save(); ctx.beginPath(); ctx.rect(L.x, L.y, L.w, L.h); ctx.clip();
    // stacked probabilities in the lower band [0, 1]
    for (let i = 0; i < n; i++) {
      const x0 = L.X(fmTime(r, i)), x1 = L.X(fmTime(r, i + 1)) + 0.6; let acc = 0;
      for (const k of [3, 2, 1, 4, 0]) { const p = r.epoch_probs[i][k]; ctx.fillStyle = STAGE_COL[k]; ctx.fillRect(x0, L.Y(acc + p), x1 - x0, L.Y(acc) - L.Y(acc + p) + 0.6); acc += p; }
    }
    // hypnograms in the upper band [1.15, 2.1]
    const Yh = (c) => L.Y(1.15 + 0.95 * STAGE_Y[c] / 4);
    const draw = (hyp, col, lw) => { ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.beginPath(); let on = false; hyp.forEach((c, i) => { if (c < 0) { on = false; return; } const y = Yh(c), x0 = L.X(fmTime(r, i)), x1 = L.X(fmTime(r, i + 1)); if (!on) { ctx.moveTo(x0, y); on = true; } else ctx.lineTo(x0, y); ctx.lineTo(x1, y); }); ctx.stroke(); };
    if (r.reference) draw(r.reference, 'rgba(250,70,22,0.85)', 2.4);
    draw(r.hypnogram, pal.fg, 1.2);
    ctx.fillStyle = pal.dim; ctx.font = `${10 * P.K(pal)}px ${pal.font}`; ctx.textBaseline = 'middle'; ctx.textAlign = 'left';
    [['W', 0], ['REM', 4], ['N1', 1], ['N2', 2], ['N3', 3]].forEach(([s, c]) => ctx.fillText(s, L.x + 3, Yh(c)));
    ctx.restore();
    // legend
    let lx = L.x + L.w - 5 * 44 * P.K(pal);
    STAGES.forEach((s, k) => { ctx.fillStyle = STAGE_COL[k]; ctx.fillRect(lx, L.y + L.h + 26 * P.K(pal), 10, 10); ctx.fillStyle = pal.dim; ctx.textBaseline = 'top'; ctx.fillText(s, lx + 13, L.y + L.h + 25 * P.K(pal)); lx += 44 * P.K(pal); });
    return L;
  },
  hover(px, py, f) {
    const L = f.L, r = SFM.r; if (!L || !r) return null;
    const i = Math.floor((L.iX(px) * 3600 - r.t0) / 30); if (i < 0 || i >= r.n_epochs) return null;
    const p = r.epoch_probs[i], c = r.hypnogram[i], ref = r.reference?.[i];
    return { html: `epoch ${r.epoch0 + i + 1} · ${tfmt(fmTime(r, i))}<br>predicted <b>${STAGES[c]}</b>${ref != null && ref >= 0 ? ` · scored <b>${STAGES[ref]}</b>` : ''}<br>${STAGES.map((s, k) => `${s} ${(100 * p[k]).toFixed(0)}%`).join(' · ')}`, text: '', anchor: { space: 'px', x: px, y: py } };
  },
  csv() { const r = SFM.r; return r && csvRows(['epoch', 'onset_s', 'predicted', ...STAGES.map(s => `p_${s}`), 'scored'], r.hypnogram.map((c, i) => [r.epoch0 + i + 1, r.t0 + 30 * i, STAGES[c], ...r.epoch_probs[i].map(v => v.toFixed(4)), r.reference?.[i] >= 0 ? STAGES[r.reference[i]] : ''])); },
});
const fCm = new Figure($('f-sl-fmcm'), {
  id: 'sleep-fm-cm', section: 'sleep', title: 'SleepFM vs scored stages', subtitle: 'confusion matrix, % of each scored stage', zoom: null,
  empty: 'Needs a scored hypnogram (EDF+ sleep-stage annotations or a loaded hypnogram) and a SleepFM run.',
  ready: () => !!SFM.r?.agreement,
  render(ctx, w, h, f, pal) {
    const a = SFM.r.agreement, cm = a.confusion;
    const Z = [0, 1, 2, 3, 4].map(j => [0, 1, 2, 3, 4].map(i => { const s = cm[i].reduce((x, y) => x + y, 0); return s ? 100 * cm[i][j] / s : NaN; }));
    const L = P.heatmap(ctx, w, h, pal, { xs: [0, 1, 2, 3, 4], ys: [0, 1, 2, 3, 4], Z, lo: 0, hi: 100, cmap: 'viridis', unit: '% of scored', xlabel: 'predicted', ylabel: 'scored', xfmt: (v) => STAGES[Math.round(v)] ?? '', yfmt: (v) => STAGES[Math.round(v)] ?? '' });
    if (!L) return null;
    ctx.font = `${11 * P.K(pal)}px ${pal.font}`; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    for (let i = 0; i < 5; i++) for (let j = 0; j < 5; j++) { const v = Z[j][i]; if (!isFinite(v)) continue; ctx.fillStyle = v > 55 ? '#111' : '#fff'; ctx.fillText(`${v.toFixed(0)}`, L.X(j), L.Y(i)); }
    return L;
  },
  csv() { const a = SFM.r?.agreement; return a && csvRows(['scored', ...STAGES.map(s => `predicted_${s}`)], a.confusion.map((row, i) => [STAGES[i], ...row])); },
});
const fMap = new Figure($('f-sl-fmmap'), {
  id: 'sleep-fm-map', section: 'sleep', title: 'Night map (SleepFM features)', subtitle: 'first two principal components of the 30 s staging features, coloured by predicted stage, joined in time', zoom: 'xy',
  empty: 'Stage the night with SleepFM.',
  ready: () => !!SFM.r?.map?.length,
  render(ctx, w, h, f, pal) {
    const m = SFM.r.map, r = SFM.r;
    let x0 = Infinity, x1 = -Infinity; m.forEach(p => { x0 = Math.min(x0, p[0]); x1 = Math.max(x1, p[0]); });
    const L = P.lines(ctx, w, h, pal, { xs: [x0, x1], ys: [[Math.min(...m.map(p => p[1])), Math.max(...m.map(p => p[1]))]], colors: ['rgba(0,0,0,0)'], view: f.view, xlabel: 'PC 1', ylabel: 'PC 2' });
    if (!L) return null;
    ctx.save(); ctx.beginPath(); ctx.rect(L.x, L.y, L.w, L.h); ctx.clip();
    ctx.strokeStyle = pal.mode === 'dark' ? 'rgba(255,255,255,0.10)' : 'rgba(0,0,0,0.10)'; ctx.lineWidth = 0.8; ctx.beginPath();
    m.forEach((p, i) => i ? ctx.lineTo(L.X(p[0]), L.Y(p[1])) : ctx.moveTo(L.X(p[0]), L.Y(p[1]))); ctx.stroke();
    const rr = 2.6 * P.K(pal);
    m.forEach((p, i) => { ctx.fillStyle = STAGE_COL[r.hypnogram[i]]; ctx.beginPath(); ctx.arc(L.X(p[0]), L.Y(p[1]), rr, 0, 2 * Math.PI); ctx.fill(); });
    ctx.restore();
    return L;
  },
  hover(px, py, f) {
    const L = f.L, r = SFM.r; if (!L || !r) return null;
    let best = -1, bd = 100; r.map.forEach((p, i) => { const d = Math.hypot(L.X(p[0]) - px, L.Y(p[1]) - py); if (d < bd) { bd = d; best = i; } });
    if (best < 0 || bd > 8) return null;
    return { html: `epoch ${r.epoch0 + best + 1} · ${tfmt(fmTime(r, best))} · <b>${STAGES[r.hypnogram[best]]}</b>`, text: '', anchor: { space: 'px', x: px, y: py } };
  },
  csv() { const r = SFM.r; return r && csvRows(['epoch', 'pc1', 'pc2', 'predicted'], r.map.map((p, i) => [r.epoch0 + i + 1, p[0], p[1], STAGES[r.hypnogram[i]]])); },
});
export function sleepFmResult() { return SFM.r; }

const fSp = avgFig($('f-sl-sp'), 'sleep-spindle', 'Average spindle', 'spindle_avg', 1, 'spindles');
const fSw = avgFig($('f-sl-sw'), 'sleep-sw', 'Average slow wave', 'sw_avg', 2, 'slow_waves');
fSp.extra.appendChild(chanSel);

function redrawAll() { syncChanSel(); [fHyp, fSpec, fBand, fSp, fSw, fHd, fCm, fMap].forEach(f => f.redraw()); }
export const figs = { fHyp, fSpec, fBand, fSp, fSw, fHd, fCm, fMap };
export function sleepResult() { return SL.r; }
