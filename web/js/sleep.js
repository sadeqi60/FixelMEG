// Sleep: hypnogram, whole-night spectrogram, band power, spindles and slow
// waves (YASA algorithms in Rust), densities per stage and sleep statistics.
import { $, S, eng, toast, fmtMs, kv, esc, job, busy, markDone, record, table, csvRows } from './core.js';
import * as P from './plots.js';
import { bus, Figure } from './fig.js';
import { palette } from './theme.js';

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
  const r = SL.r, st = r.stats, rows = [];
  if (st) {
    rows.push(['time in bed', `${st.tib_min.toFixed(1)} min`], ['total sleep time', `${st.tst_min.toFixed(1)} min`], ['sleep efficiency', `${st.se_pct.toFixed(1)} %`],
      ['sleep onset latency', `${st.sol_min.toFixed(1)} min`], ['WASO', `${st.waso_min.toFixed(1)} min`]);
    STAGES.forEach((s, k) => rows.push([`${s}`, `${st.stage_min[k].toFixed(1)} min${k ? ` · ${st.stage_pct_tst[k].toFixed(1)} % TST` : ''}`]));
    rows.push(['REM latency', isFinite(st.lat_rem_min) ? `${st.lat_rem_min.toFixed(1)} min` : '–']);
  }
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
const fSp = avgFig($('f-sl-sp'), 'sleep-spindle', 'Average spindle', 'spindle_avg', 1, 'spindles');
const fSw = avgFig($('f-sl-sw'), 'sleep-sw', 'Average slow wave', 'sw_avg', 2, 'slow_waves');
fSp.extra.appendChild(chanSel);

function redrawAll() { syncChanSel(); [fHyp, fSpec, fBand, fSp, fSw].forEach(f => f.redraw()); }
export const figs = { fHyp, fSpec, fBand, fSp, fSw };
export function sleepResult() { return SL.r; }
