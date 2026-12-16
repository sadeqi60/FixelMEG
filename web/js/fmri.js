// fMRI: BOLD loading, motion correction, smoothing and QC, EPI-to-T1
// registration, first-level GLM with contrasts, resting-state and seed
// connectivity. Numerics in Rust (fxcore fmri.rs, session_fmri.rs), validated
// against nilearn (validation/val_fmri.py).
import { $, S, eng, toast, fmtMs, kv, esc, job, busy, markDone, record, table, csvRows } from './core.js';
import * as P from './plots.js';
import { bus, Figure } from './fig.js';
import { cmaps, css } from './theme.js';

const FM = { info: null, mean: null, overlay: null, overlayName: '', qc: null, carpet: null, glm: null, rest: null, voxel: null, ijk: null };
S.fmri = FM;

// ---------------------------------------------------------------- loading
function parseTsv(txt) {
  const lines = txt.split(/\r?\n/).filter(l => l.trim());
  const head = lines[0].split('\t').map(s => s.trim());
  const col = (n) => head.indexOf(n);
  const [io, id, it, im] = [col('onset'), col('duration'), col('trial_type'), col('modulation')];
  if (io < 0) throw new Error('events.tsv needs an "onset" column');
  return lines.slice(1).map(l => { const c = l.split('\t'); return { onset: +c[io], duration: id >= 0 ? +c[id] || 0 : 0, trial_type: it >= 0 ? (c[it] || 'task').trim() : 'task', modulation: im >= 0 ? (+c[im] || 1) : 1 }; }).filter(e => isFinite(e.onset));
}

export async function loadBold(files, opts = {}) {
  const bold = files.find(f => /\.nii(\.gz)?$/i.test(f.name));
  if (!bold) throw new Error('choose a 4D NIfTI BOLD series (.nii or .nii.gz)');
  const side = files.find(f => /\.json$/i.test(f.name));
  const evf = files.find(f => /events\.tsv$|\.tsv$/i.test(f.name));
  let tr = +$('fm-tr').value || 0;
  if (side) { try { const j = JSON.parse(await side.text()); if (j.RepetitionTime) { tr = +j.RepetitionTime; $('fm-tr').value = tr; } } catch (e) { } }
  const buf = new Uint8Array(await bold.arrayBuffer());
  const r = await job('load BOLD', () => eng.json('fmri_load', [buf, bold.name, tr], null, [buf.buffer]));
  FM.info = { ...r, name: bold.name }; FM.glm = null; FM.rest = null; FM.overlay = null; FM.overlayName = '';
  FM.ijk = r.dims.map(d => Math.floor(d / 2));
  if (!opts.noRecord) record('fmri_load', { file: { name: bold.name, size: bold.size }, tr, companions: [side, evf].filter(Boolean).map(f => ({ name: f.name, size: f.size })) });
  $('fm-meta').innerHTML = kv('series', esc(bold.name)) + kv('grid', `${r.dims.join(' × ')} · ${r.vox.map(v => v.toFixed(1)).join(' × ')} mm`) + kv('volumes', `${r.nt} × ${r.tr} s (${(r.duration / 60).toFixed(1)} min)`) + kv('brain mask', `${r.n_mask} voxels`);
  if (evf) await loadEvents(evf, opts);
  await refreshVolumes(); await refreshQc();
  markDone('fmri');
  return r;
}
export async function loadEvents(file, opts = {}) {
  const ev = parseTsv(await file.text());
  const r = await eng.json('fmri_set_events', [JSON.stringify(ev)]);
  FM.events = ev; FM.conditions = r.conditions;
  if (!opts.noRecord) record('fmri_events', { events: ev, source: file.name });
  $('fm-ev-out').innerHTML = kv('events', `${r.n} · ${r.conditions.map(esc).join(', ')}`);
  if (!$('fm-contrasts').value.trim() && r.conditions.length) {
    $('fm-contrasts').value = r.conditions.map(c => c).join('\n') + (r.conditions.length > 1 ? `\n${r.conditions[0]} - ${r.conditions[1]}` : '');
  }
  redraw();
}
$('in-bold').addEventListener('change', (e) => { const fs = [...e.target.files]; e.target.value = ''; if (fs.length) loadBold(fs).catch(err => toast(String(err.message || err), true)); });
$('in-fm-events').addEventListener('change', (e) => { const f = e.target.files[0]; e.target.value = ''; if (f) loadEvents(f).catch(err => toast(String(err.message || err), true)); });

async function refreshVolumes() {
  FM.mean = await eng.call('fmri_volume', ['mean']);
  const nz = []; for (let i = 0; i < FM.mean.length; i += 7) if (FM.mean[i] > 0) nz.push(FM.mean[i]);
  nz.sort((a, b) => a - b); FM.meanMax = nz[Math.floor(nz.length * 0.98)] || 1;
  if (FM.overlayName) { try { FM.overlay = await eng.call('fmri_volume', [FM.overlayName]); } catch (e) { FM.overlay = null; } }
  redraw();
}
async function refreshQc() {
  FM.qc = await eng.json('fmri_qc', []);
  FM.carpet = await eng.json('fmri_carpet', [300]);
  fMotion.redraw(); fCarpet.redraw();
}

async function runBtn(id, fn) {
  const b = $(id); busy(b, true);
  try { await fn(); } catch (e) { if (!String(e?.message || e).includes('engine')) toast(String(e.message || e), true); } finally { busy(b, false); }
}

export async function runPreprocess(req) {
  const r = await job('fMRI preprocessing', () => eng.json('fmri_preprocess', [JSON.stringify(req)]));
  record('fmri_preprocess', { req });
  FM.glm = null; FM.overlay = null; FM.overlayName = ''; fillMaps([]);
  $('fm-pre-out').innerHTML = kv('steps', esc(r.desc)) + kv('mean FD', `${r.fd_mean.toFixed(3)} mm (max ${r.fd_max.toFixed(2)}, ${r.n_fd_05} > 0.5 mm)`) + kv('motion correction', fmtMs(r.mc_ms)) + kv('total', fmtMs(r.ms));
  await refreshVolumes(); await refreshQc();
  return r;
}
$('fm-pre-run').onclick = () => runBtn('fm-pre-run', () => runPreprocess({ realign: $('fm-realign').checked, smooth_fwhm: +$('fm-fwhm').value || 0, dummy: +$('fm-dummy').value || 0 }));

export async function runCoreg() {
  const r = await job('EPI → T1 registration', () => eng.json('fmri_coreg', []));
  record('fmri_coreg', {});
  const t = r.epi_to_t1;
  $('fm-co-out').innerHTML = kv('NMI', r.nmi.toFixed(4)) + kv('shift', `${[t[0][3], t[1][3], t[2][3]].map(v => v.toFixed(1)).join(', ')} mm`) + (r.tissue_voxels ? kv('GM / WM / CSF voxels', r.tissue_voxels.join(' / ')) : kv('tissue', 'no segmentation yet (run step 4 for WM/CSF signals)')) + kv('time', fmtMs(r.ms));
  FM.coreg = r;
  await refreshQc();
  return r;
}
$('fm-co-run').onclick = () => runBtn('fm-co-run', runCoreg);

const confSel = (id) => [...document.querySelectorAll(`#${id} input:checked`)].map(i => i.value);
export async function runGlm(req) {
  const r = await job('first-level GLM', () => eng.json('fmri_glm', [JSON.stringify(req)]));
  FM.glm = r; record('fmri_glm', { req });
  $('fm-glm-out').innerHTML = kv('design', `${r.names.length} columns × ${r.nt} scans`) + kv('voxels', r.n_vox) + kv('noise model', `${r.noise_model}${r.noise_model === 'ar1' ? ` (mean ρ ${r.mean_ar1.toFixed(2)})` : ''}`) + kv('time', fmtMs(r.ms));
  fillMaps(r.contrasts.map(c => c.name));
  await showMap(r.contrasts[0]?.name);
  if (r.contrasts[0]) { FM.ijk = r.contrasts[0].peak_ijk; await loadVoxel(); }
  fDesign.redraw(); renderTable();
  markDone('fmri');
  return r;
}
$('fm-glm-run').onclick = () => runBtn('fm-glm-run', () => runGlm({
  high_pass: +$('fm-hp').value || 0.01, noise_model: $('fm-noise').value, confounds: confSel('fm-glm-conf'),
  contrasts: $('fm-contrasts').value.split('\n').map(s => s.trim()).filter(Boolean).map(l => { const [a, b] = l.includes(':') ? l.split(':').map(s => s.trim()) : [l, l]; return { name: a, expr: b }; }),
}));

export async function runRest(req) {
  const r = await job(req.seed ? 'seed connectivity' : 'resting-state connectivity', () => eng.json('fmri_rest', [JSON.stringify(req)]));
  record('fmri_rest', { req });
  if (req.seed) {
    fillMaps([...(FM.glm?.contrasts.map(c => c.name) || []), r.map]);
    await showMap(r.map);
    $('fm-rest-out').innerHTML = kv('seed map', esc(r.map)) + kv('confounds', r.confounds.length) + kv('time', fmtMs(r.ms));
  } else {
    FM.rest = r;
    $('fm-rest-out').innerHTML = kv('regions', r.labels.length) + kv('measure', r.kind) + kv('confounds', r.confounds.length) + kv('time', fmtMs(r.ms));
    fConn.view = { x: null, y: null }; fConn.redraw(); renderTable();
  }
  return r;
}
const restReq = () => ({ atlas: +$('fm-atlas').value || 0, kind: $('fm-kind').value, high_pass: +$('fm-rhp').value || 0, low_pass: +$('fm-rlp').value || 0, confounds: confSel('fm-rest-conf') });
$('fm-rest-run').onclick = () => runBtn('fm-rest-run', () => runRest(restReq()));
$('fm-seed-run').onclick = () => runBtn('fm-seed-run', () => runRest({ ...restReq(), seed: FM.ijk }));

function fillMaps(names) {
  const sel = $('fm-map');
  sel.innerHTML = `<option value="">none</option>` + names.map(n => `<option>${esc(n)}</option>`).join('');
}
async function showMap(name) {
  if (name && name !== FM.overlayName) $('fm-thr').value = name.startsWith('seed (') ? '0.3' : '3.1';
  FM.overlayName = name || '';
  $('fm-map').value = FM.overlayName;
  FM.overlay = name ? await eng.call('fmri_volume', [name]) : null;
  fSlices.redraw();
}
$('fm-map').addEventListener('change', () => showMap($('fm-map').value));
['fm-thr', 'fm-alpha'].forEach(id => $(id).addEventListener('input', () => fSlices.redraw()));

async function loadVoxel() {
  if (!FM.info || !FM.ijk) return;
  FM.voxel = await eng.json('fmri_voxel', FM.ijk);
  fTc.redraw(); fSlices.redraw();
}

// ------------------------------------------------------- slice geometry
function orient() {
  // for each world axis (x R, y A, z S) the voxel axis that dominates it and its sign
  const A = FM.info.affine, out = [];
  for (let w = 0; w < 3; w++) {
    let best = 0, bv = 0;
    for (let a = 0; a < 3; a++) if (Math.abs(A[w][a]) > Math.abs(bv)) { bv = A[w][a]; best = a; }
    out.push({ ax: best, sign: Math.sign(bv) || 1 });
  }
  return out;
}
// views: [horizontal world axis, vertical world axis, slice world axis]
const VIEWS = [{ name: 'sagittal', h: 1, v: 2, s: 0 }, { name: 'coronal', h: 0, v: 2, s: 1 }, { name: 'axial', h: 0, v: 1, s: 2 }];
function viewLayout(w, h) {
  const d = FM.info.dims, vx = FM.info.vox, o = orient();
  const ext = (wAx) => d[o[wAx].ax] * vx[o[wAx].ax];
  const gap = 10, top = 22, bottom = 34, H = h - top - bottom;
  // one row of three views, or a 2 x 2 grid (sagittal, coronal / axial), whichever is larger
  const rowW = VIEWS.reduce((a, V) => a + ext(V.h), 0), rowH = Math.max(...VIEWS.map(V => ext(V.v)));
  const s1 = Math.min((w - gap * 4) / rowW, H / rowH);
  const gW = Math.max(ext(1) + ext(0), ext(0)), gH = Math.max(ext(2), ext(2)) + ext(1);
  const s2 = Math.min((w - gap * 3) / gW, (H - gap - 14) / gH);
  const out = [];
  if (s1 >= s2) {
    let x = (w - rowW * s1 - gap * 2) / 2;
    for (const V of VIEWS) { const ww = ext(V.h) * s1, hh = ext(V.v) * s1; out.push({ V, x, y: top + (H - hh) / 2, w: ww, h: hh, o }); x += ww + gap; }
  } else {
    const x0 = (w - (ext(1) + ext(0)) * s2 - gap) / 2;
    out.push({ V: VIEWS[0], x: x0, y: top, w: ext(1) * s2, h: ext(2) * s2, o });
    out.push({ V: VIEWS[1], x: x0 + ext(1) * s2 + gap, y: top, w: ext(0) * s2, h: ext(2) * s2, o });
    out.push({ V: VIEWS[2], x: x0 + (ext(1) * s2 + gap) / 2, y: top + ext(2) * s2 + gap + 14, w: ext(0) * s2, h: ext(1) * s2, o });
  }
  return out;
}
// pixel fraction (u, v in 0..1, v up) in a view -> voxel index triple
function viewToVoxel(r, u, v) {
  const d = FM.info.dims, ijk = FM.ijk.slice();
  const set = (wAx, f) => { const { ax, sign } = r.o[wAx]; const n = d[ax]; let i = Math.floor(f * n); i = Math.max(0, Math.min(n - 1, i)); ijk[ax] = sign > 0 ? i : n - 1 - i; };
  set(r.V.h, u); set(r.V.v, v);
  return ijk;
}
function voxelToView(r, ijk) {
  const d = FM.info.dims;
  const frac = (wAx) => { const { ax, sign } = r.o[wAx]; const i = sign > 0 ? ijk[ax] : d[ax] - 1 - ijk[ax]; return (i + 0.5) / d[ax]; };
  return [frac(r.V.h), frac(r.V.v)];
}
function sliceImage(r, pal) {
  const d = FM.info.dims, [nx, ny] = d;
  const H = d[r.o[r.V.h].ax], Vn = d[r.o[r.V.v].ax];
  const img = new ImageData(H, Vn);
  const thr = +$('fm-thr').value || 0, alpha = +$('fm-alpha').value;
  const ov = FM.overlay, ovMax = FM.ovMax || 8;
  const hot = cmaps.inferno || cmaps.magma, cold = cmaps.viridis;
  for (let py = 0; py < Vn; py++) for (let px = 0; px < H; px++) {
    const ijk = viewToVoxel(r, (px + 0.5) / H, 1 - (py + 0.5) / Vn);
    const idx = ijk[0] + nx * (ijk[1] + ny * ijk[2]);
    const g = Math.min(255, Math.max(0, 255 * FM.mean[idx] / FM.meanMax));
    let c = [g, g, g];
    if (ov) {
      const z = ov[idx];
      if (Math.abs(z) >= thr) {
        const t = Math.min(1, (Math.abs(z) - thr) / Math.max(1e-6, ovMax - thr));
        const col = z > 0 ? cmaps.ufheat ? cmaps.ufheat(0.35 + 0.65 * t) : hot(0.5 + 0.5 * t) : [40 + 60 * (1 - t), 120 + 100 * t, 255];
        c = c.map((v, k) => v * (1 - alpha) + col[k] * alpha);
      }
    }
    const k = (py * H + px) * 4;
    img.data[k] = c[0]; img.data[k + 1] = c[1]; img.data[k + 2] = c[2]; img.data[k + 3] = 255;
  }
  return img;
}

const fSlices = new Figure($('f-fm-slices'), {
  id: 'fmri-slices', section: 'fmri', title: 'Brain maps', subtitle: 'mean EPI with the selected statistical map · click to move the cursor', zoom: 'px',
  empty: 'Load a 4D BOLD series (.nii / .nii.gz) with its events.tsv and JSON sidecar from the controls.',
  ready: () => !!FM.mean && !!FM.info,
  render(ctx, w, h, f, pal) {
    const views = viewLayout(w, h);
    if (FM.overlay) { let m = 0; for (const v of FM.overlay) if (isFinite(v)) m = Math.max(m, Math.abs(v)); FM.ovMax = m; }
    for (const r of views) {
      const img = sliceImage(r, pal);
      const tmp = new OffscreenCanvas(img.width, img.height); tmp.getContext('2d').putImageData(img, 0, 0);
      ctx.save(); ctx.imageSmoothingEnabled = true; ctx.drawImage(tmp, r.x, r.y, r.w, r.h); ctx.restore();
      const [u, v] = voxelToView(r, FM.ijk);
      ctx.strokeStyle = 'rgba(250,70,22,0.85)'; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(r.x + u * r.w, r.y); ctx.lineTo(r.x + u * r.w, r.y + r.h); ctx.moveTo(r.x, r.y + (1 - v) * r.h); ctx.lineTo(r.x + r.w, r.y + (1 - v) * r.h); ctx.stroke();
      ctx.fillStyle = pal.dim; ctx.font = `${10 * P.K(pal)}px ${pal.font}`; ctx.textAlign = 'left'; ctx.textBaseline = 'bottom';
      ctx.fillText(r.V.name, r.x, r.y - 4);
      if (r.V.h === 0) { ctx.textBaseline = 'top'; ctx.fillText('L', r.x + 2, r.y + 2); ctx.textAlign = 'right'; ctx.fillText('R', r.x + r.w - 2, r.y + 2); }
    }
    // status line + colorbar
    const vx = FM.voxel;
    ctx.fillStyle = pal.fg; ctx.font = `${11 * P.K(pal)}px ${pal.font}`; ctx.textAlign = 'left'; ctx.textBaseline = 'alphabetic';
    const mm = vx?.mm ? vx.mm.map(v => v.toFixed(0)).join(', ') : '';
    const zv = vx?.maps?.find(m => m[0] === FM.overlayName);
    ctx.fillText(`voxel ${FM.ijk.join(', ')}${mm ? ` · ${mm} mm` : ''}${zv ? ` · ${FM.overlayName}: z = ${(+zv[1]).toFixed(2)}` : ''}`, 8, h - 10);
    if (FM.overlay) { const thr = +$('fm-thr').value || 0; P.colorbar(ctx, w - 170, h - 22, 150, 7, cmaps.ufheat || cmaps.magma, thr, FM.ovMax || thr + 1, 'z', pal); }
    f.views = views;
    return { kind: 'px' };
  },
  click(px, py, hit, f) {
    const r = (f.views || []).find(r => px >= r.x && px <= r.x + r.w && py >= r.y && py <= r.y + r.h);
    if (!r) return;
    FM.ijk = viewToVoxel(r, (px - r.x) / r.w, 1 - (py - r.y) / r.h);
    loadVoxel();
  },
  hover(px, py, f) {
    const r = (f.views || []).find(r => px >= r.x && px <= r.x + r.w && py >= r.y && py <= r.y + r.h);
    if (!r) return null;
    const ijk = viewToVoxel(r, (px - r.x) / r.w, 1 - (py - r.y) / r.h);
    const [nx, ny] = FM.info.dims, idx = ijk[0] + nx * (ijk[1] + ny * ijk[2]);
    return { html: `voxel ${ijk.join(', ')}${FM.overlay ? `<br><b>z = ${FM.overlay[idx].toFixed(2)}</b>` : ''}`, text: '', anchor: { space: 'px', x: px, y: py } };
  },
});

const fTc = new Figure($('f-fm-tc'), {
  id: 'fmri-voxel', section: 'fmri', title: 'Voxel time course', subtitle: 'percent signal change · model fit after the GLM · shaded: events', zoom: 'x',
  empty: 'Click a voxel in the brain maps.',
  ready: () => !!FM.voxel,
  render(ctx, w, h, f, pal) {
    const v = FM.voxel, tr = FM.info.tr, xs = v.psc.map((_, i) => i * tr);
    const ys = [v.psc], colors = [pal.dim], legend = ['data'];
    if (v.fit) { ys.push(v.fit.map((x, i) => x)); colors.push(pal.acc); legend.push('model'); }
    const conds = FM.conditions || [];
    const bands = (FM.events || []).map(e => ({ x0: e.onset, x1: e.onset + Math.max(e.duration, tr / 2), color: `rgba(${css(pal.series[conds.indexOf(e.trial_type) % pal.series.length]).match(/\d+/g)?.slice(0, 3).join(',') || '0,33,165'},0.13)` }));
    return P.lines(ctx, w, h, pal, { xs, ys, colors, legend, bands, view: f.view, xlabel: 'time (s)', ylabel: '% signal' });
  },
  csv() { const v = FM.voxel; return v && csvRows(['time_s', 'psc', 'fit'], v.psc.map((x, i) => [(i * FM.info.tr).toFixed(2), x, v.fit?.[i] ?? ''])); },
});

const fDesign = new Figure($('f-fm-design'), {
  id: 'fmri-design', section: 'fmri', title: 'Design matrix', subtitle: 'SPM HRF, cosine drifts, confounds (columns scaled)', zoom: 'xy',
  empty: 'Run the GLM to see its design.',
  ready: () => !!FM.glm,
  render(ctx, w, h, f, pal) {
    const g = FM.glm, p = g.names.length, nt = g.nt;
    const Z = g.names.map((_, j) => { let m = 0; for (let t = 0; t < nt; t++) m = Math.max(m, Math.abs(g.design[t * p + j])); return Array.from({ length: nt }, (_, t) => g.design[t * p + j] / (m || 1)); });
    return P.heatmap(ctx, w, h, pal, { xs: g.names.map((_, j) => j), ys: Array.from({ length: nt }, (_, t) => -t * FM.info.tr), Z, view: f.view, xlabel: 'regressor', ylabel: 'time (s)', xfmt: (v) => { const j = Math.round(v); return Math.abs(v - j) < 0.01 && g.names[j] && j < 8 ? g.names[j].slice(0, 8) : ''; }, yfmt: (v) => (-v).toFixed(0), cmap: 'ufdiv', signed: true });
  },
  hover(px, py, f) { const L = f.L, g = FM.glm; if (!L || !g) return null; const j = Math.round(L.iX(px)); return g.names[j] ? { html: `<b>${esc(g.names[j])}</b>`, text: '', anchor: { space: 'px', x: px, y: py } } : null; },
  csv() { const g = FM.glm; if (!g) return null; const p = g.names.length; return csvRows(['scan', ...g.names], Array.from({ length: g.nt }, (_, t) => [t, ...g.design.slice(t * p, (t + 1) * p)])); },
});

const fMotion = new Figure($('f-fm-motion'), {
  id: 'fmri-motion', section: 'fmri', title: 'Head motion', subtitle: 'translations (mm), rotations (°), framewise displacement', zoom: 'x',
  ready: () => !!FM.qc,
  render(ctx, w, h, f, pal) {
    const q = FM.qc, xs = q.fd.map((_, i) => i * q.tr);
    const ys = [0, 1, 2].map(k => q.motion.map(p => p[k])).concat([3, 4, 5].map(k => q.motion.map(p => p[k] * 180 / Math.PI)), [q.fd]);
    return P.lines(ctx, w, h, pal, { xs, ys, colors: [...pal.series.slice(0, 6), pal.fg], legend: ['x', 'y', 'z', 'pitch', 'roll', 'yaw', 'FD'], view: f.view, xlabel: 'time (s)', ylabel: 'mm / °' });
  },
  csv() { const q = FM.qc; return q && csvRows(['time_s', 'trans_x', 'trans_y', 'trans_z', 'rot_x', 'rot_y', 'rot_z', 'fd_mm', 'dvars_pct'], q.motion.map((p, i) => [(i * q.tr).toFixed(2), ...p, q.fd[i], q.dvars[i] ?? ''])); },
});

const fCarpet = new Figure($('f-fm-carpet'), {
  id: 'fmri-carpet', section: 'fmri', title: 'Carpet plot', subtitle: 'z-scored brain voxels (grouped GM / WM / CSF when registered) · DVARS above', zoom: 'x',
  ready: () => !!FM.carpet?.rows?.length,
  render(ctx, w, h, f, pal) {
    const c = FM.carpet, nt = c.nt, tr = c.tr, nr = c.rows.length;
    const Z = Array.from({ length: nt }, (_, t) => c.rows.map(r => r[t]));
    const L = P.heatmap(ctx, w, h, pal, { xs: Array.from({ length: nt }, (_, t) => t * tr), ys: c.rows.map((_, i) => nr - 1 - i), Z, view: f.view, xlabel: 'time (s)', ylabel: 'voxels', yfmt: () => '', lo: -2, hi: 2, cmap: 'ufdiv' });
    if (L && FM.qc?.dvars?.length) {
      const d = FM.qc.dvars, m = Math.max(...d, 1e-9);
      ctx.save(); ctx.beginPath(); ctx.rect(L.x, L.y, L.w, L.h); ctx.clip();
      ctx.strokeStyle = pal.acc; ctx.lineWidth = 1.2; ctx.beginPath();
      d.forEach((v, t) => { const x = L.X(t * tr), y = L.y + 4 + (1 - v / m) * L.h * 0.22; t ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
      ctx.stroke(); ctx.restore();
    }
    return L;
  },
});

const fConn = new Figure($('f-fm-conn'), {
  id: 'fmri-conn', section: 'fmri', title: 'Resting-state connectivity', subtitle: 'atlas regions · Ledoit–Wolf correlation', zoom: 'px',
  empty: 'Register to the T1 and compute region connectivity.',
  ready: () => !!FM.rest,
  render(ctx, w, h, f, pal) {
    const r = FM.rest;
    return P.matrix(ctx, w, h, pal, { M: r.matrix, n: r.labels.length, labels: r.labels, colors: r.colors, view: f.view, cmap: 'ufdiv', caption: `${r.labels.length} regions · ${r.kind}` });
  },
  hover(px, py, f) {
    const L = f.L, r = FM.rest; if (!L || !r) return null;
    const n = r.labels.length, s = L.w, j = Math.floor((px - L.x) / s * (L.c1 - L.c0)) + L.c0, i = Math.floor((py - L.y) / s * (L.r1 - L.r0)) + L.r0;
    if (i < 0 || j < 0 || i >= n || j >= n) return null;
    return { html: `${esc(r.labels[i])} ↔ ${esc(r.labels[j])}<br><b>${r.matrix[i * n + j].toFixed(3)}</b>`, text: '', anchor: { space: 'px', x: px, y: py } };
  },
  csv() { const r = FM.rest; if (!r) return null; const n = r.labels.length; return csvRows(['', ...r.labels], r.labels.map((l, i) => [l, ...r.matrix.slice(i * n, (i + 1) * n)])); },
});

function renderTable() {
  const rows = [];
  if (FM.glm) {
    FM.glm.contrasts.forEach((c, i) => rows.push([`<a href="#" data-peak="${i}" title="peak at ${c.peak_mm.map(v => v.toFixed(0)).join(', ')} mm (click to go there)"><b>${esc(c.name)}</b></a>`, `${c.peak_z.toFixed(2)}`, `${c.n_z31}`]));
  }
  if (FM.rest) {
    const r = FM.rest, n = r.labels.length, pairs = [];
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) pairs.push([r.matrix[i * n + j], i, j]);
    pairs.sort((a, b) => Math.abs(b[0]) - Math.abs(a[0]));
    rows.push(['<b>strongest connections</b>', 'r', '']);
    pairs.slice(0, 8).forEach(([v, i, j]) => rows.push([`${esc(r.labels[i])} ↔ ${esc(r.labels[j])}`, v.toFixed(3), '']));
  }
  $('fm-table').innerHTML = rows.length ? table(['contrast', 'peak z', 'voxels |z| > 3.1'], rows) : '';
  $('fm-note').textContent = FM.info ? `${FM.info.nt} scans · TR ${FM.info.tr} s` : '';
}
$('fm-table').addEventListener('click', async (e) => {
  const i = e.target.closest('[data-peak]')?.dataset.peak; if (i == null) return; e.preventDefault();
  const c = FM.glm.contrasts[+i]; await showMap(c.name); FM.ijk = c.peak_ijk; await loadVoxel();
});

document.addEventListener('fx-atlases', () => fillAtlas());
export function fillAtlas() {
  const sel = $('fm-atlas'); if (!sel) return;
  sel.innerHTML = (S.atlases || []).map((a, i) => `<option value="${i}">${esc(a.name)}</option>`).join('');
}

function redraw() { [fSlices, fTc, fDesign, fMotion, fCarpet, fConn].forEach(f => f.redraw()); renderTable(); }
export const figs = { fSlices, fTc, fDesign, fMotion, fCarpet, fConn };
export function results() { return FM.info && { series: FM.info.name, dims: FM.info.dims, nt: FM.info.nt, tr: FM.info.tr, contrasts: FM.glm?.contrasts.map(c => ({ name: c.name, expr: c.expr, peak_z: c.peak_z, peak_mm: c.peak_mm })), connectivity: FM.rest && { labels: FM.rest.labels, kind: FM.rest.kind } }; }
