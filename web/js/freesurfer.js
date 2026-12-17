// Optional FreeSurfer subject files, parsed in Rust with neuroformats-rs
// (crates/fxcore/src/fsurf.rs): surfaces, curvature / thickness / MGH overlays,
// annotations with their colour tables, and labels. Shown as a 2x2
// lateral/medial view with a region table (ROI colour, size, mean morphometry).
import { $, S, eng, toast, esc, kv, job, record, table } from './core.js';
import { fig3d } from './anat.js';
import { meshFrom, convexity } from './brain3d.js';
import * as P from './plots.js';

S.fs = { items: [], meshes: null };
const FS = S.fs;
const isFsName = (n) => /^(lh|rh)\.|\.(annot|label|mgh|mgz)$/i.test(n.split('/').pop()) && !/\.(nii|nii\.gz|json|txt|dat|log|lta|reg)$/i.test(n) && !/\/mri\//.test(n);
const base = (it) => it.name.split('/').pop().replace(/^(lh|rh)\./i, '').replace(/[.-](lh|rh)\.label$/i, '.label');
const css = (c) => `rgb(${c[0]},${c[1]},${c[2]})`;

export const fFs = fig3d($('f-fs3d'), {
  id: 'fs3d', quad: true, section: 'mri', title: 'FreeSurfer surfaces', subtitle: 'neuroformats-rs', height: 520,
  empty: 'Optional: load FreeSurfer surfaces, curvature/thickness, annotations or labels (Data step or controls).',
  ready: () => !!FS.meshes?.length,
  hover(px, py, fig) {
    if (!FS.meshes) return null;
    const hit = fig.scene.pick(px, py, FS.meshes.map(m => m.mesh)); if (!hit) return null;
    const m = FS.meshes.find(x => x.mesh === hit.object), v = hit.vertex;
    const ov = m.ov, lines = [];
    let html = `<b>${m.hemi === 'lh' ? 'left' : 'right'} ${esc(m.kind)}</b> · vertex ${v}`, text = `${m.hemi} vertex ${v}`;
    if (ov?.kind === 'annot' && ov.vals) {
      const r = ov.vals[v], reg = ov.regions[r];
      if (reg) { html = `<span class="sw" style="background:${css(reg.color)}"></span><b>${esc(reg.name)}</b><br>${html}`; text = `${reg.name}\n${text}`; }
    } else if (ov?.vals) {
      const val = ov.kind === 'label' ? ov.lab.get(v) : ov.vals[v];
      if (val != null) { lines.push(`${esc(base(ov))} <b>${P.fmt(val)}</b>`); text += `\n${base(ov)} ${P.fmt(val)}`; }
      else if (ov.kind === 'label') { lines.push(`outside ${esc(base(ov))}`); }
    }
    const extra = morphAt(m.hemi, v);
    return { html: html + (lines.length ? '<br>' + lines.join('<br>') : '') + extra, text, anchor: { space: '3d', p: hit.point } };
  },
});

function morphAt(hemi, v) {
  const out = [];
  for (const it of FS.items) if (it.hemi === hemi && it.kind === 'values' && it.vals && it.vals.length > v && it !== FS.meshes?.[0]?.ov) out.push(`<span class="dim">${esc(base(it))}</span> ${P.fmt(it.vals[v])}`);
  return out.length ? '<br>' + out.slice(0, 4).join(' · ') : '';
}

// ------------------------------------------------------------------ loading
export async function loadFsFiles(files) {
  const list = files.filter(f => isFsName(f.path || f.name));
  if (!list.length) return toast('No FreeSurfer surface, curv, annot, label or MGH overlay files found', true);
  let n = 0, errs = [];
  await job(`FreeSurfer files (${list.length})`, async () => {
    for (const f of list) {
      const name = (f.path || f.name).split('/').pop();
      // big folders: skip spheres, registration surfaces and volumes
      if (/sphere|\.reg$|seghead|orig\.nofix|\.avg_curv|\.jacobian|\.defect|\.area\.mid/i.test(name)) continue;
      try {
        const buf = new Uint8Array(await (f.file || f).arrayBuffer());
        const r = await eng.json('fs_load', [name, buf], null, [buf.buffer]);
        const old = FS.items.findIndex(x => x.id === r.id); if (old >= 0) FS.items.splice(old, 1);
        if (r.kind !== 'surface') r.vals = await eng.call('fs_values', [r.id]);
        if (r.kind === 'label') { const idx = await eng.call('fs_label_vertices', [r.id]); r.lab = new Map([...idx].map((k, i) => [k, r.vals[i]])); }
        FS.items.push(r); n++;
      } catch (e) { errs.push(`${name}: ${e.message || e}`); }
    }
  });
  record('load_freesurfer', { files: list.map(f => (f.path || f.name)) });
  refreshSelects();
  await paint();
  $('fs-out').innerHTML = kv('files', n) + kv('surfaces', FS.items.filter(x => x.kind === 'surface').length) + kv('overlays', FS.items.filter(x => x.kind !== 'surface').length) + (errs.length ? `<br><span class="note">${errs.slice(0, 4).map(esc).join('<br>')}</span>` : '');
  $('fs-meta') && ($('fs-meta').innerHTML = $('fs-out').innerHTML);
  document.dispatchEvent(new CustomEvent('inputs-changed'));
  toast(`${n} FreeSurfer file${n === 1 ? '' : 's'} read with neuroformats-rs`, 'ok');
}

function refreshSelects() {
  const surfs = [...new Set(FS.items.filter(x => x.kind === 'surface').map(base))];
  const pref = ['inflated', 'pial', 'white', 'smoothwm', 'orig'];
  surfs.sort((a, b) => ((pref.indexOf(a) + 99) % 99) - ((pref.indexOf(b) + 99) % 99));
  const cur = $('fs-surf').value;
  $('fs-surf').innerHTML = surfs.map(k => `<option${k === cur ? ' selected' : ''}>${esc(k)}</option>`).join('');
  const ovs = [...new Set(FS.items.filter(x => x.kind !== 'surface').map(base))];
  const co = $('fs-ov').value;
  const defOv = ovs.find(k => /aparc\.annot$/.test(k)) || ovs.find(k => /annot$/.test(k)) || ovs.find(k => /curv|sulc/.test(k)) || '';
  $('fs-ov').innerHTML = '<option value="">none (curvature shading)</option>' + ovs.map(k => `<option${k === (co || defOv) ? ' selected' : ''}>${esc(k)}</option>`).join('');
  const annots = ovs.filter(k => /annot$/.test(k)), ca = $('fs-annot').value;
  $('fs-annot').innerHTML = annots.length ? annots.map(k => `<option${k === ca ? ' selected' : ''}>${esc(k)}</option>`).join('') : '<option value="">(no annotation loaded)</option>';
}

async function paint() {
  const THREE = await import('three');
  const kind = $('fs-surf').value, ovName = $('fs-ov').value;
  const lo = $('fs-lo').value === '' ? NaN : +$('fs-lo').value, hi = $('fs-hi').value === '' ? NaN : +$('fs-hi').value;
  const grp = new THREE.Group(); FS.meshes = [];
  for (const hemi of ['lh', 'rh']) {
    const sf = FS.items.find(x => x.kind === 'surface' && x.hemi === hemi && base(x) === kind); if (!sf) continue;
    sf.pos ??= await eng.call('fs_positions', [sf.id]); sf.idx ??= await eng.call('fs_faces', [sf.id]);
    const n = sf.pos.length / 3;
    sf.conv ??= convexity(sf.pos, sf.idx);
    const curv = FS.items.find(x => x.hemi === hemi && x.kind === 'values' && /^(curv|sulc)$/.test(base(x)) && x.vals.length === n);
    const shade = (i) => curv ? (curv.vals[i] > 0 ? 0.5 : 0.7) : 0.72 - 0.32 * sf.conv[i];
    const col = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) { const g = shade(i); col[3 * i] = col[3 * i + 1] = col[3 * i + 2] = g; }
    const ov = ovName ? FS.items.find(x => x.kind !== 'surface' && x.hemi === hemi && base(x) === ovName) : null;
    if (ov && ov.kind !== 'label' && ov.n_vertices !== n) toast(`${ov.name}: ${ov.n_vertices} values for a ${n}-vertex surface — not shown`, true);
    else if (ov) {
      const rgb = await eng.call('fs_colors', [ov.id, lo, hi]);
      if (ov.kind === 'label') {
        let k = 0; for (const v of ov.lab.keys()) { if (v < n) for (let d = 0; d < 3; d++) col[3 * v + d] = 0.25 * shade(v) + 0.75 * rgb[3 * k + d] / 255; k++; }
      } else {
        const a = ov.kind === 'annot' ? 0.9 : 0.92;
        for (let i = 0; i < n; i++) {
          if (ov.kind === 'annot' && ov.vals[i] < 0) continue;
          const g = shade(i); for (let d = 0; d < 3; d++) col[3 * i + d] = (1 - a) * g + a * rgb[3 * i + d] / 255;
        }
      }
    }
    const mesh = meshFrom(sf.pos, null, sf.idx, { colors: col, shininess: 20 });
    mesh.userData.hemi = hemi === 'lh' ? 0 : 1;
    grp.add(mesh);
    FS.meshes.push({ mesh, hemi, kind, ov: ov && (ov.kind === 'label' || ov.n_vertices === n) ? ov : null });
  }
  fFs.scene.set('fs', grp);
  if (!fFs._viewed && FS.meshes.length) { fFs.scene.view('lat-l', 380); fFs._viewed = true; }
  fFs.host.querySelector('.fig-title small').textContent = FS.meshes.length ? `${kind}${ovName ? ' · ' + ovName : ''} · neuroformats-rs` : 'neuroformats-rs';
  fFs.redraw();
  renderTable();
}

/** Region table of the chosen annotation: colour, hemisphere, vertices, % of the hemisphere and mean of every loaded value overlay. */
function renderTable() {
  const an = $('fs-annot').value;
  const el = $('fs-table');
  const annots = FS.items.filter(x => x.kind === 'annot' && base(x) === an);
  if (!annots.length) { if (FS.items.length) el.innerHTML = `<p class="hint pad">${FS.items.length} file(s) loaded. Load an .annot to get the region table.</p>`; return; }
  const valNames = [...new Set(FS.items.filter(x => x.kind === 'values').map(base))];
  const rows = [];
  for (const a of annots.sort((x, y) => x.hemi.localeCompare(y.hemi))) {
    const vals = valNames.map(k => FS.items.find(x => x.kind === 'values' && x.hemi === a.hemi && base(x) === k && x.vals.length === a.vals.length));
    const sums = a.regions.map(() => valNames.map(() => [0, 0]));
    for (let i = 0; i < a.vals.length; i++) { const r = a.vals[i]; if (r < 0) continue; vals.forEach((v, j) => { if (v) { sums[r][j][0] += v.vals[i]; sums[r][j][1]++; } }); }
    a.regions.forEach((reg, r) => {
      if (!reg.n) return;
      rows.push([`<span class="sw" style="background:${css(reg.color)}" data-color="${css(reg.color)}"></span>`, esc(reg.name), a.hemi, String(reg.n), (100 * reg.n / a.vals.length).toFixed(1), ...sums[r].map(([s, c]) => c ? P.fmt(s / c) : '–')]);
    });
  }
  el.innerHTML = table(['', 'region', 'hemi', 'vertices', '% hemi', ...valNames.map(k => 'mean ' + esc(k))], rows, { num: [3, 4, ...valNames.map((_, j) => 5 + j)] });
  $('fs-note').textContent = `${an} · ${rows.length} regions · neuroformats-rs`;
}

$('in-fs').addEventListener('change', (e) => { const fs = [...e.target.files].map(f => ({ path: f.name, file: f })); e.target.value = ''; if (fs.length) loadFsFiles(fs).catch(err => toast(String(err.message || err), true)); });
$('in-fs-dir').addEventListener('change', (e) => { const fs = [...e.target.files].map(f => ({ path: f.webkitRelativePath || f.name, file: f })); e.target.value = ''; if (fs.length) loadFsFiles(fs).catch(err => toast(String(err.message || err), true)); });
$('fs-clear').onclick = async () => { await eng.call('fs_clear'); FS.items = []; FS.meshes = null; fFs.scene.set('fs', null); refreshSelects(); fFs.redraw(); $('fs-table').innerHTML = ''; $('fs-out').textContent = ''; document.dispatchEvent(new CustomEvent('inputs-changed')); };
['fs-surf', 'fs-ov'].forEach(id => $(id).addEventListener('change', () => paint()));
['fs-lo', 'fs-hi'].forEach(id => $(id).addEventListener('change', () => paint()));
$('fs-annot').addEventListener('change', renderTable);
