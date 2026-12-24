// Packs the current subject's surfaces and Desikan-Killiany atlas into the template-brain files. See README.md.
(async () => {
  const S = window.S, A = await import('/js/anat.js');
  const atlas = await A.atlasInfo(0), parts = [];
  let off = 0;
  const push = (arr) => { const u = new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength), at = off; parts.push(u); off += u.length; const pad = (4 - off % 4) % 4; if (pad) { parts.push(new Uint8Array(pad)); off += pad; } return at; };
  const pack = (m) => {
    const nv = m.pos.length / 3, lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    m.pos.forEach((x, k) => { lo[k % 3] = Math.min(lo[k % 3], x); hi[k % 3] = Math.max(hi[k % 3], x); });
    const step = lo.map((l, d) => (hi[d] - l) / 65535);
    const q = Uint16Array.from(m.pos, (x, k) => Math.round((x - lo[k % 3]) / (step[k % 3] || 1)));
    return { nv, nt: m.idx.length / 3, lo, step, pos: push(q), idx: push(nv > 65535 ? Uint32Array.from(m.idx) : Uint16Array.from(m.idx)) };
  };
  // the deep meshes come at full resolution: merge vertices on a coarse grid
  const thin = (m, h = 1.7) => {
    const id = new Map(), sum = [], n = [], to = new Uint32Array(m.pos.length / 3), idx = [];
    for (let v = 0; v < to.length; v++) {
      const p = [0, 1, 2].map(d => m.pos[v * 3 + d]), k = p.map(x => Math.round(x / h)).join();
      if (!id.has(k)) { id.set(k, n.length); n.push(0); sum.push(0, 0, 0); }
      const i = to[v] = id.get(k); n[i]++; p.forEach((x, d) => { sum[i * 3 + d] += x; });
    }
    for (let t = 0; t < m.idx.length; t += 3) { const [a, b, c] = [to[m.idx[t]], to[m.idx[t + 1]], to[m.idx[t + 2]]]; if (a !== b && b !== c && a !== c) idx.push(a, b, c); }
    return { ...m, pos: Float32Array.from(sum, (x, k) => x / n[Math.floor(k / 3)]), idx };
  };
  const out = { space: 'MNI152NLin2009cAsym', atlas: {} };
  for (const k of ['name', 'kind', 'labels', 'colors', 'hemi']) out.atlas[k] = atlas[k];
  out.atlas.centroids = atlas.centroids.map(c => c.map(x => +x.toFixed(1)));
  ['lh', 'rh'].forEach((h, k) => { out[h] = pack(S.surf[h]); out[h].parcel = push(Uint8Array.from(atlas.vp[k], p => p < atlas.labels.length ? p : 255)); });
  out.deep = S.surf.deep.map(d => ({ label: d.label, name: d.name, color: d.color, ...pack(thin(d)) }));
  const save = (name, data) => { const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([data])); a.download = name; a.click(); };
  save('brain.json', JSON.stringify(out)); save('brain.bin', new Blob(parts));
})();
