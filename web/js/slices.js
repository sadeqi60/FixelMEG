// Orthogonal slice viewer for the conformed 256^3 LIA volume with label overlay.
const D = 256;
export class Slices {
  constructor(ax, co, sa, onPick) {
    this.t1 = null; this.lab = null; this.cmap = null; this.alpha = 0.55;
    this.cur = [128, 128, 128];
    if (ax) this.attach(ax, co, sa, onPick);
  }
  attach(ax, co, sa, onPick) {
    this.c = { ax, co, sa }; this.onPick = onPick;
    for (const [k, cv] of Object.entries(this.c)) {
      cv.width = D; cv.height = D;
      cv.addEventListener('click', (e) => this.click(k, e));
    }
  }
  setT1(t1) { this.t1 = t1; this.draw(); }
  setLabels(lab, cmap) { this.lab = lab; this.cmap = cmap; this.draw(); }
  // voxel index: i (->Left) + D*(j (->Inferior) + D*k (->Anterior))
  px(k, sx, sy) {
    const [i, j, kk] = this.cur;
    if (k === 'ax') return [D - 1 - sx, j, D - 1 - sy];   // axial: x=R..L flipped (neurological), y=A..P
    if (k === 'co') return [D - 1 - sx, sy, kk];         // coronal: y=S..I
    return [i, sy, D - 1 - sx];                          // sagittal: x=A..P
  }
  click(k, e) {
    const r = this.c[k].getBoundingClientRect();
    const sx = Math.floor((e.clientX - r.left) / r.width * D), sy = Math.floor((e.clientY - r.top) / r.height * D);
    this.cur = this.px(k, sx, sy); this.draw();
    if (this.onPick) this.onPick(this.lab ? this.lab[this.cur[0] + D * (this.cur[1] + D * this.cur[2])] : 0, this.cur);
  }
  draw() {
    if (!this.t1 || !this.c) return;
    const cm = this.cmap, a = this.alpha;
    for (const k of ['ax', 'co', 'sa']) {
      const ctx = this.c[k].getContext('2d'), img = ctx.createImageData(D, D), d = img.data;
      for (let sy = 0; sy < D; sy++) for (let sx = 0; sx < D; sx++) {
        const [i, j, kk] = this.px(k, sx, sy), v = i + D * (j + D * kk), g = this.t1[v], o = (sy * D + sx) * 4;
        let r = g, gg = g, b = g;
        const l = this.lab ? this.lab[v] : 0;
        if (l && cm) { r = (1 - a) * g + a * cm.R[l]; gg = (1 - a) * g + a * cm.G[l]; b = (1 - a) * g + a * cm.B[l]; }
        d[o] = r; d[o + 1] = gg; d[o + 2] = b; d[o + 3] = 255;
      }
      ctx.putImageData(img, 0, 0);
      // crosshair
      ctx.strokeStyle = 'rgba(250,70,22,.75)'; ctx.lineWidth = 1;
      const [i, j, kk] = this.cur;
      const [cx, cy] = k === 'ax' ? [D - 1 - i, D - 1 - kk] : k === 'co' ? [D - 1 - i, j] : [D - 1 - kk, j];
      ctx.beginPath(); ctx.moveTo(cx + 0.5, 0); ctx.lineTo(cx + 0.5, D); ctx.moveTo(0, cy + 0.5); ctx.lineTo(D, cy + 0.5); ctx.stroke();
    }
  }
}
