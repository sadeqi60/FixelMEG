// One panel, two drawings of the same thing: the 3D surface and a flat map of it. A switch in the title bar turns
// one into the other; only the drawing on show is on screen, in the exports and in the report.

export const duos = new Map();

const switchHTML = (face) => `<div class="face-switch" role="group" aria-label="Brain drawing">
  <button type="button" data-face="solid" class="${face === 'solid' ? 'on' : ''}" title="Show the 3D surface">3D</button><button type="button" data-face="flat" class="${face === 'flat' ? 'on' : ''}" title="Show the side views flattened onto the page">Flat</button></div>`;
/** The 3D / Flat switch on its own. `pick(face)` is called with 'solid' or 'flat'. */
export function faceSwitch(face, pick) {
  const t = document.createElement('template'); t.innerHTML = switchHTML(face);
  const el = t.content.firstElementChild;
  el.addEventListener('click', (e) => { e.stopPropagation(); const b = e.target.closest('[data-face]'); if (b) pick(b.dataset.face); });
  el.addEventListener('dblclick', (e) => e.stopPropagation());
  el.show = (f) => el.querySelectorAll('[data-face]').forEach(b => { b.classList.toggle('on', b.dataset.face === f); b.setAttribute('aria-pressed', b.dataset.face === f); });
  el.show(face);
  return el;
}

/**
 * Pair two Figures that share a grid cell. `solid` may be a function that builds the 3D figure the first time it is
 * asked for, so its WebGL context is only created for people who use it. `can()` false hides the switch.
 */
export class Duo {
  constructor(key, { solid, flat, face = 'solid', can = () => true }) {
    this.key = key; this.make = typeof solid === 'function' ? solid : null;
    this.f = { solid: this.make ? null : solid, flat }; this.can = can; this.sw = {}; this.chosen = false;
    for (const k of ['solid', 'flat']) if (this.f[k]) this.adopt(k);
    if (this.make) { // the 3D twin takes its values from the flat map, so it follows every redraw of it
      const redraw = flat.redraw.bind(flat);
      flat.redraw = (...a) => { redraw(...a); if (this._face === 'solid') this.f.solid?.redraw(); };
    }
    this.set(face);
    duos.set(key, this);
  }
  get face() { return this._face; }
  get fig() { return this.f[this._face]; }
  adopt(k) {
    const f = this.f[k], setIn = f.setInReport.bind(f), draw = f.draw.bind(f);
    f.duo = this;
    this.sw[k] = faceSwitch(k, (face) => this.set(face, true));
    f.host.querySelector('.fig-head').insertBefore(this.sw[k], f.host.querySelector('.fig-tools'));
    // leaving the panel out of the report holds for both drawings
    f.setInReport = (on, quiet) => { setIn(on, quiet); const o = this.f[k === 'solid' ? 'flat' : 'solid']; if (o && o.inReport !== !!on) o.setInReport(on, true); };
    f.draw = () => { this.sync(); draw(); };
  }
  sync() { const ok = !!this.can(); for (const s of Object.values(this.sw)) s.hidden = !ok; if (!ok && this._face !== 'flat') this.set('flat'); }
  set(face, byUser = false) {
    if (byUser) this.chosen = true;
    if (face === this._face) return;
    if (face === 'solid' && !this.f.solid) { this.f.solid = this.make(); this.adopt('solid'); if (this.f.flat.inReport === false) this.f.solid.setInReport(false, true); }
    const from = this.fig; this._face = face; const to = this.fig;
    for (const k of ['solid', 'flat']) { const f = this.f[k]; if (!f) continue; f.off = k !== face; f.host.classList.toggle('face-off', f.off); this.sw[k].show(face); }
    // an enlarged panel stays enlarged
    if (from?.host.classList.contains('mag')) { from.host.classList.remove('mag'); to.host.classList.add('mag'); }
    if (byUser) { to.host.classList.add('face-in'); setTimeout(() => to.host.classList.remove('face-in'), 260); }
    to.scene?.resize?.(); if (to.scene) to.scene.dirty = true;
    to.redraw();
    if (byUser) document.dispatchEvent(new CustomEvent('fx-face', { detail: this }));
  }
  /** Until the person picks a drawing, show the one that has something to show. */
  settle() { if (!this.chosen && !this.fig.ready()) { const o = this._face === 'solid' ? 'flat' : 'solid'; if (this.f[o]?.ready()) this.set(o); } }
}
export const pair = (key, o) => new Duo(key, o);
export const duoState = () => Object.fromEntries([...duos].map(([k, d]) => [k, d.face]));
export function restoreDuos(st) { for (const [k, face] of Object.entries(st || {})) duos.get(k)?.set(face, true); }
