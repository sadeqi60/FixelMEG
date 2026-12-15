// Multi-select dropdown: search, All / None / Invert, groups, shift-click
// ranges. Used wherever several options can be chosen at once (channels,
// channel types, conditions, regions, methods, frequency bands, figures).
import { esc } from './core.js';

let openOne = null;
document.addEventListener('pointerdown', (e) => { if (openOne && !openOne.el.contains(e.target)) openOne.close(); });

export class MultiSelect {
  /**
   * el: container (replaces its content). o: { options: [{value, label, group, color}], selected: iterable,
   *   placeholder, onChange(Set), allLabel, max (shown names), single: false }
   */
  constructor(el, o = {}) {
    this.el = el; this.o = o; this.options = []; this.sel = new Set(o.selected || []); this.last = -1;
    el.classList.add('msel');
    el.innerHTML = `<button type="button" class="msel-btn"><span class="msel-txt"></span><svg class="ic" viewBox="0 0 24 24"><path d="M6 9l6 6 6-6"/></svg></button>
      <div class="msel-pop"><div class="msel-tools"><input type="search" placeholder="search…"><button type="button" data-a="all" title="Select all">All</button><button type="button" data-a="none" title="Clear">None</button><button type="button" data-a="inv" title="Invert selection">Invert</button></div><div class="msel-list"></div><div class="msel-foot"></div></div>`;
    this.btn = el.querySelector('.msel-btn'); this.pop = el.querySelector('.msel-pop'); this.list = el.querySelector('.msel-list');
    this.q = el.querySelector('input');
    this.btn.onclick = () => (this.pop.classList.contains('on') ? this.close() : this.open());
    this.q.oninput = () => this.renderList();
    el.querySelector('[data-a=all]').onclick = () => { this.visible().forEach(o => this.sel.add(o.value)); this.changed(); };
    el.querySelector('[data-a=none]').onclick = () => { const v = new Set(this.visible().map(o => o.value)); [...this.sel].forEach(x => v.has(x) && this.sel.delete(x)); this.changed(); };
    el.querySelector('[data-a=inv]').onclick = () => { this.visible().forEach(o => this.sel.has(o.value) ? this.sel.delete(o.value) : this.sel.add(o.value)); this.changed(); };
    this.list.addEventListener('click', (e) => {
      const row = e.target.closest('[data-i]'); if (!row) return;
      const vis = this.visible(), i = +row.dataset.i, v = vis[i].value;
      if (e.target.closest('[data-g]')) return;
      if (e.shiftKey && this.last >= 0) {
        const [a, b] = [Math.min(this.last, i), Math.max(this.last, i)], on = !this.sel.has(v);
        for (let k = a; k <= b; k++) on ? this.sel.add(vis[k].value) : this.sel.delete(vis[k].value);
      } else if (e.altKey || this.o.single) { this.sel = new Set([v]); }
      else this.sel.has(v) ? this.sel.delete(v) : this.sel.add(v);
      this.last = i; this.changed();
    });
    this.list.addEventListener('click', (e) => {
      const g = e.target.closest('[data-g]'); if (!g) return;
      const items = this.visible().filter(o => (o.group || '') === g.dataset.g), all = items.every(o => this.sel.has(o.value));
      items.forEach(o => all ? this.sel.delete(o.value) : this.sel.add(o.value)); this.changed();
    });
    this.setOptions(o.options || []);
  }
  open() { if (openOne && openOne !== this) openOne.close(); openOne = this; this.pop.classList.add('on'); this.renderList(); this.q.focus(); }
  close() { this.pop.classList.remove('on'); if (openOne === this) openOne = null; }
  visible() { const q = this.q.value.trim().toLowerCase(); return q ? this.options.filter(o => (o.label + ' ' + (o.group || '')).toLowerCase().includes(q)) : this.options; }
  setOptions(opts, keep = true) {
    this.options = opts.map(o => typeof o === 'object' ? { ...o, value: o.value ?? o.label, label: String(o.label ?? o.value) } : { value: o, label: String(o) });
    const vals = new Set(this.options.map(o => o.value));
    if (keep) this.sel = new Set([...this.sel].filter(v => vals.has(v))); else this.sel = new Set();
    this.renderBtn(); if (this.pop.classList.contains('on')) this.renderList();
  }
  get value() { return [...this.sel]; }
  set(values, silent = false) { this.sel = new Set(values); this.renderBtn(); this.renderList(); if (!silent) this.o.onChange?.(this.sel); }
  has(v) { return this.sel.has(v); }
  changed() { this.renderBtn(); this.renderList(); this.o.onChange?.(this.sel); }
  renderBtn() {
    const n = this.sel.size, N = this.options.length, t = this.el.querySelector('.msel-txt');
    if (!N) t.textContent = this.o.placeholder || 'nothing to select';
    else if (n === 0) t.textContent = this.o.noneLabel || 'none selected';
    else if (n === N) t.textContent = this.o.allLabel || `all ${N}`;
    else {
      const names = this.options.filter(o => this.sel.has(o.value)).map(o => o.label);
      t.textContent = n <= (this.o.max ?? 2) ? names.join(', ') : `${n} of ${N} selected`;
    }
    this.btn.title = t.textContent;
  }
  renderList() {
    if (!this.pop.classList.contains('on')) return;
    const vis = this.visible(); let g = null, html = '';
    vis.forEach((o, i) => {
      if ((o.group || '') !== g) { g = o.group || ''; if (g) html += `<div class="msel-g" data-g="${esc(g)}">${esc(g)}</div>`; }
      html += `<div class="msel-o${this.sel.has(o.value) ? ' on' : ''}" data-i="${i}"><i></i>${o.color ? `<span class="sw" style="background:${o.color}"></span>` : ''}<span>${esc(o.label)}</span></div>`;
    });
    this.list.innerHTML = html || '<p class="hint">no match</p>';
    this.el.querySelector('.msel-foot').textContent = `${this.sel.size} selected · shift-click: range · alt-click: only`;
  }
}
