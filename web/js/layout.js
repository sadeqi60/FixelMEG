// One-page panel layout: each section is a `.dash` grid that fills the
// window. Clicking a panel's title bar (or its magnify button) enlarges the
// panel to the whole section; clicking again, or pressing Esc, restores it.
import { icon } from './fig.js';
import { flip, revealSiblings } from './motion.js';

const INTERACTIVE = 'button, select, input, textarea, label, a, .fig-extra, .fig-tools, .msel, [contenteditable]';

export function magnify(panel, on = !panel.classList.contains('mag')) {
  const dash = panel.closest('.dash');
  if (!dash) return;
  dash.querySelectorAll(':scope > .mag').forEach(p => p !== panel && setMag(p, false));
  setMag(panel, on);
}
function setMag(p, on) {
  if (p.classList.contains('mag') === on) return;
  const first = p.getBoundingClientRect();
  p.classList.toggle('mag', on);
  flip(p, first);
  if (!on) revealSiblings(p);
  const b = p.querySelector(':scope > .fig-head .mag-btn, :scope > .card-head .mag-btn');
  if (b) { b.title = on ? 'Back to the section layout (Esc)' : 'Magnify this panel'; b.classList.toggle('on', on); }
  // canvases and 3D views follow through their ResizeObservers
  window.dispatchEvent(new Event('resize'));
}

function addButton(panel) {
  const head = panel.querySelector(':scope > .fig-head, :scope > .card-head');
  if (!head || head.querySelector('.mag-btn')) return;
  const b = document.createElement('button');
  b.className = 'tool mag-btn'; b.title = 'Magnify this panel'; b.innerHTML = icon('expand');
  b.addEventListener('click', (e) => { e.stopPropagation(); magnify(panel); });
  const tools = head.querySelector('.fig-tools');
  if (tools) tools.prepend(b); else head.appendChild(b);
}

export function initLayout() {
  const scan = () => document.querySelectorAll('.dash > .fig, .dash > .glass-card').forEach(addButton);
  scan();
  new MutationObserver(scan).observe(document.getElementById('main'), { childList: true, subtree: true });
  document.getElementById('main').addEventListener('click', (e) => {
    const head = e.target.closest('.fig-head, .card-head');
    if (!head || e.target.closest(INTERACTIVE)) return;
    const panel = head.parentElement;
    if (panel?.parentElement?.classList.contains('dash')) magnify(panel);
  });
  document.addEventListener('keydown', (e) => {
    if (e.key !== 'Escape') return;
    const m = document.querySelector('.view.active .dash > .mag');
    if (m) { magnify(m, false); e.preventDefault(); }
  });
}
