// Rich hover tooltips for any element with data-tip (plain text or HTML),
// optional data-tip-title and data-tip-meta (a footer line, e.g. accepted formats).
let box = null, timer = 0, cur = null;

function ensure() {
  if (box) return box;
  box = document.createElement('div'); box.className = 'xtip'; box.setAttribute('role', 'tooltip');
  document.body.appendChild(box);
  return box;
}
function place(el) {
  const b = ensure(), r = el.getBoundingClientRect();
  const t = el.dataset.tipTitle, m = el.dataset.tipMeta;
  b.innerHTML = (t ? `<div class="xtip-t">${t}</div>` : '') + `<div class="xtip-b">${el.dataset.tip}</div>` + (m ? `<div class="xtip-m">${m}</div>` : '');
  b.classList.add('show');
  const bw = b.offsetWidth, bh = b.offsetHeight, vw = innerWidth, vh = innerHeight;
  let x = Math.min(vw - bw - 8, Math.max(8, r.left + r.width / 2 - bw / 2));
  let y = r.bottom + 8; b.dataset.side = 'below';
  if (y + bh > vh - 8) { y = r.top - bh - 8; b.dataset.side = 'above'; }
  b.style.left = x + 'px'; b.style.top = Math.max(8, y) + 'px';
}
function hide() { clearTimeout(timer); cur = null; box?.classList.remove('show'); }

export function initTooltips() {
  document.addEventListener('pointerover', (e) => {
    const el = e.target.closest?.('[data-tip]');
    if (el === cur) return;
    hide();
    if (!el || !el.dataset.tip) return;
    cur = el; timer = setTimeout(() => cur === el && place(el), 260);
  });
  document.addEventListener('pointerdown', hide, true);
  document.addEventListener('scroll', hide, true);
  document.addEventListener('focusin', (e) => { const el = e.target.closest?.('[data-tip]'); if (el) { cur = el; place(el); } });
  document.addEventListener('focusout', hide);
}
