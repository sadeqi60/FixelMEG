// UI motion: step changes, panel magnify, cards, toasts, dialogs, annotations
// and loading states. Built on Motion (motion.dev, Web Animations API, so it
// runs on the compositor) plus anime.js for SVG stroke drawing.
//
// Rules: only transform / opacity / clip-path are animated, never canvas
// content or layout properties, so plots keep their frame budget. Everything
// is skipped when the user asks for reduced motion.
import { animate, stagger, spring, anime, createDrawable } from '../vendor/anim.js';

const mq = matchMedia('(prefers-reduced-motion: reduce)');
export const reduced = () => mq.matches || document.documentElement.dataset.motion === 'off';

export const EASE = [0.22, 1, 0.36, 1];             // ease-out-quint, matches --ease in app.css
export const SPRING = { type: spring, visualDuration: 0.34, bounce: 0.18 };
export const SOFT = { type: spring, visualDuration: 0.42, bounce: 0 };

/** Animate when motion is allowed; returns the animation (or null). */
export function move(el, keyframes, opts = {}) {
  if (!el || reduced()) return null;
  try { return animate(el, keyframes, { ease: EASE, duration: 0.3, ...opts }); }
  catch (e) { console.warn('motion', e); return null; }
}
const done = (a) => a ? a.finished.catch(() => { }) : Promise.resolve();
/** Drop the inline styles an animation leaves behind, so CSS stays in charge
 *  (an inline transform would make the panel a containing block for fixed children). */
const clean = (els, props = ['transform', 'opacity']) => els.forEach(e => props.forEach(p => e.style.removeProperty(p)));

// ------------------------------------------------------------------ steps
let viewToken = 0;
/** Reveal a section: header first, then its panels in a short cascade. */
export function enterView(view) {
  if (!view || reduced()) return;
  const tok = ++viewToken;
  const head = view.querySelector(':scope > .sec-head');
  const panels = [...view.querySelectorAll(':scope > .dash > *:not(.mag)')].filter(p => p.offsetParent);
  const vh = innerHeight;
  // panels below the fold just appear, so the cascade never makes anyone wait
  const vis = panels.filter(p => p.getBoundingClientRect().top < vh + 40).slice(0, 14);
  const a1 = move(head, { opacity: [0, 1], transform: ['translateY(-6px)', 'none'] }, { duration: 0.32 });
  const a2 = vis.length ? move(vis, { opacity: [0, 1], transform: ['translateY(12px) scale(.985)', 'none'] },
    { duration: 0.42, delay: stagger(0.035, { startDelay: 0.04 }) }) : null;
  Promise.all([done(a1), done(a2)]).then(() => { if (tok === viewToken) clean([head, ...vis].filter(Boolean)); });
}

/** Controls drawer: slide the new step's controls in. */
export function enterControls(ctl) {
  if (!ctl || reduced()) return;
  const kids = [...ctl.children].slice(0, 10);
  const a = move(kids, { opacity: [0, 1], transform: ['translateX(10px)', 'none'] }, { duration: 0.3, delay: stagger(0.025) });
  done(a).then(() => clean(kids));
}

// Sliding highlight behind the active step in the rail.
let ind = null;
export function initRail(nav) {
  ind = document.createElement('span'); ind.className = 'rail-ind'; ind.setAttribute('aria-hidden', 'true');
  nav.prepend(ind); nav.classList.add('has-ind');
  new ResizeObserver(() => placeRail(false)).observe(nav);
}
export function placeRail(animateIt = true) {
  const nav = ind?.parentElement, b = nav?.querySelector('button.active');
  if (!b) return;
  const y = b.offsetTop, h = b.offsetHeight;
  const from = ind.dataset.y;
  ind.style.height = h + 'px';
  ind.style.transform = `translateY(${y}px)`; ind.dataset.y = y;
  if (animateIt && from != null && +from !== y) {
    move(ind, { transform: [`translateY(${from}px)`, `translateY(${y}px)`] }, SPRING);
    move(b.querySelector('i'), { transform: ['scale(.82)', 'none'] }, { ...SPRING, bounce: 0.45 });
  }
}

/** A step was completed: small pop and a drawn check badge (anime.js). */
export function stepDone(btn) {
  if (!btn || btn.querySelector('.done-badge')) return;
  btn.querySelector('i')?.insertAdjacentHTML('beforeend', '<svg class="done-badge" viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="11"/><path d="M6.5 12.5l3.6 3.6 7.4-8"/></svg>');
  if (reduced()) return;
  const badge = btn.querySelector('.done-badge');
  move(badge, { transform: ['scale(0)', 'none'] }, { ...SPRING, bounce: 0.5 });
  try { anime(createDrawable(badge.querySelector('path')), { draw: ['0 0', '0 1'], duration: 420, delay: 140, ease: 'outQuad' }); } catch (e) { }
}

// ---------------------------------------------------------------- magnify
/** FLIP: the panel jumps to its new box at once (so canvases resize and redraw
 *  a single time) and a transform carries it there visually. */
export function flip(el, first, after) {
  if (reduced()) return;
  const last = el.getBoundingClientRect();
  if (!first.width || !last.width) return;
  const sx = first.width / last.width, sy = first.height / last.height;
  const dx = first.left - last.left, dy = first.top - last.top;
  if (Math.abs(dx) < 1 && Math.abs(dy) < 1 && Math.abs(sx - 1) < 0.01 && Math.abs(sy - 1) < 0.01) return;
  el.classList.add('flipping');
  el.style.transformOrigin = '0 0';
  const a = move(el, { transform: [`translate(${dx}px, ${dy}px) scale(${sx}, ${sy})`, 'none'] }, SOFT);
  done(a).then(() => { el.classList.remove('flipping'); clean([el], ['transform', 'transform-origin']); after?.(); });
}
/** Siblings fade back in after a panel is restored. */
export function revealSiblings(panel) {
  const sibs = [...(panel.parentElement?.children || [])].filter(s => s !== panel && s.offsetParent);
  const a = move(sibs, { opacity: [0, 1] }, { duration: 0.28, delay: 0.08 });
  done(a).then(() => clean(sibs, ['opacity']));
}

// ------------------------------------------------------- toasts and dialog
export function toastIn(el) {
  move(el, { opacity: [0, 1], transform: ['translateX(28px) scale(.96)', 'none'] }, SPRING);
}
export function toastOut(el) {
  if (reduced() || !el.isConnected) return el.remove();
  done(move(el, { opacity: 0, transform: 'translateX(18px) scale(.97)' }, { duration: 0.22 })).then(() => el.remove());
}

let modalTok = 0;
export function modalIn(m) {
  ++modalTok;
  move(m, { opacity: [0, 1] }, { duration: 0.2 });
  move(m.firstElementChild, { opacity: [0, 1], transform: ['translateY(10px) scale(.965)', 'none'] }, SPRING);
}
export function modalOut(m, hide) {
  if (reduced()) return hide();
  const tok = ++modalTok;
  move(m.firstElementChild, { opacity: 0, transform: 'translateY(6px) scale(.98)' }, { duration: 0.16 });
  done(move(m, { opacity: 0 }, { duration: 0.18 })).then(() => {
    if (tok !== modalTok) return;            // reopened meanwhile
    hide(); clean([m, m.firstElementChild]);
  });
}

// ------------------------------------------------------------ annotations
export function annoIn(...els) {
  const a = move(els, { opacity: [0, 1], transform: ['scale(.8)', 'none'] }, { ...SPRING, bounce: 0.3 });
  done(a).then(() => clean(els));
}
export function annoOut(els, then) {
  if (reduced() || !els.length) return then();
  done(move(els, { opacity: 0, transform: 'scale(.85)' }, { duration: 0.15 })).then(then);
}

// ------------------------------------------------------------ tabs, pills
export function paneIn(el) {
  const a = move(el, { opacity: [0, 1], transform: ['translateY(4px)', 'none'] }, { duration: 0.24 });
  done(a).then(() => clean([el]));
}
export function pop(el) { const a = move(el, { transform: ['scale(.9)', 'none'] }, { ...SPRING, bounce: 0.45 }); done(a).then(() => clean([el], ['transform'])); }
export function popAll(els) {
  const a = move(els, { opacity: [0.3, 1], transform: ['scale(.86)', 'none'] }, { ...SPRING, bounce: 0.4, delay: stagger(0.07) });
  done(a).then(() => clean(els));
}

// ----------------------------------------------------------------- activity
// A slim indeterminate bar under the top bar while engine jobs run. It only
// shows for jobs longer than 200 ms, so quick calls (hover, cursor) never flash it.
let active = 0, showT = 0;
export function activity(delta) {
  active = Math.max(0, active + delta);
  const bar = document.body;
  if (active > 0 && !showT && !bar.classList.contains('working')) showT = setTimeout(() => { showT = 0; if (active > 0) bar.classList.add('working'); }, 200);
  if (active === 0) { clearTimeout(showT); showT = 0; bar.classList.remove('working'); }
}

// ------------------------------------------------------------------- theme
/** Theme change as a circular reveal from the toggle (View Transitions). */
export function themeSwap(btn, apply) {
  if (reduced() || !document.startViewTransition) return apply();
  const r = btn.getBoundingClientRect(), x = r.left + r.width / 2, y = r.top + r.height / 2;
  const rad = Math.hypot(Math.max(x, innerWidth - x), Math.max(y, innerHeight - y));
  document.documentElement.classList.add('vt-theme');
  const vt = document.startViewTransition(apply);
  vt.ready.then(() => document.documentElement.animate(
    { clipPath: [`circle(0px at ${x}px ${y}px)`, `circle(${rad}px at ${x}px ${y}px)`] },
    { duration: 560, easing: 'cubic-bezier(.22,1,.36,1)', pseudoElement: '::view-transition-new(root)' })).catch(() => { });
  vt.finished.finally(() => document.documentElement.classList.remove('vt-theme'));
}

// -------------------------------------------------------------------- logo
export function drawLogo() {
  const path = document.querySelector('.brand .logo path');
  if (!path || reduced()) return;
  try {
    anime(createDrawable(path), { draw: ['0 0', '0 1'], duration: 1300, ease: 'inOutQuad', delay: 150 });
    move(document.querySelector('.brand .logo circle'), { opacity: [0, 1], transform: ['rotate(-90deg) scale(.7)', 'none'] }, { duration: 0.9, delay: 0.05 });
  } catch (e) { }
}
