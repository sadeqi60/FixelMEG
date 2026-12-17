// Entry point for web/vendor/anim.js: the parts of Motion (motion.dev) and
// anime.js that fixelMEG uses, tree-shaken into one small ES module.
// Motion's mini animate() runs on the Web Animations API, so transforms and
// opacity stay on the compositor and never compete with plot drawing.
// anime.js draws SVG strokes and tweens numbers. Rebuild with build-anim.sh.
export { animate } from 'motion/mini';
export { stagger, spring } from 'motion';
export { animate as anime } from 'animejs/animation';
export { createDrawable } from 'animejs/svg';
