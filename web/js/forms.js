// Small conveniences for the inspector's forms: every slider shows its value.
const fmt = (v, step) => { const d = (String(step).split('.')[1] || '').length; return (+v).toFixed(Math.min(d, 2)); };

function readout(input) {
  if (input.dataset.val) return;
  input.dataset.val = '1';
  const out = document.createElement('span'); out.className = 'val';
  const show = () => { out.textContent = fmt(input.value, input.step || 1); };
  // values are also set from code (session restore, plot gestures), which fires no event
  const own = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value');
  Object.defineProperty(input, 'value', { configurable: true, get() { return own.get.call(this); }, set(v) { own.set.call(this, v); show(); } });
  input.addEventListener('input', show);
  input.after(out); show();
}

export function initForms() {
  document.querySelectorAll('.form label > input[type=range]').forEach(readout);
}
