// Theme: University of Florida colours, Nature-style typography, light/dark
// palettes for figures (screen) and a print palette for exports.

export const UF = { orange: '#FA4616', blue: '#0021A5', blueLight: '#4F7BFF', orangeLight: '#FF7A45' };
export const FONT = 'Arimo, "Helvetica Neue", Helvetica, Arial, sans-serif';
export const SERIF = '"Libertinus Serif", "Times New Roman", Georgia, serif';

const lerp = (a, b, t) => a + (b - a) * t;
export function ramp(stops) {
  return (t) => {
    t = Math.max(0, Math.min(1, t));
    const n = stops.length - 1, i = Math.min(n - 1, Math.floor(t * n)), f = t * n - i;
    const a = stops[i], b = stops[i + 1];
    return [lerp(a[0], b[0], f), lerp(a[1], b[1], f), lerp(a[2], b[2], f)];
  };
}
export const cmaps = {
  // diverging UF blue - white - UF orange
  ufdiv: ramp([[0, 18, 92], [0, 33, 165], [86, 120, 210], [176, 194, 236], [246, 246, 246], [253, 196, 170], [250, 120, 70], [250, 70, 22], [150, 36, 0]]),
  // sequential heat: navy -> UF blue -> violet -> UF orange -> gold -> cream
  ufheat: ramp([[8, 14, 52], [0, 33, 165], [104, 52, 160], [212, 52, 90], [250, 70, 22], [255, 160, 60], [255, 226, 150], [255, 250, 230]]),
  rdbu: ramp([[5, 48, 97], [33, 102, 172], [67, 147, 195], [146, 197, 222], [247, 247, 247], [244, 165, 130], [214, 96, 77], [178, 24, 43], [103, 0, 31]]),
  hot: ramp([[20, 0, 0], [120, 10, 10], [220, 60, 10], [255, 160, 20], [255, 240, 120], [255, 255, 255]]),
  viridis: ramp([[68, 1, 84], [72, 40, 120], [62, 74, 137], [49, 104, 142], [38, 130, 142], [31, 158, 137], [53, 183, 121], [109, 205, 89], [180, 222, 44], [253, 231, 37]]),
  magma: ramp([[0, 0, 4], [28, 16, 68], [79, 18, 123], [129, 37, 129], [181, 54, 122], [229, 80, 100], [251, 135, 97], [254, 194, 135], [252, 253, 191]]),
};
export const css = (c, a = 1) => `rgba(${c[0] | 0},${c[1] | 0},${c[2] | 0},${a})`;

export function mode() { return document.documentElement.dataset.theme === 'light' ? 'light' : 'dark'; }

/** Palette for drawing figures. 'print' = white paper (exports, report). */
export function palette(m = mode()) {
  const dark = m === 'dark';
  return {
    mode: m,
    bg: dark ? 'rgba(0,0,0,0)' : 'rgba(255,255,255,0)',
    paper: dark ? '#0d1530' : '#ffffff',
    fg: dark ? '#e9eefb' : '#14182b',
    dim: dark ? '#93a0c4' : '#5a6380',
    grid: dark ? 'rgba(160,180,230,0.10)' : 'rgba(20,30,70,0.08)',
    axis: dark ? 'rgba(180,195,235,0.45)' : 'rgba(20,30,70,0.45)',
    zero: dark ? 'rgba(200,210,240,0.35)' : 'rgba(20,30,70,0.30)',
    acc: UF.orange,
    acc2: dark ? UF.blueLight : UF.blue,
    trace: dark ? 'rgba(120,160,255,0.55)' : 'rgba(0,33,165,0.45)',
    trace2: dark ? 'rgba(255,140,90,0.55)' : 'rgba(250,70,22,0.5)',
    bad: '#e5484d',
    head: dark ? '#dfe6fa' : '#1c2240',
    series: dark
      ? ['#5B8CFF', '#FA4616', '#2BB673', '#F2B705', '#B07CFF', '#22C3D6', '#FF6F91', '#C9D3EE']
      : ['#0021A5', '#FA4616', '#16804A', '#C48A00', '#6A3FB5', '#00838F', '#C2185B', '#3A4060'],
    font: FONT,
    serif: SERIF,
  };
}
export const printPalette = () => ({ ...palette('light'), bg: '#ffffff' });
