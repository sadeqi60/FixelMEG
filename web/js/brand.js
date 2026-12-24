// The FixelMEG identity, the twin of FixelLead's (its brand.js): same construction, same letter shapes, same colors.
//
// FixelLead's mark is a phi whose ring is the head seen from above and whose stem is a DBS lead. Here the stem is a
// recorded field: a flat trace that enters the head at 16 degrees and carries one evoked deflection, in orange.
//
// Shapes are lists of absolute M/L/C/Z commands, so the screen, SVG files, canvas and PDF all draw the same thing.

export const BRAND = {
  name: "FixelMEG",
  accent: "#FA4616",
  ink: "#171717",
  paper: "#ffffff",
  night: "#141415",
};

const rad = (d) => (d * Math.PI) / 180;

/** Cubic segments for a circular arc from a0 to a1 degrees (y points down). Starts from the current point. */
export function arcTo(cx, cy, r, a0, a1) {
  const n = Math.max(1, Math.ceil(Math.abs(a1 - a0) / 60)), step = rad((a1 - a0) / n), k = (4 / 3) * Math.tan(step / 4) * r;
  const out = [];
  for (let i = 0; i < n; i++) {
    const s = rad(a0) + i * step, e = s + step;
    out.push(["C",
      cx + r * Math.cos(s) - k * Math.sin(s), cy + r * Math.sin(s) + k * Math.cos(s),
      cx + r * Math.cos(e) + k * Math.sin(e), cy + r * Math.sin(e) - k * Math.cos(e),
      cx + r * Math.cos(e), cy + r * Math.sin(e)]);
  }
  return out;
}

export function transform(cmds, { scale = 1, x = 0, y = 0, rotate = 0, cx = 0, cy = 0 } = {}) {
  const c = Math.cos(rad(rotate)), s = Math.sin(rad(rotate));
  return cmds.map(([op, ...p]) => {
    const q = [op];
    for (let i = 0; i < p.length; i += 2) {
      const dx = p[i] - cx, dy = p[i + 1] - cy;
      q.push((cx + dx * c - dy * s) * scale + x, (cy + dx * s + dy * c) * scale + y);
    }
    return q;
  });
}

const rect = (x0, y0, x1, y1) => [["M", x0, y0], ["L", x1, y0], ["L", x1, y1], ["L", x0, y1], ["Z"]];
const poly = (...pts) => [...pts.map((p, i) => [i ? "L" : "M", ...p]), ["Z"]];

/** Outline of a polyline of width w, with mitred joins. */
function stroke(pts, w) {
  const h = w / 2, side = (s) => pts.map((p, i) => {
    const dir = (a, b) => { const d = Math.hypot(b[0] - a[0], b[1] - a[1]); return [(b[0] - a[0]) / d, (b[1] - a[1]) / d]; };
    const d0 = i ? dir(pts[i - 1], p) : dir(p, pts[i + 1]), d1 = i < pts.length - 1 ? dir(p, pts[i + 1]) : d0;
    const n0 = [-d0[1], d0[0]], n1 = [-d1[1], d1[0]], m = [n0[0] + n1[0], n0[1] + n1[1]], k = (2 * h * s) / (m[0] * m[0] + m[1] * m[1]);
    return [p[0] + m[0] * k, p[1] + m[1] * k];
  });
  return poly(...side(1), ...side(-1).reverse());
}

function buildMark(small) {
  const c = 32, w = small ? 7.4 : 6.6, t = small ? 6.6 : 5.6, r = 18, gap = small ? 6.4 : 5.2;
  const ro = r + w / 2, ri = r - w / 2;
  const ao = (Math.asin(gap / ro) * 180) / Math.PI, ai = (Math.asin(gap / ri) * 180) / Math.PI;
  const at = (R, a) => [c + R * Math.cos(rad(a)), c + R * Math.sin(rad(a))];
  const side = (flip) => {
    const o = flip ? 180 : 0;
    return [
      ["M", ...at(ro, o - 90 + ao)], ...arcTo(c, c, ro, o - 90 + ao, o + 90 - ao),
      ["L", ...at(ri, o + 90 - ai)], ...arcTo(c, c, ri, o + 90 - ai, o - 90 + ai), ["Z"],
    ];
  };
  // one cycle of a windowed sine along the stem, sampled finely enough to print smoothly
  const a = small ? 8.6 : 9.2, y0 = small ? 20.5 : 19.6, y1 = 64 - y0, g = small ? 2.4 : 2, n = 28;
  const wave = Array.from({ length: n + 1 }, (_, i) => {
    const u = i / n;
    return [c - a * Math.sin(2 * Math.PI * u) * Math.sin(Math.PI * u) ** 0.6, y0 + (y1 - y0) * u];
  });
  const shapes = [side(false), side(true)].map((cmds) => ({ cmds, role: "ink" }));
  shapes.push({ cmds: rect(c - t / 2, 1.5, c + t / 2, y0 - g), role: "ink" });
  shapes.push({ cmds: stroke(wave, small ? 5.4 : 4.6), role: "accent" });
  shapes.push({ cmds: rect(c - t / 2, y1 + g, c + t / 2, 62.5), role: "ink" });
  return shapes.map((s) => ({ ...s, cmds: transform(s.cmds, { rotate: 16, cx: c, cy: c }) }));
}

/** 64 x 64 box. The small drawing has thicker parts, for sizes under about 28 px. */
export const MARK = buildMark(false);
export const MARK_SMALL = buildMark(true);

/** Wordmark. Baseline at y = 0, cap height 148, letters above it have negative y. */
export const WORDMARK = (() => {
  const W = 17, h = W / 2, C = 148, X = 104, r = X / 2 - h, cy = -X / 2;
  const k = 21.5;
  // the G: a round bowl open to the upper right, with its bar
  const G = () => {
    const R = C / 2, cx = R, y = -C / 2, at = (q, d) => [cx + q * Math.cos(rad(d)), y + q * Math.sin(rad(d))], a = -318;
    return [
      [["M", ...at(R, 0)], ...arcTo(cx, y, R, 0, -a), ["L", ...at(R - W, -a)], ...arcTo(cx, y, R - W, -a, 0), ["Z"]],
      rect(cx + 6, y - h, 2 * R, y + h),
    ];
  };
  const letters = [
    [[poly([0, 0], [0, -C], [82, -C], [82, -C + W], [W, -C + W], [W, -C / 2 - h - 2], [71, -C / 2 - h - 2], [71, -C / 2 + h - 2], [W, -C / 2 + h - 2], [W, 0])], 82, 17],
    [[rect(0, -X, W, 0), rect(0, -C, W, -C + W * 1.25)], W, 14],
    [[poly([0, -X], [k, -X], [46, cy - 15], [92 - k, -X], [92, -X], [58.5, cy], [92, 0], [92 - k, 0], [46, cy + 15], [k, 0], [0, 0], [33.5, cy])], 92, 11],
    [null, X, 18],
    [[rect(0, -C - 6, W, 0)], W, 27],
    [[poly([0, 0], [0, -C], [18, -C], [66, -62], [114, -C], [132, -C], [132, 0], [132 - W, 0], [132 - W, -C + 31], [66, -32], [W, -C + 31], [W, 0])], 132, 27],
    [[poly([0, 0], [0, -C], [84, -C], [84, -C + W], [W, -C + W], [W, -C / 2 - h - 2], [74, -C / 2 - h - 2], [74, -C / 2 + h - 2], [W, -C / 2 + h - 2], [W, -W], [84, -W], [84, 0])], 84, 18],
    [G(), C, 0],
  ];
  // the e: an open ring and its bar
  const openRing = () => {
    const cx = h + r, at = (R, d) => [cx + R * Math.cos(rad(d)), cy + R * Math.sin(rad(d))], a = -322;
    return [["M", ...at(r + h, 0)], ...arcTo(cx, cy, r + h, 0, a), ["L", ...at(r - h, a)], ...arcTo(cx, cy, r - h, a, 0), ["Z"]];
  };
  const shapes = [];
  let x = 0;
  letters.forEach(([parts, w, gap], i) => {
    (parts || [openRing(), rect(h, cy - h, X, cy + h)]).forEach((cmds, j) =>
      shapes.push({ cmds: transform(cmds, { x }), role: i === 1 && j === 1 ? "accent" : "ink" }));
    x += w + gap;
  });
  return { shapes, width: x, cap: C, ascent: C + 6 };
})();

/** Mark and wordmark side by side. Returns shapes in a box of the given height, plus the width. */
export function lockup(height, small = false) {
  const k = height / 64, wk = (height * 0.5) / WORDMARK.cap, x = height * 0.93;
  return {
    shapes: [
      ...(small ? MARK_SMALL : MARK).map((s) => ({ role: s.role, cmds: transform(s.cmds, { scale: k }) })),
      ...WORDMARK.shapes.map((s) => ({ role: s.role, cmds: transform(s.cmds, { scale: wk, x, y: height * 0.75 }) })),
    ],
    width: x + WORDMARK.width * wk,
    height,
  };
}

const f = (v) => +v.toFixed(3);
export const pathData = (cmds) => cmds.map(([op, ...p]) => op + p.map(f).join(" ")).join("");

export function shapesToSVG(shapes, ink = "currentColor", accent = BRAND.accent) {
  return shapes.map((s) => `<path d="${pathData(s.cmds)}" fill="${s.role === "accent" ? accent : ink}"/>`).join("");
}

export function markSVG(size, { small = size < 28, cls = "", ink, accent } = {}) {
  return `<svg xmlns="http://www.w3.org/2000/svg" class="${cls}" width="${size}" height="${size}" viewBox="0 0 64 64" aria-hidden="true">${shapesToSVG(small ? MARK_SMALL : MARK, ink, accent)}</svg>`;
}

export function lockupSVG(height, { small = height < 28, cls = "", ink, label = true } = {}) {
  const l = lockup(height, small);
  return `<svg xmlns="http://www.w3.org/2000/svg" class="${cls}" width="${Math.ceil(l.width)}" height="${height}" viewBox="0 0 ${Math.ceil(l.width)} ${height}" ${label ? `role="img" aria-label="${BRAND.name}"` : 'aria-hidden="true"'}>${shapesToSVG(l.shapes, ink)}</svg>`;
}
