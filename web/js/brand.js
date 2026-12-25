// The FixelFellow identity: two f's that share one crossbar, and the crossbar is a recorded field, in orange. On screen
// the trace travels; in files, in print and for people who prefer reduced motion it stands still.
//
// Shapes are lists of absolute M/L/C/Z commands, so the screen, SVG files, canvas and PDF all draw the same thing.

export const BRAND = {
  name: "FixelFellow",
  accent: "#FA4616",
  ink: "#171717",
  paper: "#ffffff",
  night: "#141415",
};

function transform(cmds, { scale = 1, x = 0, y = 0 } = {}) {
  return cmds.map(([op, ...p]) => [op, ...p.map((v, i) => v * scale + (i % 2 ? y : x))]);
}

/** One f: a stem that bends into a hook of a quarter circle. (x, top) is the outer corner of the bend. */
function letterF(x, top, bottom, t, r, tip) {
  const k = 0.5523, R = r + t;
  return [
    ["M", x, bottom], ["L", x, top + R], ["C", x, top + R - k * R, x + R - k * R, top, x + R, top],
    ["L", x + tip, top], ["L", x + tip, top + t], ["L", x + R, top + t],
    ["C", x + R - k * r, top + t, x + t, top + R - k * r, x + t, top + R], ["L", x + t, bottom], ["Z"],
  ];
}

/** The trace as a filled band. `phase` moves the deflection along it; the ends stay on the line. */
function trace(small, phase = 0) {
  const x0 = 3, x1 = 61, y = 33, amp = small ? 6.4 : 6.8, h = small ? 3.5 : 2.9, n = 40, up = [], down = [];
  for (let i = 0; i <= n; i++) {
    const u = i / n, env = Math.sin(Math.PI * u) ** 1.2, a = 2 * Math.PI * (1.5 * u - 0.75 - phase);
    const dy = amp * (env * 1.5 * Math.PI * 2 * Math.cos(a) + 1.2 * Math.PI * Math.sin(Math.PI * u) ** 0.2 * Math.cos(Math.PI * u) * Math.sin(a));
    const px = x0 + (x1 - x0) * u, py = y + amp * env * Math.sin(a), l = Math.hypot(x1 - x0, dy), nx = -dy / l, ny = (x1 - x0) / l;
    up.push([px - nx * h, py - ny * h]); down.push([px + nx * h, py + ny * h]);
  }
  return [...[...up, ...down.reverse()].map((p, i) => [i ? "L" : "M", ...p]), ["Z"]];
}

function buildMark(small) {
  const t = small ? 8 : 7;
  return [
    { cmds: letterF(12.5, 9, 59, t, 5, 18.5), role: "ink" },
    { cmds: letterF(34, 4, 59, t, 6.5, 22), role: "ink" },
    { cmds: trace(small), role: "accent" },
  ];
}

/** 64 x 64 box. The small drawing has thicker parts, for sizes under about 28 px. */
export const MARK = buildMark(false);
export const MARK_SMALL = buildMark(true);

const parse = (d) => [...d.matchAll(/([MLCZ])([^MLCZ]*)/g)].map(([, op, p]) => [op, ...p.trim().split(/\s+/).filter(Boolean).map(Number)]);

/** Wordmark, drawn from Outfit (SIL Open Font License), semibold and light. Baseline at y = 0, cap height 148. */
export const WORDMARK = {
  shapes: [...[
    "M14.6 0L14.6 -147.9L45.4 -147.9L45.4 0ZM37.7 -59.3L37.7 -86.1L112 -86.1L112 -59.3ZM37.7 -121.1L37.7 -147.9L115.4 -147.9L115.4 -121.1Z", // F
    "M130.6 0L130.6 -101.7L160.4 -101.7L160.4 0Z", // i
    "M243.3 0L217.7 -40.3L211.5 -44.7L171.7 -101.7L206.8 -101.7L230.4 -64.5L236.5 -60.5L278.1 0ZM169.7 0L211.2 -58.6L228.3 -39L202.7 0ZM236.9 -44.9L219.7 -64.4L243.3 -101.7L276.2 -101.7Z", // x
    "M334 2.3C323.2 2.3 313.6 -0 305.1 -4.6C296.7 -9.1 290.1 -15.4 285.2 -23.5C280.4 -31.5 277.9 -40.7 277.9 -50.9C277.9 -61 280.3 -70.1 285.1 -78.1C289.8 -86 296.3 -92.4 304.5 -97C312.7 -101.6 321.8 -104 332 -104C341.9 -104 350.6 -101.8 358.2 -97.4C365.8 -93.1 371.8 -87 376.1 -79.4C380.5 -71.7 382.6 -63 382.6 -53.2C382.6 -51.3 382.5 -49.4 382.3 -47.5C382.1 -45.5 381.8 -43.3 381.2 -40.8L294.6 -40.6L294.6 -61.9L368 -62.1L355.5 -53.2C355.3 -59.1 354.3 -64.1 352.5 -68.1C350.7 -72 348.1 -75 344.7 -77.1C341.3 -79.2 337 -80.2 332 -80.2C326.8 -80.2 322.2 -79.1 318.4 -76.7C314.5 -74.3 311.5 -71 309.4 -66.7C307.3 -62.4 306.3 -57.2 306.3 -51.2C306.3 -45.1 307.4 -39.8 309.6 -35.4C311.9 -31 315.1 -27.6 319.2 -25.3C323.3 -22.9 328.2 -21.7 333.9 -21.7C339 -21.7 343.6 -22.6 347.7 -24.3C351.9 -26.1 355.5 -28.7 358.6 -32.2L375.5 -15.2C370.5 -9.5 364.4 -5.1 357.3 -2.2C350.2 0.8 342.4 2.3 334 2.3Z", // e
    "M395 0L395 -152.1L424.9 -152.1L424.9 0Z", // l
    "M454.1 0L454.1 -148.1L471.7 -148.1L471.7 0ZM465.9 -66.1L465.9 -82.2L544.4 -82.2L544.4 -66.1ZM465.9 -132.1L465.9 -148.1L548 -148.1L548 -132.1Z", // F
    "M610.6 2.1C600.5 2.1 591.4 -0.2 583.4 -4.7C575.3 -9.3 569 -15.6 564.3 -23.6C559.6 -31.6 557.3 -40.7 557.3 -50.7C557.3 -60.7 559.6 -69.6 564.1 -77.6C568.7 -85.5 575 -91.8 582.9 -96.4C590.8 -101.1 599.6 -103.4 609.4 -103.4C618.7 -103.4 626.9 -101.3 634 -97C641.1 -92.8 646.7 -87 650.8 -79.5C654.9 -72.1 656.9 -63.6 656.9 -54C656.9 -52.8 656.9 -51.3 656.7 -49.8C656.5 -48.2 656.3 -46.4 655.9 -44.4L569.1 -44.4L569.1 -58.5L646.8 -58.5L640.8 -53.2C640.9 -60.4 639.6 -66.5 637.1 -71.7C634.5 -76.8 630.9 -80.8 626.2 -83.7C621.4 -86.5 615.7 -87.9 609 -87.9C602 -87.9 595.8 -86.4 590.6 -83.3C585.3 -80.2 581.2 -76 578.3 -70.5C575.4 -65.1 573.9 -58.7 573.9 -51.3C573.9 -43.7 575.5 -37.1 578.5 -31.5C581.6 -25.8 585.9 -21.4 591.5 -18.3C597 -15.2 603.5 -13.6 610.9 -13.6C616.8 -13.6 622.2 -14.7 627.3 -16.8C632.3 -19 636.5 -22.1 640 -26.3L650.8 -15.4C646.1 -9.8 640.2 -5.4 633.2 -2.4C626.2 0.6 618.7 2.1 610.6 2.1Z", // e
    "M675.2 0L675.2 -152.4L692 -152.4L692 0Z", // l
    "M717.6 0L717.6 -152.4L734.4 -152.4L734.4 0Z", // l
    "M806.2 2.1C796.3 2.1 787.4 -0.2 779.5 -4.9C771.5 -9.6 765.2 -16 760.6 -24C755.9 -32.1 753.5 -41 753.5 -50.9C753.5 -60.8 755.9 -69.6 760.6 -77.5C765.2 -85.4 771.5 -91.7 779.5 -96.4C787.4 -101 796.3 -103.4 806.2 -103.4C816 -103.4 824.9 -101.1 832.9 -96.4C840.9 -91.8 847.2 -85.5 851.8 -77.6C856.5 -69.6 858.9 -60.8 858.9 -50.9C858.9 -41 856.5 -32 851.8 -24C847.2 -16 840.9 -9.6 832.9 -4.9C824.9 -0.2 816 2.1 806.2 2.1ZM806.2 -14C813 -14 819.1 -15.6 824.4 -18.8C829.8 -22 834 -26.4 837 -32C840 -37.6 841.6 -43.9 841.6 -51C841.6 -58 840 -64.2 836.9 -69.6C833.8 -75.1 829.7 -79.4 824.4 -82.5C819.1 -85.7 813 -87.3 806.2 -87.3C799.4 -87.3 793.4 -85.7 788 -82.5C782.6 -79.4 778.4 -75.1 775.4 -69.6C772.3 -64.2 770.8 -58 770.8 -50.9C770.8 -43.8 772.3 -37.5 775.4 -31.9C778.4 -26.3 782.6 -22 788 -18.8C793.4 -15.6 799.4 -14 806.2 -14Z", // o
    "M903.2 0L863.8 -101.2L881.3 -101.2L911.3 -19.3L905.4 -19.1L935.2 -101.2L945 -101.2L974.8 -19.1L968.9 -19.3L998.9 -101.2L1016.4 -101.2L977 0L967.1 0L936.8 -80.3L943.4 -80.3L913.1 0Z", // w
  ].map((d) => ({ cmds: parse(d), role: "ink" })), {
    cmds: parse("M145.5 -116.9C140.8 -116.9 136.9 -118.5 133.8 -121.7C130.7 -124.9 129.1 -128.9 129.1 -133.6C129.1 -138.3 130.7 -142.2 133.8 -145.4C136.9 -148.7 140.8 -150.3 145.5 -150.3C150.4 -150.3 154.3 -148.7 157.3 -145.4C160.4 -142.2 161.9 -138.3 161.9 -133.6C161.9 -128.9 160.4 -124.9 157.3 -121.7C154.3 -118.5 150.4 -116.9 145.5 -116.9Z"), role: "accent", // the dot of the i
  }],
  width: 1016.4, cap: 148,
};

/** Mark and wordmark side by side. Returns shapes in a box of the given height, plus the width. */
export function lockup(height, small = false) {
  const k = (height / 64) * 0.86, wk = (height * 0.5) / WORDMARK.cap, x = height * 0.98, y = height * 0.07;
  return {
    shapes: [
      ...(small ? MARK_SMALL : MARK).map((s) => ({ ...s, cmds: transform(s.cmds, { scale: k, y }), at: { scale: k, y }, mark: true })),
      ...WORDMARK.shapes.map((s) => ({ ...s, cmds: transform(s.cmds, { scale: wk, x, y: y + 59 * k }) })),
    ],
    width: x + WORDMARK.width * wk,
    height,
  };
}

const f = (v) => +v.toFixed(2);
const pathData = (cmds) => cmds.map(([op, ...p]) => op + p.map(f).join(" ")).join("");

/** The trace over one cycle, as frames of a looping animation. */
function travel(small, at) {
  const n = 16, frames = Array.from({ length: n + 1 }, (_, i) => pathData(transform(trace(small, i / n), at)));
  return `<animate attributeName="d" dur="2.8s" repeatCount="indefinite" values="${frames.join(";")}"/>`;
}
const still = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

function shapesToSVG(shapes, { ink = "currentColor", accent = BRAND.accent, live = false, small = false } = {}) {
  return shapes.map((s) => `<path d="${pathData(s.cmds)}" fill="${s.role === "accent" ? accent : ink}">${live && s.role === "accent" && s.at ? travel(small, s.at) : ""}</path>`).join("");
}

export function markSVG(size, { small = size < 28, cls = "", ink, accent, live = false } = {}) {
  const shapes = (small ? MARK_SMALL : MARK).map((s) => ({ ...s, at: {} }));
  return `<svg xmlns="http://www.w3.org/2000/svg" class="${cls}" width="${size}" height="${size}" viewBox="0 0 64 64" aria-hidden="true">${shapesToSVG(shapes, { ink, accent, small, live: live && !still() })}</svg>`;
}

export function lockupSVG(height, { small = height < 28, cls = "", ink, label = true, live = false } = {}) {
  const l = lockup(height, small);
  return `<svg xmlns="http://www.w3.org/2000/svg" class="${cls}" width="${Math.ceil(l.width)}" height="${height}" viewBox="0 0 ${Math.ceil(l.width)} ${height}" ${label ? `role="img" aria-label="${BRAND.name}"` : 'aria-hidden="true"'}>${shapesToSVG(l.shapes, { ink, small, live: live && !still() })}</svg>`;
}

/** The browser tab icon: the mark on a dark tile, readable on light and dark tab bars. web/favicon.svg is this drawing. */
export function tileSVG(size = 64) {
  const k = 0.86, at = { scale: k, x: 32 - 33.5 * k, y: 32 - 31.5 * k };
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${size}" height="${size}" viewBox="0 0 64 64"><rect width="64" height="64" rx="15" fill="${BRAND.ink}"/>${shapesToSVG(MARK_SMALL.map((s) => ({ ...s, cmds: transform(s.cmds, at) })), { ink: BRAND.paper })}</svg>`;
}
