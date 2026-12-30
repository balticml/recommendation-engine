/*
 * Geometry of the 3D product map: rotation, perspective, fitting, zoom, label placement and
 * hit testing. Pure functions; map units are model.json's `map.q` divided by 127.
 */

/** @typedef {[number, number, number]} Point3 */
/** @typedef {number[]} Orientation  a 3×3 rotation matrix, row by row: map units to view units */
/** @typedef {{ width: number, height: number }} Size  the canvas in CSS pixels */
/** @typedef {{ zoom: number, ox: number, oy: number }} View  zoom on the fitted radius, centre offset in px */
/**
 * @typedef {object} Camera
 * @property {Orientation} orientation  z points at the viewer
 * @property {number} radius  pixels per map unit
 * @property {number} [ox]  centre offset in px
 * @property {number} [oy]
 */

export const CAMERA = 5; // distance of the eye from the centre of the map, in map units
export const ZOOM = [0.6, 6]; // smallest and largest zoom

/** @type {Orientation} */
const IDENTITY = [1, 0, 0, 0, 1, 0, 0, 0, 1];

/**
 * The orientation that turns a point by `yaw` around the vertical axis, then by `pitch`
 * around the horizontal one.
 * @param {number} yaw
 * @param {number} pitch
 * @returns {Orientation}
 */
export function orientation(yaw, pitch) {
  return turn(IDENTITY, yaw, pitch);
}

/**
 * `m` turned further in view space: by `across` radians around the screen's vertical axis (a
 * drag sideways), then by `down` around its horizontal axis (a drag up or down). There is no
 * limit and no gimbal lock: the map turns all the way round in every direction.
 * @param {Orientation} m
 * @param {number} across
 * @param {number} down
 * @returns {Orientation}
 */
export function turn(m, across, down) {
  const [ca, sa, cd, sd] = [Math.cos(across), Math.sin(across), Math.cos(down), Math.sin(down)];
  const r = [ca, 0, sa, sd * sa, cd, -sd * ca, -cd * sa, sd, cd * ca]; // rows of Rx(down) · Ry(across)
  /** @type {number[]} */
  const out = [];
  for (let row = 0; row < 3; row++) {
    for (let col = 0; col < 3; col++) {
      out.push(r[row * 3] * m[col] + r[row * 3 + 1] * m[3 + col] + r[row * 3 + 2] * m[6 + col]);
    }
  }
  return orthonormal(out);
}

/**
 * The rotation nearest to `m` (Gram–Schmidt on its rows), so rounding errors do not pile up
 * over the thousands of small turns of a session.
 * @param {number[]} m
 * @returns {Orientation}
 */
function orthonormal(m) {
  /** @param {number[]} v */
  const unit = (v) => {
    const n = Math.hypot(...v) || 1;
    return v.map((x) => x / n);
  };
  const a = unit(m.slice(0, 3));
  const dot = a[0] * m[3] + a[1] * m[4] + a[2] * m[5];
  const b = unit([m[3] - dot * a[0], m[4] - dot * a[1], m[5] - dot * a[2]]);
  return [...a, ...b, a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

/**
 * A map point in view units.
 * @param {Point3} point
 * @param {Orientation} m
 * @returns {Point3}
 */
export function rotate([x, y, z], m) {
  return [m[0] * x + m[1] * y + m[2] * z, m[3] * x + m[4] * y + m[5] * z, m[6] * x + m[7] * y + m[8] * z];
}

/**
 * Perspective projection to canvas pixels; z points at the viewer.
 * @param {Point3} point
 * @param {Size} size
 * @param {number} [radius]  pixels per map unit
 * @returns {Point3}  [x, y, scale]
 */
export function project([x, y, z], { width, height }, radius = Math.min(width, height) / 3) {
  const scale = CAMERA / (CAMERA - z);
  return [width / 2 + x * scale * radius, height / 2 - y * scale * radius, scale];
}

/**
 * `rotate` + `project` for every point of `pos` ([x, y, z, …]) into `out.screen` ([x, y, …])
 * and `out.depth`, without allocating: it runs on every frame.
 * @param {Float32Array} pos
 * @param {Camera} camera
 * @param {Size} size
 * @param {{ screen: Float32Array, depth: Float32Array }} out
 */
export function projectAll(pos, { orientation: m, radius, ox = 0, oy = 0 }, { width, height }, { screen, depth }) {
  const midX = width / 2 + ox;
  const midY = height / 2 + oy;
  for (let i = 0, j = 0, k = 0; i < pos.length; i += 3, j += 2, k++) {
    const x = pos[i];
    const y = pos[i + 1];
    const z = pos[i + 2];
    const near = m[6] * x + m[7] * y + m[8] * z;
    const s = (CAMERA / (CAMERA - near)) * radius;
    screen[j] = midX + (m[0] * x + m[1] * y + m[2] * z) * s;
    screen[j + 1] = midY - (m[3] * x + m[4] * y + m[5] * z) * s;
    depth[k] = near;
  }
}

/**
 * The distance of the farthest point of `pos` ([x, y, z, …]) from the centre, in map units.
 * @param {Float32Array} pos
 * @returns {number}
 */
export function reach(pos) {
  let far = 0;
  for (let i = 0; i < pos.length; i += 3) far = Math.max(far, Math.hypot(pos[i], pos[i + 1], pos[i + 2]));
  return far;
}

/**
 * Pixels per map unit at which the cloud stays inside the canvas in every orientation: the
 * point farthest from the centre is walked round a half circle in front of the eye.
 * @param {Float32Array} pos
 * @param {Size} size
 * @param {number} [pad]  margin in px
 * @returns {number}
 */
export function fitRadius(pos, { width, height }, pad = 16) {
  const far = reach(pos);
  if (!far) return 1;
  let extent = 0;
  for (let step = 0; step <= 64; step++) {
    const angle = (step * Math.PI) / 64;
    extent = Math.max(extent, (far * Math.sin(angle) * CAMERA) / (CAMERA - far * Math.cos(angle)));
  }
  return Math.max(1, (Math.min(width, height) / 2 - pad) / extent);
}

/**
 * Zoom by `factor` keeping the canvas point (x, y) still; the zoom stays within ZOOM.
 * @param {View} view
 * @param {number} x
 * @param {number} y
 * @param {number} factor
 * @param {Size} size
 * @returns {View}
 */
export function zoomAt(view, x, y, factor, { width, height }) {
  const zoom = Math.min(ZOOM[1], Math.max(ZOOM[0], view.zoom * factor));
  const k = zoom / view.zoom;
  const px = x - width / 2;
  const py = y - height / 2;
  return { zoom, ox: px - (px - view.ox) * k, oy: py - (py - view.oy) * k };
}

/**
 * Place a label `w` pixels wide with its baseline at (x, y), moved inside the canvas. Returns
 * the position and records the label's box in `placed`, or null when it would overlap one.
 * @param {number[][]} placed  boxes as [left, top, right, bottom]
 * @param {number} x
 * @param {number} y
 * @param {number} w
 * @param {Size} size
 * @param {number} [pad]
 * @returns {[number, number] | null}
 */
export function placeLabel(placed, x, y, w, { width, height }, pad = 4) {
  const left = Math.min(Math.max(x, pad), Math.max(pad, width - w - pad));
  const base = Math.min(Math.max(y, 12 + pad), height - pad);
  const box = [left - pad, base - 12, left + w + pad, base + 4];
  if (placed.some((p) => box[0] < p[2] && box[2] > p[0] && box[1] < p[3] && box[3] > p[1])) return null;
  placed.push(box);
  return [left, base];
}

/**
 * Index of the dot nearest to (x, y) within `maxDist` pixels, or -1.
 * @param {Float32Array} points2d  [x0, y0, x1, y1, …]
 * @param {number} x
 * @param {number} y
 * @param {number} maxDist
 * @returns {number}
 */
export function nearestDot(points2d, x, y, maxDist) {
  let best = -1;
  let bestSq = maxDist * maxDist;
  for (let i = 0; i < points2d.length; i += 2) {
    const sq = (points2d[i] - x) ** 2 + (points2d[i + 1] - y) ** 2;
    if (sq <= bestSq) {
      bestSq = sq;
      best = i / 2;
    }
  }
  return best;
}
