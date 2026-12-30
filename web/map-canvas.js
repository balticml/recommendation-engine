/*
 * The 3D product map on a canvas: a slowly turning dot cloud with region labels, the basket and
 * its picks marked. Drag turns it all the way round in any direction, Ctrl (or Cmd) + drag or a
 * two-finger drag moves it, wheel or pinch zooms, a click picks a product.
 */

import {
  fitRadius,
  nearestDot,
  orientation,
  placeLabel,
  project,
  projectAll,
  reach,
  rotate,
  turn,
  zoomAt,
} from "./map-geometry.js";

const TINTS = ["#B9C6CA", "#93A7AE", "#6F8A92"]; // far, middle, near: one grey-teal in three steps
const DOT = [1.3, 1.7, 2.2]; // dot radius per depth step, px
const COLOUR = { basket: "#E3A22A", pick: "#1D5566", ink: "#111111", paper: "#EEF2F3", label: "#444444" };
const TURN_SECONDS = 90; // one automatic turn of the map
const HOVER_PX = 12; // a dot this close to the pointer gets the tooltip
const TAP_PX = HOVER_PX * 1.5; // and this close to a tap, picked: fingers are less precise
const TAP_MAX_MOVE_PX = 6; // a press that moves further is a drag, not a click
const DRAG_RADIANS_PER_PX = 0.008;
const WHEEL_ZOOM_RATE = 0.0015; // zoom factor exp(-deltaY × rate) per wheel event
const MAX_NAMED = 6; // basket items named on the map; a larger basket shows dots only

/**
 * @typedef {object} MapMarks
 * @property {number[]} basket  items in the basket
 * @property {number[]} picks  their suggestions
 * @property {number[][]} links  [basket item, suggestion] pairs, drawn as lines
 */

/**
 * @typedef {object} MapOptions
 * @property {(index: number) => void} onPick  a dot was clicked or tapped
 * @property {(index: number) => string} nameOf  tooltip and label text
 * @property {(index: number) => string} detailOf  the tooltip's second line
 * @property {{ sans: string, mono: string }} fonts  CSS font families for labels
 */

/**
 * The map on `canvas`, with `tip` as its tooltip (two spans: name, detail). It draws only
 * while it turns or after something changed.
 * @param {HTMLCanvasElement} canvas
 * @param {HTMLElement} tip
 * @param {MapOptions} options
 * @returns {{
 *   setData: (map: { q: number[][], clusters: { label: string, center: number[] }[] }) => void,
 *   setMarks: (marks: MapMarks) => void,
 *   zoomBy: (factor: number, x?: number, y?: number) => void,
 *   resetView: () => void,
 * }}
 */
export function createMap(canvas, tip, { onPick, nameOf, detailOf, fonts }) {
  const ctx = canvas.getContext("2d");
  const still = typeof matchMedia === "function" && matchMedia("(prefers-reduced-motion: reduce)").matches;
  let pos = null; // Float32Array [x, y, z, …] in map units
  let screen = null; // Float32Array [x, y, …] in canvas px, refreshed by every draw
  let depth = null;
  let far = 1; // the farthest dot from the centre, in map units
  let labels = [];
  /** @type {MapMarks} */
  let marks = { basket: [], picks: [], links: [] };
  const size = { width: 0, height: 0 };
  let radius = 1; // pixels per map unit at zoom 1
  let view = { zoom: 1, ox: 0, oy: 0 };
  const START = orientation(0.5, 0.25);
  let facing = START;
  let hover = -1;
  let drag = null;
  const pointers = new Map(); // pointerId → [x, y], for pinch
  let pinch = null; // [distance, mid x, mid y] of two pointers at the last move
  let inside = false;
  let onScreen = true;
  let dirty = false;
  let frame = 0;
  let last = 0;

  const turning = () => !still && !inside && !drag && onScreen && document.visibilityState === "visible";

  function schedule() {
    if (!frame && pos) frame = requestAnimationFrame(tick);
  }

  function requestDraw() {
    dirty = true;
    schedule();
  }

  function wake() {
    last = performance.now();
    schedule();
  }

  function tick(now) {
    frame = 0;
    if (turning()) {
      facing = turn(facing, (Math.min(now - last, 100) / 1000) * ((2 * Math.PI) / TURN_SECONDS), 0);
      dirty = true;
    }
    last = now;
    if (dirty) draw();
    dirty = false;
    if (turning()) schedule();
  }

  function resize() {
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    if (!w || !h || (w === size.width && h === size.height)) return;
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    size.width = w;
    size.height = h;
    canvas.width = Math.round(w * ratio);
    canvas.height = Math.round(h * ratio);
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    if (pos) radius = fitRadius(pos, size);
    requestDraw();
  }

  function setData(map) {
    const n = map.q.length;
    pos = new Float32Array(n * 3);
    map.q.forEach((p, i) => pos.set([p[0] / 127, p[1] / 127, p[2] / 127], i * 3));
    screen = new Float32Array(n * 2);
    depth = new Float32Array(n);
    far = reach(pos);
    labels = map.clusters.map((c) => ({
      text: c.label.toUpperCase(),
      at: c.center.map((v) => v / 127),
      x: 0,
      y: 0,
      z: 0,
      w: 0,
    }));
    size.width = 0; // force the next resize to refit
    resize();
    wake();
  }

  function setMarks(next) {
    marks = next;
    requestDraw();
  }

  function zoomBy(factor, x = size.width / 2, y = size.height / 2) {
    view = zoomAt(view, x, y, factor, size);
    requestDraw();
  }

  function resetView() {
    view = { zoom: 1, ox: 0, oy: 0 };
    facing = START;
    requestDraw();
  }

  /* ---------- drawing ---------- */

  function dots(step, lo, hi) {
    ctx.beginPath();
    for (let k = 0, j = 0; k < depth.length; k++, j += 2) {
      if (depth[k] >= lo && depth[k] < hi) {
        ctx.moveTo(screen[j] + DOT[step], screen[j + 1]);
        ctx.arc(screen[j], screen[j + 1], DOT[step], 0, 2 * Math.PI);
      }
    }
    ctx.fillStyle = TINTS[step];
    ctx.fill();
  }

  function disc(index, r, fill) {
    ctx.beginPath();
    ctx.arc(screen[index * 2], screen[index * 2 + 1], r, 0, 2 * Math.PI);
    ctx.fillStyle = fill;
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = COLOUR.paper; // a ring in the surface colour keeps overlapping marks apart
    ctx.stroke();
  }

  function ring(index, r) {
    ctx.beginPath();
    ctx.arc(screen[index * 2], screen[index * 2 + 1], r, 0, 2 * Math.PI);
    ctx.lineWidth = 2;
    ctx.strokeStyle = COLOUR.ink;
    ctx.stroke();
  }

  function write(text, x, y, font, colour) {
    ctx.font = font;
    ctx.lineWidth = 3;
    ctx.lineJoin = "round";
    ctx.strokeStyle = COLOUR.paper;
    ctx.strokeText(text, x, y);
    ctx.fillStyle = colour;
    ctx.fillText(text, x, y);
  }

  /** Basket names first, then region labels; nothing overlaps, nothing leaves the canvas. */
  function drawLabels() {
    const placed = [];
    const named = `500 12px ${fonts.sans}`;
    ctx.font = named;
    if (marks.basket.length <= MAX_NAMED) {
      for (const index of marks.basket) {
        const text = nameOf(index);
        const at = placeLabel(
          placed,
          screen[index * 2] + 9,
          screen[index * 2 + 1] + 4,
          ctx.measureText(text).width,
          size,
        );
        if (at) write(text, at[0], at[1], named, COLOUR.ink);
      }
    }
    const font = `500 11px ${fonts.mono}`;
    ctx.font = font;
    ctx.letterSpacing = "0.08em"; // ignored where canvas letter spacing is not supported
    for (const label of labels) {
      const [x, y, z] = rotate(label.at, facing);
      const [px, py] = project([x, y, z], size, radius * view.zoom);
      label.x = px + view.ox;
      label.y = py + view.oy;
      label.z = z;
      label.w ||= ctx.measureText(label.text).width;
    }
    labels.sort((a, b) => b.z - a.z); // nearest first; a label hidden behind a nearer one is skipped
    for (const label of labels) {
      const left = label.x - label.w / 2;
      if (left + label.w < 0 || left > size.width || label.y < 0 || label.y > size.height) continue;
      const at = placeLabel(placed, left, label.y, label.w, size);
      if (at) write(label.text, at[0], at[1], font, COLOUR.label);
    }
    ctx.letterSpacing = "0px";
  }

  function draw() {
    ctx.clearRect(0, 0, size.width, size.height);
    if (!pos) return;
    projectAll(pos, { orientation: facing, radius: radius * view.zoom, ox: view.ox, oy: view.oy }, size, {
      screen,
      depth,
    });
    dots(0, -Infinity, -far / 3);
    dots(1, -far / 3, far / 3);
    dots(2, far / 3, Infinity);
    ctx.beginPath();
    for (const [from, to] of marks.links) {
      ctx.moveTo(screen[from * 2], screen[from * 2 + 1]);
      ctx.lineTo(screen[to * 2], screen[to * 2 + 1]);
    }
    ctx.lineWidth = 1;
    ctx.strokeStyle = COLOUR.pick;
    ctx.stroke();
    for (const index of marks.picks) disc(index, 4, COLOUR.pick);
    for (const index of marks.basket) disc(index, 5.5, COLOUR.basket);
    drawLabels();
    if (hover >= 0) ring(hover, 6);
  }

  /* ---------- pointer ---------- */

  /**
   * @param {PointerEvent | WheelEvent} e
   * @returns {[number, number]}  canvas px
   */
  function point(e) {
    const box = canvas.getBoundingClientRect();
    return [e.clientX - box.left, e.clientY - box.top];
  }

  function showTip(index, x, y) {
    hover = index;
    tip.hidden = index < 0;
    if (index >= 0) {
      tip.firstChild.textContent = nameOf(index);
      tip.lastChild.textContent = detailOf(index);
      tip.style.left = `${Math.min(x + 14, Math.max(0, size.width - 200))}px`;
      tip.style.top = `${y + 14}px`;
    }
    requestDraw();
  }

  function spread() {
    const [[ax, ay], [bx, by]] = pointers.values();
    return [Math.hypot(ax - bx, ay - by), (ax + bx) / 2, (ay + by) / 2];
  }

  canvas.addEventListener("pointerenter", () => {
    inside = true;
  });
  canvas.addEventListener("pointerdown", (e) => {
    const [x, y] = point(e);
    pointers.set(e.pointerId, [x, y]);
    drag = pointers.size === 1 ? { x, y, moved: 0, pan: e.ctrlKey || e.metaKey } : null;
    if (pointers.size === 2) pinch = spread();
    try {
      canvas.setPointerCapture(e.pointerId);
    } catch {
      // the pointer can be gone already (a very short tap); the drag still works without capture
    }
    showTip(-1);
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!pos) return;
    const [x, y] = point(e);
    if (pointers.has(e.pointerId)) pointers.set(e.pointerId, [x, y]);
    if (pointers.size === 2) {
      const [d, mx, my] = spread();
      if (pinch && pinch[0] > 0 && d > 0) {
        view = { ...view, ox: view.ox + mx - pinch[1], oy: view.oy + my - pinch[2] }; // two fingers move it
        zoomBy(d / pinch[0], mx, my);
      }
      pinch = [d, mx, my];
      return;
    }
    if (!drag) return showTip(nearestDot(screen, x, y, HOVER_PX), x, y);
    if (drag.pan || e.ctrlKey || e.metaKey) view = { ...view, ox: view.ox + x - drag.x, oy: view.oy + y - drag.y };
    else facing = turn(facing, (x - drag.x) * DRAG_RADIANS_PER_PX, (y - drag.y) * DRAG_RADIANS_PER_PX);
    drag.moved += Math.abs(x - drag.x) + Math.abs(y - drag.y);
    drag.x = x;
    drag.y = y;
    requestDraw();
  });
  const release = (e) => {
    const picked =
      drag && drag.moved < TAP_MAX_MOVE_PX && pointers.size === 1 && e.type === "pointerup"
        ? nearestDot(screen, ...point(e), TAP_PX)
        : -1;
    pointers.delete(e.pointerId);
    pinch = null;
    drag = null;
    if (e.pointerType !== "mouse" || e.type === "pointerleave") {
      inside = false;
      showTip(-1);
    }
    if (picked >= 0) onPick(picked);
    wake();
  };
  canvas.addEventListener("pointerup", release);
  canvas.addEventListener("pointercancel", release);
  canvas.addEventListener("pointerleave", release);
  canvas.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      zoomBy(Math.exp(-e.deltaY * WHEEL_ZOOM_RATE), ...point(e));
    },
    { passive: false },
  );
  document.addEventListener("visibilitychange", wake);
  if (typeof IntersectionObserver !== "undefined") {
    new IntersectionObserver(([entry]) => {
      onScreen = entry.isIntersecting;
      wake();
    }).observe(canvas);
  }
  if (typeof ResizeObserver !== "undefined") new ResizeObserver(resize).observe(canvas);

  return { setData, setMarks, zoomBy, resetView };
}
