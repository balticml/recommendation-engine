import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { test } from "node:test";

import {
  CAMERA,
  ZOOM,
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
import { createRecommendWidget } from "./recommend-widget.js";
import {
  RECOMMENDERS,
  TOP_K,
  byScoreThenIndex,
  closestInBasket,
  embeddingVectors,
  metricsKey,
  reasonSource,
  recommendCooccurrence,
  recommendEmbedding,
  recommendPopular,
  strongestSource,
} from "./recommenders.js";
import {
  METHODS,
  addedFromRecs,
  basketTotal,
  bundleTotal,
  filterCatalogue,
  formatPct,
  formatPrice,
  hitSentence,
  llmSentence,
  swatchColours,
  typeWord,
} from "./shop.js";

// five items, referred to by index 0..4
const MODEL = {
  popular: [0, 1, 2, 3, 4],
  neighbors: {
    0: [
      [1, 5000],
      [2, 2000],
    ],
    1: [
      [0, 5000],
      [2, 4000],
      [3, 1000],
    ],
    4: [[3, 9000]],
  },
  embedding: {
    dim: 2,
    q: [
      [127, 0],
      [90, 90],
      [0, 127],
      [-127, 0],
      [-90, 90],
    ],
    scale: [1 / 127, 1 / 127, 1 / 127, 1 / 127, 1 / 127],
  },
};

const ids = (rows) => rows.map((r) => r.index);
const close = (a, b, tolerance = 1e-6) => a.every((v, i) => Math.abs(v - b[i]) < tolerance);

// The recommenders

test("best sellers skip the basket and keep their order", () => {
  assert.deepEqual(ids(recommendPopular(MODEL, [1], 3)), [0, 2, 3]);
});

test("a best seller's score is its order count from the catalogue", () => {
  const catalogue = [{ baskets: 50 }, { baskets: 40 }, { baskets: 30 }];
  assert.deepEqual(
    recommendPopular(MODEL, [], 2, catalogue).map((r) => r.score),
    [50, 40],
  );
});

test("bought together sums the integer weights of every basket item", () => {
  const picks = recommendCooccurrence(MODEL, [0, 1], 10).map((r) => [r.index, r.score]);
  assert.deepEqual(picks, [
    [2, 6000],
    [3, 1000],
  ]);
});

test("bought together breaks equal scores by catalogue index", () => {
  const tie = recommendCooccurrence(
    {
      ...MODEL,
      neighbors: {
        9: [
          [7, 10],
          [6, 10],
        ],
      },
    },
    [9],
    2,
  );
  assert.deepEqual(ids(tie), [6, 7]);
});

test("an item without neighbours gets no bought-together picks", () => {
  assert.deepEqual(recommendCooccurrence(MODEL, [99], 3), []);
});

test("embedding vectors are decoded to unit length once per model", () => {
  const vectors = embeddingVectors(MODEL);
  assert.ok(vectors.every((v) => Math.abs(Math.hypot(...v) - 1) < 1e-9));
  assert.equal(embeddingVectors(MODEL), vectors);
});

test("an all-zero embedding stays zero instead of dividing by zero", () => {
  const model = { ...MODEL, embedding: { dim: 2, q: [[0, 0]], scale: [0] } };
  assert.deepEqual([...embeddingVectors(model)[0]], [0, 0]);
});

test("similar ranks by cosine to the basket's mean, rounded to 1e-6", () => {
  assert.deepEqual(ids(recommendEmbedding(MODEL, [0], 2)), [1, 2]);
  assert.deepEqual(ids(recommendEmbedding(MODEL, [0, 2], 1)), [1]);
  assert.equal(recommendEmbedding(MODEL, [0], 1)[0].score, Math.round(Math.SQRT1_2 * 1e6) / 1e6);
});

test("similar ignores items outside the catalogue", () => {
  assert.deepEqual(recommendEmbedding(MODEL, [99], 3), []);
  assert.deepEqual(ids(recommendEmbedding(MODEL, [0, 99], 1)), [1]);
});

test("picks sort by score, then by index", () => {
  const picks = [
    { index: 1, score: 1 },
    { index: 0, score: 1 },
    { index: 2, score: 2 },
  ];
  assert.deepEqual(ids(picks.sort(byScoreThenIndex)), [2, 0, 1]);
});

test("a bought-together pick is explained by the basket item with the largest weight", () => {
  assert.equal(strongestSource(MODEL, [0, 1], 2), 1);
  assert.equal(strongestSource(MODEL, [0, 4], 3), 4);
  assert.equal(strongestSource(MODEL, [0], 3), -1);
});

test("a similar pick is explained by the closest basket item, ties to the earlier one", () => {
  assert.equal(closestInBasket(MODEL, [0, 2], 1), 0);
  assert.equal(closestInBasket(MODEL, [], 1), -1);
});

test("reasonSource picks the explanation of each method; best sellers have none", () => {
  assert.equal(reasonSource(MODEL, "cooccurrence", [0, 1], 2), 1);
  assert.equal(reasonSource(MODEL, "item2vec", [2, 3], 4), 2);
  assert.equal(reasonSource(MODEL, "popularity", [0], 1), -1);
});

test("Bought together reports the numbers of the neighbour method it ships", () => {
  assert.equal(metricsKey({ neighbors_method: "ease" }, "cooccurrence"), "ease");
  assert.equal(metricsKey({}, "cooccurrence"), "cooccurrence");
  assert.equal(metricsKey({ neighbors_method: "ease" }, "item2vec"), "item2vec");
});

test("every method in the shop has a recommender and three list titles", () => {
  for (const m of METHODS) {
    assert.ok(m.key in RECOMMENDERS, m.key);
    assert.ok(m.together && m.also && m.complete, m.key);
  }
});

const FIXTURE = new URL("./fixtures/recommend.json", import.meta.url);
const MODEL_FILE = new URL("../artifacts/shop/model.json", import.meta.url);
const parity = existsSync(FIXTURE) && existsSync(MODEL_FILE);

test(
  "the recommenders reproduce the Python reference on the shipped model",
  { skip: parity ? false : "web/fixtures/recommend.json or artifacts/shop/model.json missing" },
  () => {
    const { cases } = JSON.parse(readFileSync(FIXTURE, "utf-8"));
    const model = JSON.parse(readFileSync(MODEL_FILE, "utf-8"));
    assert.ok(cases.length > 0);
    for (const c of cases) {
      for (const [key, expected] of Object.entries(c.expected)) {
        const got = ids(RECOMMENDERS[key](model, c.items, expected.length));
        assert.deepEqual(got, expected, `${key} for basket ${c.items.join(",")}`);
      }
    }
  },
);

// The shop

test("typeWord names what a product is", () => {
  assert.equal(typeWord("Regency Cakestand 3 Tier"), "Cakestand");
  assert.equal(typeWord("White Hanging Heart T-Light Holder"), "Holder");
  assert.equal(typeWord("Lunch Bag Suki Design"), "Bag");
  assert.equal(typeWord("Jumbo Bag Red Retrospot"), "Bag");
  assert.equal(typeWord("Party Bunting"), "Bunting");
  assert.equal(typeWord("Set Of 3 Cake Tins Pantry Design"), "Tins");
});

test("typeWord falls back to the last word, or nothing", () => {
  assert.equal(typeWord("Red"), "Red");
  assert.equal(typeWord("3 4"), "");
});

test("swatchColours reads colour words in order, aliases included, at most three", () => {
  assert.deepEqual(swatchColours("Red White Bunting"), ["red", "white"]);
  assert.deepEqual(swatchColours("Cream Heart Card Holder"), ["ivory"]);
  assert.deepEqual(swatchColours("Grey Gray Grey Cushion"), ["grey"]);
  assert.deepEqual(swatchColours("Pink Blue Green Yellow Ribbons"), ["pink", "blue", "green"]);
  assert.deepEqual(swatchColours("Regency Cakestand 3 Tier"), []);
  assert.deepEqual(swatchColours("Redwood Tray"), []); // whole words only
});

const CATALOGUE = [
  { name: "Lunch Bag Red", baskets: 10, price: 1.65 },
  { name: "Lunch Bag Blue", baskets: 50, price: 1.65 },
  { name: "Mug", baskets: 5, price: 0.85 },
  { name: "Apron", baskets: 50, price: 4.95 },
];

test("search matches any part of the name in any case", () => {
  assert.deepEqual(filterCatalogue(CATALOGUE, { query: " LUNCH " }), [1, 0]);
  assert.deepEqual(filterCatalogue(CATALOGUE, { query: "kettle" }), []);
});

test("the catalogue sorts by orders, price or name, ties by name", () => {
  assert.deepEqual(filterCatalogue(CATALOGUE), [3, 1, 0, 2]);
  assert.deepEqual(filterCatalogue(CATALOGUE, { sort: "price" }), [2, 1, 0, 3]);
  assert.deepEqual(filterCatalogue(CATALOGUE, { sort: "name" }), [3, 1, 0, 2]);
  assert.deepEqual(filterCatalogue(CATALOGUE, { sort: "colour" }), filterCatalogue(CATALOGUE));
});

const SHOP = [{ price: 2.1 }, { price: 12.75 }, { price: 0.85 }, { price: 9.95 }];

test("prices print in pounds with two decimals", () => {
  assert.equal(formatPrice(2.1), "£2.10");
  assert.equal(formatPrice(1234.5), "£1,234.50");
});

test("totals are added in pence", () => {
  assert.equal(basketTotal(SHOP, [0, 1, 2]), 15.7);
  assert.equal(basketTotal(SHOP, []), 0);
  assert.equal(basketTotal([{ price: 0.1 }, { price: 0.2 }], [0, 1]), 0.3); // not 0.30000000000000004
});

test("a bundle costs what is ticked", () => {
  assert.equal(bundleTotal(SHOP, [0, 1, 2], new Set([0, 2])), 2.95);
  assert.equal(bundleTotal(SHOP, [0, 1, 2], new Set()), 0);
});

test("added from recommendations counts only recommended items still in the basket", () => {
  assert.deepEqual(addedFromRecs(SHOP, [0, 1, 3], new Set([1, 3])), { n: 2, total: 22.7 });
  assert.deepEqual(addedFromRecs(SHOP, [0], new Set([1, 3])), { n: 0, total: 0 });
});

test("percentages keep one decimal below 10%", () => {
  assert.equal(formatPct(0.2345), "23%");
  assert.equal(formatPct(0.03), "3.0%");
  assert.equal(formatPct(0.003), "0.3%");
});

test("the sentences and the recommenders share one top-k", () => {
  assert.ok(hitSentence(0.5, 100).includes(`top ${TOP_K};`));
  assert.equal(recommendPopular({ ...MODEL, popular: [...Array(TOP_K + 5).keys()] }, []).length, TOP_K);
});

test("the hit rate reads in plain words next to random guessing", () => {
  assert.equal(
    hitSentence(0.333, 3529),
    "Tested on later real orders with one item left out: 33% of the time that item is in the top 10; random: 0.3%.",
  );
});

test("the LLM sentence says when free answers are no better than random", () => {
  assert.equal(
    llmSentence({ free: 0.0033, candidates: 0.027, n: 300 }, 3529, { listSize: 100 }),
    "An LLM asked the same question finds the left-out item in 0.3% of orders, the same as random guessing (2.7% when given 100 candidates; measured on 300 orders).",
  );
  assert.ok(!llmSentence({ free: 0.05, candidates: 0.08, n: 300 }, 3529, { listSize: 100 }).includes("random"));
});

// The map

const SIZE = { width: 400, height: 300 };

test("an orientation turns around the vertical axis, then tilts", () => {
  assert.ok(close(rotate([1, 0, 0], orientation(0, 0)), [1, 0, 0]));
  assert.ok(close(rotate([1, 0, 0], orientation(Math.PI / 2, 0)), [0, 0, -1]));
  assert.ok(close(rotate([0, 0, 1], orientation(Math.PI / 2, 0)), [1, 0, 0]));
  assert.ok(close(rotate([0, 1, 0], orientation(1.2, 0)), [0, 1, 0]));
  assert.ok(close(rotate([0, 0, 1], orientation(0, Math.PI / 2)), [0, -1, 0]));
});

test("rotate keeps distances from the centre", () => {
  const p = [0.3, -0.5, 0.8];
  assert.ok(Math.abs(Math.hypot(...rotate(p, orientation(0.7, 0.4))) - Math.hypot(...p)) < 1e-9);
});

test("turning down keeps going past the pole: no limit, and a full turn comes back", () => {
  let m = orientation(0.5, 0.25);
  const start = rotate([0.2, 0.7, -0.4], m);
  for (let k = 0; k < 64; k++) m = turn(m, 0, Math.PI / 32); // two full turns, 3.2° at a time
  assert.ok(close(rotate([0.2, 0.7, -0.4], m), start, 1e-9));
  const upsideDown = turn(orientation(0, 0), 0, Math.PI);
  assert.ok(close(rotate([0, 1, 0], upsideDown), [0, -1, 0]));
});

test("a sideways drag turns around the screen's vertical axis, whatever the tilt", () => {
  const tilted = orientation(0.3, 1.2);
  const before = rotate([0.5, -0.2, 0.1], tilted);
  const after = rotate([0.5, -0.2, 0.1], turn(tilted, 0.4, 0));
  assert.ok(Math.abs(after[1] - before[1]) < 1e-9, "the height on screen stays the same");
});

test("thousands of small turns stay a rotation", () => {
  let m = orientation(0, 0);
  for (let k = 0; k < 5000; k++) m = turn(m, 0.013, -0.007);
  assert.ok(Math.abs(Math.hypot(...rotate([1, 2, 2], m)) - 3) < 1e-9);
});

test("project centres the origin, flips y and enlarges what is near", () => {
  const size = { width: 800, height: 400 };
  assert.deepEqual(project([0, 0, 0], size, 100), [400, 200, 1]);
  const near = project([1, 1, 1], size, 100);
  const far = project([1, 1, -1], size, 100);
  const s = CAMERA / (CAMERA - 1);
  assert.ok(close(near, [400 + 100 * s, 200 - 100 * s, s]));
  assert.ok(near[0] > far[0] && near[1] < far[1] && far[2] < 1);
});

const CLOUD = new Float32Array([1, 0, 0, 0, 0.6, 0, -0.4, -0.3, 0.8, 0.2, 0.5, -0.9]);

test("projectAll agrees with rotate and project for every point", () => {
  const size = { width: 640, height: 300 };
  const out = { screen: new Float32Array(8), depth: new Float32Array(4) };
  const radius = 90;
  for (const m of [orientation(0, 0), orientation(1.1, 0.35), turn(orientation(4, -0.35), 0.3, 2.8)]) {
    projectAll(CLOUD, { orientation: m, radius }, size, out);
    for (let k = 0; k < 4; k++) {
      const turned = rotate([...CLOUD.slice(k * 3, k * 3 + 3)], m);
      const [x, y] = project(turned, size, radius);
      assert.ok(Math.abs(out.screen[k * 2] - x) < 1e-3 && Math.abs(out.screen[k * 2 + 1] - y) < 1e-3);
      assert.ok(Math.abs(out.depth[k] - turned[2]) < 1e-6);
    }
  }
});

test("projectAll moves the centre by the view offset", () => {
  const size = { width: 640, height: 300 };
  const out = { screen: new Float32Array(8), depth: new Float32Array(4) };
  projectAll(CLOUD, { orientation: orientation(0, 0), radius: 90, ox: 10, oy: -5 }, size, out);
  const [x, y] = project([...CLOUD.slice(0, 3)], size, 90);
  assert.ok(Math.abs(out.screen[0] - x - 10) < 1e-3 && Math.abs(out.screen[1] - y + 5) < 1e-3);
});

test("fitRadius keeps the cloud inside the canvas in every orientation", () => {
  const size = { width: 640, height: 300 };
  const out = { screen: new Float32Array(8), depth: new Float32Array(4) };
  const radius = fitRadius(CLOUD, size);
  for (let across = 0; across < 2 * Math.PI; across += 0.2) {
    for (let down = 0; down < 2 * Math.PI; down += 0.2) {
      projectAll(CLOUD, { orientation: orientation(across, down), radius }, size, out);
      for (let k = 0; k < 4; k++) {
        assert.ok(out.screen[k * 2] >= 0 && out.screen[k * 2] <= size.width);
        assert.ok(out.screen[k * 2 + 1] >= 0 && out.screen[k * 2 + 1] <= size.height);
      }
    }
  }
});

test("reach is the distance of the farthest point from the centre", () => {
  assert.ok(Math.abs(reach(CLOUD) - Math.hypot(0.2, 0.5, 0.9)) < 1e-6);
  assert.equal(reach(new Float32Array(0)), 0);
});

test("fitRadius of a single point at the centre is 1", () => {
  assert.equal(fitRadius(new Float32Array(3), SIZE), 1);
});

test("zoomAt keeps the point under the pointer still", () => {
  const zoomed = zoomAt({ zoom: 1, ox: 0, oy: 0 }, 300, 100, 2, SIZE);
  assert.equal(zoomed.zoom, 2);
  // a map point that sat under (300, 100) at zoom 1 still does
  const at = (v, rx, ry) => [SIZE.width / 2 + v.ox + rx * v.zoom, SIZE.height / 2 + v.oy + ry * v.zoom];
  assert.ok(close(at(zoomed, 100, -50), [300, 100]));
  assert.deepEqual(zoomAt({ zoom: 1, ox: 0, oy: 0 }, 200, 150, 3, SIZE), { zoom: 3, ox: 0, oy: 0 });
});

test("zoomAt stays within the zoom limits", () => {
  const view = { zoom: 1, ox: 0, oy: 0 };
  assert.equal(zoomAt(view, 0, 0, 100, SIZE).zoom, ZOOM[1]);
  assert.equal(zoomAt(view, 0, 0, 0.01, SIZE).zoom, ZOOM[0]);
});

test("placeLabel moves a label inside the canvas", () => {
  assert.deepEqual(placeLabel([], 380, 5, 60, SIZE), [336, 16]); // pushed left and down
  assert.deepEqual(placeLabel([], -20, 400, 30, SIZE), [4, 296]);
});

test("placeLabel refuses a label that would overlap a placed one", () => {
  const placed = [];
  placeLabel(placed, 380, 5, 60, SIZE);
  assert.equal(placeLabel(placed, 330, 18, 40, SIZE), null);
  assert.deepEqual(placeLabel(placed, 10, 200, 40, SIZE), [10, 200]);
  assert.equal(placed.length, 2);
});

test("nearestDot finds the closest dot within reach, or -1", () => {
  const points = new Float32Array([10, 10, 50, 50, 54, 50]);
  assert.equal(nearestDot(points, 12, 11, 12), 0);
  assert.equal(nearestDot(points, 53, 50, 12), 2);
  assert.equal(nearestDot(points, 51, 50, 12), 1);
  assert.equal(nearestDot(points, 100, 100, 12), -1);
  assert.equal(nearestDot(new Float32Array(0), 0, 0, 12), -1);
});

// The widget's handle, on a stand-in for the DOM: enough to create the shop and call it

class FakeElement {
  children = [];
  dataset = {};
  style = {};
  classList = { add() {} };
  hidden = false;
  textContent = "";
  setAttribute() {}
  append(...nodes) {
    this.children.push(...nodes);
  }
  replaceChildren(...nodes) {
    this.children = nodes;
  }
  addEventListener() {}
  querySelector() {
    return null;
  }
  contains() {
    return false;
  }
  getContext() {
    return null;
  }
  getBoundingClientRect() {
    return { top: 0, left: 0 };
  }
}

/** A widget whose two JSON files arrive when `data` resolves. */
function widgetOn(data) {
  globalThis.document = { createElement: () => new FakeElement(), addEventListener() {}, activeElement: null };
  globalThis.getComputedStyle = () => ({ fontFamily: "sans-serif" });
  globalThis.fetch = (url) => data.then(() => ({ json: () => (url.includes("catalogue") ? PRODUCTS : MODEL) }));
  return createRecommendWidget(new FakeElement());
}

const PRODUCTS = ["Mug", "Red Mug", "Blue Mug", "Apron", "Tray"].map((name) => ({ name, price: 1.5, baskets: 10 }));

test("add and open do nothing until the catalogue has loaded", () => {
  const widget = widgetOn(new Promise(() => {}));
  widget.add(0);
  widget.open(1);
  assert.deepEqual(widget.state.basket, []);
  assert.equal(widget.state.product, null);
});

test("add and open ignore an index outside the catalogue and take one inside it", async () => {
  const widget = widgetOn(Promise.resolve());
  await new Promise((done) => setTimeout(done));
  widget.add(99);
  widget.open(99);
  assert.deepEqual(widget.state.basket, []);
  assert.equal(widget.state.product, null);
  widget.add(0);
  widget.open(1);
  assert.deepEqual(widget.state.basket, [0]);
  assert.equal(widget.state.product, 1);
  assert.deepEqual(widget.state.bundle, [1, 0, 2]);
});
