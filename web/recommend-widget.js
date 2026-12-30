/*
 * Product recommendations in the browser. Version 1.9.2.
 * Vanilla ES modules, no build step, no dependencies: the catalogue (names, prices, order
 * counts), the bestseller list, the "bought together" neighbours, the int8 item embeddings and
 * their 3D map are JSON files evaluated here.
 *
 *   import { createRecommendWidget } from "./recommend-widget.js";
 *   createRecommendWidget(document.querySelector("#demo"), { mapRoot: document.querySelector("#map") });
 *
 * A small shop: a product grid, a product page with "Frequently bought together" and "Customers
 * who bought this also bought", and a basket that suggests what completes the order, all
 * recomputed on every click by the method chosen next to the basket's suggestions. "Load a real
 * order" fills the basket with an order from the test months. "How it works" explains the data;
 * the 3D product map sits there too, or in `mapRoot` when the page gives one. Nothing the
 * visitor does leaves the page. Items are referred to by their index in catalogue.json
 * everywhere.
 *
 * Modules: recommenders.js (the three methods), shop.js (titles, swatches, prices, copy),
 * map-geometry.js and map-canvas.js (the product map), this file (the DOM).
 */

import { createMap } from "./map-canvas.js";
import { RECOMMENDERS, TOP_K, metricsKey, reasonSource } from "./recommenders.js";
import {
  COLOURS,
  METHODS,
  addedFromRecs,
  basketTotal,
  bundleTotal,
  filterCatalogue,
  formatCount,
  formatPrice,
  hitSentence,
  llmSentence,
  swatchColours,
  typeWord,
} from "./shop.js";

/**
 * @typedef {object} Options
 * @property {string} catalogueUrl
 * @property {string} modelUrl
 * @property {number} topK  the rank the hit rate is measured at
 * @property {number} complete  "Complete your order" picks in the basket
 * @property {number} alsoBought  "Customers who bought this also bought" cards on a product page
 * @property {number} pageSize  product cards per "show more"
 * @property {number} narrowPageSize  the same on screens up to 720px, where the basket sits under the grid
 * @property {[string, string]} llmRuns  metrics keys of the LLM baselines: free answers, candidates
 * @property {number} llmCandidates  products the second LLM run chose from (configs/baseline-qwen2.5-7b-candidates.yaml)
 * @property {HTMLElement | null} mapRoot  element for the 3D map; null keeps it in "How it works"
 */

const ZOOM_STEP = 1.4; // the map's + and − buttons

/** @type {Options} */
export const DEFAULTS = {
  catalogueUrl: "./catalogue.json",
  modelUrl: "./model.json",
  topK: TOP_K,
  complete: 6,
  alsoBought: 8,
  pageSize: 24,
  narrowPageSize: 8,
  llmRuns: ["qwen2.5-7b", "qwen2.5-7b-candidates"],
  llmCandidates: 100,
  mapRoot: null,
};

/**
 * @template {keyof HTMLElementTagNameMap} Tag
 * @param {Tag} tag
 * @param {Record<string, string | boolean>} [attrs]  `text` sets textContent, `hidden` the property
 * @param {(Node | string)[]} [children]
 * @returns {HTMLElementTagNameMap[Tag]}
 */
function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "text") node.textContent = String(v);
    else if (k === "hidden") node.hidden = Boolean(v);
    else node.setAttribute(k, String(v));
  }
  node.append(...children);
  return node;
}

/**
 * The first element under `scope` that matches, as an HTMLElement (every element here is one).
 * @param {ParentNode} scope
 * @param {string} selector
 * @returns {HTMLElement | null}
 */
function find(scope, selector) {
  return scope.querySelector(selector);
}

/**
 * The nearest element matching `selector` from where an event happened, the element itself included.
 * @param {Event} e
 * @param {string} selector
 * @returns {HTMLElement | null}
 */
function closestTo(e, selector) {
  return /** @type {HTMLElement} */ (e.target).closest(selector);
}

/**
 * Flat stripes for the colours a name mentions; otherwise a paper tile with what the product
 * is ("Cakestand"). A small swatch without colours is an empty spacer, so lists stay aligned.
 * @param {string} name
 * @param {"" | "small" | "medium" | "large"} [size]
 */
function swatch(name, size = "") {
  const colours = swatchColours(name);
  const box = el("span", { class: `rc-swatch${size ? ` rc-swatch-${size}` : ""}`, "aria-hidden": "true" });
  if (colours.length) {
    box.append(
      ...colours.map((c) =>
        el("span", { class: `rc-stripe${c === "white" ? " rc-stripe-white" : ""}`, style: `background:${COLOURS[c]}` }),
      ),
    );
  } else if (size === "small") {
    box.classList.add("rc-swatch-none");
  } else {
    box.append(el("span", { class: "rc-swatch-type", text: typeWord(name) }));
  }
  return box;
}

/**
 * Render the shop into `root` and load its data. On the returned handle, `add` and `open`
 * ignore an index that is not in the loaded catalogue, so they do nothing until the data is there.
 * @param {HTMLElement} root
 * @param {Partial<Options>} [options]
 * @returns {{
 *   element: HTMLElement,
 *   state: object,
 *   setBasket: (indices: number[]) => void,
 *   add: (index: number, fromRec?: boolean) => void,
 *   open: (index: number) => void,
 * }}
 */
export function createRecommendWidget(root, options = {}) {
  const opts = { ...DEFAULTS, ...options };
  const id = `rc-${Math.random().toString(36).slice(2, 8)}`;
  const narrow = typeof matchMedia === "function" && matchMedia("(max-width: 720px)").matches;
  const pageSize = narrow ? opts.narrowPageSize : opts.pageSize;
  /**
   * @type {{
   *   catalogue: import("./recommenders.js").Product[],
   *   model: import("./recommenders.js").Model | null,
   *   basket: number[],
   *   fromRecs: Set<number>,
   *   method: import("./recommenders.js").Method,
   *   query: string,
   *   sort: import("./shop.js").Sort,
   *   shown: number,
   *   product: number | null,
   *   bundle: number[],
   *   bundleOff: Set<number>,
   *   shownRecs: import("./recommenders.js").Pick[],
   *   ms: number,
   * }}
   */
  const state = {
    catalogue: [],
    model: null,
    basket: [], // catalogue indices
    fromRecs: new Set(), // items added from a recommendation, for the "Added from recommendations" line
    method: "cooccurrence",
    query: "",
    sort: "orders",
    shown: pageSize,
    product: null, // the open product page, or null for the grid
    bundle: [], // the open product page's bundle: the product and its top two picks
    bundleOff: new Set(), // bundle items the visitor unticked
    shownRecs: [], // the method's picks on screen in the basket column
    ms: 0, // time the last ranking took
  };

  const input = el("input", {
    type: "search",
    id: `${id}-search`,
    class: "rc-input",
    placeholder: "Search the shop, e.g. lunch bag",
    autocomplete: "off",
    spellcheck: "false",
  });
  const sort = el("select", { class: "rc-sort", id: `${id}-sort` }, [
    el("option", { value: "orders", text: "Most ordered" }),
    el("option", { value: "price", text: "Price, low to high" }),
    el("option", { value: "name", text: "A–Z" }),
  ]);
  const loadOrder = el("button", { type: "button", class: "rc-load-order", text: "Load a real order" });
  const total = el("p", { class: "rc-total" });

  const grid = el("ul", { class: "rc-grid", "aria-label": "Products" });
  const more = el("button", { type: "button", class: "rc-more", "data-focus": "more", hidden: true });
  const none = el("p", { class: "rc-empty", text: "No product matches.", hidden: true });
  const listing = el("div", { class: "rc-listing" }, [grid, none, more]);
  const page = el("article", { class: "rc-page", hidden: true });

  const clear = el("button", { type: "button", class: "rc-clear", text: "Clear", hidden: true });
  const lines = el("ul", { class: "rc-lines", "aria-label": "Basket" });
  const empty = el("p", { class: "rc-empty", text: "Your basket is empty. Add a few products, or load a real order." });
  const subtotal = el("p", { class: "rc-subtotal", hidden: true });
  const fromRecsLine = el("p", { class: "rc-from-recs", hidden: true });
  const completeTitle = el("h3", { class: "rc-eyebrow" });
  const methodButtons = METHODS.map((m) =>
    el("button", {
      type: "button",
      class: "rc-method",
      "aria-pressed": String(m.key === state.method),
      "data-key": m.key,
      "data-focus": `method:${m.key}`,
      text: m.name,
    }),
  );
  const hit = el("p", { class: "rc-method-hit" });
  const recs = el("ol", { class: "rc-recs" });
  const recsEmpty = el("p", { class: "rc-empty", text: "Add a product and the shop suggests what goes with it." });
  const side = el("aside", { class: "rc-side", id: `${id}-side` }, [
    el("section", { class: "rc-basket", "aria-label": "Basket" }, [
      el("div", { class: "rc-side-head" }, [el("h3", { class: "rc-eyebrow", text: "Basket" }), clear]),
      lines,
      empty,
      subtotal,
      fromRecsLine,
    ]),
    el("section", { class: "rc-complete", "aria-label": "Suggestions for the basket" }, [
      el("div", { class: "rc-complete-head" }, [
        completeTitle,
        el("div", { class: "rc-methods", role: "group", "aria-label": "Method" }, methodButtons),
      ]),
      hit,
      recs,
      recsEmpty,
    ]),
  ]);
  const bar = el("button", { type: "button", class: "rc-bar", hidden: true });

  const caption = el("p", { class: "rc-caption" });
  const status = el("p", { class: "rc-status", role: "status" }); // the one polite announcement
  const notice = el("p", { class: "rc-notice", text: "Loading the catalogue…" });

  const story = el("p", { class: "rc-story" });
  const llm = el("p", { class: "rc-llm", hidden: true });
  const canvas = el("canvas", { class: "rc-map-canvas", role: "img" });
  const tip = el("div", { class: "rc-map-tip", hidden: true, "aria-hidden": "true" }, [
    el("span", { class: "rc-map-tip-name" }),
    el("span", { class: "rc-map-tip-orders" }),
  ]);
  const zoomIn = el("button", { type: "button", class: "rc-zoom-btn", "aria-label": "Zoom in", text: "+" });
  const zoomOut = el("button", { type: "button", class: "rc-zoom-btn", "aria-label": "Zoom out", text: "−" });
  const zoomReset = el("button", { type: "button", class: "rc-zoom-btn", text: "Reset" });
  const mapBlock = el("figure", { class: "rc-figure", hidden: true }, [
    el("div", { class: "rc-map" }, [canvas, tip, el("div", { class: "rc-zoom" }, [zoomIn, zoomOut, zoomReset])]),
    el("figcaption", {
      class: "rc-map-caption",
      text: "Every dot is a product; dots sit together when customers buy them together. Your basket is amber, its suggestions sea blue. Drag to turn it any way, Ctrl + drag (two fingers on a phone) to move it, scroll or pinch to zoom, click a dot to add it.",
    }),
  ]);
  const how = el("details", { class: "rc-details", open: "" }, [el("summary", { text: "How it works" }), story, llm]);
  if (opts.mapRoot) opts.mapRoot.replaceChildren(mapBlock);
  else how.append(mapBlock);

  root.replaceChildren(
    el("div", { class: "rc-start" }, [
      loadOrder,
      el("p", {
        class: "rc-start-hint",
        text: "Fills the basket with an order a real customer placed and shows what the shop suggests next.",
      }),
    ]),
    el("div", { class: "rc-head" }, [
      el("div", { class: "rc-search" }, [
        el("label", { for: `${id}-search`, class: "rc-eyebrow", text: "Search" }),
        input,
      ]),
      el("div", { class: "rc-sorter" }, [el("label", { for: `${id}-sort`, class: "rc-eyebrow", text: "Sort" }), sort]),
      total,
    ]),
    el("div", { class: "rc-shop" }, [el("section", { class: "rc-main", "aria-label": "Shop" }, [listing, page]), side]),
    caption,
    status,
    how,
    notice,
    bar,
  );

  const method = () => METHODS.find((m) => m.key === state.method);
  const product = (index) => state.catalogue[index];
  const nameOf = (index) => product(index)?.name ?? `#${index}`;
  const priceOf = (index) => product(index)?.price ?? 0;
  const rank = (basket, k) => RECOMMENDERS[state.method](state.model, basket, k, state.catalogue);
  const hitRate = () => state.model?.metrics?.[metricsKey(state.model, state.method)]?.hr10;
  const map = createMap(canvas, tip, {
    onPick: (index) => add(index),
    nameOf,
    detailOf: (index) => `in ${formatCount(product(index)?.baskets ?? 0)} orders`,
    fonts: { sans: getComputedStyle(lines).fontFamily, mono: getComputedStyle(caption).fontFamily },
  });

  /** Why a pick is there: the basket item it goes with, its look-alike, or its order count. */
  function reason(basket, index) {
    if (state.method === "popularity") return `in ${formatCount(product(index).baskets)} orders`;
    const source = reasonSource(state.model, state.method, basket, index);
    if (source < 0) return "";
    return `${state.method === "cooccurrence" ? "with" : "similar to"} ${nameOf(source)}`;
  }

  /**
   * Add / In basket toggle with a stable name; its state is aria-pressed.
   * @param {number} index
   * @param {{ cls: string, where: string, fromRec?: boolean }} options  `where` keeps focus across renders
   */
  function addButton(index, { cls, where, fromRec = false }) {
    const inBasket = state.basket.includes(index);
    return el("button", {
      type: "button",
      class: cls,
      "data-add": String(index),
      "data-focus": `${where}:add:${index}`,
      ...(fromRec ? { "data-rec": "" } : {}),
      "aria-pressed": String(inBasket),
      "aria-label": `Add ${nameOf(index)}`,
      text: inBasket ? "In basket" : "Add",
    });
  }

  /**
   * A product card: the body opens the product page, the button adds it.
   * @param {number} index
   * @param {{ where: string, fromRec?: boolean }} options
   */
  function card(index, { where, fromRec = false }) {
    const p = product(index);
    return el("li", { class: "rc-card" }, [
      el(
        "button",
        { type: "button", class: "rc-card-open", "data-open": String(index), "data-focus": `${where}:open:${index}` },
        [
          swatch(p.name),
          el("span", { class: "rc-card-name", text: p.name }),
          el("span", { class: "rc-card-price", text: formatPrice(p.price) }),
          el("span", { class: "rc-card-orders", text: `in ${formatCount(p.baskets)} orders` }),
        ],
      ),
      addButton(index, { cls: "rc-add", where, fromRec }),
    ]);
  }

  function renderGrid() {
    const indices = filterCatalogue(state.catalogue, { query: state.query, sort: state.sort });
    grid.replaceChildren(...indices.slice(0, state.shown).map((index) => card(index, { where: "grid" })));
    none.hidden = indices.length > 0;
    more.hidden = indices.length <= state.shown;
    more.textContent = `Show more · ${formatCount(Math.min(state.shown, indices.length))} of ${formatCount(indices.length)}`;
  }

  function renderPage() {
    const index = state.product;
    listing.hidden = index !== null;
    page.hidden = index === null;
    if (index === null) {
      state.bundle = [];
      return;
    }
    const p = product(index);
    const m = method();
    const picks = rank([index], 2 + opts.alsoBought).map((r) => r.index);
    const bundle = [index, ...picks.slice(0, 2)];
    state.bundle = bundle;
    const ticked = new Set(bundle.filter((i) => !state.bundleOff.has(i)));
    const toAdd = bundle.filter((i) => ticked.has(i) && !state.basket.includes(i));
    const tiles = [];
    bundle.forEach((i, n) => {
      if (n) tiles.push(el("span", { class: "rc-plus", "aria-hidden": "true", text: "+" }));
      tiles.push(
        el("label", { class: "rc-tile" }, [
          el("input", {
            type: "checkbox",
            "data-bundle": String(i),
            "data-focus": `bundle:${i}`,
            ...(ticked.has(i) ? { checked: "" } : {}),
          }),
          swatch(nameOf(i), "medium"),
          el("span", { class: "rc-tile-name", text: n ? nameOf(i) : `This item: ${nameOf(i)}` }),
          el("span", { class: "rc-tile-price", text: formatPrice(priceOf(i)) }),
        ]),
      );
    });
    const all = ticked.size === bundle.length;
    page.replaceChildren(
      el("button", { type: "button", class: "rc-back", "data-focus": "back", text: "← All products" }),
      el("div", { class: "rc-hero" }, [
        swatch(p.name, "large"),
        el("div", { class: "rc-hero-text" }, [
          el("h3", { class: "rc-hero-name", tabindex: "-1", text: p.name }),
          el("p", { class: "rc-hero-price", text: formatPrice(p.price) }),
          el("p", { class: "rc-card-orders", text: `Bought in ${formatCount(p.baskets)} orders` }),
          addButton(index, { cls: "rc-hero-add", where: "hero" }),
        ]),
      ]),
      ...(bundle.length > 1
        ? [
            el("section", { class: "rc-bundle", "aria-label": m.together }, [
              el("h4", { class: "rc-eyebrow", text: m.together }),
              el("div", { class: "rc-tiles" }, tiles),
              el("div", { class: "rc-bundle-foot" }, [
                el("p", {
                  class: "rc-bundle-total",
                  text: `Total for ${all ? `all ${bundle.length}` : `${ticked.size} selected`}: ${formatPrice(bundleTotal(state.catalogue, bundle, ticked))}`,
                }),
                el("button", {
                  type: "button",
                  class: "rc-bundle-add",
                  "data-bundle-add": toAdd.join(","),
                  "data-focus": "bundle-add",
                  ...(toAdd.length ? {} : { disabled: "" }),
                  text: ticked.size && !toAdd.length ? "In basket" : "Add selected to basket",
                }),
              ]),
            ]),
          ]
        : []),
      ...(picks.length > 2
        ? [
            el("section", { class: "rc-also", "aria-label": m.also }, [
              el("h4", { class: "rc-eyebrow", text: m.also }),
              el(
                "ul",
                { class: "rc-strip" },
                picks.slice(2).map((i) => card(i, { where: "also", fromRec: true })),
              ),
            ]),
          ]
        : []),
    );
  }

  function renderBasket() {
    lines.replaceChildren(
      ...state.basket.map((index) =>
        el("li", { class: "rc-line" }, [
          swatch(nameOf(index), "small"),
          el("button", {
            type: "button",
            class: "rc-line-name",
            "data-open": String(index),
            "data-focus": `line:open:${index}`,
            text: nameOf(index),
          }),
          el("span", { class: "rc-line-price", text: formatPrice(priceOf(index)) }),
          el("button", {
            type: "button",
            class: "rc-line-remove",
            "aria-label": `Remove ${nameOf(index)}`,
            text: "×",
            "data-remove": String(index),
            "data-focus": `line:remove:${index}`,
          }),
        ]),
      ),
    );
    const n = state.basket.length;
    const sum = formatPrice(basketTotal(state.catalogue, state.basket));
    const items = `${n} item${n === 1 ? "" : "s"}`;
    empty.hidden = n > 0;
    clear.hidden = n === 0;
    subtotal.hidden = n === 0;
    subtotal.replaceChildren(el("span", { text: "Subtotal" }), el("span", { text: sum }));
    const fromRecs = addedFromRecs(state.catalogue, state.basket, state.fromRecs);
    fromRecsLine.hidden = fromRecs.n === 0;
    fromRecsLine.textContent = `Added from recommendations: ${formatPrice(fromRecs.total)} (${fromRecs.n} item${fromRecs.n === 1 ? "" : "s"})`;
    total.textContent = n ? `Basket · ${items} · ${sum}` : "Basket · empty";
    bar.textContent = n ? `${items} · ${sum} · See basket` : "See basket";
  }

  function renderRecs() {
    if (!state.model) return;
    const m = method();
    const before = new Set(state.shownRecs.map((r) => r.index));
    const onPage = new Set(state.bundle); // already offered in the open product's bundle
    const t0 = performance.now();
    const ranking = state.basket.length ? rank(state.basket, opts.complete + onPage.size) : [];
    state.ms = performance.now() - t0;
    state.shownRecs = ranking.filter((r) => !onPage.has(r.index)).slice(0, opts.complete);
    completeTitle.textContent = m.complete;
    methodButtons.forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.key === state.method)));
    const rate = hitRate();
    hit.textContent = rate === undefined ? "" : hitSentence(rate, state.catalogue.length, opts.topK);
    recs.replaceChildren(
      ...state.shownRecs.map((r) =>
        el("li", { class: `rc-rec${before.has(r.index) ? "" : " rc-new"}` }, [
          swatch(nameOf(r.index), "small"),
          el("span", { class: "rc-rec-text" }, [
            el("button", {
              type: "button",
              class: "rc-rec-name",
              "data-open": String(r.index),
              "data-focus": `rec:open:${r.index}`,
              text: nameOf(r.index),
            }),
            el("span", { class: "rc-rec-why", text: reason(state.basket, r.index) }),
          ]),
          el("span", { class: "rc-rec-price", text: formatPrice(priceOf(r.index)) }),
          addButton(r.index, { cls: "rc-rec-add", where: "rec", fromRec: true }),
        ]),
      ),
    );
    recsEmpty.hidden = state.basket.length > 0;
    map.setMarks({
      basket: state.basket,
      picks: state.shownRecs.map((r) => r.index),
      links: state.shownRecs
        .map((r) => [reasonSource(state.model, state.method, state.basket, r.index), r.index])
        .filter(([from]) => from >= 0),
    });
    const n = formatCount(state.catalogue.length);
    caption.textContent = state.basket.length
      ? `Suggestions computed on your device in ${state.ms < 1 ? "under 1" : state.ms.toFixed(0)} ms from ${n} products. Nothing leaves this page.`
      : `${n} products and two years of real orders from a UK online gift wholesaler. Nothing you do leaves this page.`;
  }

  /** Re-render, then give focus back to the same control if the visitor was on one. */
  function render() {
    const active = /** @type {HTMLElement | null} */ (document.activeElement);
    const key = root.contains(active) ? active?.dataset?.focus : undefined;
    renderBasket();
    renderGrid();
    renderPage();
    renderRecs();
    if (!key) return;
    // a removed line takes its button with it: the next line's, or the search box, gets focus
    const next =
      find(root, `[data-focus="${key}"]`) ??
      (key.startsWith("line:remove") ? (find(lines, ".rc-line-remove") ?? input) : null);
    next?.focus({ preventScroll: true });
  }

  function announce(text) {
    status.textContent = text;
  }

  function setBasket(indices) {
    state.basket = [...new Set(indices)];
    state.fromRecs = new Set([...state.fromRecs].filter((i) => state.basket.includes(i)));
    render();
  }

  function add(index, fromRec = false) {
    if (!product(index) || state.basket.includes(index)) return;
    if (fromRec) state.fromRecs.add(index);
    setBasket([...state.basket, index]);
    announce(`Added ${nameOf(index)}. Suggestions updated.`);
  }

  function remove(index) {
    setBasket(state.basket.filter((i) => i !== index));
    announce(`Removed ${nameOf(index)}. Suggestions updated.`);
  }

  function open(index) {
    if (!product(index)) return;
    state.product = index;
    state.bundleOff = new Set();
    render();
    const heading = find(page, ".rc-hero-name");
    if (root.getBoundingClientRect().top < 0) page.scrollIntoView({ block: "start" });
    heading?.focus({ preventScroll: true });
  }

  function back() {
    const index = state.product;
    state.product = null;
    render();
    find(grid, `[data-focus="grid:open:${index}"]`)?.focus();
  }

  input.addEventListener("input", () => {
    state.query = input.value;
    state.shown = pageSize;
    state.product = null;
    render();
  });
  sort.addEventListener("change", () => {
    state.sort = /** @type {import("./shop.js").Sort} */ (sort.value);
    render();
  });
  more.addEventListener("click", () => {
    state.shown += pageSize;
    renderGrid();
  });
  // every product card, basket line and pick shares two actions: open the page, add or remove
  root.addEventListener("click", (e) => {
    const target = closestTo(e, "[data-open], [data-add], [data-remove]");
    if (!target || !root.contains(target)) return;
    if (target.dataset.open !== undefined) open(Number(target.dataset.open));
    else if (target.dataset.remove !== undefined) remove(Number(target.dataset.remove));
    else {
      const index = Number(target.dataset.add);
      if (state.basket.includes(index)) remove(index);
      else add(index, target.dataset.rec !== undefined);
    }
  });
  page.addEventListener("click", (e) => {
    if (closestTo(e, ".rc-back")) return back();
    const bundleAdd = closestTo(e, "[data-bundle-add]");
    if (!bundleAdd) return;
    const items = bundleAdd.dataset.bundleAdd.split(",").map(Number);
    for (const i of items) if (i !== state.product) state.fromRecs.add(i);
    setBasket([...state.basket, ...items]);
    announce(`Added ${items.length} item${items.length === 1 ? "" : "s"}. Suggestions updated.`);
  });
  page.addEventListener("change", (e) => {
    const box = /** @type {HTMLInputElement | null} */ (closestTo(e, "[data-bundle]"));
    if (!box) return;
    const i = Number(box.dataset.bundle);
    if (box.checked) state.bundleOff.delete(i);
    else state.bundleOff.add(i);
    render();
  });
  clear.addEventListener("click", () => {
    state.fromRecs = new Set();
    setBasket([]);
    announce("Basket cleared.");
    input.focus();
  });
  methodButtons.forEach((b) =>
    b.addEventListener("click", () => {
      state.method = /** @type {import("./recommenders.js").Method} */ (b.dataset.key);
      state.shownRecs = [];
      render();
    }),
  );
  loadOrder.addEventListener("click", () => {
    const orders = state.model?.test_baskets ?? [];
    if (!orders.length) return;
    const b = orders[Math.floor(Math.random() * orders.length)];
    state.fromRecs = new Set();
    state.product = null;
    setBasket([...b.items, b.hidden]); // stored as the leave-one-out split; the shop loads all of it
    announce(`Loaded a real order of ${b.items.length + 1} items. Suggestions updated.`);
    if (narrow) side.scrollIntoView({ block: "start" });
  });
  bar.addEventListener("click", () => side.scrollIntoView({ block: "start" }));
  if (narrow && typeof IntersectionObserver !== "undefined") {
    // the bar points down to the basket; once the basket is on screen it is not needed
    new IntersectionObserver(([entry]) => {
      bar.hidden = entry.isIntersecting;
    }).observe(side);
  }
  zoomIn.addEventListener("click", () => map.zoomBy(ZOOM_STEP));
  zoomOut.addEventListener("click", () => map.zoomBy(1 / ZOOM_STEP));
  zoomReset.addEventListener("click", () => map.resetView());

  function renderHow() {
    const { model, catalogue } = state;
    const tested = model.metrics?.[metricsKey(model, "cooccurrence")]?.n;
    story.textContent = [
      model.shop
        ? `Every suggestion comes from the orders of a UK online gift wholesaler: ${formatCount(model.shop.orders)} of them before October 2011, over ${formatCount(catalogue.length)} products.`
        : "",
      "The shop recomputes everything on your device as you click; the three methods are switched next to the basket's suggestions.",
      tested
        ? `To measure them, ${formatCount(tested)} later orders were replayed with one item left out, to see whether each method suggests it.`
        : "",
    ]
      .filter(Boolean)
      .join(" ");
    const [free, cand] = opts.llmRuns.map((key) => model.metrics?.[key]);
    if (free && cand) {
      llm.textContent = llmSentence({ free: free.hr10, candidates: cand.hr10, n: free.n }, catalogue.length, {
        k: opts.topK,
        listSize: opts.llmCandidates,
      });
      llm.hidden = false;
    }
  }

  async function load() {
    try {
      const [catalogue, model] = await Promise.all(
        [opts.catalogueUrl, opts.modelUrl].map((u) => fetch(u).then((r) => r.json())),
      );
      state.catalogue = catalogue;
      state.model = model;
      if (model.map) {
        mapBlock.hidden = false;
        canvas.setAttribute(
          "aria-label",
          `A 3D map of ${formatCount(catalogue.length)} products; products bought together sit close. Use the shop above to add products.`,
        );
        map.setData(model.map);
      }
      notice.textContent = "";
      if (narrow) bar.hidden = false;
      renderHow();
      render();
    } catch (err) {
      console.error("[recommend-widget]", err);
      notice.textContent = "The catalogue could not be loaded. Check your connection and try again.";
    }
  }
  load();

  return { element: root, state, setBasket, add, open };
}
