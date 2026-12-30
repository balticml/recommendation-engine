/*
 * The shop around the recommenders: list titles per method, product swatches, catalogue
 * search, prices and the measured numbers in plain words. Pure functions, no DOM.
 */

import { TOP_K } from "./recommenders.js";

/** @typedef {import("./recommenders.js").Product} Product */
/** @typedef {import("./recommenders.js").Method} Method */
/** @typedef {"orders" | "price" | "name"} Sort */

/**
 * The three methods and the titles of the shop's lists under each.
 * @type {{ key: Method, name: string, together: string, also: string, complete: string }[]}
 */
export const METHODS = [
  {
    key: "cooccurrence",
    name: "Bought together",
    together: "Frequently bought together",
    also: "Customers who bought this also bought",
    complete: "Complete your order",
  },
  {
    key: "item2vec",
    name: "Similar",
    together: "Similar products",
    also: "Similar to this",
    complete: "Goes with your basket",
  },
  { key: "popularity", name: "Bestsellers", together: "Bestsellers", also: "Bestsellers", complete: "Bestsellers" },
];

/**
 * Colour words of product names and the flat colour each one stands for.
 * @type {Record<string, string>}
 */
export const COLOURS = {
  red: "#B23A3A",
  pink: "#E8A3B6",
  blue: "#3D6FA8",
  green: "#4E8A5A",
  ivory: "#EFE7D2",
  white: "#FFFFFF",
  black: "#111111",
  gold: "#C9A23A",
  silver: "#BFC6C9",
  purple: "#7A5AA5",
  yellow: "#E9C84E",
  orange: "#DD7B3A",
  brown: "#7B5434",
  grey: "#8E9BA1",
};
/** @type {Record<string, string>} */
const COLOUR_ALIASES = { cream: "ivory", gray: "grey" };

/**
 * The COLOURS key a lower-case word stands for, or undefined.
 * @param {string} word
 * @returns {string | undefined}
 */
function colourOf(word) {
  const colour = COLOUR_ALIASES[word] ?? word;
  return Object.hasOwn(COLOURS, colour) ? colour : undefined;
}

/**
 * The colours a product name mentions, in order, at most three: "Red White Bunting" → [red, white].
 * @param {string} name
 * @returns {string[]}
 */
export function swatchColours(name) {
  /** @type {string[]} */
  const out = [];
  for (const word of name.toLowerCase().match(/[a-z]+/g) ?? []) {
    const colour = colourOf(word);
    if (colour && !out.includes(colour)) out.push(colour);
  }
  return out.slice(0, 3);
}

/** Words at the end of a name that describe a product rather than name its type. */
const NOT_A_TYPE = new Set(
  (
    "design designs set sets large small medium mini jumbo assorted colour colours retrospot polkadot " +
    "spotty spot spots paisley christmas garden girl boy home metal font tier tiers vintage doily skull " +
    "suki spaceboy woodland fairy pantry rustic charm style scandinavian english french antique classic " +
    "regency the and with for"
  ).split(" "),
);

/**
 * What a product is, from its name: "Regency Cakestand 3 Tier" → "Cakestand", "Lunch Bag Suki Design" → "Bag".
 * @param {string} name
 * @returns {string}  "" when the name has no word of three letters or more
 */
export function typeWord(name) {
  const words = (name.match(/[A-Za-z][A-Za-z']*/g) ?? []).filter((w) => w.length >= 3);
  /** @param {string} w */
  const isType = (w) => !NOT_A_TYPE.has(w.toLowerCase()) && !colourOf(w.toLowerCase());
  const word = words.findLast(isType) ?? words.at(-1) ?? "";
  return word && word[0].toUpperCase() + word.slice(1).toLowerCase();
}

/**
 * Catalogue indices whose name contains `query` (any case), most ordered, cheapest or A–Z
 * first; ties by name, then index. An unknown sort falls back to "orders".
 * @param {Product[]} catalogue
 * @param {{ query?: string, sort?: Sort }} [options]
 * @returns {number[]}
 */
export function filterCatalogue(catalogue, { query = "", sort = "orders" } = {}) {
  const q = query.trim().toLowerCase();
  /** @type {number[]} */
  const out = [];
  catalogue.forEach((p, i) => {
    if (!q || p.name.toLowerCase().includes(q)) out.push(i);
  });
  /** @type {(a: number, b: number) => number} */
  const byName = (a, b) =>
    catalogue[a].name < catalogue[b].name ? -1 : catalogue[a].name > catalogue[b].name ? 1 : a - b;
  /** @type {Record<Sort, (a: number, b: number) => number>} */
  const order = {
    name: byName,
    price: (a, b) => catalogue[a].price - catalogue[b].price || byName(a, b),
    orders: (a, b) => catalogue[b].baskets - catalogue[a].baskets || byName(a, b),
  };
  return out.sort(order[sort] ?? order.orders);
}

/**
 * Whole percent, one decimal below 10% so that 0.3% does not read as 0%.
 * @param {number} x  a share, 0 to 1
 */
export function formatPct(x) {
  const pct = x * 100;
  return `${pct < 10 ? pct.toFixed(1) : Math.round(pct)}%`;
}

/** @param {number} n */
export function formatCount(n) {
  return n.toLocaleString("en-GB");
}

/** @param {number} gbp */
export function formatPrice(gbp) {
  return `£${gbp.toLocaleString("en-GB", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
}

/**
 * The catalogue prices of `indices` added in pence, so a total never shows 24.749999.
 * @param {Product[]} catalogue
 * @param {number[]} indices
 * @returns {number}  pounds
 */
export function basketTotal(catalogue, indices) {
  return indices.reduce((sum, i) => sum + Math.round((catalogue[i]?.price ?? 0) * 100), 0) / 100;
}

/**
 * "Frequently bought together": the price of the ticked items of a bundle.
 * @param {Product[]} catalogue
 * @param {number[]} items
 * @param {Set<number>} selected
 */
export function bundleTotal(catalogue, items, selected) {
  return basketTotal(
    catalogue,
    items.filter((i) => selected.has(i)),
  );
}

/**
 * What the recommendations put in the basket: items added from a pick that are still there.
 * @param {Product[]} catalogue
 * @param {number[]} basket
 * @param {Set<number>} fromRecs
 * @returns {{ n: number, total: number }}
 */
export function addedFromRecs(catalogue, basket, fromRecs) {
  const kept = basket.filter((i) => fromRecs.has(i));
  return { n: kept.length, total: basketTotal(catalogue, kept) };
}

/**
 * The measured hit rate in plain words, next to random guessing.
 * @param {number} hr10
 * @param {number} products
 * @param {number} [k]
 */
export function hitSentence(hr10, products, k = TOP_K) {
  return `Tested on later real orders with one item left out: ${formatPct(hr10)} of the time that item is in the top ${k}; random: ${formatPct(k / products)}.`;
}

/**
 * The LLM comparison: free answers, then answers picked from a list of candidates.
 * @param {{ free: number, candidates: number, n: number }} hitRates  HR@10 of both runs, orders measured
 * @param {number} products
 * @param {{ k?: number, listSize: number }} options  `listSize`: candidates the second run chose from
 */
export function llmSentence({ free, candidates, n }, products, { k = TOP_K, listSize }) {
  const random = k / products;
  const likeRandom = Math.abs(free - random) < 0.005 ? ", the same as random guessing" : "";
  return `An LLM asked the same question finds the left-out item in ${formatPct(free)} of orders${likeRandom} (${formatPct(candidates)} when given ${listSize} candidates; measured on ${formatCount(n)} orders).`;
}
