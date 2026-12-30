/*
 * The three recommenders and the basket item behind each pick. Pure functions of model.json;
 * items are catalogue indices. They mirror `predict_*` in src/recommend/export.py and are
 * parity-tested against web/fixtures/recommend.json.
 */

/**
 * model.json, written by src/recommend/export.py. Every item is an index into catalogue.json.
 * @typedef {object} Model
 * @property {number[]} popular  best sellers, most ordered first
 * @property {Record<string, [number, number][]>} neighbors  item → [[other, weight × 10,000], …]
 * @property {string} [neighbors_method]  the model behind `neighbors`: "cooccurrence" or "ease"
 * @property {{ dim: number, q: number[][], scale: number[] }} embedding  int8 rows, one scale per item
 * @property {{ q: number[][], clusters: { label: string, center: number[], n: number }[] }} [map]  int8 3D positions
 * @property {Record<string, { hr10: number, n: number }>} [metrics]  test results per run name
 * @property {{ orders: number }} [shop]  train orders
 * @property {{ items: number[], hidden: number }[]} [test_baskets]  real test orders, as their leave-one-out split
 */
/** @typedef {{ name: string, price: number, baskets: number }} Product  a row of catalogue.json */
/** @typedef {{ index: number, score: number }} Pick */
/** @typedef {"cooccurrence" | "item2vec" | "popularity"} Method  the widget's three methods */

export const TOP_K = 10;

/**
 * The run whose numbers describe a method: "Bought together" ships the neighbour lists of
 * whichever method won on validation (co-occurrence or EASE), named in `neighbors_method`.
 * @param {Model} model
 * @param {Method} method
 * @returns {string}
 */
export function metricsKey(model, method) {
  return method === "cooccurrence" ? (model.neighbors_method ?? "cooccurrence") : method;
}

/**
 * Highest score first; equal scores by catalogue index ascending, so every method is deterministic.
 * @param {Pick} a
 * @param {Pick} b
 */
export function byScoreThenIndex(a, b) {
  return b.score - a.score || a.index - b.index;
}

/**
 * The best sellers not in the basket; the score shown is the item's train basket count.
 * @param {Model} model
 * @param {number[]} basket
 * @param {number} [k]
 * @param {Product[]} [catalogue]
 * @returns {Pick[]}
 */
export function recommendPopular(model, basket, k = TOP_K, catalogue = []) {
  const inBasket = new Set(basket);
  const out = [];
  for (const index of model.popular) {
    if (out.length === k) break;
    if (!inBasket.has(index)) out.push({ index, score: catalogue[index]?.baskets ?? 0 });
  }
  return out;
}

/**
 * The sum of each basket item's neighbour weights. They are integers, so the sum is exact and
 * the order matches Python's.
 * @param {Model} model
 * @param {number[]} basket
 * @param {number} [k]
 * @returns {Pick[]}
 */
export function recommendCooccurrence(model, basket, k = TOP_K) {
  const inBasket = new Set(basket);
  /** @type {Map<number, number>} */
  const scores = new Map();
  for (const b of basket) {
    for (const [index, score] of model.neighbors[b] ?? []) {
      if (!inBasket.has(index)) scores.set(index, (scores.get(index) ?? 0) + score);
    }
  }
  return [...scores]
    .map(([index, score]) => ({ index, score }))
    .sort(byScoreThenIndex)
    .slice(0, k);
}

/** @type {WeakMap<Model, Float64Array[]>} */
const vectorCache = new WeakMap();

/**
 * Unit-length vectors, one per item, decoded once per model from the int8 table (q × scale).
 * @param {Model} model
 * @returns {Float64Array[]}
 */
export function embeddingVectors(model) {
  const cached = vectorCache.get(model);
  if (cached) return cached;
  const { q, scale, dim } = model.embedding;
  const vectors = q.map((row, i) => {
    const v = new Float64Array(dim);
    let norm = 0;
    for (let j = 0; j < dim; j++) {
      v[j] = row[j] * scale[i];
      norm += v[j] * v[j];
    }
    norm = Math.sqrt(norm) || 1;
    for (let j = 0; j < dim; j++) v[j] /= norm;
    return v;
  });
  vectorCache.set(model, vectors);
  return vectors;
}

/**
 * @param {Float64Array} a
 * @param {Float64Array} b
 */
function dot(a, b) {
  let s = 0;
  for (let j = 0; j < a.length; j++) s += a[j] * b[j];
  return s;
}

/**
 * Cosine to the mean of the basket's unit vectors, rounded to 1e-6 like the Python side.
 * @param {Model} model
 * @param {number[]} basket
 * @param {number} [k]
 * @returns {Pick[]}
 */
export function recommendEmbedding(model, basket, k = TOP_K) {
  const vectors = embeddingVectors(model);
  const known = basket.filter((i) => i >= 0 && i < vectors.length);
  if (!known.length) return [];
  const dim = model.embedding.dim;
  const mean = new Float64Array(dim);
  for (const i of known) {
    const v = vectors[i];
    for (let j = 0; j < dim; j++) mean[j] += v[j] / known.length;
  }
  const inBasket = new Set(basket);
  /** @type {Pick[]} */
  const out = [];
  vectors.forEach((v, index) => {
    if (!inBasket.has(index)) out.push({ index, score: Math.round(dot(mean, v) * 1e6) / 1e6 });
  });
  return out.sort(byScoreThenIndex).slice(0, k);
}

/** @type {Record<Method, (model: Model, basket: number[], k?: number, catalogue?: Product[]) => Pick[]>} */
export const RECOMMENDERS = {
  popularity: recommendPopular,
  cooccurrence: recommendCooccurrence,
  item2vec: recommendEmbedding,
};

/**
 * The basket item whose neighbour list gives `index` its largest weight, or -1.
 * @param {Model} model
 * @param {number[]} basket
 * @param {number} index
 * @returns {number}
 */
export function strongestSource(model, basket, index) {
  let best = -1;
  let bestScore = 0;
  for (const b of basket) {
    for (const [other, score] of model.neighbors[b] ?? []) {
      if (other === index && score > bestScore) {
        best = b;
        bestScore = score;
      }
    }
  }
  return best;
}

/**
 * The basket item whose embedding is closest to `index`, or -1; ties go to the earlier item.
 * @param {Model} model
 * @param {number[]} basket
 * @param {number} index
 * @returns {number}
 */
export function closestInBasket(model, basket, index) {
  const vectors = embeddingVectors(model);
  let best = -1;
  let bestScore = -Infinity;
  for (const b of basket) {
    if (!vectors[b] || !vectors[index]) continue;
    const s = dot(vectors[b], vectors[index]);
    if (s > bestScore) {
      best = b;
      bestScore = s;
    }
  }
  return best;
}

/**
 * The basket item a method's pick is explained by; -1 for best sellers, which have none.
 * @param {Model} model
 * @param {Method} method
 * @param {number[]} basket
 * @param {number} index
 * @returns {number}
 */
export function reasonSource(model, method, basket, index) {
  if (method === "cooccurrence") return strongestSource(model, basket, index);
  if (method === "item2vec") return closestInBasket(model, basket, index);
  return -1;
}
