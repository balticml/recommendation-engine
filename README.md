# recommendation-engine

"Customers who bought this also bought" on the real orders of an online shop, a
[Baltic ML](https://balticml.eu) demo. Three methods run as plain JavaScript in the visitor's
browser and are measured on held-out baskets, next to an open LLM asked the same question in
words.

- Data: [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii)
  (CC BY 4.0): two years of invoices of a UK online gift wholesaler, December 2009 to December
  2011; 36,108 baskets of 3,529 products after cleaning (`data.py`).
- Methods: best sellers (popularity), item-item co-occurrence (cosine, Jaccard or asymmetric
  weighting of basket co-counts), EASE (a closed-form item-item model, Steck 2019) and item2vec
  (64-dimensional item embeddings, skip-gram with negative sampling over basket pairs). The
  widget's "Bought together" runs whichever neighbour model won on validation: EASE.
- Baseline: Qwen 2.5 7B instruct, 4-bit (q4_K_M), on Ollama, zero-shot, asked in plain words
  to name ten products the customer is likely to add, with and without a list of candidates.
- Runtime: the catalogue, the best-seller list, the neighbour lists and the int8 vectors are
  JSON files; the widget is a small shop that ranks the catalogue for any basket in a few
  milliseconds.

## The problem

Every product page and every basket has a slot for "you might also like". Filling it needs
no large model: the signal is in the shop's own orders. This repo is the whole path: data,
four methods, a leave-one-out test against an LLM, export, web page.

## Results

<!-- RESULTS:BEGIN -->
**Leave-one-out on the test baskets (from 01 October 2011)**

| run | method | HR@10 % | MRR@10 | coverage@10 % | n baskets | seconds | notes |
|---|---|---|---|---|---|---|---|
| 20261104-100835-popularity | popularity | 3.0 | 0.011 | 1.1 | 4865 | 0 | — |
| 20261104-100836-cooccurrence | cooccurrence | 23.2 | 0.114 | 51.6 | 4865 | 13 | 70,580 params |
| 20261104-100948-item2vec | item2vec | 15.6 | 0.070 | 47.0 | 4865 | 200 | 451,712 params |
| 20261104-125250-qwen2.5-7b | qwen2.5:7b-instruct-q4_K_M | 0.3 | 0.003 | — | 300 | 134 | 890 ms per basket, 904 unmatched |
| 20261104-125519-qwen2.5-7b-candidates | qwen2.5:7b-instruct-q4_K_M | 2.7 | 0.017 | — | 300 | 199 | 1297 ms per basket, 43 unmatched |
| 20261105-100116-cooccurrence | cooccurrence | 24.7 | 0.123 | 53.3 | 4865 | 12 | 70,580 params |
| 20261105-100116-ease | ease | 33.3 | 0.161 | 60.5 | 4865 | 3 | 105,870 params |

**Browser artifact**

| artifact | items | neighbours | embedding | map | catalogue.json | model.json |
|---|---|---|---|---|---|---|
| shop | 3,529 | 105,870 (1169 KB) | int8 × 64 (752 KB) | 42 KB | 271 KB | 1974 KB |
<!-- RESULTS:END -->

What the numbers say:

- EASE wins: one basket in three (33.3%) has its hidden product in the top ten, against
  23.2% for plain co-occurrence (cosine, run `20261104-100836`) and 24.7% for its best
  weighting (Jaccard, 20 neighbours, run `20261105-100116-cooccurrence`). EASE learns item-item
  weights jointly instead of one pair at a time, so it can discount a product that comes with
  everything and give negative weight to substitutes. Best sellers alone find the hidden
  product one time in thirty-three.
- Both were tuned on the validation split only (train baskets from 2011-07-24 on).
  Co-occurrence: neighbours 20, 50 or 100 × cosine, Jaccard or asymmetric (alpha 0.3, 0.5,
  0.7); best 26.8% (Jaccard, 20). EASE: lambda from 5 to 2,000 × 20 or 30 neighbours; the
  planned grid started at 50, and because its best value sat at that edge the grid was
  extended down to 5. Chosen: lambda 10, 30 neighbours, 34.3% on validation with the truncated
  lists; the untruncated model scores 34.0% at the same lambda and 34.5% at its best lambda
  (50), so truncation costs 0.2 points. The integer weights the browser receives reproduce the
  test score (33.3%).
- The embedding model does not catch up. Its recipe was chosen on the same split (48
  combinations of dimension, epochs, learning rate, negatives and subsampling, `search.json`
  in the run directory) and reaches 15.6% on the test months. With baskets this large,
  modelling pairs directly beats compressing them into 64 numbers per item.
- The open LLM asked in plain words finds the hidden product in 1 of its 300 baskets: 36% of
  its answer lines are not a product of the shop and 61% repeat a product already in the
  basket, which every method is forbidden to do. Given the 100 best sellers to choose from it
  reaches 2.7% (8 baskets), no better than the best-seller list itself, at 0.9 to 1.3 seconds
  per basket on a GPU.

Leave-one-out: for every test basket with at least three products, one product is hidden at
random (one seeded draw, the same hidden items for every method) and the method ranks the
whole catalogue from the rest. HR@10 is the share of baskets whose hidden product is in the
top ten, MRR@10 rewards it for being near the top, coverage is the share of the catalogue that
ever appears in a top ten. The LLM sees a seeded sample of 300 of those baskets (product
names, no codes) and answers with names, matched to the catalogue by normalised exact name or
a close fuzzy match; a name that two products share counts as a hit for either, and unmatched
lines count as misses. Coverage is only reported for runs that saw every test basket. Run
directories are local and not committed; the table is regenerated from them by
`recommend-report`.

## Reproduce

```bash
uv sync                                                        # torch from the CUDA 12.8 index
uv run recommend-data                                          # xlsx -> data/baskets.parquet, catalogue, shop
uv run recommend-baseline --config configs/baseline-popularity.yaml
uv run recommend-baseline --config configs/baseline-cooccurrence-cosine.yaml  # untuned, the 23.2% row
uv run recommend-baseline --config configs/baseline-cooccurrence.yaml  # validation grid, ~5 min
uv run recommend-baseline --config configs/baseline-ease.yaml          # validation grid, a few minutes
uv run recommend-train --config configs/item2vec.yaml          # validation grid + fit, ~1.5 h on a GPU
uv run recommend-baseline --config configs/baseline-qwen2.5-7b.yaml             # Ollama
uv run recommend-baseline --config configs/baseline-qwen2.5-7b-candidates.yaml
uv run recommend-eval --all
uv run recommend-export --run runs/<timestamp>-item2vec --out artifacts/shop
uv run recommend-report --readme README.md
```

The workbook `online_retail_II.xlsx` goes into `data/raw/` (UCI, 46 MB). CPU-only machine:
`uv sync --no-install-package torch`, then
`uv pip install torch --index-url https://download.pytorch.org/whl/cpu`.

## How it works

1. `data.py`: invoices become baskets: no cancellations, positive quantity and price, real
   product codes only, upper-cased (the source mixes `85123a` and `85123A`), one row per
   product. The catalogue is the products seen in at least 20 train baskets, so the test months
   shape nothing; baskets with fewer than two catalogue products are dropped. Train is
   everything before 2011-10-01, test the rest. A product's price is its median unit price over
   train rows.
2. `models.py`: popularity ranks by train basket count; co-occurrence keeps each item's
   nearest neighbours by a weighting of co-counts and sums them over the basket; EASE solves
   B = -P / diag(P) with P = (X^T X + lambda I)^-1 over the binary basket-item matrix, keeps
   each row's largest weights by magnitude and is scored by the same sum; item2vec trains two
   embedding tables with negative sampling and ranks by cosine between input vectors (on
   validation that beat the trained dot product; the torch training is `sgns.py`). Ties are
   broken by id so the browser reproduces every list.
3. `baseline.py`: popularity, co-occurrence and EASE as run dirs, each optionally tuned on
   the validation split first (`search` in the config, trials in `search.json`); `llm.py`: the
   LLM through a local Ollama server (resumable, tokens and latency recorded, stored answers
   matched again with `--rematch`); `train.py`: the same for item2vec.
4. `evaluate.py`: the leave-one-out above, every run scored the same way, and the validation
   search both `baseline.py` and `train.py` use. The split dates, k and the seed are in
   `protocol.py`, the run directory layout in `runs.py`, config loading in `config.py`.
5. `export.py` + `web/`: the evaluated popularity counts and the neighbour lists of the
   co-occurrence or EASE run with the higher validation score (`neighbors_method` in
   `model.json`), ids as catalogue indices, neighbour scores as integers, vectors int8 with one
   scale per item; `web/fixtures/recommend.json` holds 40 baskets with the expected top ten per
   method, which the JavaScript port reproduces exactly (the fixtures and `artifacts/shop/` are
   committed, so CI runs the parity test). The widget's "Load a real order" button fills the
   basket with one of 200 test orders of 3 to 8 products, so a visitor can read them; the
   metrics above use every test order. The widget shows three lists: on a product page
   "Frequently bought together" (the top two for that product) and "Customers who bought this
   also bought" (the next eight), next to the basket "Complete your order" (the top six for the
   whole basket). The 3D map sits under "How it works", or wherever the page passes `mapRoot`.
6. `layout.py`: the map in the widget. t-SNE of the item vectors places every product in 3D,
   k-means cuts the catalogue into 60 regions, and a region is named after the word that covers
   a quarter of its products and is rarest elsewhere ("Christmas", "Doormat", "Metal Sign").

## Web widget

Five ES modules in `web/`, no build step and no dependencies. A page copies them as one folder
next to `catalogue.json` and `model.json`:

| file | role |
|---|---|
| `recommend-widget.js` | entry: `createRecommendWidget(root, options)`, the shop's DOM |
| `recommenders.js` | the three methods and the basket item behind each pick |
| `shop.js` | list titles per method, colour swatches, search, prices, copy |
| `map-geometry.js` | rotation, projection, zoom and label placement of the 3D map |
| `map-canvas.js` | the map on a canvas: drawing, drag, zoom, pick |

`createRecommendWidget` returns `{ element, state, setBasket, add, open }`. `add` and `open`
ignore an index that is not in the loaded catalogue, so they do nothing until the data is there.
`recommend-widget.css` styles everything the widget creates, on the page's colour and font
tokens. `recommend-widget.test.js` holds the unit and parity tests; `index.html` is a dev page
(`python -m http.server 8000` at the repo root, then open `/web/`).

## Development

```bash
uv run ruff check . && uv run ruff format --check .   # lint and format
uv run mypy                                           # strict, src and tests
uv run pytest                                         # planted data, CPU, seconds
node --test "web/*.test.js"                           # widget, parity with Python on the shipped model
npx prettier@3.3.3 --check "web/*.js"                 # widget format
npx -p typescript@5.6.3 tsc -p jsconfig.json          # widget JSDoc types
```

CI runs all of them, Python on 3.11 and 3.12 from the lockfile with the CPU build of torch.

## Design

- **Neighbour lists, not a model runtime.** Co-occurrence and EASE both ship as a short list
  of weighted neighbours per product (EASE: 30), and a basket is scored by adding them up: a
  few lines of JavaScript, no library on the page. For EASE this means truncating a dense
  item × item matrix; `search.json` records the HR@10 of both (`hr10`, `hr10_dense`) for every
  trial.
- **Integers and a tie rule, so two languages agree exactly.** Weights are stored × 10,000 as
  integers, item2vec scores are rounded to 1e-6, and equal scores go to the lower id. The
  Python reference (`predict_*` in `export.py`) writes the expected top ten of 40 real orders,
  and the node tests replay them against the committed `model.json`. The cost: every method
  exists twice.
- **int8 vectors with one scale per item.** Small integers instead of floats keep the 64
  numbers per product at 752 KB of JSON for the whole catalogue; the parity fixtures are
  computed on the dequantised vectors, so what is tested is what the browser sees.
- **The test months decide nothing.** The catalogue is the products of train baskets and every
  setting is chosen on the validation split, which ends where the test months begin.
- **One run contract.** Each stage writes a run directory with `config.yaml` and
  `summary.json`; `recommend-eval` adds `eval.json`, and `recommend-report` reads only those.
- **torch only where it trains.** `sgns.py` is the one module that imports it; evaluation,
  export and the other methods run without it.
- **Pure modules apart from the DOM.** The recommenders, the shop's copy and the map geometry
  are pure functions, tested in Node; only `recommend-widget.js` and `map-canvas.js` touch the
  page.

## Limitations

- One shop, mostly UK wholesale customers buying gifts in bulk; baskets are large (median 17
  products), which makes item-item methods strong and the hidden-item test forgiving.
- The test months are October to December: Christmas stock. Methods that learnt from the
  previous Christmas have an advantage the LLM does not.
- Prices are shown but not used: a real slot would re-rank by margin, stock and what the shop
  wants to sell.
- The LLM is a zero-shot baseline on 300 baskets: it sees product names only, none of the
  shop's orders.
- item2vec trains on a GPU; the seed fixes the initialisation and the sampling, but CUDA
  kernels are not bit-reproducible, so a refit can differ in the last decimals.

## Licence

Apache-2.0. Online Retail II: CC BY 4.0 (Chen, D. 2019, UCI Machine Learning Repository).
