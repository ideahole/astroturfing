# Astroturfing Is a Pricing Problem: code and results

Replication package for the paper *"Astroturfing Is a Pricing Problem:
Provenance-Priced Aggregation for Manipulation-Resistant Web Ratings."*

The paper measures the robustness of a web rating by its **manipulation price**,
the minimum adversary spend that moves it to a target, and proposes
**provenance-priced aggregation**, which weights each review by what its
author's account would cost to acquire. This package holds the code for every
experiment in the paper, the measured results those runs produced, and the
script that draws the paper's figure.

Everything runs on one CPU core except the optional GraphSAGE detector. No API
keys, accounts, network access or hosted services are needed at run time; the
two corpora are public downloads described in Section 3.

---

## 1. Layout

```
.
├── README.md
├── requirements.txt
├── pricetag/                  library: price sheet, aggregators, closed forms
├── verify_theorems.py         30 closed-form checks against exhaustive search
├── verify_revision.py         8 checks of Theorems 1-2 and Propositions 2-3
├── check_mixed_attacks.py     450 mixed-allocation cases vs. single-class
├── rq3_detector_ledger.py     Yelp loader, price classes, detectors (Table 8)
├── rq3b_priceloss.py          price-weighted training loss (Sec. 6.7)
├── rq3c_asof.py               point-in-time detector features (Table 8)
├── rq7_graph_detector.py      GraphSAGE detector on rebuilt relations (Table 8)
├── rq10_canonical.py          shared protocol definitions (estimators, constants)
├── rq10e_exact.py             exact prices on the ladder of Sec. 3.2 (Table 4, Fig. 1)
├── make_rq10f.py, rq10f_aware.py   same protocol, manufacture-aware sheet (Table 4)
├── rq2c_amazon.py             Amazon loader and corpus statistics
├── rq2d_amazon_seeds.py, rq2e_amazon_net.py   Amazon clean error (Table 5)
├── rq2f_amazon_exact.py       Amazon exact prices (Table 5)
├── rq4_price_collapse.py, rq4c_floor.py   rating price vs. context price (Sec. 6.9)
├── rq4b_retrieval_attack.py   BM25 context-control attack (Sec. 6.9)
├── rq5b_certificates.py       count vs. price certificates (Sec. 6.8)
├── rq6e_exact.py              ablation and wrong-sheet rows (Tables 6-7)
├── rq6f_labour.py, rq6f_extra.py, rq6h_aware.py   filler route, labour,
│                              tenure-gated and manufacture-aware sheets (Table 7)
├── rq6g_pit.py                classes as of each review's date (Table 7)
├── rq6i_breakeven.py          break-even aged-account price and labour (Sec. 6.6)
├── rq9_equity.py, rq9b_equity_dial.py, rq9c_dial_exact.py, rq9d_aware.py
│                              class composition, voice share, equity dial (Tables 3, 9)
├── rq11_reinsert.py           re-inserted filtered reviews; IRLS monotonicity check
├── stats_extra.py             exact permutation p-values, bootstrap intervals
└── results/
    ├── make_figure_frontier.py   draws Figure 1 from rq10e_results.json
    ├── *.json                    measured results, one file per experiment
    ├── logs/                     stdout of each run, for numbers not in JSON
    └── fig_frontier.{pdf,png}
```

Scripts import each other by module name and resolve `pricetag` from the
current directory, so **run every script from this top-level directory**. Each
writes its output into `results/`.

---

## 2. Environment

Measured on Python 3.12 with numpy 1.26.4, scipy 1.17.0, scikit-learn 1.8.0 and
matplotlib 3.10.8:

```bash
python -m venv .venv && . .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`rq7_graph_detector.py` additionally needs `torch` and `torch_geometric`. BM25 is
implemented inside `rq4b_retrieval_attack.py`.

---

## 3. Getting the data

Both corpora are public. Create a `data/` directory here with two
subdirectories, `data/yelp` and `data/amazon`, and place the files as shown.
The scripts read these two locations by default; override with the environment
variables `YELP_META` and `PRICETAG_DATA` if you keep the data elsewhere.

### 3.1 YelpNYC (raw release)

The paper uses the **raw** YelpNYC release from Rayana and Akoglu, *Collective
Opinion Spam Detection: Bridging Review Networks and Metadata*, KDD 2015 — the
one carrying reviewer ids, ratings, dates and the platform's filter decision.
The widely circulated preprocessed graph version keeps only anonymised
normalised features and **cannot** be used here: it has no reviewer identity,
timestamp or rating, so no price can be assigned.

Landing page: <https://shebuti.com/yelpnyc-dataset/>
(The Stony Brook ODDS mirror at `odds.cs.stonybrook.edu/yelpnyc-dataset/` is
currently unreachable over HTTPS — its TLS handshake fails — so use the page
above. An archived copy is on the Wayback Machine.)

The data files ship inside the SpEagle code bundle linked from that page as
`[CODE]`, a Dropbox folder of about 253 MiB that needs no login:

```
https://www.dropbox.com/sh/iqcuj0363zcj3go/AAAvbZVR_PSNyJX8AXUXpBqea?dl=1
```

Unpack it and copy the extension-less file named `metadata` to:

```
data/yelp/metadata
```

That single file is all the Yelp experiments need; `reviewContent` and
`reviewGraph` are not used. Its format is tab-separated with **no header row**
and five columns in this order:

```
user_id <TAB> prod_id <TAB> rating <TAB> label <TAB> date
```

with `label = -1` for a review filtered by the platform and `label = 1` for a
recommended one. Sanity check after copying — the file should have 359,052
rows, 160,225 distinct reviewer ids, 923 distinct business ids, and 10.27 % of
rows labelled `-1`:

```bash
wc -l data/yelp/metadata                     # 359052
awk -F'\t' '$4==-1' data/yelp/metadata | wc -l   # 36885
```

If the Dropbox link ever moves, the landing page also gives an email address for
requesting the dataset directly from its maintainer. The bundle's own README
states the data is **available for academic use only, not for commercial use**.

### 3.2 Amazon Reviews 2023

Two categories, `All_Beauty` and `Appliances`, chosen because their items carry
listed prices. Landing page: <https://amazon-reviews-2023.github.io/>

Download four files into `data/amazon/`, keeping these exact names:

```bash
mkdir -p data/amazon && cd data/amazon
B=https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw
curl -O $B/review_categories/All_Beauty.jsonl.gz
curl -O $B/review_categories/Appliances.jsonl.gz
curl -O $B/meta_categories/meta_All_Beauty.jsonl.gz
curl -O $B/meta_categories/meta_Appliances.jsonl.gz
```

Expected sizes, which also identify the exact snapshot used in the paper:

| file                       | bytes       |
|----------------------------|-------------|
| `All_Beauty.jsonl.gz`      | 94,441,517  |
| `Appliances.jsonl.gz`      | 270,209,794 |
| `meta_All_Beauty.jsonl.gz` | 39,871,253  |
| `meta_Appliances.jsonl.gz` | 66,406,659  |

Each line is one JSON record. Reviews carry `rating`, `parent_asin`, `user_id`
and `timestamp` (Unix epoch in **milliseconds**); metadata carries `price` and
`parent_asin`, and items are joined on `parent_asin`, not `asin`. `price` is a
JSON number or `null` — it is absent for about 83 % of `All_Beauty` items and
45 % of `Appliances` items, which is why the experiments retain only items with
a listed price and at least three reviews.

A Hugging Face mirror exists at `McAuley-Lab/Amazon-Reviews-2023`, but it loads
through a dataset script that recent `datasets` releases refuse to execute, and
it has no parquet conversion for these configurations. The direct downloads
above are the reliable route.

---

## 4. Reproducing the paper

### 4.1 Where every reported number comes from

| Paper item | Script | Stored result (in `results/`) |
|---|---|---|
| Table 2, corpus sizes | `rq3_detector_ledger.py`, `rq2c_amazon.py` | `logs/rq3_detector_ledger.log`, `logs/rq2c_amazon.log` |
| Table 3, class composition and weight share | `rq9_equity.py` | `logs/rq9_equity.log` |
| Sec. 5, 30 + 8 closed-form checks | `verify_theorems.py`, `verify_revision.py` | `logs/verify_theorems.log`, `logs/verify_revision.log` |
| Sec. 5, 450 mixed allocations | `check_mixed_attacks.py` | `logs/check_mixed_attacks.log` |
| Sec. 5, IRLS monotonicity check | `rq11_reinsert.py` | `rq11_results.json` |
| Table 4 top block, Figure 1, downward attacks, paired test, run time | `rq10e_exact.py --seed S` (S = 0..4), then `--merge 5` | `rq10e_part*.json`, `rq10e_results.json`, `logs/rq10e_*` |
| Table 4 bottom block | `make_rq10f.py`, then `rq10f_aware.py --seed S` and `--merge 5` | `rq10f_part*.json`, `rq10f_results.json` |
| Sec. 6.1 bootstrap intervals; Sec. 6.3 median on reachable corpora | `stats_extra.py` | `stats_extra.json` |
| Sec. 6.3, re-inserted filtered reviews | `rq11_reinsert.py` | `rq11_results.json` |
| Table 5, exact prices | `rq2f_amazon_exact.py CATEGORY SCENARIO` | `rq2f_*.json` |
| Table 5, clean error | `rq2d_amazon_seeds.py`, `rq2e_amazon_net.py` | `rq2d_results.json`, `rq2e_results.json` |
| Table 6 | `rq6e_exact.py` | `rq6e_results.json` |
| Table 7, first block, and the Theorem 1 gap check | `rq6e_exact.py`, `rq6f_labour.py` | `rq6e_results.json`, `rq6f_results.json` |
| Table 7, manufacture-aware block | `rq6f_extra.py`, `rq6h_aware.py` | `rq6f_results.json` |
| Table 7, classes as of each review's date | `rq6g_pit.py` | `rq6g_results.json` |
| Sec. 6.6, break-even prices | `rq6i_breakeven.py` | `rq6i_results.json` |
| Table 8 | `rq3_detector_ledger.py`, `rq3c_asof.py`, `rq7_graph_detector.py`, `stats_extra.py` | `rq3_results.json`, `rq3c_asof_results.json`, `rq7_results.json`, `stats_extra.json` |
| Sec. 6.7, re-weighted training loss | `rq3b_priceloss.py` | `logs/rq3b_priceloss.log` |
| Sec. 6.8 | `rq5b_certificates.py` | `rq5b_results.json`, `logs/rq5b_certificates.log` |
| Sec. 6.9 | `rq4b_retrieval_attack.py`, `rq4c_floor.py` | `rq4b_results.json`, `logs/rq4c_floor.log` |
| Table 9 and Sec. 6.10 | `rq9_equity.py`, `rq9b_equity_dial.py`, `rq9c_dial_exact.py`, `rq9d_aware.py` | `rq9*_results.json`, `logs/rq9*.log` |

### 4.2 Commands

```bash
# theory checks (no data needed)
python verify_theorems.py
python verify_revision.py

# Yelp
python check_mixed_attacks.py
python rq3_detector_ledger.py
python rq3b_priceloss.py
python rq3c_asof.py
for s in 0 1 2 3 4; do python rq10e_exact.py --seed $s; done; python rq10e_exact.py --merge 5
python make_rq10f.py
for s in 0 1 2 3 4; do python rq10f_aware.py --seed $s; done; python rq10f_aware.py --merge 5
python rq6e_exact.py
python rq6f_labour.py && python rq6f_extra.py && python rq6h_aware.py
python rq6g_pit.py
python rq6i_breakeven.py
python rq9_equity.py && python rq9b_equity_dial.py && python rq9c_dial_exact.py && python rq9d_aware.py
python rq11_reinsert.py
python stats_extra.py

# Amazon
python rq2c_amazon.py
python rq2d_amazon_seeds.py
python rq2e_amazon_net.py
for c in Appliances All_Beauty; do
  for s in gross+commission gross seller-net; do python rq2f_amazon_exact.py $c $s; done
done
python rq5b_certificates.py
python rq4b_retrieval_attack.py
python rq4c_floor.py

# optional, needs torch and torch_geometric
python rq7_graph_detector.py

# Figure 1
cd results && python make_figure_frontier.py
```

### 4.3 Run time and determinism

On one core, a single draw of `rq10e_exact.py` or `rq10f_aware.py` takes about
2.5 minutes, each `rq2f_amazon_exact.py` run 10 to 40 minutes, and every other
script a few minutes; the draws are independent and can run in parallel. Every
experiment seeds its own generator and the corpora are fixed snapshots, so
reruns reproduce the stored results; wall-clock timings and the GraphSAGE
training of `rq7_graph_detector.py` are the only quantities expected to vary.
A different data snapshot (check the byte sizes in Section 3.2) will move the
item counts.

---

## 5. Scope

The price ladders used by the scripts are anchored to published measurements
of account markets and to public fee schedules, as described in the paper; the
aged-account rungs are assumptions, and Table 7 reports how much each result
depends on them. No experiment transacts with any market or injects anything
into a live platform.
