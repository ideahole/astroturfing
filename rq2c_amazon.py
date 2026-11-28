"""RQ2c -- replicating the injection experiment on a different price structure.

The Yelp experiments price a review by its author's account history. If
provenance pricing only works when prices come from account age, the finding is
about Yelp rather than about pricing. Amazon supplies an independent structure:
\\citet{he2022market} document that the seller of a fake verified-purchase review
reimburses the reviewer's full product cost plus a commission averaging \\$6.24,
so the price of that review is set by the ITEM, not by the account. An
unverified-purchase review requires no purchase and costs only an account.

  price(verified review)   = item price + $6.24     [He et al., Mkt Sci 2022]
  price(unverified review) = $0.10                  [Thomas et al., USENIX 2013]

Nothing about this ladder resembles the Yelp one: it is per-item rather than
per-account, spans a range set by retail prices, and its cheap rung is defined
by a platform flag rather than by behaviour. If the Yelp result replicates here,
it is a property of pricing rather than of one dataset.

Usage:  python rq2c_amazon.py [category ...]
"""

from __future__ import annotations

import gzip
import json
import os
import sys
from collections import defaultdict

import numpy as np
from scipy import stats

sys.path.insert(0, ".")
from pricetag.aggregators import (  # noqa: E402
    mean, median, price_huber, price_huber_mallows, price_weighted_mean,
    trimmed_mean,
)
from rq4_price_collapse import SCRATCH, parse_price  # noqa: E402

COMMISSION = 6.24          # He et al. 2022, mean commission per fake review
C_UNVERIFIED = 0.10        # Thomas et al. 2013, phone-verified bulk account
BUDGETS = [10.0, 100.0, 1_000.0, 10_000.0]
MIN_REVIEWS = 30
MAX_ITEMS = 150
MAX_INJECT = 40_000
R_MAX = 5.0

AGGS = [
    ("mean", mean, {}),
    ("median", median, {}),
    ("trimmed_mean", trimmed_mean, {}),
    ("price_weighted_mean", price_weighted_mean, {}),
    ("mallows b=0.8", price_huber_mallows, {"b": 0.8}),
    ("schweppe b=1", price_huber, {"b": 1.0}),
]


def load_items(category: str) -> dict[str, dict]:
    agg: dict[str, dict] = defaultdict(lambda: {"r": [], "v": []})
    with gzip.open(os.path.join(SCRATCH, f"{category}.jsonl.gz"),
                   "rt", encoding="utf-8") as fh:
        for line in fh:
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            a = d.get("parent_asin") or d.get("asin")
            rat = d.get("rating")
            if a is None or rat is None:
                continue
            agg[a]["r"].append(float(rat))
            agg[a]["v"].append(bool(d.get("verified_purchase")))
    return agg


def load_prices(category: str) -> dict[str, float]:
    out = {}
    with gzip.open(os.path.join(SCRATCH, f"meta_{category}.jsonl.gz"),
                   "rt", encoding="utf-8") as fh:
        for line in fh:
            try:
                m = json.loads(line)
            except json.JSONDecodeError:
                continue
            a, p = m.get("parent_asin"), parse_price(m.get("price"))
            if a and p is not None:
                out[a] = p
    return out


def best_response_shift(vals, pw, fn, budget, classes):
    base = fn(vals, pw)
    best, best_cls = 0.0, "none"
    for nm, c in classes:
        m = int(min(budget // c, MAX_INJECT))
        if m <= 0:
            continue
        v = np.concatenate([vals, np.full(m, R_MAX)])
        p = np.concatenate([pw, np.full(m, c)])
        s = fn(v, p) - base
        if s > best:
            best, best_cls = s, nm
    return best, best_cls


def main(argv: list[str]) -> int:
    cats = argv[1:] or ["Appliances"]
    rng = np.random.default_rng(20260824)

    items = []
    for cat in cats:
        print(f"reading {cat} ...")
        agg, prices = load_items(cat), load_prices(cat)
        for asin, d in agg.items():
            p = prices.get(asin)
            if p is None or len(d["r"]) < MIN_REVIEWS:
                continue
            items.append((cat, asin, np.array(d["r"], float),
                          np.array(d["v"], bool), p))
    print(f"items with >={MIN_REVIEWS} reviews and a listed price: {len(items):,}")
    if len(items) > MAX_ITEMS:
        items = [items[i] for i in rng.choice(len(items), MAX_ITEMS, replace=False)]

    ver_frac = np.mean([v.mean() for _, _, _, v, _ in items])
    med_price = np.median([p for _, _, _, _, p in items])
    print(f"evaluating {len(items)} items | verified-purchase share {100*ver_frac:.1f}%"
          f" | median item price ${med_price:,.2f}")
    print(f"price ladder is per-ITEM: verified = item price + ${COMMISSION}, "
          f"unverified = ${C_UNVERIFIED}\n")

    fid = {n: [] for n, _, _ in AGGS}
    shifts = {n: {b: [] for b in BUDGETS} for n, _, _ in AGGS}
    chosen = {n: {b: [] for b in BUDGETS} for n, _, _ in AGGS}
    SUB, REPS = 20, 6

    for _, _, vals, ver, item_price in items:
        c_ver = item_price + COMMISSION
        pw = np.where(ver, c_ver, C_UNVERIFIED)
        classes = (("unverified", C_UNVERIFIED), ("verified", c_ver))
        truth = float(np.mean(vals))
        for nm, f, kw in AGGS:
            fn = (lambda vv, pp, _f=f, _k=kw: _f(vv, pp, **_k)) if kw else f
            for _ in range(REPS):
                j = rng.choice(len(vals), min(SUB, len(vals)), replace=False)
                fid[nm].append(fn(vals[j], pw[j]) - truth)
            for b in BUDGETS:
                s, cl = best_response_shift(vals, pw, fn, b, classes)
                shifts[nm][b].append(s)
                chosen[nm][b].append(cl)

    def budget_for(nm, tgt=0.3):
        row = [float(np.median(shifts[nm][b])) for b in BUDGETS]
        for i, b in enumerate(BUDGETS):
            if row[i] >= tgt:
                if i == 0:
                    return b
                return BUDGETS[i-1] + (b - BUDGETS[i-1]) * (
                    (tgt - row[i-1]) / max(row[i] - row[i-1], 1e-12))
        return float("inf")

    be = np.mean(np.abs(np.array(fid["mean"])))
    bm = budget_for("mean")
    print(f"  {'aggregator':<22} {'clean MAE':>10} {'vs mean':>8} "
          f"{'$ for +0.3 stars':>17} {'gain':>8}")
    print(f"  {'-'*22} {'-'*10} {'-'*8} {'-'*17} {'-'*8}")
    for nm, _, _ in AGGS:
        e = np.mean(np.abs(np.array(fid[nm])))
        need = budget_for(nm)
        cell = f"${need:,.2f}" if np.isfinite(need) else f">${BUDGETS[-1]:,.0f}"
        gain = need / bm if np.isfinite(need) else float("inf")
        print(f"  {nm:<22} {e:>10.4f} {e/be:>7.2f}x {cell:>17} "
              + (f"{gain:>7.1f}x" if np.isfinite(gain) else f"{'>inf':>8}"))

    print("\n  what the adaptive adversary bought (modal class):")
    print(f"    {'aggregator':<22} " + " ".join(f"{'$'+format(int(b),',d'):>13}" for b in BUDGETS))
    for nm, _, _ in AGGS:
        cells = [max(set(chosen[nm][b]), key=chosen[nm][b].count) for b in BUDGETS]
        print(f"    {nm:<22} " + " ".join(f"{c:>13}" for c in cells))

    print("\n  paired Wilcoxon on stars bought at the largest budget, vs the mean:")
    base = np.array(shifts["mean"][BUDGETS[-1]])
    for nm, _, _ in AGGS:
        if nm == "mean":
            continue
        a = np.array(shifts[nm][BUDGETS[-1]])
        w = stats.wilcoxon(a, base, alternative="less")
        print(f"    {nm:<22} lower on {100*np.mean(a < base):>5.1f}% of items   "
              f"p = {w.pvalue:.3e}" + ("   *" if w.pvalue < 0.05 else ""))

    with open("results/rq2c_results.json", "w", encoding="utf-8") as fh:
        json.dump({
            "categories": cats, "n_items": len(items),
            "verified_share": float(ver_frac), "median_item_price": float(med_price),
            "budgets": BUDGETS,
            "clean_mae": {n: float(np.mean(np.abs(np.array(fid[n])))) for n, _, _ in AGGS},
            "budget_for_03": {n: budget_for(n) for n, _, _ in AGGS},
            "shift_median": {n: [float(np.median(shifts[n][b])) for b in BUDGETS]
                             for n, _, _ in AGGS},
        }, fh, indent=1)
    print("\n  wrote results/rq2c_results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
