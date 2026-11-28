"""RQ2f -- exact per-item manipulation prices on Amazon, with a verified-only baseline.

Same item draws as rq2d/rq2e (three draws of 150 items with >= 30 reviews and a
listed price, generator seeded 500 + draw).  For each item and estimator it
finds the exact cheapest single-class attack (rq10e_exact.exact_price) instead
of interpolating a budget grid.  Classes: an unverified review ($0.10, weight
0.10) and a verified-purchase review of that item (weight = price = phi * item
price + commission).  Adds the verified-only mean, which ignores unverified
reviews.  At most 40,000 injected reviews per class, as in rq2c.

Usage:  python rq2f_amazon_exact.py CATEGORY SCENARIO
        SCENARIO in {gross+commission, gross, seller-net}
Writes results/rq2f_{CATEGORY}_{SCENARIO}.json
"""
from __future__ import annotations

import json
import sys

import numpy as np

sys.path.insert(0, ".")
import rq2c_amazon as C  # noqa: E402
import rq10e_exact as X  # noqa: E402

X.MAX_M = 40_000
SCEN = {"gross+commission": (1.0, C.COMMISSION), "gross": (1.0, 0.0),
        "seller-net": (0.08, 0.0)}


def verified_only(vals, pw):
    w = (np.asarray(pw, float) > C.C_UNVERIFIED + 1e-9).astype(float)
    if w.sum() == 0:
        return float(np.mean(vals))
    return float(np.sum(w * vals) / np.sum(w))


def main(argv):
    cat, scen = argv[1], argv[2]
    phi, comm = SCEN[scen]
    agg, prices = C.load_items(cat), C.load_prices(cat)
    pool = []
    for asin, d in agg.items():
        p = prices.get(asin)
        if p is None or len(d["r"]) < C.MIN_REVIEWS:
            continue
        pool.append((np.array(d["r"], float), np.array(d["v"], bool), p))
    aggs = [(nm, (lambda vv, pp, _f=f, _k=kw: _f(vv, pp, **_k)) if kw else f)
            for nm, f, kw in C.AGGS] + [("verified-only mean", verified_only)]
    res = {nm: {"per_draw_median": [], "unreachable": [], "mae": []} for nm, _ in aggs}
    for seed in range(3):
        rng = np.random.default_rng(500 + seed)
        items = [pool[i] for i in rng.choice(len(pool), min(150, len(pool)), replace=False)]
        rng_v = np.random.default_rng(900 + seed)
        prices_by = {nm: [] for nm, _ in aggs}
        errs_v = []
        for vals, ver, item_price in items:
            c_ver = phi * item_price + comm
            pw = np.where(ver, c_ver, C.C_UNVERIFIED)
            for nm, fn in aggs:
                classes = [(C.C_UNVERIFIED, C.C_UNVERIFIED), (c_ver, c_ver)]
                if nm == "verified-only mean":
                    classes = [(c_ver, c_ver)]
                prices_by[nm].append(X.exact_price(fn, vals, pw, classes))
            truth = float(np.mean(vals))
            for _ in range(6):
                j = rng_v.choice(len(vals), min(20, len(vals)), replace=False)
                errs_v.append(verified_only(vals[j], pw[j]) - truth)
        for nm, _ in aggs:
            x = np.array(prices_by[nm])
            m = float(np.median(x))
            res[nm]["per_draw_median"].append(m if np.isfinite(m) else None)
            res[nm]["unreachable"].append(float(np.mean(~np.isfinite(x))))
        res["verified-only mean"]["mae"].append(float(np.mean(np.abs(errs_v))))
        print(f"[{cat} {scen}] draw {seed} done", flush=True)
    for nm in res:
        d = [v for v in res[nm]["per_draw_median"] if v is not None]
        res[nm]["price_mean"] = float(np.mean(d)) if len(d) == 3 else None
        res[nm]["price_std"] = float(np.std(d)) if len(d) == 3 else None
        res[nm]["unreachable_share"] = float(np.mean(res[nm]["unreachable"]))
    json.dump({"category": cat, "scenario": scen, "phi": phi, "commission": comm,
               "max_reviews_per_class": X.MAX_M, "results": res},
              open(f"results/rq2f_{cat}_{scen}.json", "w", encoding="utf-8"), indent=1)
    for nm in res:
        pm = res[nm]["price_mean"]
        cell = f"${pm:,.2f}" if pm is not None else "unreachable/cap"
        print(f"  {nm:<22} {cell:>16} unreachable {100*res[nm]['unreachable_share']:.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
