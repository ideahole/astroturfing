"""RQ6e -- exact per-corpus prices for the ladder ablation (Table 6) and the
misspecification experiment (Table 7), on their shared draw of 150 Yelp corpora.

Replaces the grid interpolation of rq6/rq6b/rq6c with the exact single-class
search of rq10e_exact.  An injected review of class k carries the platform's
weight w_k (or threshold input) and costs the adversary its true price p_k.
For weighted means it also reports Theorem 1's bound per corpus and the gap
between the exact price and the bound, which the theorem caps at one review.

Usage:  python rq6e_exact.py      (writes results/rq6e_results.json)
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, ".")
from pricetag.aggregators import price_huber  # noqa: E402
from rq3_detector_ledger import load, price_class, to_days  # noqa: E402
from rq10e_exact import exact_price  # noqa: E402

R_MAX, DELTA = 5.0, 0.3
ANCHORED = [0.02, 0.10, 1.00, 20.00]
ABLATION = {
    "anchored": [0.02, 0.10, 1.00, 20.00], "three-rung": [0.02, 0.02, 1.00, 20.00],
    "geometric": [0.02, 0.20, 2.00, 20.00], "cultivated $50": [0.02, 0.10, 1.00, 50.00],
    "cultivated $5": [0.02, 0.10, 1.00, 5.00], "two-rung": [0.02, 0.02, 1.00, 1.00],
    "compressed": [0.50, 0.75, 1.00, 2.00], "uniform": [1.0, 1.0, 1.0, 1.0],
    "reversed": [20.0, 1.00, 0.10, 0.02],
}
TRUE = {
    "as anchored": [0.02, 0.10, 1.00, 20.00],
    "cultivated rents at $5": [0.02, 0.10, 1.00, 5.00],
    "cultivated rents at $1": [0.02, 0.10, 1.00, 1.00],
    "established at $0.10": [0.02, 0.10, 0.10, 20.00],
    "all aged accounts $0.10": [0.02, 0.10, 0.10, 0.10],
    "every account $0.02": [0.02, 0.02, 0.02, 0.02],
}
VALIDATED = [0.02, 0.10, 0.10, 0.10]


def wmean(v, w):
    return float(np.sum(w * v) / np.sum(w))


def capped(v, w):
    return wmean(v, np.minimum(w, 1.0))


def mean_(v, w):
    return float(np.mean(v))


def schweppe(v, w):
    return price_huber(v, w, b=0.5)


def bound(vals, w, wk_list, pk_list):
    gam = max(a / b for a, b in zip(wk_list, pk_list))
    W, mu = float(np.sum(w)), wmean(vals, w)
    room = R_MAX - mu - DELTA
    return W * DELTA / (gam * room) if room > 0 else float("inf")


def med(x):
    m = float(np.median(x))
    return m if np.isfinite(m) else None


def main() -> int:
    u, p, r, lab, dt = load()
    day = to_days(dt)
    genuine = lab == 1
    urev, uf, ul = defaultdict(int), defaultdict(lambda: 1e18), defaultdict(lambda: -1e18)
    for i in range(len(r)):
        urev[u[i]] += 1
        uf[u[i]] = min(uf[u[i]], day[i]); ul[u[i]] = max(ul[u[i]], day[i])
    k = price_class(np.array([urev[x] for x in u], float),
                    np.array([ul[x] - uf[x] for x in u], float))
    by_prod = defaultdict(list)
    for i in np.nonzero(genuine)[0]:
        by_prod[p[i]].append(i)
    items = [np.array(v) for v in by_prod.values() if len(v) >= 50]
    rng = np.random.default_rng(20260824)
    if len(items) > 150:
        items = [items[i] for i in rng.choice(len(items), 150, replace=False)]

    out = {"n_items": len(items), "ablation": {}, "misspec": {}}
    # price-blind mean
    mp = [exact_price(mean_, r[idx], np.ones(len(idx)), [(1.0, c) for c in ANCHORED])
          for idx in items]
    out["mean_price"] = med(mp)
    print(f"mean: ${out['mean_price']:.2f}")

    # Table 6: weights vary, adversary pays anchored prices
    for name, belief in ABLATION.items():
        pr = []
        for idx in items:
            w = np.array([belief[j] for j in k[idx]], float)
            pr.append(exact_price(wmean, r[idx], w,
                                  [(belief[j], ANCHORED[j]) for j in range(4)]))
        out["ablation"][name] = {"weights": belief, "price": med(pr),
                                 "unreachable": float(np.mean(~np.isfinite(pr)))}
        print(f"  ablation {name:<16} ${out['ablation'][name]['price']:.2f}")

    # Table 7: anchored weights, true prices vary (+ validated-floor row)
    scen = dict(TRUE)
    scen["validated floor"] = VALIDATED
    for sname, true in scen.items():
        sheet = VALIDATED if sname == "validated floor" else ANCHORED
        row = {"true": true, "sheet": sheet}
        for aname, fn, wfun in (
                ("price-weighted", wmean, lambda s_: np.array(s_, float)),
                ("capped", capped, lambda s_: np.array(s_, float)),
                ("Schweppe b=0.5", schweppe, lambda s_: np.array(s_, float))):
            pr, bd, gaps = [], [], []
            for idx in items:
                w = np.array([sheet[j] for j in k[idx]], float)
                classes = [(sheet[j], true[j]) for j in range(4)]
                x = exact_price(fn, r[idx], w, classes)
                pr.append(x)
                if aname != "Schweppe b=0.5":
                    eff = w if aname == "price-weighted" else np.minimum(w, 1.0)
                    wk = sheet if aname == "price-weighted" else [min(s_, 1.0) for s_ in sheet]
                    b = bound(r[idx], eff, wk, true)
                    bd.append(b)
                    if np.isfinite(x) and np.isfinite(b):
                        gaps.append(x - b)
            row[aname] = {"price": med(pr), "bound": med(bd) if bd else None,
                          "max_gap_over_bound": float(max(gaps)) if gaps else None,
                          "min_gap_over_bound": float(min(gaps)) if gaps else None}
        out["misspec"][sname] = row
        print(f"  {sname:<26} PW ${row['price-weighted']['price']:.2f} "
              f"[{row['price-weighted']['bound']:.2f}]  cap ${row['capped']['price']:.2f} "
              f"[{row['capped']['bound']:.2f}]  sch ${row['Schweppe b=0.5']['price']:.2f}")
    json.dump(out, open("results/rq6e_results.json", "w", encoding="utf-8"), indent=1)
    print("wrote results/rq6e_results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
