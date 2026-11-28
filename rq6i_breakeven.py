"""RQ6i -- break-even prices for the manufacture-aware sheet, on the draw of rq6e.

For the weighted means (price-weighted, capped, tenure-gated threshold) the
exact single-class price is closed-form (Theorem 1 with integer counts):
min_k p_k * ceil(A*/w_k), A* = W Delta / (r_max - mu_w - Delta).  This script
finds, by bisection, (a) the price of an aged (established and cultivated)
account at which each estimator's median price equals the mean's, i.e. how much
more than a $0.02 account a farmed 180-day account must cost, and (b) the
per-review labour at which the ratio to the mean falls to 1.  Also reports the
row 'aged accounts farmed at $0.02'.

Usage:  python rq6i_breakeven.py     (writes results/rq6i_results.json)
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, ".")
from rq3_detector_ledger import load, to_days  # noqa: E402
from rq6f_labour import classes_of  # noqa: E402

R_MAX, DELTA = 5.0, 0.3
AWARE = [0.02, 0.02, 1.00, 20.00]
FLOOR = [0.02, 0.02, 0.10, 0.10]


def wm_price(vals, w, classes):
    W = float(np.sum(w))
    if W <= 0:
        return math.inf
    mu = float(np.sum(w * vals) / W)
    room = R_MAX - mu - DELTA
    if room <= 0:
        return math.inf
    A = W * DELTA / room
    best = math.inf
    for wk, pk in classes:
        if wk > 0:
            best = min(best, pk * math.ceil(A / wk - 1e-12))
    return best


def mean_price(vals, true):
    return wm_price(vals, np.ones(len(vals)), [(1.0, p) for p in true])


def main() -> int:
    u, p, r, lab, dt = load()
    day = to_days(dt)
    urev, uf, ul = defaultdict(int), defaultdict(lambda: 1e18), defaultdict(lambda: -1e18)
    for i in range(len(r)):
        urev[u[i]] += 1
        uf[u[i]] = min(uf[u[i]], day[i]); ul[u[i]] = max(ul[u[i]], day[i])
    k = classes_of(np.array([urev[x] for x in u], float),
                   np.array([ul[x] - uf[x] for x in u], float), True)
    by_prod = defaultdict(list)
    for i in np.nonzero(lab == 1)[0]:
        by_prod[p[i]].append(i)
    items = [np.array(v) for v in by_prod.values() if len(v) >= 50]
    rng = np.random.default_rng(20260824)
    items = [items[i] for i in rng.choice(len(items), 150, replace=False)]

    def ratio(est, sheet, true):
        pr, base = [], []
        for idx in items:
            kk, v = k[idx], r[idx]
            if est == "threshold":
                w = (kk >= 2).astype(float); cl = [(1.0, true[j]) for j in (2, 3)]
            else:
                ws = [min(s, 1.0) for s in sheet] if est == "capped" else list(sheet)
                w = np.array([ws[j] for j in kk], float); cl = [(ws[j], true[j]) for j in range(4)]
            pr.append(wm_price(v, w, cl)); base.append(mean_price(v, true))
        return float(np.median(pr)) / float(np.median(base)), float(np.median(base))

    out = {"aged_breakeven": {}, "labour_breakeven": {}, "farmed_002": {}}
    # cross-check against the exact solver (rq6h: 117.16x, 23.48x, 23.17x as priced)
    out["check_as_priced"] = {e: ratio(e, AWARE, AWARE)[0] for e in ("price-weighted", "capped", "threshold")}
    print("closed-form check, as priced:", out["check_as_priced"], flush=True)
    for est, sheet in (("price-weighted", AWARE), ("capped", AWARE), ("threshold", AWARE),
                       ("price-weighted floor", FLOOR)):
        e = est.replace(" floor", "")
        out["farmed_002"][est] = ratio(e, sheet, [0.02] * 4)[0]
        lo, hi = 0.02, 1.0 if sheet is AWARE else 0.10       # aged price x for both aged rungs
        if ratio(e, sheet, [0.02, 0.02, hi, hi if sheet is FLOOR else max(hi, 1.0)])[0] < 1:
            out["aged_breakeven"][est] = None
        else:
            for _ in range(30):
                mid = (lo + hi) / 2
                t = [0.02, 0.02, mid, mid]
                lo, hi = (mid, hi) if ratio(e, sheet, t)[0] < 1 else (lo, mid)
            out["aged_breakeven"][est] = hi
        lo, hi = 0.0, 10.0                                    # labour per review
        for _ in range(30):
            mid = (lo + hi) / 2
            t = [s + mid for s in sheet]
            lo, hi = (mid, hi) if ratio(e, sheet, t)[0] > 1 else (lo, mid)
        out["labour_breakeven"][est] = lo
        print(f"{est:<22} farmed $0.02: {out['farmed_002'][est]:.2f}x   aged break-even: "
              f"{out['aged_breakeven'][est]}   labour break-even: ${out['labour_breakeven'][est]:.3f}",
              flush=True)
    json.dump(out, open("results/rq6i_results.json", "w", encoding="utf-8"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
