"""RQ11 -- re-insert Yelp's own filtered reviews, and check IRLS monotonicity.

(a) Real campaigns.  For every business with >= 50 recommended reviews, the
    displayed rating is computed on the recommended reviews alone and again
    with the business's filtered reviews put back, each review weighted by its
    author's class (manufacture-aware sheet, tenure-gated classes).  The shift
    is what Yelp's filter removed; an aggregator that moves less under it
    resists the manipulation the platform actually saw.
(b) Monotonicity.  The solver's binary search assumes each estimator is
    non-decreasing in the number of injected 5-star reviews.  For the IRLS
    estimators the reported value is the root reached from the sample median,
    so this is checked numerically on the 150 corpora of rq10f's first draw,
    over 0..2^17 injected singleton reviews on a dense geometric grid.

Usage:  python rq11_reinsert.py      (writes results/rq11_results.json)
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, ".")
import rq10_canonical as R  # noqa: E402
from rq3_detector_ledger import load, to_days  # noqa: E402
from rq6f_labour import classes_of  # noqa: E402

AWARE = [0.02, 0.02, 1.00, 20.00]


def wmean(v, w):
    return float(np.sum(w * v) / np.sum(w))


def main() -> int:
    u, p, r, lab, dt = load()
    day = to_days(dt)
    urev, uf, ul = defaultdict(int), defaultdict(lambda: 1e18), defaultdict(lambda: -1e18)
    for i in range(len(r)):
        urev[u[i]] += 1
        uf[u[i]] = min(uf[u[i]], day[i]); ul[u[i]] = max(ul[u[i]], day[i])
    k = classes_of(np.array([urev[x] for x in u], float),
                   np.array([ul[x] - uf[x] for x in u], float), True)
    w_all = np.array([AWARE[j] for j in k], float)
    rec, fil = defaultdict(list), defaultdict(list)
    for i in range(len(r)):
        (rec if lab[i] == 1 else fil)[p[i]].append(i)
    ests = {
        "mean": lambda v, w: float(np.mean(v)),
        "median": lambda v, w: float(np.median(v)),
        "threshold": lambda v, w: wmean(v, (w >= 1.0).astype(float)) if (w >= 1.0).any() else float(np.mean(v)),
        "capped": lambda v, w: wmean(v, np.minimum(w, 1.0)),
        "price-weighted": wmean,
    }
    shifts = {e: [] for e in ests}
    n_biz, n_fil = 0, 0
    for b, idx in rec.items():
        if len(idx) < 50 or not fil.get(b):
            continue
        n_biz += 1; n_fil += len(fil[b])
        ri, wi = r[np.array(idx)], w_all[np.array(idx)]
        both = np.array(idx + fil[b])
        rb, wb = r[both], w_all[both]
        for e, f in ests.items():
            shifts[e].append(f(rb, wb) - f(ri, wi))
    out = {"n_businesses": n_biz, "n_filtered_reinserted": n_fil, "reinsert": {}}
    for e, d in shifts.items():
        d = np.array(d); ad = np.abs(d)
        out["reinsert"][e] = {"mean_abs": float(ad.mean()), "p95_abs": float(np.percentile(ad, 95)),
                              "share_gt_010": float(np.mean(ad > 0.10)), "mean_signed": float(d.mean())}
        print(f"reinsert {e:<15} mean|d| {ad.mean():.4f}  p95 {np.percentile(ad,95):.3f}  "
              f">0.1 {100*np.mean(ad>0.10):.1f}%  signed {d.mean():+.4f}", flush=True)

    # (b) monotonicity of the IRLS estimators in the injected count
    pool = [np.array(v) for v in rec.values() if len(v) >= R.MIN_REVIEWS]
    k_old = k  # aware classes; the estimators' monotonicity does not depend on the sheet
    rng = np.random.default_rng(1000)
    items = [pool[i] for i in rng.choice(len(pool), 150, replace=False)]
    grid = np.unique(np.round(np.geomspace(1, 2 ** 17, 120)).astype(int))
    grid = np.concatenate([[0], grid])
    aggs = {nm: ((lambda vv, pp, _f=f, _k=kw: _f(vv, pp, **_k)) if kw else f)
            for nm, f, kw in R.AGGS if nm.startswith(("schweppe", "mallows"))}
    mono = {}
    for nm, fn in aggs.items():
        viol, worst = 0, 0.0
        for idx in items:
            v, w = r[idx], np.array([AWARE[j] for j in k_old[idx]], float)
            prev = -np.inf
            for m in grid:
                vv = np.concatenate([v, np.full(m, R.R_MAX)])
                ww = np.concatenate([w, np.full(m, AWARE[0])])
                y = fn(vv, ww)
                if y < prev - 1e-9:
                    viol += 1; worst = max(worst, prev - y)
                prev = max(prev, y)
        mono[nm] = {"corpora": len(items), "grid_points": int(len(grid)), "violations": viol,
                    "worst_drop": worst}
        print(f"monotone {nm:<16} violations {viol}  worst drop {worst:.2e}", flush=True)
    out["monotonicity"] = mono
    json.dump(out, open("results/rq11_results.json", "w", encoding="utf-8"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
