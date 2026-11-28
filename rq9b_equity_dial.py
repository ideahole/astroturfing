"""RQ9b -- the equity dial with absolute shifts and the capped estimator.

rq9's Table 9 reports the SIGNED mean shift of the displayed rating, which can
hide large moves in both directions, and omits the capped weight that the
main protocol found to dominate Schweppe b=0.5.  This script reports, for each
setting and over all businesses with >= 30 recommended reviews:

  mean signed shift, mean |shift|, 95th-percentile |shift|,
  share of businesses moved by more than 0.25 stars,
  Spearman(cheap-reviewer share, signed shift)   -- who bears it,

and the cost of +0.3 stars on the same 120-business subset rq9 used.

Usage:  python rq9b_equity_dial.py     (writes results/rq9b_results.json)
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict

import numpy as np
from scipy import stats

sys.path.insert(0, ".")
from pricetag.aggregators import mean, price_huber, price_weighted_mean  # noqa: E402
import rq9_equity as Q  # noqa: E402
from rq3_detector_ledger import PRICE_LADDER, load, price_class, to_days  # noqa: E402


def capped(vals, pw, cap=1.0):
    w = np.minimum(np.asarray(pw, float), cap)
    return float(np.sum(w * vals) / np.sum(w))


def main() -> int:
    u, p, r, lab, dt = load()
    day = to_days(dt)
    gen = lab == 1
    urev, uf, ul = (defaultdict(int), defaultdict(lambda: 1e18),
                    defaultdict(lambda: -1e18))
    for i in range(len(r)):
        urev[u[i]] += 1
        uf[u[i]] = min(uf[u[i]], day[i]); ul[u[i]] = max(ul[u[i]], day[i])
    k = price_class(np.array([urev[x] for x in u], float),
                    np.array([ul[x] - uf[x] for x in u], float))
    price = np.array([PRICE_LADDER[i][1] for i in k], float)

    by_prod = defaultdict(list)
    for i in np.nonzero(gen)[0]:
        by_prod[p[i]].append(i)
    items = [(pid, np.array(v)) for pid, v in by_prod.items() if len(v) >= Q.MIN_REVIEWS]
    cheap = np.array([float(np.mean(k[idx] <= 1)) for _, idx in items])

    rng = np.random.default_rng(3)                       # identical subset to rq9
    sub = [idx for _, idx in (items if len(items) <= 120 else
                              [items[i] for i in rng.choice(len(items), 120, replace=False)])]
    classes = [c for _, c in PRICE_LADDER]

    cfgs = [("mean (no pricing)", None, None)]
    for bb in (5.0, 2.0, 1.0, 0.5):
        cfgs.append((f"Schweppe b={bb:g}", price_huber, {"b": bb}))
    for cap in (1.0, 2.0):
        cfgs.append((f"capped k=${cap:g}", capped, {"cap": cap}))
    cfgs.append(("price-weighted", price_weighted_mean, {}))

    out = {"n_businesses": len(items), "n_cost_subset": len(sub), "settings": {}}
    print(f"{len(items)} businesses; cost on {len(sub)}-business subset\n")
    print(f"  {'setting':<20} {'signed':>8} {'mean|d|':>8} {'p95|d|':>8} "
          f"{'>0.25':>7} {'rho(cheap,d)':>13} {'$ +0.3':>9}")
    for nm, f, kw in cfgs:
        if f is None:
            d = np.zeros(len(items))
            cost = Q._price(sub, r, price, mean, {}, classes)
        else:
            fn = (lambda vv, pp, _f=f, _k=kw: _f(vv, pp, **_k))
            d = np.array([fn(r[idx], price[idx]) - mean(r[idx], None) for _, idx in items])
            cost = Q._price(sub, r, price, fn, {}, classes)
        ad = np.abs(d)
        rho = stats.spearmanr(cheap, d).statistic if f is not None else float("nan")
        rec = {"signed_mean": float(d.mean()), "abs_mean": float(ad.mean()),
               "abs_p95": float(np.percentile(ad, 95)),
               "share_abs_gt_025": float(np.mean(ad > 0.25)),
               "p5_signed": float(np.percentile(d, 5)),
               "spearman_cheap_shift": None if np.isnan(rho) else float(rho),
               "cost_03": float(cost)}
        out["settings"][nm] = rec
        print(f"  {nm:<20} {rec['signed_mean']:>+8.3f} {rec['abs_mean']:>8.3f} "
              f"{rec['abs_p95']:>8.3f} {100*rec['share_abs_gt_025']:>6.1f}% "
              f"{rho:>+13.3f} {cost:>9.2f}")
    with open("results/rq9b_results.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print("\n  wrote results/rq9b_results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
