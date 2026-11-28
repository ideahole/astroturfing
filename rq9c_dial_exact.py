"""RQ9c -- exact manipulation prices for the equity dial (Table 9).

Same 120-business subset and settings as rq9b; the cost of +0.3 stars is the
median exact per-business price (rq10e_exact.exact_price) instead of a value
interpolated on a budget grid.  Shift statistics are taken from rq9b.

Usage:  python rq9c_dial_exact.py      (writes results/rq9c_results.json)
"""
import json
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, ".")
from pricetag.aggregators import mean, price_huber, price_weighted_mean  # noqa: E402
import rq9_equity as Q  # noqa: E402
from rq3_detector_ledger import PRICE_LADDER, load, price_class, to_days  # noqa: E402
from rq10e_exact import exact_price  # noqa: E402


def capped(vals, pw, cap=1.0):
    w = np.minimum(np.asarray(pw, float), cap)
    return float(np.sum(w * vals) / np.sum(w))


u, p, r, lab, dt = load()
day = to_days(dt)
gen = lab == 1
urev, uf, ul = defaultdict(int), defaultdict(lambda: 1e18), defaultdict(lambda: -1e18)
for i in range(len(r)):
    urev[u[i]] += 1
    uf[u[i]] = min(uf[u[i]], day[i]); ul[u[i]] = max(ul[u[i]], day[i])
k = price_class(np.array([urev[x] for x in u], float), np.array([ul[x] - uf[x] for x in u], float))
price = np.array([PRICE_LADDER[i][1] for i in k], float)
by_prod = defaultdict(list)
for i in np.nonzero(gen)[0]:
    by_prod[p[i]].append(i)
items = [(pid, np.array(v)) for pid, v in by_prod.items() if len(v) >= Q.MIN_REVIEWS]
rng = np.random.default_rng(3)
sub = [idx for _, idx in (items if len(items) <= 120 else
                          [items[i] for i in rng.choice(len(items), 120, replace=False)])]
cls = [c for _, c in PRICE_LADDER]
cfgs = [("mean (no pricing)", lambda v, w: float(np.mean(v)))]
for bb in (5.0, 2.0, 1.0, 0.5):
    cfgs.append((f"Schweppe b={bb:g}", lambda v, w, _b=bb: price_huber(v, w, b=_b)))
for cap in (1.0, 2.0):
    cfgs.append((f"capped k=${cap:g}", lambda v, w, _c=cap: capped(v, w, _c)))
cfgs.append(("price-weighted", price_weighted_mean))
out = {}
for nm, fn in cfgs:
    pr = [exact_price(fn, r[idx], price[idx], [(c, c) for c in cls]) for idx in sub]
    out[nm] = float(np.median(pr))
    print(f"  {nm:<20} ${out[nm]:,.2f}", flush=True)
json.dump({"n_subset": len(sub), "price_03": out}, open("results/rq9c_results.json", "w"), indent=1)
print("  wrote results/rq9c_results.json")
