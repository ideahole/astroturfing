"""Soundness check: can a MIXED-class attack beat the best single-class one?

The injection experiments let the adversary pick one price class per budget.
If mixing classes ever buys a larger shift for the same money, the reported
manipulation costs OVERSTATE security -- the unsafe direction -- so this has to
be checked rather than assumed.

We enumerate mixed purchase vectors exhaustively on small instances and compare
the best mixed shift against the best single-class shift at the same budget.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from itertools import product

import numpy as np

sys.path.insert(0, ".")
from pricetag.aggregators import (
    mean, median, price_huber, price_huber_mallows, price_weighted_mean,
    trimmed_mean,
)
from rq3_detector_ledger import PRICE_LADDER, load, price_class, to_days

R_MAX = 5.0
BUDGETS = [1.0, 10.0, 100.0]
N_ITEMS = 25
AGGS = [
    ("mean", mean, {}),
    ("median", median, {}),
    ("trimmed_mean", trimmed_mean, {}),
    ("price_weighted_mean", price_weighted_mean, {}),
    ("mallows b=0.8", price_huber_mallows, {"b": 0.8}),
    ("schweppe b=1", price_huber, {"b": 1.0}),
]


def best_single(vals, pw, fn, budget, classes, cap):
    best = 0.0
    base = fn(vals, pw)
    for c in classes:
        m = int(min(budget // c, cap))
        if m <= 0:
            continue
        v = np.concatenate([vals, np.full(m, R_MAX)])
        p = np.concatenate([pw, np.full(m, c)])
        best = max(best, fn(v, p) - base)
    return best


def best_mixed(vals, pw, fn, budget, classes, cap, grid=9):
    """Exhaustive over how the budget is split across classes."""
    base = fn(vals, pw)
    best = 0.0
    K = len(classes)
    # enumerate integer shares of the budget on a coarse simplex
    for shares in product(range(grid + 1), repeat=K):
        if sum(shares) != grid:
            continue
        vv, pp = [vals], [pw]
        tot = 0
        for s, c in zip(shares, classes):
            m = int(min((budget * s / grid) // c, cap))
            tot += m
            if m > 0:
                vv.append(np.full(m, R_MAX)); pp.append(np.full(m, c))
        if tot == 0:
            continue
        best = max(best, fn(np.concatenate(vv), np.concatenate(pp)) - base)
    return best


def main() -> int:
    u, p, r, lab, dt = load()
    day = to_days(dt)
    gen = lab == 1
    urev, uf, ul = (defaultdict(int), defaultdict(lambda: 1e18),
                    defaultdict(lambda: -1e18))
    for i in range(len(r)):
        urev[u[i]] += 1
        uf[u[i]] = min(uf[u[i]], day[i]); ul[u[i]] = max(ul[u[i]], day[i])
    nrev = np.array([urev[x] for x in u], float)
    ten = np.array([ul[x] - uf[x] for x in u], float)
    k = price_class(nrev, ten)
    price = np.array([PRICE_LADDER[i][1] for i in k], float)
    classes = [c for _, c in PRICE_LADDER]

    by_prod = defaultdict(list)
    for i in np.nonzero(gen)[0]:
        by_prod[p[i]].append(i)
    pool = [np.array(v) for v in by_prod.values() if 50 <= len(v) <= 200]
    rng = np.random.default_rng(5)
    items = [pool[i] for i in rng.choice(len(pool), min(N_ITEMS, len(pool)),
                                         replace=False)]
    print("Mixed vs single-class attacks")
    print(f"  {len(items)} corpora, budgets {BUDGETS}, "
          f"{len(classes)} price classes, exhaustive over a 9-point simplex\n")

    print(f"  {'aggregator':<22} {'budget':>8} {'best single':>12} "
          f"{'best mixed':>11} {'mixed gain':>11}")
    print(f"  {'-'*22} {'-'*8} {'-'*12} {'-'*11} {'-'*11}")
    worst = 0.0
    for nm, f, kw in AGGS:
        fn = (lambda vv, pp, _f=f, _k=kw: _f(vv, pp, **_k)) if kw else f
        for b in BUDGETS:
            cap = int(b / min(classes)) + 1
            gains = []
            for idx in items:
                vals, pw = r[idx], price[idx]
                s1 = best_single(vals, pw, fn, b, classes, cap)
                sm = best_mixed(vals, pw, fn, b, classes, cap)
                gains.append(sm - s1)
            g = float(np.max(gains))
            worst = max(worst, g)
            s1m = float(np.median([best_single(r[i], price[i], fn, b, classes, cap)
                                   for i in items]))
            smm = float(np.median([best_mixed(r[i], price[i], fn, b, classes, cap)
                                   for i in items]))
            print(f"  {nm:<22} ${b:>7.0f} {s1m:>12.5f} {smm:>11.5f} "
                  f"{g:>+11.6f}")

    print(f"\n  largest advantage mixing ever gained, over all "
          f"{len(AGGS)*len(BUDGETS)*len(items)} cases: {worst:+.6f} stars")
    if worst <= 1e-6:
        print("  => mixing never helps. The single-class attack model is not a")
        print("     restriction on the adversary here, so the reported costs do")
        print("     not overstate security.")
    else:
        print("  => mixing DOES help. Reported manipulation costs OVERSTATE")
        print("     security and must be recomputed over mixed strategies.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
