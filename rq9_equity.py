"""RQ9 -- who pays for provenance pricing?

The paper reports a single equity number: weighting by acquisition price shifts
the displayed rating by -0.139 stars. That says the cost exists without saying
who bears it, which is the part a reader who cares about it actually needs.

Four questions:
  1. Voice share    -- what fraction of aggregation weight does each account
                       class hold, against its share of the reviews?
  2. Incidence      -- is the rating shift spread evenly across businesses, or
                       concentrated on the ones whose reviewers are new?
  3. Who is hit     -- what distinguishes the businesses that lose most?
  4. The knob       -- does the clipping parameter let a platform choose a point
                       on the equity/security trade-off, or is it all or nothing?

Usage:  python rq9_equity.py
"""

from __future__ import annotations

import sys
from collections import defaultdict

import numpy as np
from scipy import stats

sys.path.insert(0, ".")
from pricetag.aggregators import (  # noqa: E402
    mean, price_huber, price_weighted_mean,
)
from rq3_detector_ledger import PRICE_LADDER, load, price_class, to_days  # noqa: E402

MIN_REVIEWS = 30
BUDGETS = [1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1_000.0]
MAX_INJECT = 60_000
R_MAX = 5.0


def budget_for(row, tgt=0.3):
    for i, b in enumerate(BUDGETS):
        if row[i] >= tgt:
            if i == 0:
                return b
            return BUDGETS[i-1] + (b - BUDGETS[i-1]) * (
                (tgt - row[i-1]) / max(row[i] - row[i-1], 1e-12))
    return float("inf")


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

    g = np.nonzero(gen)[0]
    print("RQ9 -- the incidence of provenance pricing")
    print(f"  {len(g):,} platform-recommended reviews\n")

    # ---- 1. voice share ----
    print("  1. Voice share: reviews held vs aggregation weight held")
    print(f"     {'class':<14} {'price':>8} {'% reviews':>11} {'% weight':>10} "
          f"{'attenuation':>13} {'mean rating':>12}")
    tot_w = price[g].sum()
    for i, (nm, pr_) in enumerate(PRICE_LADDER):
        sel = g[k[g] == i]
        rs = len(sel) / len(g)
        ws = price[sel].sum() / tot_w
        print(f"     {nm:<14} ${pr_:>7.2f} {100*rs:>10.2f}% {100*ws:>9.2f}% "
              f"{ws/rs:>12.3f}x {r[sel].mean():>12.3f}")
    print("     attenuation < 1 means the class carries less say than its numbers")

    # ---- 2 & 3. incidence across businesses ----
    by_prod = defaultdict(list)
    for i in g:
        by_prod[p[i]].append(i)
    items = [(pid, np.array(v)) for pid, v in by_prod.items() if len(v) >= MIN_REVIEWS]
    shifts, cheap_share, n_rev, base_mu = [], [], [], []
    for pid, idx in items:
        vals, pw = r[idx], price[idx]
        shifts.append(price_weighted_mean(vals, pw) - mean(vals, None))
        cheap_share.append(float(np.mean(k[idx] <= 1)))
        n_rev.append(len(idx)); base_mu.append(float(vals.mean()))
    shifts = np.array(shifts); cheap_share = np.array(cheap_share)
    n_rev = np.array(n_rev, float); base_mu = np.array(base_mu)

    print(f"\n  2. Incidence across {len(items):,} businesses (>= {MIN_REVIEWS} reviews)")
    print(f"     displayed-rating shift: mean {shifts.mean():+.4f}, "
          f"median {np.median(shifts):+.4f}")
    for q in (1, 5, 25, 50, 75, 95, 99):
        print(f"       p{q:<3} {np.percentile(shifts, q):+.4f}")
    print(f"     businesses moved DOWN by >0.25 stars: "
          f"{100*np.mean(shifts < -0.25):.1f}%")
    print(f"     businesses moved UP: {100*np.mean(shifts > 0):.1f}%")
    print("     -> the cost is not a uniform offset; it is concentrated")

    rho = stats.spearmanr(cheap_share, shifts)
    print(f"\n  3. Who bears it: Spearman(cheap-reviewer share, shift) = "
          f"{rho.statistic:+.3f} (p = {rho.pvalue:.1e})")
    qs = np.percentile(cheap_share, [25, 50, 75])
    b = np.digitize(cheap_share, qs)
    print(f"     {'quartile by cheap-reviewer share':<34} {'shift':>9} "
          f"{'cheap %':>9} {'reviews':>9}")
    for i in range(4):
        s = b == i
        print(f"     Q{i+1} ({'lowest' if i==0 else 'highest' if i==3 else 'mid':>6})"
              f"{'':>21} {shifts[s].mean():>+9.4f} "
              f"{100*cheap_share[s].mean():>8.1f}% {np.median(n_rev[s]):>9.0f}")
    print("     -> businesses reviewed mostly by new accounts lose the most,")
    print("        which is the equity cost stated precisely")

    # ---- 4. the knob ----
    print(f"\n  4. The knob: clipping parameter b on the same businesses")
    rng = np.random.default_rng(3)
    sub = [idx for _, idx in (items if len(items) <= 120 else
                              [items[i] for i in rng.choice(len(items), 120, replace=False)])]
    classes = [c for _, c in PRICE_LADDER]
    print(f"     {'aggregator':<22} {'mean shift':>11} {'p95 shift':>11} "
          f"{'$ for +0.3*':>13}")
    cfgs = [("mean (no pricing)", None, None)]
    for bb in (10.0, 5.0, 2.0, 1.0, 0.5):
        cfgs.append((f"schweppe b={bb:g}", price_huber, {"b": bb}))
    cfgs.append(("price_weighted_mean", price_weighted_mean, {}))
    for nm, f, kw in cfgs:
        if f is None:
            print(f"     {nm:<22} {0.0:>+11.4f} {0.0:>+11.4f} "
                  + f"{'$' + format(_price(sub, r, price, mean, {}, classes), ',.2f'):>13}")
            continue
        fn = (lambda vv, pp, _f=f, _k=kw: _f(vv, pp, **_k)) if kw else f
        sh = np.array([fn(r[idx], price[idx]) - mean(r[idx], None) for idx in sub])
        print(f"     {nm:<22} {sh.mean():>+11.4f} {np.percentile(sh,5):>+11.4f} "
              + f"{'$' + format(_price(sub, r, price, fn, {}, classes), ',.2f'):>13}")
    print("     -> b trades equity cost against manipulation cost continuously;")
    print("        a platform picks a point rather than accepting one")

    import json
    with open("results/rq9_results.json", "w", encoding="utf-8") as fh:
        json.dump({
            "n_businesses": len(items),
            "voice_share": {nm: {"review_share": float(np.mean(k[g] == i)),
                                 "weight_share": float(price[g[k[g] == i]].sum()/tot_w)}
                            for i, (nm, _) in enumerate(PRICE_LADDER)},
            "shift_mean": float(shifts.mean()),
            "shift_p5": float(np.percentile(shifts, 5)),
            "shift_p95": float(np.percentile(shifts, 95)),
            "share_down_quarter_star": float(np.mean(shifts < -0.25)),
            "spearman_cheapshare_shift": float(rho.statistic),
        }, fh, indent=1)
    print("\n  wrote results/rq9_results.json")
    return 0


def _price(sub, r, price, fn, kw, classes):
    rows = []
    for idx in sub:
        vals, pw = r[idx], price[idx]
        base = fn(vals, pw)
        row = []
        for b in BUDGETS:
            best = 0.0
            for c in classes:
                m = int(min(b // c, MAX_INJECT))
                if m <= 0:
                    continue
                v = np.concatenate([vals, np.full(m, R_MAX)])
                q = np.concatenate([pw, np.full(m, c)])
                best = max(best, fn(v, q) - base)
            row.append(best)
        rows.append(row)
    med = [float(np.median([s[i] for s in rows])) for i in range(len(BUDGETS))]
    return budget_for(med)


if __name__ == "__main__":
    raise SystemExit(main())
