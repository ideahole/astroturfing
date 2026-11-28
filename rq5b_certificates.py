"""RQ5b -- count vs price certificates under one consistent attack space.

rq5 multiplied the count certificate of the all-review mean by the price of a
VERIFIED review, while the replication of Section 6.4 lets the adversary post
unverified reviews at $0.10.  Under that unrestricted attack space the cheapest
route for every item is the same $0.10 action, so the price certificate is
0.10 * k(i) and the two certificates order items identically.  That is reported
here as the control.

The two certificates can disagree only when the cheapest admissible action has
an item-specific price.  That is the case for an aggregate computed over
verified-purchase reviews alone, a view the platform exposes: the only action
that enters it is a verified purchase of that item.  This script recomputes both
certificates for that aggregate, using only verified reviews for n_i and mu_i,
and prices the action at phi * price(i) with no commission.  Rankings do not
depend on phi, so the overlap statistics hold for any net-cost fraction.

Certificate semantics: k(i) is the MINIMUM number of injected reviews that
reaches the target, so item i withstands any k(i) - 1 reviews; likewise it
withstands any spend below C(i).

Usage:  python rq5b_certificates.py      (writes results/rq5b_results.json)
"""
from __future__ import annotations

import gzip
import json
import math
import os
import sys
from collections import Counter, defaultdict

import numpy as np
from scipy import stats

sys.path.insert(0, ".")
from rq4_price_collapse import SCRATCH, load_prices  # noqa: E402

DELTA, R_MAX, MIN_REVIEWS, C_UNVERIFIED = 0.3, 5.0, 3, 0.10


def load_verified(path):
    agg = defaultdict(lambda: [0, 0.0, 0, 0.0])          # n_all, s_all, n_ver, s_ver
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            a, x = r.get("parent_asin") or r.get("asin"), r.get("rating")
            if a is None or x is None:
                continue
            x = float(x)
            g = agg[a]
            g[0] += 1; g[1] += x
            if r.get("verified_purchase"):
                g[2] += 1; g[3] += x
    return agg


def kmin(n, s):
    mu = s / n
    d = R_MAX - mu - DELTA
    if d <= 1e-9:
        return None
    return math.ceil(n * DELTA / d - 1e-9)


def main() -> int:
    rows_u, rows_v = [], []
    for cat in ("Appliances", "All_Beauty"):
        agg = load_verified(os.path.join(SCRATCH, f"{cat}.jsonl.gz"))
        prices = load_prices(os.path.join(SCRATCH, f"meta_{cat}.jsonl.gz"))
        for a, (n, s, nv, sv) in agg.items():
            p = prices.get(a)
            if p is None:
                continue
            if n >= MIN_REVIEWS:
                k = kmin(n, s)
                if k:
                    rows_u.append((k, C_UNVERIFIED * k))
            if nv >= MIN_REVIEWS:
                k = kmin(nv, sv)
                if k:
                    rows_v.append((cat, k, p, k * p, nv))

    ku = np.array([r[0] for r in rows_u], float); pu = np.array([r[1] for r in rows_u])
    rho_u = stats.spearmanr(ku, pu).statistic
    print(f"unrestricted attack space (any review enters the mean): {len(rows_u):,} items")
    print(f"  price certificate = $0.10 x count; Spearman = {rho_u:+.4f} (identical order)")

    k = np.array([r[1] for r in rows_v], float)
    price = np.array([r[2] for r in rows_v], float)
    C = np.array([r[3] for r in rows_v], float)          # phi = 1; phi scales C only
    nv = np.array([r[4] for r in rows_v], float)
    print(f"\nverified-purchase aggregate: {len(rows_v):,} items "
          f"(>= {MIN_REVIEWS} verified reviews and a listed price)")
    rho = stats.spearmanr(k, C).statistic
    corr = float(np.corrcoef(np.log10(nv), np.log10(price))[0, 1])
    print(f"  Spearman(count, price) = {rho:+.4f};  corr(log n, log price) = {corr:+.3f}")

    order_p = np.argsort(C, kind="stable")
    rng = np.random.default_rng(7)
    overlap, audit = {}, {}
    for N in (50, 100, 500, 1000, 5000):
        if N > len(C):
            break
        vals, ratios = [], []
        for _ in range(20):
            ok = np.lexsort((rng.random(len(k)), k))          # random tie-break
            sel_k, sel_p = ok[:N], order_p[:N]
            vals.append(len(set(sel_k.tolist()) & set(sel_p.tolist())) / N)
            ratios.append(np.median(C[sel_k]) / np.median(C[sel_p]))
        overlap[N] = (float(np.mean(vals)), float(np.std(vals)))
        audit[N] = (float(np.mean(ratios)), float(np.std(ratios)))
        print(f"  top-{N:<5} overlap {100*overlap[N][0]:5.1f}% +/- {100*overlap[N][1]:.1f}"
              f"   median attack cost of count-selected set / true cheapest set "
              f"= {audit[N][0]:.1f}x")

    cnt = Counter(k.astype(int))
    kv, nblk = cnt.most_common(1)[0]
    idx = np.nonzero(k.astype(int) == kv)[0]
    lo, hi = idx[np.argmin(C[idx])], idx[np.argmax(C[idx])]
    print(f"\n  largest tie block: k={kv}, {nblk:,} items ({100*nblk/len(k):.1f}%)")
    print(f"  attack cost within it (phi=1): ${C[idx].min():,.2f} to ${C[idx].max():,.2f}"
          f"  ({C[idx].max()/C[idx].min():,.0f}x)")
    print(f"    cheapest: price ${price[lo]:,.2f}, n_verified={nv[lo]:.0f}; "
          f"dearest: price ${price[hi]:,.2f}, n_verified={nv[hi]:.0f}")

    with open("results/rq5b_results.json", "w", encoding="utf-8") as fh:
        json.dump({"unrestricted": {"n_items": len(rows_u), "spearman": float(rho_u)},
                   "verified_only": {
                       "n_items": len(rows_v), "spearman_count_price": float(rho),
                       "corr_logn_logprice": corr,
                       "overlap": {str(a): b for a, b in overlap.items()},
                       "audit_cost_ratio": {str(a): b for a, b in audit.items()},
                       "tie_block_k": int(kv), "tie_block_items": int(nblk),
                       "tie_block_share": float(nblk / len(k)),
                       "tie_block_cost_min_phi1": float(C[idx].min()),
                       "tie_block_cost_max_phi1": float(C[idx].max()),
                       "tie_block_cheap_price": float(price[lo]),
                       "tie_block_dear_price": float(price[hi]),
                       "tie_block_cheap_n": float(nv[lo]),
                       "tie_block_dear_n": float(nv[hi])}}, fh, indent=1)
    print("\n  wrote results/rq5b_results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
