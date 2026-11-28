"""RQ2e -- the Amazon replication under defensible verified-purchase prices.

rq2d priced a fake verified-purchase review at item price + $6.24.  Two parts of
that are not lower bounds.  The $6.24 is He et al.'s AVERAGE commission, and
most listings in their data offered none.  And when the adversary is the seller
boosting its own item, the reimbursed purchase returns to it as sales revenue,
so what it cannot recover is the platform's fee plus the unit's cost of goods,
not the retail price.

This script reruns the seed-averaged protocol under three price scenarios, each
used consistently as both the platform's weights and the adversary's cost:

  gross+commission   verified = price + $6.24    (the earlier model)
  gross              verified = price             (no commission)
  seller-net floor   verified = 0.08 * price      (only the lowest platform
                                                   referral fee is unrecoverable;
                                                   cost of goods ignored)

Unverified reviews cost $0.10 throughout.  The budget grid is 9 points from $1
to $10,000 (rq2d used 4), and thresholds are linearly interpolated between grid
points exactly as in rq10.

Usage:  python rq2e_amazon_net.py [n_seeds] [n_items]
"""
from __future__ import annotations

import json
import sys

import numpy as np

sys.path.insert(0, ".")
import rq2c_amazon as C  # noqa: E402

C.BUDGETS = [1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1_000.0, 3_000.0, 10_000.0]
SCENARIOS = {
    "gross+commission": (1.00, C.COMMISSION),
    "gross": (1.00, 0.0),
    "seller-net floor": (0.08, 0.0),
}


def threshold(row, tgt=0.3):
    for i, b in enumerate(C.BUDGETS):
        if row[i] >= tgt:
            if i == 0:
                return b
            return C.BUDGETS[i - 1] + (b - C.BUDGETS[i - 1]) * (
                (tgt - row[i - 1]) / max(row[i - 1 + 1] - row[i - 1], 1e-12))
    return float("inf")


def run(cat, pool, n_seeds, n_items, phi, comm):
    out = {n: {"budget": [], "mae": []} for n, _, _ in C.AGGS}
    for seed in range(n_seeds):
        rng = np.random.default_rng(500 + seed)
        items = [pool[i] for i in rng.choice(len(pool), min(n_items, len(pool)),
                                              replace=False)]
        fid = {n: [] for n, _, _ in C.AGGS}
        shifts = {n: {b: [] for b in C.BUDGETS} for n, _, _ in C.AGGS}
        SUB, REPS = 20, 6
        for vals, ver, item_price in items:
            c_ver = phi * item_price + comm
            pw = np.where(ver, c_ver, C.C_UNVERIFIED)
            classes = (("unverified", C.C_UNVERIFIED), ("verified", c_ver))
            truth = float(np.mean(vals))
            for nm, f, kw in C.AGGS:
                fn = (lambda vv, pp, _f=f, _k=kw: _f(vv, pp, **_k)) if kw else f
                for _ in range(REPS):
                    j = rng.choice(len(vals), min(SUB, len(vals)), replace=False)
                    fid[nm].append(fn(vals[j], pw[j]) - truth)
                for b in C.BUDGETS:
                    s, _ = C.best_response_shift(vals, pw, fn, b, classes)
                    shifts[nm][b].append(s)
        for nm, _, _ in C.AGGS:
            row = [float(np.median(shifts[nm][b])) for b in C.BUDGETS]
            out[nm]["budget"].append(threshold(row))
            out[nm]["mae"].append(float(np.mean(np.abs(np.array(fid[nm])))))
    summ = {}
    for nm, _, _ in C.AGGS:
        b = np.array(out[nm]["budget"], float)
        m = np.array(out[nm]["mae"], float)
        fin = np.isfinite(b)
        summ[nm] = {"mae_mean": float(m.mean()), "mae_std": float(m.std()),
                    "budget_mean": float(b[fin].mean()) if fin.any() else None,
                    "budget_std": float(b[fin].std()) if fin.any() else None,
                    "per_seed": [x if np.isfinite(x) else None for x in b.tolist()],
                    "n_finite": int(fin.sum())}
    return summ


def main(argv):
    n_seeds = int(argv[1]) if len(argv) > 1 else 3
    n_items = int(argv[2]) if len(argv) > 2 else 150
    res = {}
    for cat in ("Appliances", "All_Beauty"):
        agg, prices = C.load_items(cat), C.load_prices(cat)
        pool = []
        for asin, d in agg.items():
            p = prices.get(asin)
            if p is None or len(d["r"]) < C.MIN_REVIEWS:
                continue
            pool.append((np.array(d["r"], float), np.array(d["v"], bool), p))
        res[cat] = {}
        for sname, (phi, comm) in SCENARIOS.items():
            res[cat][sname] = run(cat, pool, n_seeds, n_items, phi, comm)
            mb = res[cat][sname]["mean"]["budget_mean"]
            print(f"[{cat}] {sname}")
            for nm, s in res[cat][sname].items():
                bm = s["budget_mean"]
                cell = (f"${bm:,.2f} +/- {s['budget_std']:,.2f}" if s["n_finite"] == n_seeds
                        else f">${C.BUDGETS[-1]:,.0f} ({n_seeds - s['n_finite']} seeds)")
                ratio = f"{bm / mb:8.1f}x" if (bm and mb and s["n_finite"] == n_seeds) else ""
                print(f"    {nm:<22} MAE {s['mae_mean']:.4f}  {cell:>26} {ratio}")
    with open("results/rq2e_results.json", "w", encoding="utf-8") as fh:
        json.dump({"n_seeds": n_seeds, "n_items": n_items, "budgets": C.BUDGETS,
                   "scenarios": {k: {"phi": v[0], "commission": v[1]}
                                 for k, v in SCENARIOS.items()},
                   "categories": res}, fh, indent=1)
    print("\n  wrote results/rq2e_results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
