"""Amazon replication with seed variance: repeat rq2c's protocol over
independent item samples for both categories and report mean +/- std of the
budget for +0.3 stars and of clean MAE.

Usage:  python rq2d_amazon_seeds.py [n_seeds] [n_items]
"""
from __future__ import annotations

import json
import sys

import numpy as np

sys.path.insert(0, ".")
import rq2c_amazon as C  # noqa: E402


def run_category(cat: str, n_seeds: int, n_items: int):
    agg, prices = C.load_items(cat), C.load_prices(cat)
    pool = []
    for asin, d in agg.items():
        p = prices.get(asin)
        if p is None or len(d["r"]) < C.MIN_REVIEWS:
            continue
        pool.append((np.array(d["r"], float), np.array(d["v"], bool), p))
    print(f"[{cat}] pool {len(pool):,} items")
    out = {n: {"budget": [], "mae": []} for n, _, _ in C.AGGS}
    for seed in range(n_seeds):
        rng = np.random.default_rng(500 + seed)
        items = [pool[i] for i in rng.choice(len(pool), min(n_items, len(pool)), replace=False)]
        fid = {n: [] for n, _, _ in C.AGGS}
        shifts = {n: {b: [] for b in C.BUDGETS} for n, _, _ in C.AGGS}
        SUB, REPS = 20, 6
        for vals, ver, item_price in items:
            c_ver = item_price + C.COMMISSION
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
            need = None
            for i, b in enumerate(C.BUDGETS):
                if row[i] >= 0.3:
                    need = b if i == 0 else C.BUDGETS[i-1] + (b - C.BUDGETS[i-1]) * (
                        (0.3 - row[i-1]) / max(row[i] - row[i-1], 1e-12))
                    break
            out[nm]["budget"].append(need if need is not None else float("inf"))
            out[nm]["mae"].append(float(np.mean(np.abs(np.array(fid[nm])))))
        print(f"  [{cat}] seed {seed} done")
    print(f"\n  {cat}: {'aggregator':<22} {'MAE mean+/-sd':>18} {'$ for +0.3 mean+/-sd':>26}")
    summ = {}
    for nm, _, _ in C.AGGS:
        b = np.array(out[nm]["budget"], float); m = np.array(out[nm]["mae"], float)
        fin = np.isfinite(b)
        summ[nm] = {"mae_mean": float(m.mean()), "mae_std": float(m.std()),
                    "budget_mean": float(b[fin].mean()) if fin.any() else None,
                    "budget_std": float(b[fin].std()) if fin.any() else None,
                    "budget_all_finite": bool(fin.all()), "n_finite": int(fin.sum())}
        bcell = (f"${b[fin].mean():,.2f} +/- {b[fin].std():,.2f}" if fin.all()
                 else f">${C.BUDGETS[-1]:,.0f} in {(~fin).sum()}/{len(b)} seeds")
        print(f"        {nm:<22} {m.mean():>8.4f} +/- {m.std():<7.4f} {bcell:>26}")
    return summ


def main(argv):
    n_seeds = int(argv[1]) if len(argv) > 1 else 3
    n_items = int(argv[2]) if len(argv) > 2 else 150
    res = {}
    for cat in ("Appliances", "All_Beauty"):
        res[cat] = run_category(cat, n_seeds, n_items)
    with open("results/rq2d_results.json", "w", encoding="utf-8") as fh:
        json.dump({"n_seeds": n_seeds, "n_items": n_items, "categories": res}, fh, indent=1)
    print("\n  wrote results/rq2d_results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
