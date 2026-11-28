"""RQ10e -- the headline protocol with EXACT per-corpus manipulation prices.

rq10_canonical reads the cost of +0.3 stars off a 15-point budget grid by
linear interpolation of the median shift, which overstates it between grid
points.  This script computes, for every corpus, the manipulation price of
Definition 1 directly: for each class it finds the fewest injected reviews that
reach the target (exponential then binary search over the integer count; every
estimator here is non-decreasing in the number of injected r_max reviews) and
takes the cheapest class (Proposition 2).  The reported figure is the median
per-corpus price, averaged over draws.

Sampling, fidelity subsamples and the detector draw consume the random
generator exactly as rq10 does, so clean MAE is identical.  Added: a hard
provenance threshold (drop singleton and fresh accounts), downward attacks
(-0.3 stars with 1-star reviews), the share of corpora where the target is
unreachable, and a paired Wilcoxon test of price weighting vs the mean.

Usage:  python rq10e_exact.py [n_seeds] [n_items]   (writes results/rq10e_results.json)
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict

import numpy as np
from scipy import stats

sys.path.insert(0, ".")
from pricetag.aggregators import mean  # noqa: E402
import rq10_canonical as R  # noqa: E402
from rq3_detector_ledger import PRICE_LADDER, load, price_class, to_days  # noqa: E402

MAX_M = 200_000
DELTA = 0.3


def threshold_mean(vals, pw):
    w = (np.asarray(pw, float) >= 1.0).astype(float)      # established+ only
    if w.sum() == 0:
        return float(np.mean(vals))
    return float(np.sum(w * vals) / np.sum(w))


def min_count(fn, vals, w, wk, payload, base, delta, sign):
    """Fewest injected reviews of one class reaching sign*(f - base) >= delta."""
    def ok(m):
        v = np.concatenate([vals, np.full(m, payload)])
        ww = np.concatenate([w, np.full(m, wk)])
        return sign * (fn(v, ww) - base) >= delta - 1e-12
    hi = 1
    while not ok(hi):
        hi *= 2
        if hi > MAX_M:
            return None
    lo = hi // 2 + 1 if hi > 1 else 1
    while lo < hi:
        mid = (lo + hi) // 2
        if ok(mid):
            hi = mid
        else:
            lo = mid + 1
    return hi


def exact_price(fn, vals, w, classes, delta=DELTA, sign=1):
    """classes: list of (weight the aggregator gives it, price the adversary pays)."""
    base = fn(vals, w)
    payload = R.R_MAX if sign > 0 else 1.0
    best = float("inf")
    for wk, pk in classes:
        if wk <= 0:
            continue
        m = min_count(fn, vals, w, wk, payload, base, delta, sign)
        if m is not None:
            best = min(best, m * pk)
    return best


def summarise(prices_by_seed):
    meds = [float(np.median(p)) for p in prices_by_seed]
    unreach = [float(np.mean(~np.isfinite(np.array(p)))) for p in prices_by_seed]
    fin = np.isfinite(meds)
    return {"median_price_per_seed": [m if np.isfinite(m) else None for m in meds],
            "price_mean": float(np.mean(np.array(meds)[fin])) if fin.any() else None,
            "price_std": float(np.std(np.array(meds)[fin])) if fin.any() else None,
            "all_finite": bool(fin.all()),
            "unreachable_share": float(np.mean(unreach))}


def _enc(x):
    return [v if np.isfinite(v) else None for v in x]


def _dec(x):
    return [float("inf") if v is None else v for v in x]


def main(argv):
    # modes:  --seed S [n_items]   run one draw, write results/rq10e_part{S}.json
    #         --merge N            combine parts 0..N-1 into results/rq10e_results.json
    n_items = 150
    if argv[1:2] == ["--merge"]:
        n_seeds = int(argv[2])
        up = defaultdict(list); down = defaultdict(list); mae = defaultdict(list)
        first_draw = {}
        for sd in range(n_seeds):
            part = json.load(open(f"results/rq10e_part{sd}.json", encoding="utf-8"))
            n_items = part["n_items"]
            for nm, v in part["up"].items():
                up[nm].append(_dec(v))
            for nm, v in part["down"].items():
                down[nm].append(_dec(v))
            for nm, v in part["mae"].items():
                mae[nm].append(v)
            if sd == 0:
                first_draw = {nm: _dec(v) for nm, v in part["up"].items()}
        return finish(up, down, mae, first_draw, n_seeds, n_items)
    seed_only = int(argv[2]) if argv[1:2] == ["--seed"] else None
    if seed_only is not None and len(argv) > 3:
        n_items = int(argv[3])
    t0 = time.time()
    u, p, r, lab, dt = load()
    day = to_days(dt)
    genuine = lab == 1
    urev, uf, ul = (defaultdict(int), defaultdict(lambda: 1e18), defaultdict(lambda: -1e18))
    for i in range(len(r)):
        urev[u[i]] += 1
        uf[u[i]] = min(uf[u[i]], day[i]); ul[u[i]] = max(ul[u[i]], day[i])
    k = price_class(np.array([urev[x] for x in u], float),
                    np.array([ul[x] - uf[x] for x in u], float))
    price = np.array([PRICE_LADDER[i][1] for i in k], float)
    cls = [c for _, c in PRICE_LADDER]
    det = [c / s for c, s in zip(cls, R.DET_SURVIVAL)]

    by_prod = defaultdict(list)
    for i in np.nonzero(genuine)[0]:
        by_prod[p[i]].append(i)
    pool = [np.array(v) for v in by_prod.values() if len(v) >= R.MIN_REVIEWS]

    aggs = [(nm, (lambda vv, pp, _f=f, _k=kw: _f(vv, pp, **_k)) if kw else f)
            for nm, f, kw in R.AGGS]
    weight_of = {  # weight the aggregator assigns to an injected review of each class
        "mean": lambda c: 1.0, "median": lambda c: 1.0, "trimmed_mean": lambda c: 1.0,
        "capped_price cap=1": lambda c: c, "price_weighted_mean": lambda c: c,
    }
    DOWN = ["mean", "median", "trimmed_mean", "capped_price cap=1",
            "schweppe b=0.5", "price_weighted_mean"]
    up = defaultdict(list); down = defaultdict(list); mae = defaultdict(list)
    first_draw = {}
    for seed in [seed_only]:
        rng = np.random.default_rng(1000 + seed)
        items = [pool[i] for i in rng.choice(len(pool), n_items, replace=False)]
        for nm, fn in aggs:
            errs, pr, prd = [], [], []
            for idx in items:
                vals, pw = r[idx], price[idx]
                truth = float(np.mean(vals))
                for _ in range(R.REPS):
                    j = rng.choice(len(vals), min(R.SUB, len(vals)), replace=False)
                    errs.append(fn(vals[j], pw[j]) - truth)
                # injected reviews carry the class price as their weight/threshold input
                classes = [(c, c) for c in cls]
                pr.append(exact_price(fn, vals, pw, classes))
                if nm in DOWN:
                    prd.append(exact_price(fn, vals, pw, classes, sign=-1))
            up[nm].append(pr); mae[nm].append(float(np.mean(np.abs(errs))))
            if nm in DOWN:
                down[nm].append(prd)
            if seed == 0:
                first_draw[nm] = pr
        # detector then mean: survivors needed, each at expected price c_k/s_k
        nm = "mean + detector a=0.01"
        errs, pr = [], []
        for idx in items:
            vals = r[idx]
            keep = rng.random(len(vals)) >= R.DET_ALPHA
            vk = vals[keep]
            truth = float(np.mean(vals))
            for _ in range(R.REPS):
                j = rng.choice(len(vk), min(R.SUB, len(vk)), replace=False)
                errs.append(mean(vk[j], None) - truth)
            pr.append(exact_price(mean, vk, np.ones(len(vk)), [(1.0, d) for d in det]))
        up[nm].append(pr); mae[nm].append(float(np.mean(np.abs(errs))))
        # hard provenance threshold (added after the detector to keep rq10's RNG stream)
        nm = "threshold (established+)"
        errs, pr = [], []
        for idx in items:
            vals, pw = r[idx], price[idx]
            truth = float(np.mean(vals))
            for _ in range(R.REPS):
                j = rng.choice(len(vals), min(R.SUB, len(vals)), replace=False)
                errs.append(threshold_mean(vals[j], pw[j]) - truth)
            pr.append(exact_price(threshold_mean, vals, pw, [(c, c) for c in cls if c >= 1.0]))
        up[nm].append(pr); mae[nm].append(float(np.mean(np.abs(errs))))
        print(f"  seed {seed} done ({time.time()-t0:.0f}s)", flush=True)
    json.dump({"seed": seed_only, "n_items": n_items,
               "up": {nm: _enc(v[0]) for nm, v in up.items()},
               "down": {nm: _enc(v[0]) for nm, v in down.items()},
               "mae": {nm: v[0] for nm, v in mae.items()}},
              open(f"results/rq10e_part{seed_only}.json", "w", encoding="utf-8"))
    print(f"  wrote results/rq10e_part{seed_only}.json")
    return 0


def finish(up, down, mae, first_draw, n_seeds, n_items):
    out = {"n_seeds": n_seeds, "n_items": n_items, "delta": DELTA, "std": "population (ddof=0)",
           "up": {}, "down": {}}
    base = None
    for nm in up:
        s = summarise(up[nm]); s["mae_mean"] = float(np.mean(mae[nm])); s["mae_std"] = float(np.std(mae[nm]))
        out["up"][nm] = s
    base = out["up"]["mean"]["price_mean"]
    for nm in down:
        out["down"][nm] = summarise(down[nm])
    a, b = np.array(first_draw["price_weighted_mean"]), np.array(first_draw["mean"])
    fin = np.isfinite(a) & np.isfinite(b)
    w = stats.wilcoxon(a[fin], b[fin], alternative="greater")
    out["paired_pw_vs_mean_draw0"] = {"n": int(fin.sum()), "share_pw_higher": float(np.mean(a[fin] > b[fin])),
                                      "wilcoxon_p": float(w.pvalue)}
    print(f"\n  {'aggregator':<26} {'MAE':>7} {'exact price':>20} {'x mean':>8} {'unreach':>8}")
    for nm, s in out["up"].items():
        pm = s["price_mean"]
        print(f"  {nm:<26} {s['mae_mean']:>7.4f} {pm:>12,.2f} +/- {s['price_std']:<6.2f}"
              f" {pm/base:>7.1f}x {100*s['unreachable_share']:>7.1f}%")
    dbase = out["down"]["mean"]["price_mean"]
    print("\n  downward (-0.3 stars):")
    for nm, s in out["down"].items():
        print(f"  {nm:<26} {s['price_mean']:>12,.2f} +/- {s['price_std']:<6.2f} {s['price_mean']/dbase:>7.1f}x")
    print("\n  paired, draw 0:", out["paired_pw_vs_mean_draw0"])
    json.dump(out, open("results/rq10e_results.json", "w", encoding="utf-8"), indent=1)
    print("  wrote results/rq10e_results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
