"""RQ10 -- the canonical headline harness (revision 2).

Reviewers asked that the headline table, the abstract, the figures and the
seed-variance section all come from ONE protocol with ONE set of numbers.
This script is that protocol.  It repeats the injection experiment over
independent samples of real Yelp corpora and records, per aggregator:

  * clean fidelity      subsample error against the full honest-corpus mean
  * stars purchased     median shift at each budget (for the figure)
  * $ for +0.3 stars    budget at which the median shift first reaches 0.3
  * per-seed values     so mean +/- std can be reported

Two baselines requested in review are added:

  * capped price weight   w = min(c(a), cap): the capped-economic-weight family
                          of Duffie & Dworczak (2021), the closest prior
                          estimator; also tests whether the 85%-weight
                          concentration is NECESSARY for the security gain.
  * mean + detector       an end-to-end filter-then-average pipeline at a
                          deployable operating point (alpha = 0.01), using the
                          per-class survival rates measured for the strongest
                          feature-based detector; answers "why not filter?".

The adversary is adaptive (chooses the class that buys the most stars) and by
Proposition 4 single-class purchasing is without loss for every estimator here.

Usage:  python rq10_canonical.py [n_seeds] [n_items]
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict

import numpy as np

sys.path.insert(0, ".")
from pricetag.aggregators import (  # noqa: E402
    mean, median, price_huber, price_huber_mallows, price_weighted_mean,
    trimmed_mean,
)
from rq3_detector_ledger import PRICE_LADDER, load, price_class, to_days  # noqa: E402

BUDGETS = [1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 30.0, 50.0, 100.0, 200.0, 300.0,
           500.0, 1_000.0, 2_000.0, 3_000.0]
MIN_REVIEWS = 50
MAX_INJECT = 60_000
R_MAX = 5.0
SUB, REPS = 40, 6
TARGET = 0.3

# survival of class-k spam through the strongest feature detector at alpha=0.01
# (RQ3/RQ3b, random forest): singleton 0.934, fresh 1.000, established 1.000;
# cultivated had <30 test positives, treated as 1.000 (no evidence of catch).
DET_ALPHA = 0.01
DET_SURVIVAL = [0.934, 1.000, 1.000, 1.000]


def capped_price_weighted_mean(vals, pw, cap=1.0):
    w = np.minimum(np.asarray(pw, float), cap)
    return float(np.sum(w * vals) / np.sum(w))


AGGS = [
    ("mean",                mean, {}),
    ("median",              median, {}),
    ("trimmed_mean",        trimmed_mean, {}),
    ("capped_price cap=1",  capped_price_weighted_mean, {"cap": 1.0}),
    ("schweppe b=5",        price_huber, {"b": 5.0}),
    ("schweppe b=1",        price_huber, {"b": 1.0}),
    ("schweppe b=0.5",      price_huber, {"b": 0.5}),
    ("mallows b=0.8",       price_huber_mallows, {"b": 0.8}),
    ("mallows b=0.4",       price_huber_mallows, {"b": 0.4}),
    ("price_weighted_mean", price_weighted_mean, {}),
]


def budget_for(row, tgt=TARGET):
    for i, b in enumerate(BUDGETS):
        if row[i] >= tgt:
            if i == 0:
                return b
            return BUDGETS[i - 1] + (b - BUDGETS[i - 1]) * (
                (tgt - row[i - 1]) / max(row[i] - row[i - 1], 1e-12))
    return float("inf")


def best_shift(vals, pw, fn, budget, class_prices):
    """Adaptive single-class attack (Proposition 4: without loss)."""
    base = fn(vals, pw)
    best = 0.0
    for c in class_prices:
        m = int(min(budget // c, MAX_INJECT))
        if m <= 0:
            continue
        v = np.concatenate([vals, np.full(m, R_MAX)])
        p = np.concatenate([pw, np.full(m, c)])
        best = max(best, fn(v, p) - base)
    return best


def main(argv):
    n_seeds = int(argv[1]) if len(argv) > 1 else 5
    n_items = int(argv[2]) if len(argv) > 2 else 150
    t0 = time.time()

    u, p, r, lab, dt = load()
    day = to_days(dt)
    genuine = lab == 1
    urev, uf, ul = (defaultdict(int), defaultdict(lambda: 1e18),
                    defaultdict(lambda: -1e18))
    for i in range(len(r)):
        urev[u[i]] += 1
        uf[u[i]] = min(uf[u[i]], day[i]); ul[u[i]] = max(ul[u[i]], day[i])
    nrev = np.array([urev[x] for x in u], float)
    ten = np.array([ul[x] - uf[x] for x in u], float)
    k = price_class(nrev, ten)
    price = np.array([PRICE_LADDER[i][1] for i in k], float)
    class_prices = [c for _, c in PRICE_LADDER]
    # effective prices the adversary pays to get a SURVIVING action past the
    # detector: c_k / s_k  (the expected-cost model)
    det_prices = [c / s for (_, c), s in zip(PRICE_LADDER, DET_SURVIVAL)]

    by_prod = defaultdict(list)
    for i in np.nonzero(genuine)[0]:
        by_prod[p[i]].append(i)
    pool = [np.array(v) for v in by_prod.values() if len(v) >= MIN_REVIEWS]
    print(f"RQ10 canonical: {n_seeds} seeds x {n_items} corpora from pool {len(pool):,}")

    names = [n for n, _, _ in AGGS] + ["mean + detector a=0.01"]
    per_seed_budget = {n: [] for n in names}
    per_seed_mae = {n: [] for n in names}
    per_seed_bias = {n: [] for n in names}
    curves = {n: [] for n in names}      # per seed: median shift per budget
    cert_time = {n: [] for n in names}   # seconds per corpus (runtime table)

    for seed in range(n_seeds):
        rng = np.random.default_rng(1000 + seed)
        items = [pool[i] for i in rng.choice(len(pool), n_items, replace=False)]

        for nm, f, kw in AGGS:
            fn = (lambda vv, pp, _f=f, _k=kw: _f(vv, pp, **_k)) if kw else f
            errs, shifts = [], []
            tt = time.perf_counter()
            for idx in items:
                vals, pw = r[idx], price[idx]
                truth = float(np.mean(vals))
                for _ in range(REPS):
                    j = rng.choice(len(vals), min(SUB, len(vals)), replace=False)
                    errs.append(fn(vals[j], pw[j]) - truth)
                shifts.append([best_shift(vals, pw, fn, b, class_prices)
                               for b in BUDGETS])
            cert_time[nm].append((time.perf_counter() - tt) / len(items))
            med = [float(np.median([s[i] for s in shifts])) for i in range(len(BUDGETS))]
            curves[nm].append(med)
            per_seed_budget[nm].append(budget_for(med))
            e = np.array(errs)
            per_seed_mae[nm].append(float(np.mean(np.abs(e))))
            per_seed_bias[nm].append(float(np.mean(e)))

        # end-to-end filter-then-average at alpha = 0.01
        nm = "mean + detector a=0.01"
        errs, shifts = [], []
        tt = time.perf_counter()
        for idx in items:
            vals = r[idx]
            keep = rng.random(len(vals)) >= DET_ALPHA         # honest FPs removed
            vk = vals[keep]
            truth = float(np.mean(vals))
            for _ in range(REPS):
                j = rng.choice(len(vk), min(SUB, len(vk)), replace=False)
                errs.append(mean(vk[j], None) - truth)
            shifts.append([best_shift(vk, np.ones(len(vk)), mean, b, det_prices)
                           for b in BUDGETS])
        cert_time[nm].append((time.perf_counter() - tt) / len(items))
        med = [float(np.median([s[i] for s in shifts])) for i in range(len(BUDGETS))]
        curves[nm].append(med)
        per_seed_budget[nm].append(budget_for(med))
        e = np.array(errs)
        per_seed_mae[nm].append(float(np.mean(np.abs(e))))
        per_seed_bias[nm].append(float(np.mean(e)))
        print(f"  seed {seed} done ({time.time()-t0:.0f}s)")

    print(f"\n  {'aggregator':<24} {'clean MAE':>16} {'bias':>8} "
          f"{'$ for +0.3 stars':>22} {'x mean':>7}")
    print(f"  {'-'*24} {'-'*16} {'-'*8} {'-'*22} {'-'*7}")
    base_mu = float(np.mean(per_seed_budget["mean"]))
    summary = {}
    for nm in names:
        b = np.array(per_seed_budget[nm], float)
        m = np.array(per_seed_mae[nm], float)
        bias = float(np.mean(per_seed_bias[nm]))
        ok = np.isfinite(b)
        bm, bs = (float(b[ok].mean()), float(b[ok].std())) if ok.any() else (float("inf"), 0.0)
        summary[nm] = {"budget_mean": bm, "budget_std": bs, "budget_all_finite": bool(ok.all()),
                       "mae_mean": float(m.mean()), "mae_std": float(m.std()),
                       "bias_mean": bias,
                       "cert_seconds_per_corpus": float(np.mean(cert_time[nm]))}
        bcell = f"${bm:,.2f} +/- {bs:,.2f}" if ok.all() else f">${BUDGETS[-1]:,.0f}"
        print(f"  {nm:<24} {m.mean():>8.4f} +/- {m.std():<5.4f} {bias:>+8.4f} "
              f"{bcell:>22} {bm/base_mu:>6.1f}x")

    print("\n  certification time per corpus (seconds, all budgets, adaptive attack):")
    for nm in names:
        print(f"    {nm:<24} {summary[nm]['cert_seconds_per_corpus']*1000:>8.1f} ms")

    out = {"n_seeds": n_seeds, "n_items": n_items, "budgets": BUDGETS,
           "target_shift": TARGET, "sub": SUB, "reps": REPS,
           "detector_alpha": DET_ALPHA, "detector_survival": DET_SURVIVAL,
           "summary": summary,
           "per_seed_budget": per_seed_budget,
           "per_seed_mae": per_seed_mae,
           "curve_mean": {n: [float(np.mean([c[i] for c in curves[n]]))
                              for i in range(len(BUDGETS))] for n in names}}
    with open("results/rq10_results.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print("\n  wrote results/rq10_results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
