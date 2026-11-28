"""Statistics quoted in the text that are derived from stored results.

  * exact permutation p-values for the detector Spearman correlations (Sec. 6.7)
  * best-F1 detector multipliers under the validated floor (Table 8, 'floor')
  * within-draw bootstrap 95% intervals of the median price (Sec. 6.1)
  * the median estimator over reachable corpora, and how often it is cheaper
    than the mean (Sec. 6.3)

Reads results/rq3_results.json, results/rq3c_asof_results.json, results/rq3_run.log
values listed below, and results/rq10e_part0.json.
Usage:  python stats_extra.py     (writes paper/stats_extra.json)
"""
from __future__ import annotations

import itertools
import json

import numpy as np
from scipy import stats

FLOOR = [0.02, 0.10, 0.10, 0.10]
C_MIN = 0.02


def exact_spearman(a, b):
    r = stats.spearmanr(a, b).statistic
    ra, rb = stats.rankdata(a), stats.rankdata(b)
    hits = tot = 0
    for perm in itertools.permutations(rb):
        tot += 1
        hits += abs(stats.spearmanr(ra, perm).statistic) >= abs(r) - 1e-12
    return float(r), hits / tot


def floor_mult(det):
    cep = min(p / s for p, s in zip(FLOOR, det["surv"]) if s > 0)   # classes with s = 0 excluded
    return (1 - det["alpha"]) * cep / C_MIN


def main() -> int:
    out = {}
    best = json.load(open("results/rq3_results.json", encoding="utf-8"))["best_f1"]
    auc = [d["auc"] for d in best]
    out["bestf1_auc_vs_multiplier"] = exact_spearman(auc, [d["mult"] for d in best])
    out["bestf1_auc_vs_cep"] = exact_spearman(auc, [d["cep"] for d in best])
    out["bestf1_floor_multiplier"] = {d["name"]: floor_mult(d) for d in best}
    pit = json.load(open("results/rq3c_asof_results.json", encoding="utf-8"))["best_f1"]
    out["bestf1_floor_multiplier_point_in_time"] = {d["name"]: floor_mult(d) for d in pit}
    out["bestf1_anchored_multiplier_point_in_time"] = {d["name"]: d["mult"] for d in pit}
    # matched alpha = 0.01, detectors whose achieved rate is exactly 1% (rq3_run.log):
    # logistic regression, random forest, gradient boosting, perceptron, rating-deviation heuristic
    auc01 = [0.7383, 0.7502, 0.7476, 0.7441, 0.5581]
    mult01 = [1.055, 1.060, 1.054, 1.049, 1.024]
    out["alpha001_auc_vs_multiplier_n5"] = exact_spearman(auc01, mult01)
    auc05 = [0.7383, 0.7502, 0.7476, 0.7441, 0.5581]
    mult05 = [1.203, 1.240, 1.255, 1.218, 1.100]
    out["alpha005_auc_vs_multiplier_n5"] = exact_spearman(auc05, mult05)

    part = json.load(open("results/rq10e_part0.json", encoding="utf-8"))["up"]
    dec = lambda v: np.array([np.inf if x is None else x for x in v])  # noqa: E731
    rng = np.random.default_rng(7)
    boot = {}
    for nm in ("mean", "capped_price cap=1", "price_weighted_mean", "threshold (established+)"):
        x = dec(part[nm]); n = len(x)
        bs = [np.median(x[rng.integers(0, n, n)]) for _ in range(2000)]
        boot[nm] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    out["bootstrap95_first_draw"] = boot
    m, md = dec(part["mean"]), dec(part["median"])
    fin = np.isfinite(m) & np.isfinite(md)
    out["median_cheaper_than_mean_on_reachable"] = float(np.mean(md[fin] < m[fin]))
    out["median_unreachable_share_first_draw"] = float(np.mean(~np.isfinite(md)))
    json.dump(out, open("results/stats_extra.json", "w", encoding="utf-8"), indent=1)
    for k, v in out.items():
        print(k, v)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
