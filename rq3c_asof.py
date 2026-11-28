"""RQ3c -- the detector ledger with point-in-time (leak-free) features.

rq3_detector_ledger.py computes reviewer and product features over the full
observation window, so a review written in 2011 sees its author's 2013
activity.  A temporal train/test split does not remove that leakage.  This
script recomputes every feature AS OF the date of each review (only that
review and earlier ones contribute), assigns price classes the same way, and
re-runs the identical ledger and operating-point sweep.

Leakage can only help a detector, so the full-window ledger is the optimistic
one; this run reports what the detectors achieve without it.

Usage:  python rq3c_asof.py        (writes results/rq3c_asof_results.json)
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, ".")
import rq3_detector_ledger as R  # noqa: E402


def build_features_asof(u, p, r, day):
    n = len(r)
    order = np.lexsort((np.arange(n), day))          # by date, ties by row
    u_cnt, u_sum, u_sq, u_first = (defaultdict(int), defaultdict(float),
                                   defaultdict(float), {})
    p_cnt, p_sum = defaultdict(int), defaultdict(float)
    urev = np.zeros(n); uten = np.zeros(n); umean = np.zeros(n)
    ustd = np.zeros(n); prev = np.zeros(n); pmean = np.zeros(n)
    for i in order:
        a, b, x, d = u[i], p[i], r[i], day[i]
        if a not in u_first:
            u_first[a] = d
        u_cnt[a] += 1; u_sum[a] += x; u_sq[a] += x * x
        p_cnt[b] += 1; p_sum[b] += x
        c = u_cnt[a]
        urev[i] = c
        uten[i] = d - u_first[a]
        umean[i] = u_sum[a] / c
        ustd[i] = np.sqrt(max(u_sq[a] / c - umean[i] ** 2, 0.0))
        prev[i] = p_cnt[b]
        pmean[i] = p_sum[b] / p_cnt[b]
    age = uten.copy()
    X = np.column_stack([
        r, r - pmean, r - umean, np.log1p(urev), np.log1p(uten), umean, ustd,
        np.log1p(prev), pmean, np.log1p(age), (urev == 1).astype(float),
        (r >= 5).astype(float), (r <= 1).astype(float),
    ])
    return X, urev, uten


if __name__ == "__main__":
    R.build_features = build_features_asof
    real_open = open

    def redirect(path, *a, **k):              # keep the published ledger intact
        if isinstance(path, str) and path.endswith("rq3_results.json"):
            path = path.replace("rq3_results.json", "rq3c_asof_results.json")
        return real_open(path, *a, **k)

    import builtins
    builtins.open = redirect
    raise SystemExit(R.main())
