"""RQ9d -- the equity dial (Table 9) for the manufacture-aware sheet.

Same businesses as rq9b (>= 30 recommended reviews) and the same 120-business
cost subset (generator seed 3).  Classes are tenure-gated and priced
0.02 / 0.02 / 1 / 20.  Rows: capped (kappa = $1), price-weighted and the
tenure-gated threshold (drop singleton and fresh accounts).  Shifts are against
the plain mean with no attack; the exact price of +0.3 stars uses the closed
form for weighted means (rq6i_breakeven.wm_price).  Also reports each
setting's weight share of reviews from singleton and fresh accounts.

Usage:  python rq9d_aware.py      (writes results/rq9d_results.json)
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict

import numpy as np
from scipy import stats

sys.path.insert(0, ".")
import rq9_equity as Q  # noqa: E402
from rq3_detector_ledger import load, to_days  # noqa: E402
from rq6f_labour import classes_of  # noqa: E402
from rq6i_breakeven import mean_price, wm_price  # noqa: E402

AWARE = [0.02, 0.02, 1.00, 20.00]


def main() -> int:
    u, p, r, lab, dt = load()
    day = to_days(dt)
    urev, uf, ul = defaultdict(int), defaultdict(lambda: 1e18), defaultdict(lambda: -1e18)
    for i in range(len(r)):
        urev[u[i]] += 1
        uf[u[i]] = min(uf[u[i]], day[i]); ul[u[i]] = max(ul[u[i]], day[i])
    k = classes_of(np.array([urev[x] for x in u], float),
                   np.array([ul[x] - uf[x] for x in u], float), True)
    by_prod = defaultdict(list)
    for i in np.nonzero(lab == 1)[0]:
        by_prod[p[i]].append(i)
    items = [(pid, np.array(v)) for pid, v in by_prod.items() if len(v) >= Q.MIN_REVIEWS]
    cheap = np.array([float(np.mean(k[idx] <= 1)) for _, idx in items])
    rng = np.random.default_rng(3)                      # identical subset to rq9 / rq9b
    sub = [idx for _, idx in (items if len(items) <= 120 else
                              [items[i] for i in rng.choice(len(items), 120, replace=False)])]
    allrec = np.concatenate([idx for _, idx in items])

    def weights(est, kk):
        if est == "threshold":
            return (kk >= 2).astype(float), [(1.0, AWARE[j]) for j in (2, 3)]
        ws = [min(s, 1.0) for s in AWARE] if est == "capped" else AWARE
        return np.array([ws[j] for j in kk], float), [(ws[j], AWARE[j]) for j in range(4)]

    out = {"n_businesses": len(items), "n_cost_subset": len(sub), "settings": {}}
    base = float(np.median([mean_price(r[idx], AWARE) for idx in sub]))
    out["mean_cost_03"] = base
    for est in ("capped", "price-weighted", "threshold"):
        d = []
        for _, idx in items:
            w, _ = weights(est, k[idx])
            fw = float(np.sum(w * r[idx]) / np.sum(w)) if w.sum() > 0 else float(np.mean(r[idx]))
            d.append(fw - float(np.mean(r[idx])))
        d = np.array(d); ad = np.abs(d)
        cost = float(np.median([wm_price(r[idx], *weights(est, k[idx])) for idx in sub]))
        w_all, _ = weights(est, k[allrec])
        new_share = float(np.sum(w_all[k[allrec] <= 1]) / np.sum(w_all))
        rec = {"signed_mean": float(d.mean()), "abs_mean": float(ad.mean()),
               "abs_p95": float(np.percentile(ad, 95)), "share_abs_gt_025": float(np.mean(ad > 0.25)),
               "spearman_cheap_shift": float(stats.spearmanr(cheap, d).statistic),
               "cost_03": cost, "weight_share_new_accounts": new_share,
               "review_share_new_accounts": float(np.mean(k[allrec] <= 1))}
        out["settings"][est] = rec
        print(f"{est:<16} signed {rec['signed_mean']:+.3f} |d| {rec['abs_mean']:.3f} p95 {rec['abs_p95']:.3f} "
              f">0.25 {100*rec['share_abs_gt_025']:.1f}% rho {rec['spearman_cheap_shift']:+.3f} "
              f"cost ${cost:.2f} ({cost/base:.1f}x of ${base:.2f}) new-account weight {100*new_share:.2f}% "
              f"of {100*rec['review_share_new_accounts']:.1f}% reviews", flush=True)
    json.dump(out, open("results/rq9d_results.json", "w", encoding="utf-8"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
