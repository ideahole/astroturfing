"""RQ3b -- the transplant test.  Does re-weighting a detector's training loss
by 1/c(a) raise the price it buys?

The worth-condition says a detector's contribution is (1 - alpha) * CEP(g)/c_min, with
CEP = min_k c_k/s_k.  Standard training minimises an unweighted loss, which
values catching a $20 fake exactly as much as catching a $0.02 one -- although
only the cheap one can be bought at scale.  Weighting the positive-class loss
by 1/c(a) redistributes effort onto the classes that set the minimum.

The weights are RENORMALISED to preserve total positive mass, so this is a pure
redistribution within the spam class and not a disguised change of class
balance.  Everything else -- features, split, hyperparameters, seed -- is held
fixed, and every comparison is made at MATCHED ACHIEVED alpha, because
comparing at unmatched operating points invalidates the ranking.

Usage:  python rq3b_priceloss.py
"""

from __future__ import annotations

import os
import sys

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, ".")
from pricetag.certify import cheapest_evasion_price, detection_is_worth_it  # noqa: E402
from rq3_detector_ledger import (  # noqa: E402
    C_MIN, PRICE_LADDER, build_features, load, price_class, to_days,
)

ALPHAS = [0.001, 0.005, 0.01, 0.05]


def evaluate(score, y, k, honest, target_alpha):
    """Re-threshold to a target FP rate on honest evidence; return the ledger."""
    thr = np.quantile(score[honest], 1 - target_alpha)
    flag = score >= thr
    alpha = float(np.mean(flag[honest]))
    surv = []
    for i in range(len(PRICE_LADDER)):
        sel = (k == i) & (y == 1)
        surv.append(float(np.mean(~flag[sel])) if sel.sum() >= 30 else 0.0)
    cep = cheapest_evasion_price([p for _, p in PRICE_LADDER], surv)
    return {
        "alpha": alpha,
        "cep": cep,
        "mult": (1 - alpha) * cep / C_MIN,
        "worth": detection_is_worth_it(alpha, cep, C_MIN),
        "surv": surv,
    }


def main() -> int:
    u, p, r, lab, dt = load()
    day = to_days(dt)
    y = (lab == -1).astype(int)
    X, urev, uten = build_features(u, p, r, day)
    k = price_class(urev, uten)
    price = np.array([PRICE_LADDER[i][1] for i in k], float)

    yr = np.array([int(d[:4]) for d in dt])
    tr, te = yr < 2012, yr >= 2012
    sc = StandardScaler().fit(X[tr])
    Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
    ytr, yte, kte = y[tr], y[te], k[te]
    honest = yte == 0

    # PriceLoss weights: redistribute positive-class mass toward cheap actions.
    w_base = np.ones(tr.sum())
    w_price = np.ones(tr.sum())
    pos = ytr == 1
    inv = 1.0 / price[tr][pos]
    w_price[pos] = inv * (pos.sum() / inv.sum())   # preserve total positive mass

    print("RQ3b -- PriceLoss transplant on raw YelpNYC")
    print(f"  train={tr.sum():,}  test={te.sum():,}  spam(train)={pos.sum():,}")
    print("\n  positive-class weight redistribution (total mass preserved):")
    for i, (nm, pr_) in enumerate(PRICE_LADDER):
        sel = pos & (k[tr][pos.nonzero()[0] * 0 + np.arange(len(pos))[pos]] == i) \
            if False else (ytr == 1) & (k[tr] == i)
        if sel.sum():
            print(f"    {nm:<14} ${pr_:>6.2f}  {sel.sum():>6,} spam  "
                  f"baseline w=1.000  ->  PriceLoss w={w_price[sel].mean():.3f}")

    models = [
        ("LogisticRegression", lambda: LogisticRegression(max_iter=2000)),
        ("DecisionTree(d=6)", lambda: DecisionTreeClassifier(max_depth=6, random_state=0)),
        ("RandomForest", lambda: RandomForestClassifier(
            n_estimators=200, min_samples_leaf=20, random_state=0, n_jobs=-1)),
        ("GradientBoosting", lambda: GradientBoostingClassifier(random_state=0)),
    ]

    results = []
    for name, ctor in models:
        out = {}
        for tag, w in (("base", w_base), ("price", w_price)):
            m = ctor()
            m.fit(Xtr, ytr, sample_weight=w)
            s = m.predict_proba(Xte)[:, 1]
            out[tag] = {"auc": roc_auc_score(yte, s), "score": s}
        results.append((name, out))

    print("\n" + "=" * 78)
    print("  PRICE MULTIPLIER AT MATCHED ACHIEVED ALPHA")
    print("=" * 78)
    hdr = "  {:<22} {:>6} ".format("detector", "AUC") + " ".join(
        f"{'a=' + str(a):>16}" for a in ALPHAS)
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))

    gains = {a: [] for a in ALPHAS}
    for name, out in results:
        for tag, lbl in (("base", "baseline"), ("price", "PriceLoss")):
            cells = []
            for a in ALPHAS:
                e = evaluate(out[tag]["score"], yte, kte, honest, a)
                out.setdefault("ev_" + tag, {})[a] = e
                cells.append(f"{e['mult']:>7.3f}x@{e['alpha']:.3f}")
            print(f"  {name if tag=='base' else '':<22} {out[tag]['auc']:>6.4f} "
                  + " ".join(f"{c:>16}" for c in cells) + f"   [{lbl}]")
        for a in ALPHAS:
            b = out["ev_base"][a]["mult"]
            q = out["ev_price"][a]["mult"]
            gains[a].append((q - 1.0) / max(b - 1.0, 1e-9))
        print()

    print("=" * 78)
    print("  DID PRICELOSS BUY ANYTHING?")
    print("=" * 78)
    print("  Reported as the ABSOLUTE change in the multiplier.  A ratio of")
    print("  gains-above-1.0 is degenerate here: baseline multipliers sit at")
    print("  1.000-1.06x, so dividing by (b - 1) explodes without meaning.\n")
    for a in ALPHAS:
        deltas = []
        for _, out in results:
            deltas.append(out["ev_price"][a]["mult"] - out["ev_base"][a]["mult"])
        d = np.array(deltas)
        print(f"    alpha={a:<6}  median delta {d.mean():+.4f}x   "
              f"range [{d.min():+.4f}, {d.max():+.4f}]")

    print("\n  AUC cost of the transplant:")
    for name, out in results:
        d = out["price"]["auc"] - out["base"]["auc"]
        print(f"    {name:<22} {out['base']['auc']:.4f} -> {out['price']['auc']:.4f} "
              f"({d:+.4f})")

    print("\n  per-class survival at alpha=0.01 (fraction of class-k spam surviving):")
    print(f"    {'detector':<22} {'variant':<10} "
          + " ".join(f"{nm:>12}" for nm, _ in PRICE_LADDER))
    for name, out in results:
        for tag, lbl in (("base", "baseline"), ("price", "PriceLoss")):
            s = out["ev_" + tag][0.01]["surv"]
            print(f"    {name:<22} {lbl:<10} " + " ".join(f"{v:>12.3f}" for v in s))

    print("\n  CEP at alpha=0.01:")
    for name, out in results:
        b, q = out["ev_base"][0.01]["cep"], out["ev_price"][0.01]["cep"]
        print(f"    {name:<22} ${b:>7.4f} -> ${q:>7.4f}  ({q/max(b,1e-9):.2f}x)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
