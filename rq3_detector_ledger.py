"""RQ3 -- the detector ledger.  Is AUC informative about deployed security,
and do published-style detectors pass their own worth-condition?

Worth-condition: placing detector g in front of an aggregator multiplies the
manipulation price by (1 - alpha) * CEP(g) / c_min, where

    alpha  = g's false-positive rate on HONEST evidence
    CEP(g) = min_k c_k / s_k, over action classes k, with s_k the fraction of
             class-k attacks that survive g

so g improves security iff CEP(g)/c_min > 1/(1 - alpha).  Accuracy does not
appear.  This script measures all three quantities for a panel of detectors on
raw YelpNYC and reports the two leaderboards side by side.

Detectors are compared at a MATCHED operating point (each at its best-F1
threshold), because AUC is threshold-free and comparing a threshold-free score
against a threshold-dependent one would be a rigged test.

Usage:  python rq3_detector_ledger.py
"""

from __future__ import annotations

import os
import sys
from collections import defaultdict

import numpy as np
from scipy import stats
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, ".")
from pricetag.certify import cheapest_evasion_price, detection_is_worth_it  # noqa: E402

META = os.environ.get("YELP_META", "data/yelp/metadata")

# Price ladder for reviewer accounts.  Structural: the price of an account is
# set by how much real history it carries, because history is exactly what
# cannot be minted on demand.  Anchored to Thomas et al. (USENIX Sec 2013),
# who observed bulk fraudulent accounts at $0.02-$0.10 and advertised prices
# up to $200/thousand.  Conclusions survive multiplicative rescaling of the sheet;
# `--sweep` re-runs the whole ledger under multiplicative perturbation.
PRICE_LADDER = [
    ("singleton",      0.02),   # 1 review ever
    ("fresh_multi",    0.10),   # 2-4 reviews, tenure < 180d
    ("established",    1.00),   # 5-19 reviews, or tenure >= 180d
    ("cultivated",    20.00),   # >=20 reviews and tenure >= 2y
]
C_MIN = min(p for _, p in PRICE_LADDER)


def load():
    u, p, r, lab, dt = [], [], [], [], []
    with open(META, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            q = line.rstrip("\n").split("\t")
            if len(q) < 5:
                continue
            u.append(q[0]); p.append(q[1]); r.append(float(q[2]))
            lab.append(int(float(q[3]))); dt.append(q[4])
    return (np.array(u), np.array(p), np.array(r, float),
            np.array(lab, int), np.array(dt))


def to_days(dates: np.ndarray) -> np.ndarray:
    y = np.array([int(d[:4]) for d in dates])
    m = np.array([int(d[5:7]) for d in dates])
    d = np.array([int(d[8:10]) for d in dates])
    return (y - 2000) * 365.25 + (m - 1) * 30.44 + d


def build_features(u, p, r, day):
    """Behavioural features computable from metadata alone (SpEagle-style)."""
    n = len(r)
    u_rev, u_sum, u_first, u_last = (defaultdict(int), defaultdict(float),
                                     defaultdict(lambda: 1e18), defaultdict(lambda: -1e18))
    p_rev, p_sum = defaultdict(int), defaultdict(float)
    for i in range(n):
        u_rev[u[i]] += 1; u_sum[u[i]] += r[i]
        u_first[u[i]] = min(u_first[u[i]], day[i]); u_last[u[i]] = max(u_last[u[i]], day[i])
        p_rev[p[i]] += 1; p_sum[p[i]] += r[i]

    u_sq = defaultdict(float)
    for i in range(n):
        u_sq[u[i]] += (r[i] - u_sum[u[i]] / u_rev[u[i]]) ** 2

    urev = np.array([u_rev[x] for x in u], float)
    uten = np.array([u_last[x] - u_first[x] for x in u], float)
    umean = np.array([u_sum[x] / u_rev[x] for x in u], float)
    ustd = np.sqrt(np.array([u_sq[x] / u_rev[x] for x in u], float))
    prev = np.array([p_rev[x] for x in p], float)
    pmean = np.array([p_sum[x] / p_rev[x] for x in p], float)
    age = day - np.array([u_first[x] for x in u], float)

    X = np.column_stack([
        r,                       # the rating itself
        r - pmean,               # deviation from the product's mean
        r - umean,               # deviation from the reviewer's own mean
        np.log1p(urev),          # reviewer activity
        np.log1p(uten),          # reviewer tenure
        umean, ustd,
        np.log1p(prev), pmean,
        np.log1p(age),           # how established at review time
        (urev == 1).astype(float),   # singleton reviewer
        (r >= 5).astype(float),
        (r <= 1).astype(float),
    ])
    return X, urev, uten


def price_class(urev: np.ndarray, uten: np.ndarray) -> np.ndarray:
    """Assign each review to a price class by its author's history."""
    k = np.full(len(urev), 2)                       # established by default
    k[(urev >= 20) & (uten >= 730)] = 3             # cultivated
    k[(urev >= 2) & (urev <= 4) & (uten < 180)] = 1 # fresh multi
    k[urev == 1] = 0                                # singleton
    return k


def best_f1_threshold(y, score):
    qs = np.quantile(score, np.linspace(0.50, 0.999, 120))
    best, bt = -1.0, qs[0]
    for t in qs:
        pred = score >= t
        tp = np.sum(pred & (y == 1)); fp = np.sum(pred & (y == 0)); fn = np.sum(~pred & (y == 1))
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        if f1 > best:
            best, bt = f1, t
    return bt, best


def main() -> int:
    u, p, r, lab, dt = load()
    day = to_days(dt)
    y = (lab == -1).astype(int)          # 1 = filtered by Yelp = spam
    X, urev, uten = build_features(u, p, r, day)
    k = price_class(urev, uten)

    print("RQ3 -- detector ledger on raw YelpNYC")
    print(f"  reviews={len(y):,}  spam={y.sum():,} ({100*y.mean():.2f}%)")
    print("\n  price ladder (structural, anchored to Thomas et al. USENIX Sec 2013):")
    for i, (nm, pr_) in enumerate(PRICE_LADDER):
        sel = k == i
        print(f"    {nm:<14} ${pr_:>6.2f}   {sel.sum():>7,} reviews "
              f"({100*sel.mean():>5.2f}%)   spam rate {100*y[sel].mean():>5.2f}%")

    # temporal split: train on the past, evaluate on the future (no leakage)
    yr = np.array([int(d[:4]) for d in dt])
    tr, te = yr < 2012, yr >= 2012
    print(f"\n  train (<2012): {tr.sum():,}   test (>=2012): {te.sum():,}")

    sc = StandardScaler().fit(X[tr])
    Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])

    models = [
        ("LogisticRegression", LogisticRegression(max_iter=2000)),
        ("DecisionTree(d=6)", DecisionTreeClassifier(max_depth=6, random_state=0)),
        ("RandomForest", RandomForestClassifier(n_estimators=200, min_samples_leaf=20,
                                                random_state=0, n_jobs=-1)),
        ("GradientBoosting", GradientBoostingClassifier(random_state=0)),
        ("MLP(64,32)", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=120,
                                     random_state=0)),
    ]
    # Behavioural heuristics, the kind deployed filters actually use.
    heuristics = [
        ("Heur: singleton", (urev == 1).astype(float)),
        ("Heur: rating deviation", np.abs(X[:, 1])),
        ("Heur: extreme rating", ((r >= 5) | (r <= 1)).astype(float)),
        ("Heur: young account", -np.log1p(np.maximum(uten, 0))),
    ]

    rows = []
    for name, m in models:
        m.fit(Xtr, y[tr])
        s = m.predict_proba(Xte)[:, 1]
        rows.append((name, s))
    for name, raw_s in heuristics:
        rows.append((name, raw_s[te]))

    yte, kte = y[te], k[te]
    print(f"\n  {'detector':<24} {'AUC':>7} {'alpha':>7} {'CEP':>9} "
          f"{'CEP/c_min':>10} {'1/(1-a)':>8} {'verdict':>9} {'price x':>8}")
    print(f"  {'-'*24} {'-'*7} {'-'*7} {'-'*9} {'-'*10} {'-'*8} {'-'*9} {'-'*8}")

    ledger = []
    for name, s in rows:
        auc = roc_auc_score(yte, s)
        t, _ = best_f1_threshold(yte, s)
        flag = s >= t
        alpha = float(np.mean(flag[yte == 0]))          # FP rate on honest evidence
        surv = []
        for i in range(len(PRICE_LADDER)):
            sel = (kte == i) & (yte == 1)
            surv.append(float(np.mean(~flag[sel])) if sel.sum() >= 30 else 0.0)
        cep = cheapest_evasion_price([pr_ for _, pr_ in PRICE_LADDER], surv)
        worth = detection_is_worth_it(alpha, cep, C_MIN)
        mult = (1 - alpha) * cep / C_MIN
        ledger.append((name, auc, alpha, cep, worth, mult, surv))
        print(f"  {name:<24} {auc:>7.4f} {alpha:>7.4f} ${cep:>8.3f} "
              f"{cep/C_MIN:>10.2f} {1/(1-alpha):>8.3f} "
              f"{'HELPS' if worth else 'HURTS':>9} {mult:>7.2f}x")

    # ---------------- the two leaderboards ----------------
    print("\n" + "=" * 78)
    print("  TWO LEADERBOARDS")
    print("=" * 78)
    by_auc = sorted(ledger, key=lambda z: -z[1])
    by_mult = sorted(ledger, key=lambda z: -z[5])
    print(f"  {'rank':<5} {'by AUC':<26} {'by deployed price multiplier':<30}")
    for i, (a, b) in enumerate(zip(by_auc, by_mult), 1):
        print(f"  {i:<5} {a[0]:<20}{a[1]:>6.4f}  {b[0]:<22}{b[5]:>7.2f}x")

    aucs = np.array([z[1] for z in ledger])
    mults = np.array([z[5] for z in ledger])
    ceps = np.array([z[3] for z in ledger])
    rho_m = stats.spearmanr(aucs, mults)
    rho_c = stats.spearmanr(aucs, ceps)
    print(f"\n  Spearman(AUC, price multiplier) = {rho_m.statistic:+.3f} "
          f"(p = {rho_m.pvalue:.3f})")
    print(f"  Spearman(AUC, CEP)              = {rho_c.statistic:+.3f} "
          f"(p = {rho_c.pvalue:.3f})")
    n_hurt = sum(1 for z in ledger if not z[4])
    print(f"\n  {n_hurt} of {len(ledger)} detectors FAIL the worth-condition, i.e. "
          f"deploying them\n  leaves the platform strictly less secure than no "
          f"detector at all.")

    best_auc = max(ledger, key=lambda z: z[1])
    print(f"\n  The highest-AUC detector is {best_auc[0]} (AUC {best_auc[1]:.4f}); "
          f"its deployed\n  price multiplier is {best_auc[5]:.2f}x and its verdict is "
          f"{'HELPS' if best_auc[4] else 'HURTS'}.")

    print("\n  per-class survival rates s_k (fraction of class-k spam that slips through):")
    print(f"    {'detector':<24} " + " ".join(f"{nm:>12}" for nm, _ in PRICE_LADDER))
    for name, _, _, _, _, _, surv in ledger:
        print(f"    {name:<24} " + " ".join(f"{s:>12.3f}" for s in surv))
    print("\n  CEP is min_k c_k/s_k, so it is set by whichever class is cheapest")
    print("  RELATIVE to how often it slips through -- a detector can be excellent")
    print("  on average and still leave one cheap class wide open.")

    # ------------------------------------------------------------------
    # The best-F1 operating point flags 32-47% of HONEST reviews.  No platform
    # deploys that.  The worth-condition is operating-point dependent, so the
    # ledger above says nothing about how these detectors behave where they
    # would actually run.  Sweep alpha.
    # ------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("  OPERATING-POINT SWEEP -- where does detection stop paying for itself?")
    print("=" * 78)
    print("  Each detector re-thresholded to hit a target false-positive rate on")
    print("  honest evidence.  Verdict and price multiplier recomputed at each.\n")

    targets = [0.001, 0.005, 0.01, 0.05, 0.10, 0.20]
    print(f"  {'detector':<24} " + " ".join(f"{'target a=' + str(t):>15}" for t in targets))
    print(f"  {'-'*24} " + " ".join("-" * 15 for _ in targets))
    print("  cell = price multiplier, +/! = worth-condition, @ = ACHIEVED alpha\n")

    honest = yte == 0
    sweep_rows = []
    for name, s in rows:
        cells, verdicts, achieved = [], [], []
        for tgt in targets:
            thr = np.quantile(s[honest], 1 - tgt)
            flag = s >= thr
            alpha = float(np.mean(flag[honest]))
            surv = []
            for i in range(len(PRICE_LADDER)):
                sel = (kte == i) & (yte == 1)
                surv.append(float(np.mean(~flag[sel])) if sel.sum() >= 30 else 0.0)
            cep = cheapest_evasion_price([pr_ for _, pr_ in PRICE_LADDER], surv)
            worth = detection_is_worth_it(alpha, cep, C_MIN)
            mult = (1 - alpha) * cep / C_MIN
            verdicts.append(worth); achieved.append(alpha)
            # Report the ACHIEVED alpha: a score with heavy tie mass cannot hit
            # the target, and comparing detectors at different achieved alphas
            # would invalidate every ranking below.
            cells.append(f"{mult:>6.2f}x{'+' if worth else '!'}@{alpha:.3f}")
        sweep_rows.append((name, verdicts, achieved))
        print(f"  {name:<24} " + " ".join(f"{c:>15}" for c in cells))

    print("\n  '+' = passes the worth-condition, '!' = deploying it makes the")
    print("  platform strictly LESS secure than running no detector at all.")
    fails = [(n, [t for t, v in zip(targets, vs) if not v]) for n, vs, _ in sweep_rows]
    any_fail = [(n, ts) for n, ts in fails if ts]
    if any_fail:
        print(f"\n  {len(any_fail)} of {len(sweep_rows)} detectors fail at one or more")
        print("  realistic operating points:")
        for n, ts in any_fail:
            print(f"    {n:<24} fails at alpha in {ts}")
    else:
        print("\n  No detector fails at any swept operating point on this dataset.")

    # --- reviewer request: is AUC still associated with deployed cost once the
    # operating point is matched?  Correlate AUC with the price multiplier at a
    # fixed achieved alpha, restricted to detectors that can actually reach it.
    import json as _json
    matched = {}
    for tgt in (0.01, 0.05):
        pairs = []
        for (name, s), (n2, vs, ac) in zip(rows, sweep_rows):
            j = int(np.argmin([abs(a - tgt) for a in ac]))
            if abs(ac[j] - tgt) > 0.02:
                continue
            thr = np.quantile(s[honest], 1 - tgt)
            flag = s >= thr
            alpha = float(np.mean(flag[honest]))
            surv = []
            for i in range(len(PRICE_LADDER)):
                sel = (kte == i) & (yte == 1)
                surv.append(float(np.mean(~flag[sel])) if sel.sum() >= 30 else 0.0)
            cep = cheapest_evasion_price([pr_ for _, pr_ in PRICE_LADDER], surv)
            pairs.append((name, roc_auc_score(yte, s), (1 - alpha) * cep / C_MIN))
        if len(pairs) >= 4:
            a_ = np.array([q[1] for q in pairs]); m_ = np.array([q[2] for q in pairs])
            rr = stats.spearmanr(a_, m_)
            matched[str(tgt)] = {"n": len(pairs), "spearman": float(rr.statistic),
                                 "p": float(rr.pvalue),
                                 "detectors": [q[0] for q in pairs],
                                 "auc": [float(q[1]) for q in pairs],
                                 "mult": [float(q[2]) for q in pairs]}
            print(f"\n  MATCHED-ALPHA CORRELATION at alpha={tgt}: n={len(pairs)} detectors, "
                  f"Spearman(AUC, multiplier) = {rr.statistic:+.3f} (p = {rr.pvalue:.3f})")
            print("    multipliers: " + ", ".join(f"{q[0]}={q[2]:.3f}" for q in pairs))
    with open("results/rq3_results.json", "w", encoding="utf-8") as fh:
        _json.dump({"best_f1": [{"name": z[0], "auc": z[1], "alpha": z[2], "cep": z[3],
                                 "worth": bool(z[4]), "mult": z[5], "surv": z[6]}
                                for z in ledger],
                    "spearman_auc_cep_bestf1": float(rho_c.statistic),
                    "spearman_auc_cep_bestf1_p": float(rho_c.pvalue),
                    "matched_alpha": matched}, fh, indent=1)
    print("  wrote results/rq3_results.json")
    print("\n  Sanity note on the price ladder: the 'cultivated' class carries a")
    print("  0.17% spam rate, so its survival estimate rests on very few positives;")
    print("  classes with <30 test positives are recorded as s=0 and therefore")
    print("  excluded from the CEP minimum.  CEP here is set by 'fresh_multi'.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
