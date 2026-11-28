"""Numerical checks of the statements added or corrected in the revision.

  T1  misspecification bound for class-weighted means (Theorem 1)
  T2  price-proportional weights maximise the guaranteed cost of a
      normalised displacement among class-weighted means (Theorem 2)
  P5  corrected retrieved-context condition, plus the reviewers'
      counterexample to the original statement (Proposition 5)
  P4  single-class solver within one action's price of the integer optimum

Each check compares the closed form against brute-force enumeration over
integer purchase vectors on random small instances.  Pure simulation, no data.

Usage:  python verify_revision.py
"""
from __future__ import annotations

import itertools
import math

import numpy as np

RNG = np.random.default_rng(20261125)
R_MAX = 5.0
results = []


def record(name, ok, detail=""):
    results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}  {detail}")


def wmean(v, w):
    return float(np.dot(v, w) / np.sum(w))


def brute_min_cost(vals, w, wk, pk, target, budget_evals=400_000):
    """Exact cheapest integer purchase vector (payload r_max) reaching f >= target.

    The shift depends on a purchase only through the injected weight A, and the
    target needs A >= A* = W (target - mu) / (r_max - target).  An optimal
    covering never buys more than ceil(A*/w_k) actions of class k (drop one and
    it still covers), so enumerating those ranges is exhaustive.  Returns None
    when the enumeration would be too large; the caller skips the instance.
    """
    W, mu = float(np.sum(w)), wmean(vals, w)
    if target >= R_MAX:
        return math.inf
    A_star = W * (target - mu) / (R_MAX - target)
    if A_star <= 0:
        return 0.0
    ranges = [range(math.ceil(A_star / x - 1e-12) + 1) for x in wk]
    if math.prod(len(r_) for r_ in ranges) > budget_evals:
        return None
    best = math.inf
    for m in itertools.product(*ranges):
        if float(np.dot(m, wk)) >= A_star - 1e-9:
            best = min(best, float(np.dot(m, pk)))
    return best


print("T1  misspecification bound")
ok_all, checked = True, 0
for trial in range(300):
    K = 3
    n = int(RNG.integers(5, 25))
    cls = RNG.integers(0, K, n)
    vals = RNG.choice([1, 2, 3, 4, 5], n, p=[.05, .05, .15, .35, .40]).astype(float)
    wk = np.sort(RNG.uniform(0.05, 5.0, K))
    pk = wk * RNG.uniform(0.2, 3.0, K)            # true prices, misspecified
    w = wk[cls]
    mu, W = wmean(vals, w), float(np.sum(w))
    delta = float(RNG.uniform(0.05, 0.5))
    if R_MAX - mu - delta <= 0.05:
        continue
    gam = float(np.max(wk / pk))
    bound = W * delta / (gam * (R_MAX - mu - delta))
    exact = brute_min_cost(vals, w, wk, pk, mu + delta)
    if exact is None or not math.isfinite(exact):
        continue
    checked += 1
    ok = exact >= bound - 1e-9 and exact < bound + float(np.max(pk)) + 1e-9
    ok_all &= ok
record("brute-force minimum >= bound, and within one action's price of it", ok_all and checked > 50, f"({checked} instances)")

print("\nT2  optimality of price-proportional weights")
ok_all = True
for trial in range(2000):
    K = 4
    nk = RNG.integers(1, 40, K).astype(float)
    pk = np.sort(RNG.uniform(0.02, 20.0, K))
    wk = RNG.uniform(0.01, 30.0, K)                # arbitrary positive weights
    delta = float(RNG.uniform(0.05, 0.9))
    gam = float(np.max(wk / pk))
    L = (np.dot(nk, wk) / gam) * delta / (1 - delta)
    cap = delta / (1 - delta) * float(np.dot(nk, pk))
    ok_all &= L <= cap * (1 + 1e-12)
lam = 3.7
L_pp = (np.dot(nk, lam * pk) / lam) * delta / (1 - delta)
record("no weight vector beats delta/(1-delta) * sum_k n_k p_k", ok_all)
record("price-proportional weights attain it", math.isclose(L_pp, cap, rel_tol=1e-12),
       f"({L_pp:.4f} vs {cap:.4f})")
# equality needs every PRESENT class to attain Gamma: a purchasable class absent
# from D with a higher weight per dollar breaks it (reviewer's counterexample)
nk2, pk2, wk2 = np.array([10.0, 0.0]), np.array([1.0, 1.0]), np.array([1.0, 2.0])
g2 = float(np.max(wk2 / pk2))
lhs = float(np.dot(nk2, wk2)) / g2
record("absent class with higher w/p makes the bound strict", lhs < float(np.dot(nk2, pk2)),
       f"(W/Gamma = {lhs:.1f} < sum n_k p_k = {float(np.dot(nk2, pk2)):.1f})")

print("\nP5  retrieved context")
genuine = np.array([100, 90, 80, 70, 60], float)
k = 5
m = math.ceil((k + 1) / 2)
adv_old = np.full(m, 65.0)                      # beats only the k-th genuine score
top = np.sort(np.concatenate([genuine, adv_old]))[::-1][:k]
n_adv_old = int(np.sum(np.isin(top, adv_old)))
record("original statement fails on the reviewers' counterexample",
       n_adv_old < m, f"(only {n_adv_old} of {m} injected documents enter the top {k})")
ok_all = True
for trial in range(5000):
    k = int(RNG.integers(1, 12))
    m = math.ceil((k + 1) / 2)
    g = np.sort(RNG.uniform(0, 100, int(RNG.integers(k, 60))))[::-1]
    tau = g[k - m]                               # (k-m+1)-th highest genuine score
    s = tau + float(RNG.uniform(1e-6, 5.0))
    pool = [(x, 0) for x in g] + [(s, 1)] * m
    pool.sort(key=lambda t: (-t[0], t[1]))       # ties against the adversary
    ok_all &= sum(t[1] for t in pool[:k]) >= m
record("m copies scoring above tau_{k-m+1} always hold a majority", ok_all)

print("\nP4  single-class solver vs integer optimum")
ok_all, ok_div = True, True
for trial in range(300):
    pk = np.array(sorted(RNG.choice([2, 3, 5, 7, 11], 2, replace=False)), float)
    vals = RNG.choice([3, 4, 5], 12).astype(float)
    w = np.full(12, 4.0)
    mu = wmean(vals, w)
    target = mu + float(RNG.uniform(0.05, 0.6))
    if target >= R_MAX:
        continue
    exact = brute_min_cost(vals, w, pk, pk, target)
    if exact is None:
        continue
    A_need = np.sum(w) * (target - mu) / (R_MAX - target)
    single = min(c * math.ceil(A_need / c - 1e-12) for c in pk)
    ok_all &= exact <= single + 1e-9 and single - exact < pk.min() + 1e-9
    q = np.array([1.0, 3.0])                      # integer multiples of c_min
    ex2 = brute_min_cost(vals, w, q, q, target)
    if ex2 is None:
        continue
    s2 = min(c * math.ceil(A_need / c - 1e-12) for c in q)
    ok_div &= math.isclose(ex2, s2, rel_tol=1e-9)
record("single-class price exceeds the integer optimum by < c_min", ok_all)
record("equal when every price is an integer multiple of c_min", ok_div)

print(f"\n  {sum(results)} / {len(results)} checks passed")
raise SystemExit(0 if all(results) else 1)
