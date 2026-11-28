"""Aggregators, from the arithmetic mean to the price-scaled Huber estimator.

Every aggregator has the same signature: it maps (values, prices) to a scalar
output.  `prices` is the acquisition price of each piece of evidence; honest
aggregators ignore it, PRICETAG's does not.

The design rule the price-scaled estimator implements is a no-arbitrage
condition.  Under uniform weights, injecting one action of price c into a
corpus of total weight W moves the mean by a fixed amount regardless of c, so
influence per dollar is proportional to 1/c: the cheapest class is better by a
factor c_max/c_min, which on real price sheets is four orders of magnitude.
Setting w = c makes influence per dollar equal to 1/(W + c) for every class,
collapsing that ratio to 1 + (c_max - c_min)/(W + c_min) -- a residual that is
second-order in c/W and vanishes as honest evidence accumulates.

Price weighting therefore removes the arbitrage but not the last O(c/W) of it;
that residual is what the clipping term in `price_huber` bounds.  The two
components are not redundant.
"""

from __future__ import annotations

import numpy as np


def mean(values: np.ndarray, prices: np.ndarray | None = None) -> float:
    return float(np.mean(values))


def bayesian_mean(
    values: np.ndarray,
    prices: np.ndarray | None = None,
    prior_mean: float = 3.0,
    prior_count: float = 10.0,
) -> float:
    """Wilson/Trustpilot-style shrinkage toward a prior."""
    n = len(values)
    return float((np.sum(values) + prior_mean * prior_count) / (n + prior_count))


def trimmed_mean(values: np.ndarray, prices: np.ndarray | None = None, trim: float = 0.2) -> float:
    v = np.sort(values)
    k = int(np.floor(trim * len(v)))
    if len(v) - 2 * k <= 0:
        return float(np.median(v))
    return float(np.mean(v[k : len(v) - k]))


def median(values: np.ndarray, prices: np.ndarray | None = None) -> float:
    return float(np.median(values))


def recency_weighted_mean(
    values: np.ndarray,
    prices: np.ndarray | None = None,
    ages: np.ndarray | None = None,
    half_life: float = 90.0,
) -> float:
    """Exponentially decayed mean.  `ages` in days."""
    if ages is None:
        ages = np.zeros(len(values))
    w = np.power(0.5, ages / half_life)
    return float(np.sum(w * values) / np.sum(w))


def effective_sample_size(ages: np.ndarray, half_life: float = 90.0) -> float:
    """n_eff = sum of recency weights.  The recency discount is n / n_eff."""
    w = np.power(0.5, ages / half_life)
    return float(np.sum(w))


def price_weighted_mean(values: np.ndarray, prices: np.ndarray) -> float:
    w = np.asarray(prices, dtype=float)
    return float(np.sum(w * values) / np.sum(w))


def _mestimate(values: np.ndarray, weights: np.ndarray, clips: np.ndarray,
               iters: int = 60, tol: float = 1e-10) -> float:
    """Solve sum_i w_i * clip(v_i - theta, ±k_i) = 0 by IRLS."""
    v = np.asarray(values, dtype=float)
    w0 = np.asarray(weights, dtype=float)
    k = np.asarray(clips, dtype=float)
    theta = float(np.median(v))
    for _ in range(iters):
        r = v - theta
        a = np.abs(r)
        with np.errstate(divide="ignore", invalid="ignore"):
            shrink = np.where(a <= k, 1.0, k / np.maximum(a, 1e-300))
        w = w0 * shrink
        s = np.sum(w)
        if s <= 0:
            break
        new = float(np.sum(w * v) / s)
        if abs(new - theta) < tol:
            theta = new
            break
        theta = new
    return theta


def price_huber_mallows(values, prices, b: float = 0.5) -> float:
    """MALLOWS form: psi_a(r) = c(a) * clip(r, ±b).  Price as a WEIGHT.

    Satisfies the price-scaled influence bound, but is not the variance-optimal
    solution of the constrained program -- see `price_huber`.
    """
    c = np.asarray(prices, dtype=float)
    return _mestimate(values, c, np.full(len(c), b))


def price_huber(values, prices, b: float = 0.5) -> float:
    """SCHWEPPE form: psi_a(r) = clip(r, ±b*c(a)).  Price as a CLIP THRESHOLD.

    This is the variance-minimising solution of

        min V(psi)  s.t.  sup_{a,r} |psi_a(r)| / (c(a) * E[psi']) <= b,

    i.e. Hampel's program with a *record-specific* influence bound.  Under a
    per-record bound the optimum is the Schweppe / Krasker-Welsch form -- the
    unconstrained optimal score clipped at a record-specific threshold -- not
    the Mallows form that multiplies a common clip by the weight.  An earlier
    draft of this work stated the Mallows form; that was an error.

    Both forms bound influence-per-dollar by b (Mallows: |c*clip(r,b)|/c = b;
    Schweppe: |clip(r, b*c)|/c <= b), which is why the error was easy to miss.
    Only one of them is optimal.

    b -> infinity recovers the arithmetic mean; b -> 0 recovers a price-weighted
    median.  b is the single knob selecting a point on the price-fidelity
    frontier.
    """
    c = np.asarray(prices, dtype=float)
    return _mestimate(values, np.ones(len(c)), b * c)


AGGREGATORS = {
    "mean": mean,
    "bayesian_mean": bayesian_mean,
    "trimmed_mean": trimmed_mean,
    "median": median,
    "price_weighted_mean": price_weighted_mean,
    "price_huber_mallows": price_huber_mallows,
    "price_huber": price_huber,
}
