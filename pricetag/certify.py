"""PriceCert: computing the Certified Manipulation Price.

Two independent routes to the same number, so that each checks the other:

  * closed forms, derived analytically for the aggregates the web actually uses;
  * `cmp_search`, an exact best-first (Dijkstra-style) search over how many
    actions to buy from each class, which makes no analytic assumption at all.

A closed form that disagrees with the search is a wrong theorem, and the
verification script treats it as a test failure.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np


# --------------------------------------------------------------------------
# Closed forms
# --------------------------------------------------------------------------


def cmp_mean(n: int, mu: float, delta: float, c_min: float, r_max: float = 5.0) -> float:
    """Proposition 2: price of shifting an arithmetic mean upward by delta.

    m = n*delta / (r_max - mu - delta) injected maximal ratings are required,
    each bought at the cheapest admissible price.  Returns math.inf when the
    target lies outside the rating scale.
    """
    denom = r_max - mu - delta
    if denom <= 1e-12:
        return math.inf
    # Tolerant ceiling: r_max - mu - delta is a difference of floats, so an
    # exactly-integral m can land at 12.000000000000004 and round up to 13.
    m = math.ceil(n * delta / denom - 1e-9)
    return c_min * max(m, 0)


def cmp_recency_weighted(
    n_eff: float, mu: float, delta: float, c_min: float, r_max: float = 5.0
) -> float:
    """Same shape as the mean, with n replaced by the effective sample size.

    The recency discount is exactly n / n_eff.
    """
    return cmp_mean(int(math.ceil(n_eff)), mu, delta, c_min, r_max)


def cmp_rag(k: int, c_doc: float) -> float:
    """Price of controlling a top-k retrieved context.

    Control of a majority of the retrieved context suffices; the price does not
    scale with corpus size, only with k.
    """
    return c_doc * (k // 2 + 1)


def cmp_with_detector(
    cmp_undefended: float,
    alpha: float,
    cep: float,
    c_min: float,
) -> float:
    """Pipeline price once a detector is placed in front.

    CMP(g o f) = CMP(f) * (1 - alpha) * CEP(g) / c_min.

    alpha is the detector's false-positive rate on HONEST evidence; CEP is the
    price of the cheapest action that survives the detector.  Deploying the
    detector helps iff CEP / c_min > 1 / (1 - alpha).
    """
    return cmp_undefended * (1.0 - alpha) * (cep / c_min)


def cheapest_evasion_price(
    class_prices: Sequence[float], survival_rates: Sequence[float]
) -> float:
    """CEP = min_k c_k / s_k, the price of a fake that actually survives.

    s_k is the probability that an action of class k is accepted by the
    detector (its per-class false-negative rate).  A class the detector never
    catches has s_k = 1 and contributes its raw price.
    """
    best = math.inf
    for c, s in zip(class_prices, survival_rates):
        if s <= 0.0:
            continue  # always caught: unusable, price is effectively infinite
        best = min(best, c / s)
    return best


def detection_is_worth_it(alpha: float, cep: float, c_min: float) -> bool:
    """The detector worth-condition."""
    if alpha >= 1.0:
        return False
    return (cep / c_min) > (1.0 / (1.0 - alpha))


# --------------------------------------------------------------------------
# Exact search (assumption-free ground truth)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class AttackClass:
    """A class of injectable action: a price and the payload it can carry."""

    name: str
    price: float
    payload: float          # the rating/value an injected action asserts


def cmp_search(
    values: np.ndarray,
    prices: np.ndarray,
    aggregator: Callable[[np.ndarray, np.ndarray], float],
    classes: Sequence[AttackClass],
    target: float,
    max_actions: int = 4000,
) -> tuple[float, dict[str, int]]:
    """Exact minimum-cost attack by best-first search over purchase vectors.

    Explores count vectors in increasing order of total cost, so the first
    vector that reaches the target is optimal.  Returns (cost, counts); cost is
    inf if the target is unreachable within `max_actions` purchases.

    This makes no assumption about the aggregator: it works for the clipped,
    non-linear price-scaled Huber estimator exactly as it does for the mean.
    """
    values = np.asarray(values, dtype=float)
    prices = np.asarray(prices, dtype=float)
    k = len(classes)

    start = (0.0, (0,) * k)
    heap = [start]
    seen: set[tuple[int, ...]] = {start[1]}

    while heap:
        cost, counts = heapq.heappop(heap)
        total = sum(counts)

        if total > 0:
            inj_v = np.concatenate(
                [np.full(c, cls.payload) for c, cls in zip(counts, classes) if c > 0]
            )
            inj_p = np.concatenate(
                [np.full(c, cls.price) for c, cls in zip(counts, classes) if c > 0]
            )
            out = aggregator(
                np.concatenate([values, inj_v]), np.concatenate([prices, inj_p])
            )
            if out >= target:
                return cost, {cls.name: c for cls, c in zip(classes, counts)}

        if total >= max_actions:
            continue

        for i, cls in enumerate(classes):
            nxt = list(counts)
            nxt[i] += 1
            nxt_t = tuple(nxt)
            if nxt_t in seen:
                continue
            seen.add(nxt_t)
            heapq.heappush(heap, (cost + cls.price, nxt_t))

    return math.inf, {}


def cmp_search_greedy(
    values: np.ndarray,
    prices: np.ndarray,
    aggregator: Callable[[np.ndarray, np.ndarray], float],
    classes: Sequence[AttackClass],
    target: float,
    max_actions: int = 200_000,
) -> tuple[float, dict[str, int]]:
    """Greedy upper bound: repeatedly buy the class with the best gain per dollar.

    Used for instances too large for the exact search.  Being an explicit
    attack, it is always a valid UPPER bound on the manipulation price; the
    gap against a lower bound is reported rather than hidden.
    """
    values = np.asarray(values, dtype=float)
    prices = np.asarray(prices, dtype=float)
    counts = {cls.name: 0 for cls in classes}
    cur_v, cur_p = values.copy(), prices.copy()
    cost = 0.0
    base = aggregator(cur_v, cur_p)

    for _ in range(max_actions):
        if base >= target:
            return cost, counts
        best_ratio, best_i, best_state = -math.inf, None, None
        for i, cls in enumerate(classes):
            nv = np.append(cur_v, cls.payload)
            np_ = np.append(cur_p, cls.price)
            gain = aggregator(nv, np_) - base
            ratio = gain / cls.price
            if ratio > best_ratio:
                best_ratio, best_i, best_state = ratio, i, (nv, np_)
        if best_ratio <= 0:
            return math.inf, counts
        cur_v, cur_p = best_state
        cost += classes[best_i].price
        counts[classes[best_i].name] += 1
        base = aggregator(cur_v, cur_p)

    return (cost, counts) if base >= target else (math.inf, counts)


def cmp_single_class_bisect(
    values: np.ndarray,
    prices: np.ndarray,
    aggregator: Callable[[np.ndarray, np.ndarray], float],
    classes: Sequence[AttackClass],
    target: float,
    max_m: int = 200_000,
) -> tuple[float, str]:
    """Cheapest single-class attack, by bisection on the purchase count.

    For each class independently, binary-search the smallest m with
    f(D + m copies) >= target, then take the cheapest class.  Requires only
    that the output be monotone in m within a class, which holds for every
    aggregator here when the injected payload is the maximum rating.

    Exact for single-supplier attacks -- the realistic procurement model -- and
    a valid UPPER bound on the unrestricted price.  O(K log max_m) aggregator
    evaluations instead of O(K * max_m), which is what makes it usable when the
    aggregator is an IRLS fit.
    """
    values = np.asarray(values, dtype=float)
    prices = np.asarray(prices, dtype=float)
    best, best_name = math.inf, ""
    for cls in classes:
        def reach(m: int) -> bool:
            if m <= 0:
                return aggregator(values, prices) >= target
            v = np.concatenate([values, np.full(m, cls.payload)])
            p = np.concatenate([prices, np.full(m, cls.price)])
            return aggregator(v, p) >= target
        if not reach(max_m):
            continue
        lo, hi = 0, max_m
        while lo < hi:
            mid = (lo + hi) // 2
            if reach(mid):
                hi = mid
            else:
                lo = mid + 1
        cost = lo * cls.price
        if cost < best:
            best, best_name = cost, cls.name
    return best, best_name
