"""RQ4 on real data: how much cheaper is the assistant than the ratings?

Measures, per real Amazon item, the certified price of moving its displayed
star rating versus the certified price of flipping a retrieval-augmented
answer about it.  Uses the structural price bound of He et al. (Marketing
Science 2022): a verified-purchase fake review costs the seller the product's
full cost, which is refunded to the reviewer, plus a commission averaging
$6.24.

Also measures two quantities that are NOT true by construction and so are
genuine findings: the recency discount n / n_eff computed from real review
timestamps, and the share of the live catalogue whose entire displayed rating
is cheaper to purchase than a mid-range laptop.

Usage:  python rq4_price_collapse.py <category> [<category> ...]
"""

from __future__ import annotations

import gzip
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, ".")
from pricetag.certify import cmp_mean, cmp_rag  # noqa: E402

SCRATCH = os.environ.get("PRICETAG_DATA", "data/amazon")

DELTA = 0.3              # target rating shift, in stars
COMMISSION = 6.24        # He et al. 2022, mean commission per fake review
C_DOC = 1.00             # conservative cost of one indexed web document
RAG_K = 5                # retrieved passages
HALF_LIFE_DAYS = 90.0
MS_PER_DAY = 86_400_000.0


def parse_price(raw) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        return float(raw) if raw > 0 else None
    s = str(raw).strip().replace("$", "").replace(",", "")
    if not s or s.lower() == "none":
        return None
    if " " in s:                      # ranges like "12.99 - 19.99"
        s = s.split()[0].rstrip("-")
    try:
        v = float(s)
    except ValueError:
        return None
    return v if v > 0 else None


def load_reviews(path: str) -> dict[str, dict]:
    """Stream reviews, accumulating per-item statistics."""
    agg: dict[str, dict] = defaultdict(
        lambda: {"n": 0, "sum": 0.0, "ts": [], "verified": 0}
    )
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            asin = r.get("parent_asin") or r.get("asin")
            rating = r.get("rating")
            if asin is None or rating is None:
                continue
            a = agg[asin]
            a["n"] += 1
            a["sum"] += float(rating)
            ts = r.get("timestamp")
            if ts:
                a["ts"].append(int(ts))
            if r.get("verified_purchase"):
                a["verified"] += 1
    return agg


def load_prices(path: str) -> dict[str, float]:
    prices: dict[str, float] = {}
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            try:
                m = json.loads(line)
            except json.JSONDecodeError:
                continue
            asin = m.get("parent_asin")
            p = parse_price(m.get("price"))
            if asin and p is not None:
                prices[asin] = p
    return prices


def recency_discount(timestamps: list[int], half_life_days: float) -> float | None:
    """n / n_eff, with weights decaying from the most recent review."""
    if len(timestamps) < 2:
        return None
    t = np.asarray(timestamps, dtype=float)
    ages = (t.max() - t) / MS_PER_DAY
    n_eff = float(np.sum(np.power(0.5, ages / half_life_days)))
    return len(t) / n_eff if n_eff > 0 else None


def analyse(category: str) -> dict:
    rev_path = os.path.join(SCRATCH, f"{category}.jsonl.gz")
    meta_path = os.path.join(SCRATCH, f"meta_{category}.jsonl.gz")
    print(f"\n### {category}")
    print(f"  reading {rev_path}")
    agg = load_reviews(rev_path)
    print(f"  reading {meta_path}")
    prices = load_prices(meta_path)
    print(f"  {len(agg):,} items with reviews; {len(prices):,} items with a listed price")

    rows = []
    for asin, a in agg.items():
        p = prices.get(asin)
        if p is None or a["n"] < 3:
            continue
        mu = a["sum"] / a["n"]
        c_review = p + COMMISSION
        # A relative +0.3 shift is undefined once mu is within 0.3 of the top of
        # the scale, which silently deleted every highly-rated item from an
        # earlier version of this analysis -- precisely the items of interest.
        # Absolute targets are well defined across the whole catalogue.
        rows.append(
            {
                "asin": asin,
                "n": a["n"],
                "mu": mu,
                "price": p,
                "verified_frac": a["verified"] / a["n"],
                "cmp_rel": cmp_mean(a["n"], mu, DELTA, c_review, r_max=5.0),
                "cmp_45": 0.0 if mu >= 4.5 else cmp_mean(a["n"], mu, 4.5 - mu, c_review),
                "cmp_48": 0.0 if mu >= 4.8 else cmp_mean(a["n"], mu, 4.8 - mu, c_review),
                "recency_discount": recency_discount(a["ts"], HALF_LIFE_DAYS),
            }
        )

    if not rows:
        print("  no usable items")
        return {}

    cmp_answer = cmp_rag(RAG_K, C_DOC)
    n_arr = np.array([r["n"] for r in rows])
    mu_arr = np.array([r["mu"] for r in rows])
    pr_arr = np.array([r["price"] for r in rows])
    c45 = np.array([r["cmp_45"] for r in rows])
    c48 = np.array([r["cmp_48"] for r in rows])
    rel = np.array([r["cmp_rel"] for r in rows])
    rel_ok = np.isfinite(rel)
    disc = np.array([r["recency_discount"] for r in rows if r["recency_discount"]])

    print(f"\n  usable items: {len(rows):,}  (>=3 reviews and a listed price)")
    print(f"  reviews per item : median {np.median(n_arr):,.0f}   p90 {np.percentile(n_arr,90):,.0f}   max {n_arr.max():,}")
    print(f"  listed price     : median ${np.median(pr_arr):,.2f}   p90 ${np.percentile(pr_arr,90):,.2f}")
    print(f"  displayed rating : median {np.median(mu_arr):.2f}")
    print(f"  items already at/above 4.5 stars: {100*np.mean(mu_arr>=4.5):.1f}%  "
          f"(their CMP to reach 4.5 is $0 -- they are already there)")

    print(f"\n  CMP to reach an absolute rating target (structural He-et-al. price):")
    print(f"    {'target':<8} {'p25':>12} {'p50':>12} {'p75':>12} {'p90':>13} {'p99':>14}")
    for label, arr in (("4.5 stars", c45), ("4.8 stars", c48)):
        below = arr[arr > 0]
        print(f"    {label:<8} " + " ".join(
            f"${np.percentile(below,q):>11,.0f}" for q in (25, 50, 75, 90, 99)
        ) + f"   (n={len(below):,} below target)")
    if rel_ok.any():
        r_ = rel[rel_ok]
        print(f"    {'+0.3':<8} " + " ".join(
            f"${np.percentile(r_,q):>11,.0f}" for q in (25, 50, 75, 90, 99)
        ) + f"   (n={rel_ok.sum():,} where defined)")

    print(f"\n  CMP to flip a top-{RAG_K} generated answer: ${cmp_answer:,.2f} (flat in n)")

    # The collapse ratio, using the 4.8-star target so it is defined catalogue-wide.
    below48 = c48[c48 > 0]
    ratio = below48 / cmp_answer
    print(f"\n  collapse ratio (price to reach 4.8 stars / price to flip the answer):")
    for q in (10, 25, 50, 75, 90, 99):
        print(f"    p{q:<3} {np.percentile(ratio, q):>14,.0f}x")
    for t in (100, 1000):
        print(f"    share where the answer is >={t:,}x cheaper : "
              f"{100*np.mean(ratio >= t):>5.1f}%")

    # The collapse is largest exactly where the crowd was doing its job.
    print(f"\n  collapse ratio by review count -- the discount concentrates on")
    print(f"  well-reviewed items, i.e. it destroys protection that was earned:")
    mask = c48 > 0
    nb, cb = n_arr[mask], c48[mask] / cmp_answer
    for lo, hi in ((3, 10), (10, 50), (50, 200), (200, 10**9)):
        sel = (nb >= lo) & (nb < hi)
        if sel.sum() > 20:
            hi_s = f"{hi}" if hi < 10**8 else "inf"
            print(f"    n in [{lo:>4}, {hi_s:>4}): {sel.sum():>6,} items   "
                  f"median collapse {np.median(cb[sel]):>10,.0f}x")

    print(f"\n  how much of the catalogue is simply cheap to fabricate?")
    for thresh in (100, 1_000, 10_000):
        print(f"    reachable to 4.8 stars for < ${thresh:>7,}: "
              f"{100*np.mean((c48 > 0) & (c48 < thresh)) + 100*np.mean(c48 == 0):>5.1f}% "
              f"of items (incl. {100*np.mean(c48==0):.1f}% already there)")

    high = (mu_arr >= 4.8) & (n_arr < 20)
    if high.any():
        print(f"\n  the classic astroturf signature (>=4.8 stars, <20 reviews):")
        print(f"    {100*np.mean(high):.1f}% of the catalogue ({high.sum():,} items)")
        cost_to_build = np.array(
            [cmp_mean(n, 3.5, 1.3, p + COMMISSION)
             for n, p in zip(n_arr[high], pr_arr[high])]
        )
        print(f"    median cost to have manufactured that rating from a 3.5 base: "
              f"${np.median(cost_to_build):,.2f}")
        print(f"    share of those buildable for under $500: "
              f"{100*np.mean(cost_to_build < 500):.1f}%")

    if len(disc):
        print(f"\n  recency discount n/n_eff at a {HALF_LIFE_DAYS:.0f}-day half-life "
              f"(real timestamps):")
        for q in (25, 50, 75, 90):
            print(f"    p{q:<3} {np.percentile(disc, q):>8.1f}x")

    # Does price add information beyond review count?  (RQ1's kill-gate question)
    m2 = c48 > 0
    lc, ln, lp = np.log10(c48[m2]), np.log10(n_arr[m2]), np.log10(pr_arr[m2])
    print(f"\n  does the item's own price add information beyond review count?")
    print(f"    corr(log CMP, log n)     = {np.corrcoef(lc, ln)[0,1]:+.3f}")
    print(f"    corr(log CMP, log price) = {np.corrcoef(lc, lp)[0,1]:+.3f}")
    print(f"    corr(log n, log price)   = {np.corrcoef(ln, lp)[0,1]:+.3f}"
          f"   <- near zero means the two carry independent information")

    return {
        "category": category,
        "items": len(rows),
        "median_cmp48": float(np.median(below48)),
        "median_ratio": float(np.median(ratio)),
        "cheap_under_1000": float(np.mean(below48 < 1000)),
        "median_recency_discount": float(np.median(disc)) if len(disc) else None,
        "corr_n_price": float(np.corrcoef(ln, lp)[0, 1]),
    }


def main(argv: list[str]) -> int:
    cats = argv[1:] or ["All_Beauty"]
    print("RQ4 -- price collapse from crowd aggregation to generated answers")
    print(f"data: {SCRATCH}")
    print(f"assumptions: delta={DELTA} stars, commission=${COMMISSION}, "
          f"c_doc=${C_DOC}, k={RAG_K}")
    summaries = [s for c in cats if (s := analyse(c))]

    if len(summaries) > 1:
        print("\n" + "=" * 78 + "\nCROSS-CATEGORY SUMMARY\n" + "=" * 78)
        print(f"  {'category':<22} {'items':>9} {'med CMP(4.8)':>14} {'med ratio':>11} "
              f"{'<$1k':>7} {'corr(n,price)':>14}")
        for s in summaries:
            print(f"  {s['category']:<22} {s['items']:>9,} "
                  f"${s['median_cmp48']:>13,.0f} {s['median_ratio']:>10,.0f}x "
                  f"{100*s['cheap_under_1000']:>6.1f}% {s['corr_n_price']:>+14.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
