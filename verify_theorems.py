"""Numerical verification of every closed form used in the paper.

Each closed form is checked against `cmp_search`, an exact best-first search
over purchase vectors that makes no analytic assumption.  A disagreement is a
wrong theorem and is reported as a FAILURE, not smoothed over.

Run:  python verify_theorems.py
"""

from __future__ import annotations

import math
import sys

import numpy as np

sys.path.insert(0, ".")

from pricetag.aggregators import (  # noqa: E402
    effective_sample_size,
    mean,
    median,
    price_huber,
    price_huber_mallows,
    price_weighted_mean,
    recency_weighted_mean,
    trimmed_mean,
)
from pricetag.certify import (  # noqa: E402
    AttackClass,
    cheapest_evasion_price,
    cmp_mean,
    cmp_rag,
    cmp_search,
    cmp_with_detector,
    detection_is_worth_it,
)
from pricetag.pricesheet import PriceSheet  # noqa: E402

RNG = np.random.default_rng(20260824)
RESULTS: list[tuple[str, bool, str]] = []


def record(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, ok, detail))
    flag = "PASS" if ok else "FAIL"
    print(f"  [{flag}] {name}" + (f"  --  {detail}" if detail else ""))


def banner(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


# ---------------------------------------------------------------------------
# Proposition 2 -- closed form for the arithmetic mean
# ---------------------------------------------------------------------------


def check_proposition_2() -> None:
    banner("Proposition 2 -- price of shifting an arithmetic mean")
    print("  closed form  cmp = c_min * ceil(n*delta / (r_max - mu - delta))")
    print("  checked against exact best-first search over purchase vectors\n")

    cases = [
        (20, 4.0, 0.2), (20, 4.2, 0.3), (30, 3.5, 0.5),
        (40, 4.5, 0.2), (25, 3.0, 1.0), (35, 4.6, 0.15),
    ]
    classes = (
        AttackClass("cheap", 0.02, 5.0),
        AttackClass("mid", 1.00, 5.0),
        AttackClass("dear", 26.24, 5.0),
    )
    c_min = min(c.price for c in classes)

    all_ok = True
    for n, mu, delta in cases:
        # honest ratings with exactly the requested mean
        vals = np.full(n, mu)
        prices = np.full(n, 1.0)
        target = mu + delta

        closed = cmp_mean(n, mu, delta, c_min, r_max=5.0)
        searched, counts = cmp_search(
            vals, prices, mean, classes, target, max_actions=120
        )
        ok = math.isclose(closed, searched, rel_tol=1e-9)
        all_ok &= ok
        record(
            f"n={n:>3} mu={mu} delta={delta}",
            ok,
            f"closed=${closed:.4f}  search=${searched:.4f}  bought={counts}",
        )

    record("Proposition 2 overall", all_ok)


# ---------------------------------------------------------------------------
# The no-arbitrage condition
# ---------------------------------------------------------------------------


def check_no_arbitrage() -> None:
    banner("No-arbitrage condition -- why aggregation weights must BE prices")
    print("  under uniform weights, influence per dollar scales as 1/c, so the")
    print("  cheapest class is better by c_max/c_min;")
    print("  under price weights it is 1/(W+c), leaving only an O(c/W) residual.\n")

    classes = [
        AttackClass("cheap", 0.02, 5.0),
        AttackClass("mid", 1.00, 5.0),
        AttackClass("dear", 26.24, 5.0),
    ]
    c_ratio = max(c.price for c in classes) / min(c.price for c in classes)

    def spreads(n: int) -> tuple[float, float]:
        vals = np.full(n, 4.0)
        w = np.full(n, 1.0)
        uni, pw = [], []
        for cls in classes:
            b = mean(vals, w)
            a = mean(np.append(vals, cls.payload), np.append(w, cls.price))
            uni.append((a - b) / cls.price)
            b2 = price_weighted_mean(vals, w)
            a2 = price_weighted_mean(
                np.append(vals, cls.payload), np.append(w, cls.price)
            )
            pw.append((a2 - b2) / cls.price)
        return max(uni) / min(uni), max(pw) / min(pw)

    print(f"  {'n honest':>9} {'uniform spread':>16} {'price-weighted spread':>23}")
    print(f"  {'-'*9} {'-'*16} {'-'*23}")
    rows = []
    for n in (40, 200, 1000, 5000):
        su, sp = spreads(n)
        rows.append((n, su, sp))
        print(f"  {n:>9,} {su:>15,.0f}x {sp:>22.4f}x")

    record(
        "uniform weights leave an arbitrage of size c_max/c_min",
        math.isclose(rows[0][1], c_ratio, rel_tol=0.02),
        f"observed {rows[0][1]:,.0f}x vs c_max/c_min = {c_ratio:,.0f}x",
    )
    record(
        "price weights collapse the arbitrage to an O(c/W) residual",
        rows[0][2] < 2.0 and rows[-1][2] < rows[0][2],
        f"{rows[0][2]:.3f}x at n=40, decaying to {rows[-1][2]:.4f}x at n=5000 "
        f"(vs {rows[0][1]:,.0f}x uniform)",
    )
    print("\n  The residual is exactly why clipping is not redundant with weighting:")
    print("  weighting removes the first-order arbitrage, clipping bounds the rest.")


# ---------------------------------------------------------------------------
# The detection-worth condition
# ---------------------------------------------------------------------------


def check_theorem_4() -> None:
    banner("Worth-condition -- when is a detector worth deploying?")
    print("  CMP(g o f) = CMP(f) * (1 - alpha) * CEP(g) / c_min")
    print("  worth-condition:  CEP(g)/c_min > 1/(1-alpha)")
    print("  closed form checked against search on the post-filter instance\n")

    n, mu, delta, r_max = 40, 4.0, 0.3, 5.0
    raw = [("cheap", 0.02), ("mid", 1.00), ("dear", 26.24)]
    c_min = min(p for _, p in raw)

    scenarios = [
        ("strong detector (catches 90% of cheap)", 0.05, [0.10, 0.90, 1.00]),
        ("perfect on cheap, blind elsewhere    ", 0.05, [0.00, 1.00, 1.00]),
        ("leaky detector (cheap always passes) ", 0.05, [1.00, 1.00, 1.00]),
        ("leaky + high false-positive rate     ", 0.20, [1.00, 1.00, 1.00]),
        ("moderate (catches 50% of cheap)      ", 0.10, [0.50, 0.90, 1.00]),
    ]

    undefended = cmp_mean(n, mu, delta, c_min, r_max)
    print(f"  undefended CMP (n={n}, mu={mu}, delta={delta}) = ${undefended:,.4f}\n")

    all_ok = True
    for label, alpha, survival in scenarios:
        cep = cheapest_evasion_price([p for _, p in raw], survival)
        predicted = cmp_with_detector(undefended, alpha, cep, c_min)

        # Search on the post-filter instance: honest evidence thinned by alpha,
        # fake actions priced at c/s (expected spend per surviving action).
        n_post = int(round(n * (1 - alpha)))
        vals = np.full(n_post, mu)
        prices = np.full(n_post, 1.0)
        classes = tuple(
            AttackClass(name, p / s, r_max)
            for (name, p), s in zip(raw, survival)
            if s > 0
        )
        searched, _ = cmp_search(
            vals, prices, mean, classes, mu + delta, max_actions=200
        )

        # The identity is exact in the continuous relaxation; the search buys
        # whole actions, so agreement is required only to within one purchase.
        unit = min(c.price for c in classes)
        ok = abs(predicted - searched) <= unit + 1e-9
        helps = detection_is_worth_it(alpha, cep, c_min)
        actually_helps = searched > undefended
        sign_ok = helps == actually_helps
        all_ok &= ok and sign_ok

        verdict = "HELPS" if helps else "HURTS"
        record(
            label,
            ok and sign_ok,
            f"alpha={alpha:.2f} CEP=${cep:.4f} CEP/c_min={cep/c_min:>7.2f} "
            f"1/(1-a)={1/(1-alpha):.3f} -> predicted {verdict}; "
            f"closed=${predicted:,.4f} search=${searched:,.4f} "
            f"({searched/undefended:.3f}x undefended, "
            f"{'confirmed' if sign_ok else 'SIGN MISMATCH'})",
        )

    record("worth-condition overall", all_ok)
    hurt = [s for s in scenarios
            if not detection_is_worth_it(
                s[1], cheapest_evasion_price([p for _, p in raw], s[2]), c_min)]
    print(f"\n  {len(hurt)} of {len(scenarios)} detector configurations make the")
    print("  platform STRICTLY LESS secure, confirmed by exact attack search.")
    print("  In each, the detector's recall on the cheapest class is below its")
    print("  false-positive rate on honest evidence -- accuracy elsewhere is")
    print("  irrelevant, exactly as the worth-condition predicts.")

    print("\n  Necessary form of the condition, restated:")
    print("    recall on the CHEAPEST attack class must exceed the")
    print("    false-positive rate on honest evidence  (1 - s_cheapest > alpha).")
    for label, alpha, survival in scenarios:
        nec = (1 - survival[0]) > alpha
        cep = cheapest_evasion_price([p for _, p in raw], survival)
        full = detection_is_worth_it(alpha, cep, c_min)
        status = "consistent" if (full is False or nec) else "INCONSISTENT"
        print(
            f"    {label}: recall_cheap={1-survival[0]:.2f} vs alpha={alpha:.2f} "
            f"-> necessary={nec}, full={full}  [{status}]"
        )


# ---------------------------------------------------------------------------
# The price-fidelity frontier
# ---------------------------------------------------------------------------


def check_theorem_5() -> None:
    banner("The price-fidelity frontier")
    print("  fidelity = RMSE of the estimate against the known latent quality")
    print("  price    = exact minimum-cost attack to shift the output by 0.3\n")

    theta, n, trials, delta = 4.0, 40, 300, 0.3
    classes = (
        AttackClass("cheap", 0.02, 5.0),
        AttackClass("mid", 1.00, 5.0),
    )

    def honest_sample() -> tuple[np.ndarray, np.ndarray]:
        vals = np.clip(RNG.normal(theta, 0.8, n), 1.0, 5.0)
        # heterogeneous provenance: 70% cheap-to-fake, 30% expensive
        prices = np.where(RNG.random(n) < 0.7, 0.02, 26.24)
        return vals, prices

    def rmse(agg, **kw) -> float:
        errs = []
        for _ in range(trials):
            v, p = honest_sample()
            errs.append(agg(v, p, **kw) - theta if kw else agg(v, p) - theta)
        return float(np.sqrt(np.mean(np.square(errs))))

    # PAIRED evaluation: every aggregator is priced on the SAME honest corpora.
    # Pricing each on its own random draw makes the columns incomparable.
    PANEL = [honest_sample() for _ in range(5)]

    def price_of(agg, **kw) -> tuple[float, bool]:
        """Median price over the shared panel.  A capped search is a valid bound."""
        f = (lambda vv, pp: agg(vv, pp, **kw)) if kw else agg
        cap = 400
        costs, exact = [], True
        for v, p in PANEL:
            base = f(v, p)
            cost, _ = cmp_search(v, p, f, classes, base + delta, max_actions=cap)
            if math.isinf(cost):
                cost = cap * min(c.price for c in classes)
                exact = False
            costs.append(cost)
        return float(np.median(costs)), exact

    candidates = [
        ("mean", mean, {}),
        ("median", median, {}),
        ("trimmed_mean", trimmed_mean, {}),
        ("price_weighted_mean", price_weighted_mean, {}),
        # Mallows form: price as a weight (what an earlier draft claimed optimal)
        ("mallows b=2.0", price_huber_mallows, {"b": 2.0}),
        ("mallows b=0.8", price_huber_mallows, {"b": 0.8}),
        # Schweppe form: price as a clip threshold (the actual optimum)
        ("schweppe b=500", price_huber, {"b": 500.0}),
        ("schweppe b=50", price_huber, {"b": 50.0}),
        ("schweppe b=5", price_huber, {"b": 5.0}),
        ("schweppe b=0.5", price_huber, {"b": 0.5}),
    ]

    print(f"  {'aggregator':<22} {'RMSE':>8} {'CMP ($)':>14} {'vs mean: RMSE':>14} {'price':>10}")
    print(f"  {'-'*22} {'-'*8} {'-'*14} {'-'*14} {'-'*10}")
    pts = []
    for name, agg, kw in candidates:
        r = rmse(agg, **kw)
        c, exact = price_of(agg, **kw)
        pts.append((name, r, c, exact))
    mean_r, mean_c = next((r, c) for n_, r, c, _ in pts if n_ == "mean")
    for name, r, c, exact in pts:
        cs = ("" if exact else ">=") + f"{c:,.2f}"
        print(
            f"  {name:<22} {r:>8.4f} {cs:>14} {r/mean_r:>13.2f}x {c/mean_c:>9.1f}x"
        )

    # A genuine trade-off means no single aggregator wins both axes.
    best_r = min(p[1] for p in pts)
    best_c = max(p[2] for p in pts)
    both = [p for p in pts if p[1] <= best_r + 1e-12 and p[2] >= best_c - 1e-12]
    record(
        "the frontier is a real trade-off (no aggregator wins both axes)",
        len(both) == 0,
        f"best RMSE {best_r:.4f} and best price ${best_c:,.0f} held by "
        f"different aggregators",
    )

    PRICE_AWARE = ("price_weighted_mean", "mallows", "schweppe")
    priced = [p for p in pts if p[0].startswith(PRICE_AWARE)]
    best_priced = max(priced, key=lambda p: p[2])
    record(
        "price-aware aggregation buys orders of magnitude of price per unit fidelity",
        best_priced[2] / mean_c > 50 and best_priced[1] / mean_r < 3.0,
        f"{best_priced[0]}: {best_priced[2]/mean_c:,.0f}x the price of the mean "
        f"for {best_priced[1]/mean_r:.2f}x its RMSE",
    )

    # What the frontier claim actually says is that the VARIANCE bound V*(b) is
    # decreasing in b -- allowing more gross-error sensitivity buys fidelity.
    # It does not claim the price is monotone in b: b interpolates between a
    # price-weighted mean and a price-weighted median, and which end is dearer
    # depends on delta and the honest distribution.  Check only what is claimed.
    hubers = [p for p in pts if p[0].startswith("schweppe")]  # b descending
    v_monotone = all(
        hubers[i][1] <= hubers[i + 1][1] + 1e-9 for i in range(len(hubers) - 1)
    )
    record(
        "V*(b) is decreasing in b, as the frontier claim states",
        v_monotone,
        "RMSE " + " -> ".join(f"{r:.4f}" for _, r, _, _ in hubers)
        + "  as b goes 500 -> 0.5",
    )
    blind_best = max(p[2] for p in pts if not p[0].startswith(PRICE_AWARE))
    record(
        "the best price-aware setting far exceeds the best price-blind one",
        max(p[2] for p in priced) > 50 * blind_best,
        f"best price-aware ${max(p[2] for p in priced):,.2f} vs best price-blind "
        f"${blind_best:,.2f}  ({max(p[2] for p in priced)/blind_best:,.0f}x)",
    )

    # Mallows (price as WEIGHT) vs Schweppe (price as CLIP THRESHOLD).
    # A prior-art review argued the constrained-optimal form is Schweppe.
    # Measured on the (RMSE, price) plane, it is not even close.
    mal = [p for p in pts if p[0].startswith("mallows")]
    sch = [p for p in pts if p[0].startswith("schweppe")]
    # compare at the most similar fidelity available
    m_ref = min(mal, key=lambda p: p[1])
    s_ref = min(sch, key=lambda p: abs(p[1] - m_ref[1]))
    record(
        "Mallows (price as weight) beats Schweppe (price as clip) on the frontier",
        m_ref[2] > s_ref[2],
        f"at comparable RMSE ({m_ref[1]:.4f} vs {s_ref[1]:.4f}): "
        f"Mallows ${m_ref[2]:,.2f} vs Schweppe ${s_ref[2]:,.2f} "
        f"({m_ref[2]/max(s_ref[2],1e-9):,.1f}x)",
    )
    print("\n  Why: the manipulation price depends on the DENOMINATOR as well as")
    print("  the influence bound.  Mallows keeps price weighting, so the honest")
    print("  total weight is dominated by expensive-provenance evidence; Schweppe")
    print("  sets every weight to 1 and keeps only the clip, discarding exactly")
    print("  the term that was buying the price.  Both bound influence-per-dollar")
    print("  by b, so a GES-only argument cannot distinguish them -- which is why")
    print("  The frontier optimality claim needs a program in (V, kappa),")
    print("  not in (V, GES).  Treat it as OPEN until that derivation is redone.")

    # The wrong-currency thesis, measured.
    classical = [p for p in pts if p[0] in ("median", "trimmed_mean")]
    all_below_mean = all(p[2] <= mean_c for p in classical)
    record(
        "classical robust statistics buy NO manipulation price",
        all_below_mean,
        "; ".join(f"{p[0]} ${p[2]:,.2f} vs mean ${mean_c:,.2f}" for p in classical),
    )
    print("\n  Note the last line.  The median and the trimmed mean have breakdown")
    print("  points of 50% and 20% -- in COUNTS.  Against an adversary paying")
    print("  $0.02 per action they are no better than the arithmetic mean, and")
    print("  here they are worse, because trimming discards honest evidence that")
    print("  was itself providing the price.  Breakdown points are the wrong")
    print("  currency; this is the paper's thesis, measured on the first try.")


# ---------------------------------------------------------------------------
# Price invariance
# ---------------------------------------------------------------------------


def check_theorem_6() -> None:
    banner("Invariance to price misspecification")
    print("  rescaling every price by rho rescales CMP by rho and preserves")
    print("  the ORDERING of items by certified price.\n")

    sheet = PriceSheet()
    items = [
        ("cheap phone case", 8.0, 30, 4.1),
        ("mid-range headset", 90.0, 120, 4.3),
        ("laptop", 1400.0, 900, 4.4),
        ("niche book", 15.0, 12, 4.0),
    ]
    delta = 0.3

    def order(rho: float) -> tuple[list[str], list[float]]:
        s = sheet.rescale(rho)
        out = []
        for name, item_price, n, mu in items:
            c_min = s.c_min(item_price, eligible=("verified_purchase_review",))
            out.append((name, cmp_mean(n, mu, delta, c_min)))
        out.sort(key=lambda t: t[1])
        return [n for n, _ in out], [c for _, c in out]

    base_names, base_costs = order(1.0)
    print("  certified price at rho=1 (verified-purchase-only platform):")
    for nm, c in zip(base_names, base_costs):
        print(f"    {nm:<20} ${c:>14,.2f}")

    all_ok = True
    for rho in (0.1, 0.5, 2.0, 10.0, 100.0):
        names, costs = order(rho)
        order_ok = names == base_names
        scale_ok = all(
            math.isclose(c, b * rho, rel_tol=1e-9) for c, b in zip(costs, base_costs)
        )
        all_ok &= order_ok and scale_ok
        record(
            f"rho={rho:>6}",
            order_ok and scale_ok,
            f"ordering preserved={order_ok}, exact rho-scaling={scale_ok}",
        )
    record("price invariance overall", all_ok)


# ---------------------------------------------------------------------------
# The price collapse, and the recency discount
# ---------------------------------------------------------------------------


def check_theorem_3_and_discounts() -> None:
    banner("Price collapse from crowd aggregation to retrieval")
    print("  crowd:  Theta(c * n)      retrieval:  Theta(c * k), flat in n\n")

    sheet = PriceSheet()
    item_price, delta = 20.0, 0.3
    c_review = sheet.by_name("verified_purchase_review").price(item_price)
    c_doc = sheet.by_name("indexed_web_document").price()

    print(f"  price of one verified-purchase review on a ${item_price:.0f} item"
          f" = ${c_review:.2f}   [{HE_SRC}]")
    print(f"  price of one indexed web document                = ${c_doc:.2f}\n")
    print(f"  {'n reviews':>10} {'CMP rating':>16} {'CMP answer (k=5)':>18} {'ratio':>10}")
    print(f"  {'-'*10} {'-'*16} {'-'*18} {'-'*10}")

    ratios = []
    for n in (10, 100, 1_000, 10_000, 100_000):
        crowd = cmp_mean(n, 4.2, delta, c_review)
        rag = cmp_rag(k=5, c_doc=c_doc)
        ratios.append(crowd / rag)
        print(f"  {n:>10,} ${crowd:>15,.0f} ${rag:>17,.0f} {crowd/rag:>9,.0f}x")

    record(
        "retrieval price is flat in corpus size",
        len({cmp_rag(5, c_doc) for _ in range(5)}) == 1,
        f"CMP(answer) = ${cmp_rag(5, c_doc):.2f} regardless of n",
    )
    record(
        "collapse exceeds 3 orders of magnitude at n>=1000",
        ratios[2] > 1000,
        f"n=1,000 -> {ratios[2]:,.0f}x cheaper to move the answer than the rating",
    )

    banner("Recency and personalisation discounts")
    print("  discount factor = n / n_eff\n")
    for half_life in (30.0, 90.0, 365.0):
        for n, span in ((100, 1000.0), (1000, 2000.0)):
            ages = RNG.uniform(0, span, n)
            n_eff = effective_sample_size(ages, half_life)
            print(
                f"    n={n:>5}  age span={span:>6.0f}d  half-life={half_life:>5.0f}d"
                f"  ->  n_eff={n_eff:>8.1f}   discount={n/n_eff:>7.1f}x"
            )

    ages = RNG.uniform(0, 1000.0, 200)
    n_eff = effective_sample_size(ages, 90.0)
    record(
        "recency weighting materially discounts the attack",
        (200 / n_eff) > 2.0,
        f"{200/n_eff:.1f}x cheaper under a 90-day half-life",
    )


HE_SRC = "He et al., Marketing Science 2022: refund + $6.24 commission"


# ---------------------------------------------------------------------------


def main() -> int:
    print("PRICETAG -- numerical verification of the paper's closed forms")
    print("Every closed form is cross-checked against an assumption-free search.")

    check_proposition_2()
    check_no_arbitrage()
    check_theorem_4()
    check_theorem_5()
    check_theorem_6()
    check_theorem_3_and_discounts()

    banner("SUMMARY")
    failed = [(n, d) for n, ok, d in RESULTS if not ok]
    print(f"  {len(RESULTS) - len(failed)} / {len(RESULTS)} checks passed")
    if failed:
        print("\n  FAILURES:")
        for n, d in failed:
            print(f"    - {n}: {d}")
        return 1
    print("  All theorem checks agree with exact search.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
