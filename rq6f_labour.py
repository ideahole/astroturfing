"""RQ6f -- manufactured provenance, per-review labour and a tenure-gated ladder,
on the draw of rq6e (Tables 6 and 7).

The platform keeps its sheet's weights.  The adversary's true price of an
injected review of class k is  account price + labour per review.  Under the
class definition of Sec. 3.2 a $0.02 singleton account that first posts filler
reviews elsewhere becomes fresh after one (q = 2) and established after four
(q = 5), so those rungs can also be reached at 0.02 + (fillers + 1) * labour.
Cultivated accounts need two years of tenure and cannot be manufactured this
way.  The tenure-gated ladder makes 'established' require t >= 180 days, which
closes the filler route to that rung: it must then be bought as an aged account.
The hard threshold (drop singleton and fresh accounts) is added to every row.

Usage:  python rq6f_labour.py      (writes results/rq6f_results.json after each row)
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, ".")
from rq3_detector_ledger import load, to_days  # noqa: E402
from rq10e_exact import exact_price  # noqa: E402
from rq6e_exact import ANCHORED, TRUE, VALIDATED, capped, mean_, med, schweppe, wmean  # noqa: E402

ACCT = [0.02, 0.10, 1.00, 20.00]


def classes_of(urev, uten, gated):
    k = np.full(len(urev), 2)
    k[(urev >= 20) & (uten >= 730)] = 3
    k[(urev >= 2) & (urev <= 4) & (uten < 180)] = 1
    if gated:                                   # established needs 180 days of tenure
        k[(urev >= 5) & (uten < 180)] = 1
    k[urev == 1] = 0
    return k


def with_labour(labour, filler_fresh, filler_est, acct=ACCT):
    t = [a + labour for a in acct]
    if filler_fresh:
        t[1] = min(t[1], 0.02 + 2 * labour)
    if filler_est:
        t[2] = min(t[2], 0.02 + 5 * labour)
    return t


ROWS = [(n, False, ANCHORED, t) for n, t in TRUE.items()]
ROWS.append(("validated floor", False, VALIDATED, VALIDATED))
ROWS += [
    ("filler route, free text", False, ANCHORED, with_labour(0.0, True, True)),
    ("labour $0.01, filler route", False, ANCHORED, with_labour(0.01, True, True)),
    ("labour $0.10, filler route", False, ANCHORED, with_labour(0.10, True, True)),
    ("labour $1.00", False, ANCHORED, with_labour(1.00, True, True)),
    ("validated floor, filler route", False, VALIDATED, [0.02, 0.02, 0.02, 0.10]),
    ("gated: as anchored", True, ANCHORED, ANCHORED),
    ("gated: fresh via filler", True, ANCHORED, [0.02, 0.02, 1.00, 20.00]),
    ("gated: fresh via filler, established $0.10", True, ANCHORED, [0.02, 0.02, 0.10, 20.00]),
    ("gated: validated floor, fresh via filler", True, VALIDATED, [0.02, 0.02, 0.10, 0.10]),
]


def main() -> int:
    u, p, r, lab, dt = load()
    day = to_days(dt)
    genuine = lab == 1
    urev, uf, ul = defaultdict(int), defaultdict(lambda: 1e18), defaultdict(lambda: -1e18)
    for i in range(len(r)):
        urev[u[i]] += 1
        uf[u[i]] = min(uf[u[i]], day[i]); ul[u[i]] = max(ul[u[i]], day[i])
    q = np.array([urev[x] for x in u], float)
    ten = np.array([ul[x] - uf[x] for x in u], float)
    K = {False: classes_of(q, ten, False), True: classes_of(q, ten, True)}
    by_prod = defaultdict(list)
    for i in np.nonzero(genuine)[0]:
        by_prod[p[i]].append(i)
    items = [np.array(v) for v in by_prod.values() if len(v) >= 50]
    rng = np.random.default_rng(20260824)            # same draw as rq6e
    if len(items) > 150:
        items = [items[i] for i in rng.choice(len(items), 150, replace=False)]

    out = {"n_items": len(items), "rows": {}}
    for name, gated, sheet, true in ROWS:
        k = K[gated]
        row = {"gated": gated, "sheet": sheet, "true": true}
        for aname in ("mean", "price-weighted", "capped", "Schweppe b=0.5", "threshold"):
            pr = []
            for idx in items:
                kk = k[idx]
                if aname == "mean":
                    fn, w = mean_, np.ones(len(idx))
                    cl = [(1.0, true[j]) for j in range(4)]
                elif aname == "threshold":           # drop singleton and fresh accounts
                    fn, w = wmean, (kk >= 2).astype(float)
                    cl = [(1.0, true[j]) for j in (2, 3)]
                    if w.sum() == 0:
                        pr.append(float("inf")); continue
                else:
                    fn = {"price-weighted": wmean, "capped": capped, "Schweppe b=0.5": schweppe}[aname]
                    w = np.array([sheet[j] for j in kk], float)
                    cl = [(sheet[j], true[j]) for j in range(4)]
                pr.append(exact_price(fn, r[idx], w, cl))
            row[aname] = {"price": med(pr), "unreachable": float(np.mean(~np.isfinite(pr)))}
        base = row["mean"]["price"]
        cells = []
        for a in ("price-weighted", "capped", "Schweppe b=0.5", "threshold"):
            v = row[a]["price"]
            cells.append(f"{a} " + (f"${v:.2f} ({v/base:.2f}x)" if v is not None else "n/r"))
        print(f"{name:<44} mean ${base:.2f}  " + "  ".join(cells), flush=True)
        out["rows"][name] = row
        json.dump(out, open("results/rq6f_results.json", "w", encoding="utf-8"), indent=1)
    if True:
        share = {g: [float(np.mean(K[g][np.concatenate(items)] == c)) for c in range(4)] for g in K}
        out["class_shares_in_draw"] = {str(g): s for g, s in share.items()}
        json.dump(out, open("results/rq6f_results.json", "w", encoding="utf-8"), indent=1)
    print("wrote results/rq6f_results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
