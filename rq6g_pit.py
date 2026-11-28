"""RQ6g -- point-in-time price classes, on the draw of rq6e (Tables 6, 7).

The main protocol classes each honest review by its author's in-corpus history
over the whole observation window (review count q, tenure t = span between the
author's first and last review), i.e. the class a rating displayed at the end
of the window would use.  Here each review is classed by its author's history
AS OF THAT REVIEW'S DATE (reviews up to and including it, and the span from the
author's first review to it), the class a rating displayed when the review was
posted would have used.  Injected reviews keep the anchored class prices.

Usage:  python rq6g_pit.py      (writes results/rq6g_results.json)
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, ".")
from rq3_detector_ledger import load, price_class, to_days  # noqa: E402
from rq10e_exact import exact_price  # noqa: E402
from rq6e_exact import ANCHORED, VALIDATED, capped, mean_, med, schweppe, wmean  # noqa: E402


def main() -> int:
    u, p, r, lab, dt = load()
    day = to_days(dt)
    genuine = lab == 1
    n = len(r)
    urev, uf, ul = defaultdict(int), defaultdict(lambda: 1e18), defaultdict(lambda: -1e18)
    for i in range(n):
        urev[u[i]] += 1
        uf[u[i]] = min(uf[u[i]], day[i]); ul[u[i]] = max(ul[u[i]], day[i])
    k_end = price_class(np.array([urev[x] for x in u], float),
                        np.array([ul[x] - uf[x] for x in u], float))
    # point in time: order each author's reviews by date
    q_pit = np.zeros(n); t_pit = np.zeros(n)
    by_user = defaultdict(list)
    for i in range(n):
        by_user[u[i]].append(i)
    for us, idx in by_user.items():
        idx.sort(key=lambda j: day[j])
        first = day[idx[0]]
        for c, j in enumerate(idx, start=1):
            q_pit[j] = c; t_pit[j] = day[j] - first
    k_pit = price_class(q_pit, t_pit)

    by_prod = defaultdict(list)
    for i in np.nonzero(genuine)[0]:
        by_prod[p[i]].append(i)
    items = [np.array(v) for v in by_prod.values() if len(v) >= 50]
    rng = np.random.default_rng(20260824)
    if len(items) > 150:
        items = [items[i] for i in rng.choice(len(items), 150, replace=False)]
    allidx = np.concatenate(items)
    out = {"n_items": len(items),
           "class_share_end": [float(np.mean(k_end[allidx] == c)) for c in range(4)],
           "class_share_pit": [float(np.mean(k_pit[allidx] == c)) for c in range(4)],
           "rows": {}}
    print("class shares end-of-window", out["class_share_end"])
    print("class shares point-in-time", out["class_share_pit"])
    for cname, k in (("end of window", k_end), ("point in time", k_pit)):
        for sname, sheet in (("anchored", ANCHORED), ("validated floor", VALIDATED)):
            row = {}
            for aname in ("mean", "price-weighted", "capped", "Schweppe b=0.5", "threshold"):
                pr = []
                for idx in items:
                    kk = k[idx]
                    if aname == "mean":
                        fn, w, cl = mean_, np.ones(len(idx)), [(1.0, c) for c in sheet]
                    elif aname == "threshold":
                        fn, w = wmean, (kk >= 2).astype(float)
                        cl = [(1.0, sheet[j]) for j in (2, 3)]
                        if w.sum() == 0:
                            pr.append(float("inf")); continue
                    else:
                        fn = {"price-weighted": wmean, "capped": capped, "Schweppe b=0.5": schweppe}[aname]
                        w = np.array([sheet[j] for j in kk], float)
                        cl = [(c, c) for c in sheet]
                    pr.append(exact_price(fn, r[idx], w, cl))
                row[aname] = {"price": med(pr), "unreachable": float(np.mean(~np.isfinite(pr)))}
            base = row["mean"]["price"]
            print(f"{cname:<14} {sname:<16} mean ${base:.2f}  " + "  ".join(
                f"{a} " + (f"${row[a]['price']:.2f} ({row[a]['price']/base:.1f}x)" if row[a]['price'] else "n/r")
                for a in ("price-weighted", "capped", "Schweppe b=0.5", "threshold")), flush=True)
            out["rows"][f"{cname} | {sname}"] = row
            json.dump(out, open("results/rq6g_results.json", "w", encoding="utf-8"), indent=1)
    print("wrote results/rq6g_results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
