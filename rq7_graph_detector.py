"""RQ7 -- a graph neural detector in the price ledger.

The detector panel of RQ3 is entirely feature-based, which a reviewer will
correctly flag: the published state of the art on these corpora is graph-based
(GDN, GAGA, ConsisGAD, PMP, SEC-GFD). Those implementations consume the
community `.mat` distribution of the Yelp corpora, which retains only 32
min-max-normalised anonymous features and no reviewer identity, timestamp or
rating -- exactly the fields the price ladder is built from. They therefore
cannot be run and priced at the same time.

We close the gap from the other side: we rebuild the standard relation graph
from the raw release, so that provenance and graph structure coexist, and train
a heterogeneous GraphSAGE over it. The relations are the ones the published
detectors use (Dou et al.):

  R-U-R  reviews written by the same reviewer
  R-T-R  reviews of the same business posted in the same month
  R-S-R  reviews of the same business carrying the same star rating

This is a graph neural detector on the standard relation set, not a
reimplementation of any particular published system, and we describe it as such.
What it establishes is whether the RQ3 finding -- that a detector's deployed
price multiplier is far smaller than its accuracy suggests -- survives when the
detector can see the graph.

Usage:  python rq7_graph_detector.py
"""

from __future__ import annotations

import sys
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch_geometric.nn import SAGEConv

sys.path.insert(0, ".")
from pricetag.certify import cheapest_evasion_price, detection_is_worth_it  # noqa: E402
from rq3_detector_ledger import (  # noqa: E402
    C_MIN, PRICE_LADDER, build_features, load, price_class, to_days,
)

MAX_DEG = 12          # per relation, per node; keeps the graph tractable on CPU
EPOCHS = 30
HIDDEN = 64
SEEDS = (0, 1, 2)


def build_edges(groups: dict, rng, max_deg: int = MAX_DEG) -> np.ndarray:
    """Connect nodes sharing a group key, capping each node's degree."""
    src, dst = [], []
    for members in groups.values():
        m = len(members)
        if m < 2:
            continue
        arr = np.asarray(members)
        if m <= max_deg + 1:
            for i in range(m):
                for j in range(m):
                    if i != j:
                        src.append(arr[i]); dst.append(arr[j])
        else:
            for i in range(m):
                pick = rng.choice(m, max_deg, replace=False)
                for j in pick:
                    if arr[j] != arr[i]:
                        src.append(arr[i]); dst.append(arr[j])
    if not src:
        return np.zeros((2, 0), dtype=np.int64)
    return np.stack([np.array(src, dtype=np.int64), np.array(dst, dtype=np.int64)])


class RelSAGE(torch.nn.Module):
    """One GraphSAGE stack per relation, concatenated, then a classifier."""

    def __init__(self, in_dim: int, hid: int, n_rel: int):
        super().__init__()
        self.c1 = torch.nn.ModuleList([SAGEConv(in_dim, hid) for _ in range(n_rel)])
        self.c2 = torch.nn.ModuleList([SAGEConv(hid, hid) for _ in range(n_rel)])
        self.out = torch.nn.Sequential(
            torch.nn.Linear(hid * n_rel + in_dim, hid), torch.nn.ReLU(),
            torch.nn.Linear(hid, 2))

    def forward(self, x, edges):
        hs = []
        for c1, c2, ei in zip(self.c1, self.c2, edges):
            h = F.relu(c1(x, ei))
            hs.append(F.relu(c2(h, ei)))
        return self.out(torch.cat(hs + [x], dim=1))


def main() -> int:
    u, p, r, lab, dt = load()
    day = to_days(dt)
    y = (lab == -1).astype(np.int64)
    X, urev, uten = build_features(u, p, r, day)
    k = price_class(urev, uten)
    n = len(y)
    print("RQ7 -- graph neural detector on the raw Yelp relation graph")
    print(f"  {n:,} review nodes, {y.sum():,} filtered ({100*y.mean():.2f}%)")

    rng = np.random.default_rng(0)
    month = (np.array([int(d[:4]) for d in dt]) * 12
             + np.array([int(d[5:7]) for d in dt]))
    g_rur, g_rtr, g_rsr = defaultdict(list), defaultdict(list), defaultdict(list)
    for i in range(n):
        g_rur[u[i]].append(i)
        g_rtr[(p[i], month[i])].append(i)
        g_rsr[(p[i], r[i])].append(i)

    edges = []
    for name, g in (("R-U-R", g_rur), ("R-T-R", g_rtr), ("R-S-R", g_rsr)):
        e = build_edges(g, rng)
        print(f"  {name}: {e.shape[1]:>12,} edges over {len(g):,} groups")
        edges.append(torch.from_numpy(e))

    yr = np.array([int(d[:4]) for d in dt])
    tr, te = yr < 2012, yr >= 2012
    sc = StandardScaler().fit(X[tr])
    Xt = torch.tensor(sc.transform(X), dtype=torch.float32)
    yt = torch.tensor(y)
    tr_t, te_t = torch.tensor(tr), torch.tensor(te)
    print(f"  train {tr.sum():,} / test {te.sum():,}\n")

    w = torch.tensor([1.0, float((y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1))],
                     dtype=torch.float32)

    aucs, scores = [], []
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = RelSAGE(Xt.shape[1], HIDDEN, len(edges))
        opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
        for ep in range(EPOCHS):
            model.train(); opt.zero_grad()
            out = model(Xt, edges)
            loss = F.cross_entropy(out[tr_t], yt[tr_t], weight=w)
            loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            s = F.softmax(model(Xt, edges), dim=1)[:, 1].numpy()
        a = roc_auc_score(y[te], s[te])
        aucs.append(a); scores.append(s[te])
        print(f"  seed {seed}: test AUC {a:.4f}  (final train loss {loss.item():.4f})")

    s_mean = np.mean(scores, axis=0)
    yte, kte = y[te], k[te]
    honest = yte == 0
    print(f"\n  GraphSAGE(R-U-R,R-T-R,R-S-R): AUC {np.mean(aucs):.4f} "
          f"+/- {np.std(aucs):.4f} over {len(SEEDS)} seeds")

    print(f"\n  {'target a':>9} {'achieved a':>11} {'CEP':>9} {'multiplier':>11} {'verdict':>9}")
    print(f"  {'-'*9} {'-'*11} {'-'*9} {'-'*11} {'-'*9}")
    rows = {}
    for tgt in (0.001, 0.005, 0.01, 0.05, 0.10):
        thr = np.quantile(s_mean[honest], 1 - tgt)
        flag = s_mean >= thr
        alpha = float(np.mean(flag[honest]))
        surv = []
        for i in range(len(PRICE_LADDER)):
            sel = (kte == i) & (yte == 1)
            surv.append(float(np.mean(~flag[sel])) if sel.sum() >= 30 else 0.0)
        cep = cheapest_evasion_price([pr for _, pr in PRICE_LADDER], surv)
        mult = (1 - alpha) * cep / C_MIN
        worth = detection_is_worth_it(alpha, cep, C_MIN)
        rows[tgt] = (alpha, cep, mult, worth, surv)
        print(f"  {tgt:>9.3f} {alpha:>11.4f} ${cep:>8.3f} {mult:>10.2f}x "
              f"{'HELPS' if worth else 'HURTS':>9}")

    print("\n  per-class survival at alpha=0.01: "
          + ", ".join(f"{nm} {rows[0.01][4][i]:.3f}"
                      for i, (nm, _) in enumerate(PRICE_LADDER)))
    print(f"\n  Compare RQ3's feature-based panel, which multiplies the price by")
    print(f"  1.05-1.10x at alpha=0.01. This graph detector reaches AUC "
          f"{np.mean(aucs):.4f} and")
    print(f"  multiplies it by {rows[0.01][2]:.2f}x. Seeing the graph raises accuracy")
    print(f"  {'and' if rows[0.01][2] > 1.10 else 'but not'} the deployed price.")

    import json
    with open("results/rq7_results.json", "w", encoding="utf-8") as fh:
        json.dump({"auc_mean": float(np.mean(aucs)), "auc_std": float(np.std(aucs)),
                   "seeds": list(SEEDS), "edges": [int(e.shape[1]) for e in edges],
                   "ledger": {str(t): {"alpha": v[0], "cep": v[1], "multiplier": v[2],
                                       "worth": bool(v[3])} for t, v in rows.items()}},
                  fh, indent=1)
    print("\n  wrote results/rq7_results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
