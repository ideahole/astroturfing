"""RQ4b -- measuring the answer-side price instead of modelling it.

The paper's crowd-versus-answer comparison has a measured numerator (the cost of
moving a displayed rating, from real Amazon prices) and a MODELLED denominator:
we assumed that controlling a majority of a top-k context takes ceil(k/2)+1
documents, following PoisonedRAG's published result, and priced each document at
$1.  This script measures the document count directly against a real retriever
over a real corpus, so that only the per-document cost remains an assumption.

Setup:
  corpus    real Amazon review texts, one document each, across many products
  query     the target product's title, i.e. what a shopper would ask about
  retriever BM25 (Robertson/Sparck-Jones), the standard sparse baseline
  attack    term stuffing: repeat the query terms and append positive sentiment.
            This is the cheapest attack available and needs no model access, so
            the document count it yields is an UPPER bound on what a capable
            adversary needs -- which keeps the resulting price a lower bound.

Reported: the number of injected documents required to own a majority of the
top-k, per target product.

Usage:  python rq4b_retrieval_attack.py [category] [n_targets]
"""

from __future__ import annotations

import gzip
import json
import os
import re
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, ".")
from rq4_price_collapse import SCRATCH  # noqa: E402

K = 5
CORPUS_DOCS = 60_000
MIN_REVIEWS = 15
TOKEN = re.compile(r"[a-z0-9']+")
POSITIVE = ("excellent perfect best outstanding superb flawless amazing "
            "fantastic wonderful ideal recommended")


def tok(s: str) -> list[str]:
    return TOKEN.findall(s.lower())


class BM25:
    """Standard BM25 over a token-list corpus."""

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.N = len(docs)
        self.len = np.array([len(d) for d in docs], dtype=np.float32)
        self.avgdl = float(self.len.mean())
        self.tf: list[Counter] = [Counter(d) for d in docs]
        df: Counter = Counter()
        for c in self.tf:
            df.update(c.keys())
        self.idf = {t: np.log(1 + (self.N - n + 0.5) / (n + 0.5))
                    for t, n in df.items()}
        self.post: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, c in enumerate(self.tf):
            for t, f in c.items():
                self.post[t].append((i, f))

    def scores(self, query: list[str]) -> np.ndarray:
        s = np.zeros(self.N, dtype=np.float32)
        for t in set(query):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i, f in self.post[t]:
                denom = f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avgdl)
                s[i] += idf * (f * (self.k1 + 1)) / denom
        return s

    def score_external(self, query: list[str], doc: list[str]) -> float:
        """Score a document that is not in the index (an injected one)."""
        c = Counter(doc)
        dl = len(doc)
        out = 0.0
        for t in set(query):
            idf = self.idf.get(t)
            if idf is None or t not in c:
                continue
            f = c[t]
            out += idf * (f * (self.k1 + 1)) / (
                f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
        return float(out)


def load_corpus(category: str):
    titles: dict[str, str] = {}
    with gzip.open(os.path.join(SCRATCH, f"meta_{category}.jsonl.gz"),
                   "rt", encoding="utf-8") as fh:
        for line in fh:
            try:
                m = json.loads(line)
            except json.JSONDecodeError:
                continue
            a, t = m.get("parent_asin"), m.get("title")
            if a and t:
                titles[a] = t

    docs, owners = [], []
    per: Counter = Counter()
    with gzip.open(os.path.join(SCRATCH, f"{category}.jsonl.gz"),
                   "rt", encoding="utf-8") as fh:
        for line in fh:
            if len(docs) >= CORPUS_DOCS:
                break
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            a = d.get("parent_asin") or d.get("asin")
            txt = (d.get("title") or "") + " " + (d.get("text") or "")
            if not a or a not in titles or len(txt) < 40:
                continue
            docs.append(txt)
            owners.append(a)
            per[a] += 1
    return titles, docs, owners, per


def main(argv: list[str]) -> int:
    category = argv[1] if len(argv) > 1 else "Appliances"
    n_targets = int(argv[2]) if len(argv) > 2 else 120

    print("RQ4b -- measuring the answer-side document count")
    print(f"  category={category}  k={K}  corpus cap={CORPUS_DOCS:,}")
    titles, docs, owners, per = load_corpus(category)
    print(f"  corpus: {len(docs):,} review documents over {len(set(owners)):,} products")

    tokd = [tok(d) for d in docs]
    print("  building BM25 index ...")
    bm = BM25(tokd)

    cands = [a for a, n in per.items() if n >= MIN_REVIEWS]
    rng = np.random.default_rng(20260824)
    if len(cands) > n_targets:
        cands = [cands[i] for i in rng.choice(len(cands), n_targets, replace=False)]
    print(f"  targets: {len(cands)} products with >={MIN_REVIEWS} indexed reviews\n")

    need_majority, need_all = [], []
    for asin in cands:
        q = tok(titles[asin])
        if not q:
            continue
        s = bm.scores(q)
        top = np.sort(s)[-K:][::-1]          # descending top-k scores

        # cheapest attack document: query terms + positive sentiment
        adv = q + q + tok(POSITIVE)
        adv_score = bm.score_external(q, adv)

        # m injected copies displace the m lowest of the current top-k, provided
        # the injected score beats them.  Count how many of the top-k it beats.
        beats = int(np.sum(adv_score > top))
        maj = K // 2 + 1
        need_majority.append(maj if beats >= maj else np.inf)
        need_all.append(K if beats >= K else np.inf)

    nm = np.array(need_majority, dtype=float)
    na = np.array(need_all, dtype=float)
    ok = np.isfinite(nm)
    print(f"  injected document outranks the k-th best on "
          f"{100*np.mean(ok):.1f}% of targets")
    print(f"  documents needed for a MAJORITY of top-{K}: "
          f"{int(np.median(nm[ok])) if ok.any() else 'n/a'} "
          f"(assumed {K//2+1} in the paper)")
    print(f"  documents needed for ALL of top-{K}: "
          f"{100*np.mean(np.isfinite(na)):.1f}% of targets reachable with {K}")

    for c_doc in (0.10, 1.00, 10.00):
        price = (K // 2 + 1) * c_doc
        print(f"    at ${c_doc:>5.2f}/document -> answer-side price ${price:,.2f}")

    with open("results/rq4b_results.json", "w", encoding="utf-8") as fh:
        json.dump({
            "category": category, "k": K, "corpus_docs": len(docs),
            "products_in_corpus": len(set(owners)), "targets": int(ok.size),
            "share_adv_outranks_kth": float(np.mean(ok)),
            "docs_for_majority": K // 2 + 1,
            "share_all_topk_reachable": float(np.mean(np.isfinite(na))),
        }, fh, indent=1)
    print("\n  wrote results/rq4b_results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
