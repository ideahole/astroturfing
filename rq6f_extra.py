"""RQ6f (extra rows) -- tenure-gated ladder with cheap aged rungs, plus fresh via filler.

Appends rows to results/rq6f_results.json using rq6f_labour's machinery.
Usage:  python rq6f_extra.py
"""
from __future__ import annotations

import json
import sys

sys.path.insert(0, ".")
import rq6f_labour as F  # noqa: E402
from rq6e_exact import ANCHORED  # noqa: E402

F.ROWS = [
    ("gated: fresh via filler, cultivated $1", True, ANCHORED, [0.02, 0.02, 1.00, 1.00]),
    ("gated: fresh via filler, all aged $0.10", True, ANCHORED, [0.02, 0.02, 0.10, 0.10]),
]
old = json.load(open("results/rq6f_results.json", encoding="utf-8"))
_dump = json.dump


def merged_dump(obj, fh, **kw):
    if isinstance(obj, dict) and "rows" in obj:
        obj = dict(old, rows={**old["rows"], **obj["rows"]})
    return _dump(obj, fh, **kw)


F.json.dump = merged_dump
raise SystemExit(F.main())
