"""RQ6h -- the manufacture-aware sheet, on the draw of rq6e.

Classes are tenure-gated (established needs t >= 180 days, so filler reviews
cannot reach it) and the fresh rung is priced like a singleton, since one
filler review turns a $0.02 singleton account into a fresh one.  The sheet is
therefore 0.02 / 0.02 / 1 / 20 (and 0.02 / 0.02 / 0.10 / 0.10 for the measured
floor).  Rows stress it with cheaper aged rungs and per-review labour.

Usage:  python rq6h_aware.py      (appends rows to results/rq6f_results.json)
"""
from __future__ import annotations

import json
import sys

sys.path.insert(0, ".")
import rq6f_labour as F  # noqa: E402

AWARE = [0.02, 0.02, 1.00, 20.00]
AWARE_FLOOR = [0.02, 0.02, 0.10, 0.10]
F.ROWS = [
    ("aware: as priced", True, AWARE, AWARE),
    ("aware: cultivated $5", True, AWARE, [0.02, 0.02, 1.00, 5.00]),
    ("aware: cultivated $1", True, AWARE, [0.02, 0.02, 1.00, 1.00]),
    ("aware: established $0.10", True, AWARE, [0.02, 0.02, 0.10, 20.00]),
    ("aware: all aged $0.10", True, AWARE, [0.02, 0.02, 0.10, 0.10]),
    ("aware: labour $0.10", True, AWARE, [0.12, 0.12, 1.10, 20.10]),
    ("aware: labour $1.00", True, AWARE, [1.02, 1.02, 2.00, 21.00]),
    ("aware floor: as priced", True, AWARE_FLOOR, AWARE_FLOOR),
]
old = json.load(open("results/rq6f_results.json", encoding="utf-8"))
_dump = json.dump


def merged_dump(obj, fh, **kw):
    if isinstance(obj, dict) and "rows" in obj:
        obj = dict(old, rows={**old["rows"], **obj["rows"]})
    return _dump(obj, fh, **kw)


F.json.dump = merged_dump
raise SystemExit(F.main())
