"""RQ4c -- the rating-price collapse of Sec. 6.9 under the seller-net floor.

Runs rq4_price_collapse unchanged except that a verified-purchase review costs
0.08 x item price with no commission (the floor of Sec. 3.2) instead of
item price + $6.24.

Usage:  python rq4c_floor.py
"""
import sys

sys.path.insert(0, ".")
import rq4_price_collapse as Q  # noqa: E402

Q.COMMISSION = 0.0
_orig = Q.load_prices
Q.load_prices = lambda path: {a: 0.08 * p for a, p in _orig(path).items()}
raise SystemExit(Q.main(["rq4c", "All_Beauty", "Appliances"]))
