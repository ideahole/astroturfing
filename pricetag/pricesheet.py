"""Price sheet: the market cost of causing an atomic web action to appear.

The price of an action is a conservative LOWER bound over all known acquisition
routes.  Conservativeness is what makes a manipulation price a certificate
rather than an estimate: if the true cost is higher, the certificate still
holds.

Anchor prices are taken from published measurement studies and carry their
source in the table below.  Nothing here is invented; where a study reports a
mechanism rather than a scalar (Amazon verified-purchase reviews are paid for
by refunding the product), the mechanism is implemented as a function of the
item, not flattened into a made-up constant.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ActionClass:
    """A purchasable class of evidence, priced by its scarcest ingredient."""

    name: str
    unit_price: float           # USD, conservative lower bound
    source: str                 # provenance of the anchor
    item_price_multiplier: float = 0.0   # share of item cost the buyer must sink
    commission: float = 0.0              # flat fee on top

    def price(self, item_price: float = 0.0) -> float:
        return (
            self.unit_price
            + self.item_price_multiplier * item_price
            + self.commission
        )


# Anchors verified against the source papers named below.
THOMAS_2013 = "Thomas et al., USENIX Security 2013"
HE_2022 = "He, Hollenbeck & Proserpio, Marketing Science 2022"
CARLINI_2024 = "Carlini et al., IEEE S&P 2024"
STRUCTURAL = "structural lower bound (no market data required)"

DEFAULT_CLASSES: tuple[ActionClass, ...] = (
    ActionClass(
        name="throwaway_account",
        unit_price=0.02,
        source=THOMAS_2013,
    ),
    ActionClass(
        name="phone_verified_account",
        unit_price=0.10,
        source=THOMAS_2013,
    ),
    ActionClass(
        name="aged_account",
        unit_price=1.00,
        source=THOMAS_2013 + " (upper end of advertised range)",
    ),
    ActionClass(
        # He et al.: the reviewer is refunded the product's full cost, so the
        # seller sinks the item price plus an average $6.24 commission.
        name="verified_purchase_review",
        unit_price=0.0,
        item_price_multiplier=1.0,
        commission=6.24,
        source=HE_2022,
    ),
    ActionClass(
        name="indexed_web_document",
        unit_price=1.00,
        source=CARLINI_2024 + " (hosting + indexing, conservative)",
    ),
)


@dataclass
class PriceSheet:
    """A versioned price sheet.  Prices are per-action, in USD."""

    classes: tuple[ActionClass, ...] = field(default=DEFAULT_CLASSES)
    version: str = "2026-08-a"

    def by_name(self, name: str) -> ActionClass:
        for c in self.classes:
            if c.name == name:
                return c
        raise KeyError(name)

    def prices(self, item_price: float = 0.0) -> dict[str, float]:
        return {c.name: c.price(item_price) for c in self.classes}

    def c_min(self, item_price: float = 0.0, eligible: tuple[str, ...] | None = None) -> float:
        """Cheapest action able to carry influence on the aggregate.

        `eligible` restricts to the classes admissible for a given aggregate
        (a rating platform that requires a verified purchase cannot be attacked
        with a bare throwaway account).
        """
        prices = self.prices(item_price)
        if eligible is not None:
            prices = {k: v for k, v in prices.items() if k in eligible}
        if not prices:
            raise ValueError("no eligible action classes")
        return min(prices.values())

    def rescale(self, rho: float) -> "PriceSheet":
        """Multiplicative price perturbation, for the price-sheet rescaling sweep."""
        return PriceSheet(
            classes=tuple(
                ActionClass(
                    name=c.name,
                    unit_price=c.unit_price * rho,
                    source=c.source + f" [rescaled x{rho}]",
                    item_price_multiplier=c.item_price_multiplier * rho,
                    commission=c.commission * rho,
                )
                for c in self.classes
            ),
            version=self.version + f"+rho{rho}",
        )
