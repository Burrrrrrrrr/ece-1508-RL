"""Reversible copy/storage optimization for the existing option account engine.

All financial methods are inherited. Internal deepcopy starts with an empty
shadow trace and shares immutable market/rule objects and terminal orders;
engine-mutable financial fields are independent. Original account trace remains
complete. This is an engine shadow operation, not an archival clone API.
"""

from copy import copy, deepcopy
from .option_account import OptionAccount


class ReplayAccount(OptionAccount):
    """Same economics, bounded executable-book consumption, cheap shadow copies."""

    def _consumption_keys_still_reachable(self):
        keys = set()
        for cid, q in self.quotes.items():
            keys.add((cid, "buy", q.tick_id))
            keys.add((cid, "sell", q.tick_id))
        for (cid, side), q in self.cost_anchors.items():
            keys.add((cid, side, q.tick_id))
        return keys

    def _prune_unreachable_consumption(self):
        keep = self._consumption_keys_still_reachable()
        self.consumed = {k: v for k, v in self.consumed.items() if k in keep}

    def update_quote(self, quote):
        # Internal shadows normally never receive quotes. Copy on write also
        # protects the original if a caller explicitly advances a shadow later.
        if getattr(self, "_shared_market_dictionaries", False):
            self.quotes = dict(self.quotes)
            self.anchors = dict(self.anchors)
            self.cost_anchors = dict(self.cost_anchors)
            self.seen_ticks = dict(self.seen_ticks)
            self._shared_market_dictionaries = False
        super().update_quote(quote)
        # An old raw ID is rejected/ignored by the original seen_ticks logic;
        # it can never become the executable current book again. Keep stale
        # cost anchors, since residual scoring may still need their consumption.
        self._prune_unreachable_consumption()

    def __deepcopy__(self, memo):
        existing = memo.get(id(self))
        if existing is not None:
            return existing
        other = type(self).__new__(type(self))
        memo[id(self)] = other
        shared = {
            "contracts",
            "fee_model",
            "margin_model",
            "quotes",
            "anchors",
            "cost_anchors",
            "seen_ticks",
        }
        scalars = {
            "initial_capital",
            "cash",
            "fee_payable",
            "product",
            "now",
            "session",
            "market_open",
            "risk_triggered",
            "total_fees",
            "total_impact",
            "_sequence",
        }
        for name, value in self.__dict__.items():
            if name in shared or name in scalars:
                setattr(other, name, value)
            elif name == "trace":
                setattr(other, name, [])
            elif name == "positions":
                setattr(other, name, {key: copy(item) for key, item in value.items()})
            elif name == "orders":
                # Engine mutation sites all require status == pending. Terminal
                # objects remain read-only historical evidence; keep every ID in
                # an independent dictionary, copying only orders still mutable.
                setattr(
                    other,
                    name,
                    {
                        key: item if item.status in {"filled", "cancelled"} else copy(item)
                        for key, item in value.items()
                    },
                )
            elif name in {"registrations", "external_fee_events"}:
                setattr(other, name, dict(value))  # Frozen dataclasses, never modified in-place.
            elif name == "consumed":
                keep = self._consumption_keys_still_reachable()
                setattr(other, name, {key: item for key, item in value.items() if key in keep})
            elif name == "_shared_market_dictionaries":
                continue
            else:
                setattr(other, name, deepcopy(value, memo))
        other._shared_market_dictionaries = True
        return other
