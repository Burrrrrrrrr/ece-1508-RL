"""Historical per-core cover, including still-pending shorts and core sales."""

from decimal import Decimal as D
from .option_account import Position, Rejected
from .replay_account import ReplayAccount


def _historical_match(a, cid, rule):
    core = a.contracts.get(rule["core_id"])
    aux = a.contracts.get(cid)
    if core is None or aux is None:
        return False
    # A later unverified adjustment invalidates opening permission. Reductions
    # are allowed even when the original cover evidence has become uncertain.
    return (
        core.expiry == aux.expiry == rule["expiry"]
        and core.multiplier == aux.multiplier == D(rule["multiplier"])
        and core.option_type == aux.option_type == rule["option_type"]
        and core.strike == D(rule["core_strike"])
        and aux.strike == D(rule["aux_strike"])
    )


def assert_coverage(a, positions=None, *, include_pending=False, skip_order=None):
    positions = a.positions if positions is None else positions
    rules = getattr(a, "covered_aux_rules", {})
    used = {}
    available = {}
    for cid, r in rules.items():
        core = r["core_id"]
        available[core] = positions.get(core, Position()).long
        used[core] = used.get(core, 0) + positions.get(cid, Position()).short
    if include_pending:
        for oid, o in a.orders.items():
            if oid == skip_order or o.status != "pending":
                continue
            if o.action == "sell_open" and o.contract_id in rules:
                core = rules[o.contract_id]["core_id"]
                used[core] = used.get(core, 0) + o.remaining
            elif o.action == "sell_close" and o.contract_id in available:
                available[o.contract_id] -= o.remaining
    if any(used.get(core, 0) > n for core, n in available.items()):
        raise Rejected(
            "covered auxiliary short exceeds remaining actual core cover including reserved orders"
        )
    return dict(used=used, available=available)


class _CoverageGuard:
    def _positions_after(self, cid, action, quantity):
        result = super()._positions_after(cid, action, quantity)
        rules = getattr(self, "covered_aux_rules", {})
        if action == "sell_open":
            if (
                cid not in rules
                or not rules[cid].get("new_open_admitted", True)
                or not _historical_match(self, cid, rules[cid])
            ):
                raise Rejected("new covered short lacks current compatible historical cover")
            if result[cid].long:
                raise Rejected("covered short cannot cross an auxiliary long or core ID")
            if getattr(self, "exit_latched", False):
                raise Rejected("Exit already activated")
        assert_coverage(self, result)
        return result

    def submit(self, order_id, cid, action, quantity, **kwargs):
        # Reserve the entire new request against existing unfilled requests.
        # The original monetary checks independently admit/reduce its quantity.
        result = super()._positions_after(cid, action, quantity)
        assert_coverage(self, result, include_pending=True)
        return super().submit(order_id, cid, action, quantity, **kwargs)


class GuardedAccount(_CoverageGuard, ReplayAccount):
    """Historical ledger with coverage checks at submission and on every fill."""
