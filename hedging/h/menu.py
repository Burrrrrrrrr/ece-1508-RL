"""Finite B-authority option menus on an as-of historical DecisionFrame."""

from dataclasses import dataclass, field
from itertools import permutations
import math
import numpy as np

from ..core import OrderIntent, preview
from .learning import MenuState


FAMILIES = (
    "hold",
    "delta_neutralise",
    "delta_positive",
    "delta_negative",
    "call_wing",
    "put_wing",
    "paired_wings",
    "auxiliary_reduce",
    "core_pair_reduce",
    "core_call_reduce",
    "core_put_reduce",
    "full_exit",
)
TIERS = (1 / 3, 2 / 3, 1.0)


@dataclass(frozen=True)
class MenuConfig:
    """Freeze from H training fold. Risk is one-percent-forward shock cash divided by E0."""

    delta_reference: float
    cost_scale: float
    tracking_weight: float = 1.0
    ridge: float = 1.0e-6
    improvement_tol: float = 1.0e-12

    def __post_init__(self):
        if (
            not all(
                math.isfinite(x) and x > 0
                for x in (self.delta_reference, self.cost_scale, self.tracking_weight, self.ridge)
            )
            or not math.isfinite(self.improvement_tol)
            or self.improvement_tol < 0
        ):
            raise ValueError("H requires positive frozen scales, tracking weight and ridge")

    @classmethod
    def from_training_handoffs(cls, frames, *, training_cutoff):
        """Engineering calibration from one mature initial frame per training request.

        Use median gross core Delta over E0 to retain a scale for neutral books.
        The cost scale is median one-way spread-plus-fee on a representative
        core-sized auxiliary buy, divided by E0; impact/funding remain exact in previews.
        """
        from ..core.frames import civil

        seen = set()
        risk = []
        cost = []
        cutoff = civil(training_cutoff)
        for f in frames:
            if f.request_id in seen:
                raise ValueError("One starting observation per training request is required")
            seen.add(f.request_id)
            part = f.metadata.get("partition")
            if not (part == "train" or (part is None and ":train:" in f.request_id)):
                raise ValueError("H calibration accepts training requests only")
            if not f.metadata.get("score_at") or civil(f.metadata["score_at"]) > cutoff:
                raise ValueError("Calibration sample crosses the training maturity cutoff")
            snap = f.assembled["snapshot"]
            legs = snap["legs"]
            core = [l for l in legs if l["role"] == "core" and l["quantity"]]
            if core and all(l.get("unit_risk") is not None and _known(l["unit_risk"][0]) for l in core):
                scale = sum(abs(l["quantity"] * float(l["unit_risk"][0])) for l in core)
                if scale > 0:
                    risk.append(scale)
            aux = [
                float(l["halfspread_cny"]) + float(l["buy_fee_cny"])
                for l in legs
                if l["role"] == "auxiliary"
                and _known(l.get("halfspread_cny"))
                and _known(l.get("buy_fee_cny"))
            ]
            if core and aux:
                scale = (
                    np.median(aux) * np.median([abs(l["quantity"]) for l in core]) / float(snap["E0"])
                )
                if scale > 0:
                    cost.append(scale)
        if not risk or not cost:
            raise ValueError("No positive H risk/cost training evidence to calibrate scales")
        return cls(float(np.median(risk)), float(np.median(cost)))


@dataclass
class Candidate:
    key: str
    family: str
    tier: float
    target_units: float
    units: int
    orders: tuple
    persistent: bool
    feasible: bool
    reason: str
    cost: float | None
    cash_change: float | None
    available_after: float | None
    margin_after: float | None
    reserve_after: float | None
    peak_cash: float | None
    risk: np.ndarray
    pool_risk: dict = field(default_factory=dict)
    aliases: list = field(default_factory=list)
    leg_features: tuple = ()

    @property
    def completion(self):
        return self.units / self.target_units if self.target_units > 0 else 0.0


def _risk(positions, legs):
    totals = {}
    for k, q in positions.items():
        if q == 0:
            continue
        leg = legs[k]
        v = leg.get("unit_risk")
        v = np.asarray(v if v is not None else [None] * 3, dtype=float)
        if v.shape != (3,):
            v = np.full(3, np.nan)
        pool = leg["pool_id"]
        totals[pool] = totals.get(pool, np.zeros(3)) + q * v
    return sum(totals.values(), np.zeros(3)), totals


def _known(value):
    return value is not None and math.isfinite(float(value))


def _order_key(order):
    return (order.contract_id, order.action, order.quantity)


@dataclass(frozen=True)
class DecisionMenu:
    candidates: tuple
    E0: float

    def encode(self, observation):
        rows = []
        for c in self.candidates:
            family = np.zeros(len(FAMILIES))
            family[FAMILIES.index(c.family)] = 1.0
            money = [
                c.cost,
                c.cash_change,
                c.available_after,
                c.margin_after,
                c.reserve_after,
                c.peak_cash,
            ]
            physical = [float(v) / self.E0 if _known(v) else np.nan for v in money]
            raw = np.asarray([*physical, *c.risk], float)
            mask = np.isfinite(raw)
            rows.append(
                np.r_[
                    family,
                    c.tier,
                    np.log1p(c.units),
                    np.log1p(c.target_units),
                    c.completion,
                    float(c.persistent),
                    np.where(mask, raw, 0.0),
                    mask,
                    c.leg_features,
                ]
            )
        return MenuState.encode(
            [c.key for c in self.candidates], observation, rows, [c.feasible for c in self.candidates]
        )


class HistoricalH:
    def __init__(self, config):
        self.config = config

    def decide(self, frame, observation, learner, *, deterministic=True, epsilon=0.1, **build_options):
        menu = self.build(frame, **build_options)
        state = menu.encode(observation)
        choice = learner.act(state, deterministic=deterministic, epsilon=epsilon)
        return menu.candidates[choice.index], state, choice

    def build(self, frame, *, initial_core_lineage_ids=None, exit_requested=False, forced=False):
        """Presolve on isolated account clones. Caller routes an existing exit to replay."""
        if exit_requested or forced or frame.intake.get("finance", {}).get("checked_risk_triggered"):
            raise ValueError("Persistent exit or common risk control owns this decision")
        return _Builder(frame, self.config, initial_core_lineage_ids).run()


class _Builder:
    def __init__(self, frame, cfg, core_history):
        self.frame, self.cfg = frame, cfg
        a = frame.assembled
        s = a["snapshot"]
        self.E0 = float(s["E0"])
        self.cash = float(s["cash"])
        self.available = float(a["baseline_available_cash_cny"])
        self.reserve = float(a["current_dynamic_reserve_cny"])
        self.margin = float(a["baseline_margin_cny"])
        self.legs = {str(v["contract_id"]): v for v in s["legs"]}
        self.meta = {str(v["contract_id"]): v for v in a.get("repricing_inputs", [])}
        for v in frame.intake.get("holds", []) + frame.intake.get("candidates", []):
            key = str(v["contract_id"])
            if key not in self.meta:
                self.meta[key] = {
                    "type": v.get("option_type"),
                    "strike": v.get("strike"),
                    "F": (v.get("risk") or {}).get("F"),
                    "multiplier": v.get("multiplier"),
                }
        self.pos = {k: int(v["quantity"]) for k, v in self.legs.items()}
        self.pre, self.pre_pool = _risk(self.pos, self.legs)
        self.core = [k for k in sorted(self.legs) if self.legs[k]["role"] == "core" and self.pos[k]]
        self.aux = [k for k in sorted(self.legs) if self.legs[k]["role"] == "auxiliary"]
        if core_history is None:
            core_history = frame.metadata.get(
                "initial_core_lineage_ids", frame.intake.get("initial_core_lineage_ids")
            )
        # Recovered starting positions with both original legs support the initial
        # decision. A single remaining core leg needs the saved excluded lineage.
        initial = (
            str(frame.intake.get("asof", "")) == str(frame.asof)
            and {self.typ(k) for k in self.core} == {"C", "P"}
            and all(not self.pos[k] for k in self.aux)
        )
        ex = set(map(str, core_history or ())) | {
            k for k in self.legs if self.legs[k]["role"] == "core"
        }
        permit = {
            str(x["contract_id"])
            for x in frame.intake.get("candidates", ())
            if x.get("action") == "buy_open" and x.get("direction_execution_ready") is True
        }
        permit.update(map(str, frame.intake.get("eligible_aux_ids", ())))
        self.new = (
            [
                k
                for k in self.aux
                if k in permit
                and k not in ex
                and self.side_ok(k, "buy")
                and self.meta.get(k, {}).get("type") in ("C", "P")
                and _known(self.meta[k].get("strike"))
            ]
            if self.core and (initial or core_history is not None)
            else []
        )
        self.hi = {
            k: max(0, int(math.floor(x))) if _known(x) else 0
            for k, x in zip(self.legs, a["bounds_lots"]["high"])
        }
        self.out = []
        self.unique = {}
        self.cache = {}
        self.key_counts = {}

    def typ(self, k):
        return self.meta.get(k, {}).get("type")

    def pool(self, k):
        return self.legs[k]["pool_id"]

    def strike(self, k):
        return float(self.meta[k]["strike"])

    def side_ok(self, k, side):
        l = self.legs[k]
        return (
            _known(l.get(side + "_fee_cny"))
            and _known(l.get(side + "_depth"))
            and float(l[side + "_depth"]) > 0
            and _known(l.get("halfspread_cny"))
            and _known(l.get("tick_cny"))
        )

    def record(
        self, family, tier, target, units, orders, valid, reason="", audit=None, peak=None, binding=""
    ):
        persistent = family == "full_exit"
        signature = (tuple(_order_key(o) for o in orders), persistent)
        key = f"{family}:{tier:.6f}:{binding}"
        if valid and signature in self.unique:
            self.unique[signature].aliases.append(key)
            return
        if orders:
            key += "|" + "|".join(f"{o.contract_id}:{o.action}:{o.quantity}" for o in orders)
        self.key_counts[key] = self.key_counts.get(key, 0) + 1
        if self.key_counts[key] > 1:
            key = f"{key}#{self.key_counts[key]}"
        post = dict(self.pos)
        for o in orders:
            post[o.contract_id] += o.quantity * (1 if o.action.startswith("buy") else -1)
        risk, pools = _risk(post, self.legs)
        current = family == "hold"
        c = Candidate(
            key,
            family,
            tier,
            float(target),
            int(units),
            orders,
            persistent,
            valid,
            reason,
            audit.cost_cny if audit else (0.0 if current else None),
            float(audit.cash_after) - self.cash if audit else (0.0 if current else None),
            audit.available_cash_after if audit else (self.available if current else None),
            audit.margin_after if audit else (self.margin if current else None),
            audit.reserve_after if audit else (self.reserve if current else None),
            peak,
            risk,
            pools,
        )
        # Two individual slots suffice for all ordinary templates. For full
        # exits the third slot summarizes any remaining legs in the chosen order.
        desc = []
        for o in orders:
            k = o.contract_id
            m = self.meta.get(k, {})
            f, strike = m.get("F"), m.get("strike")
            moneyness = (
                math.log(float(strike) / float(f))
                if _known(f) and _known(strike) and float(strike) > 0 and float(f) > 0
                else np.nan
            )
            unit = self.legs[k].get("unit_risk")
            rawleg = np.asarray([moneyness, *([None] * 3 if unit is None else unit)], float)
            good = np.isfinite(rawleg)
            desc.append(
                np.r_[
                    1.0,
                    self.typ(k) == "C",
                    self.typ(k) == "P",
                    k in self.core,
                    o.action == "buy_open",
                    o.action == "buy_close",
                    o.action == "sell_close",
                    np.log1p(o.quantity),
                    np.where(good, rawleg, 0.0),
                    good,
                ]
            )
        slots = [desc[j] if len(desc) > j else np.zeros(16) for j in range(2)]
        slots.append(np.mean(desc[2:], axis=0) if len(desc) > 2 else np.zeros(16))
        c.leg_features = tuple(np.r_[len(desc), *slots])
        self.out.append(c)
        if valid:
            self.unique[signature] = c

    def review(self, orders, disposal=False):
        key = (tuple(_order_key(o) for o in orders), disposal)
        if key not in self.cache:
            self.cache[key] = preview(self.frame, orders, close_only=disposal)
        return self.cache[key]

    def legal(self, sequence, budget=None, disposal=False):
        peak = 0.0
        for i in range(1, len(sequence) + 1):
            a = self.review(sequence[:i], disposal)
            if not a.feasible:
                return None, None, str(a.reason)
            peak = max(peak, self.available - float(a.available_cash_after))
            if budget is not None and peak > budget + 1.0e-8:
                return None, None, "tier_cash_budget"
        return a, peak, ""

    def sized(self, family, tier, binding, maximum, target, delta_change=None):
        bound = ",".join(k for k, _ in binding)
        if maximum < 1 or target <= 0:
            return
        for k, action in binding:
            if not self.side_ok(k, action.split("_")[0]):
                self.record(
                    family, tier, target, 0, (), False, "missing_executable_side", binding=bound
                )
                return
        new = any(action == "buy_open" for _, action in binding)
        budget = tier * max(self.available - self.reserve, 0.0) if new else None
        # Continuous convex problem over complete structure units. Its slope
        # is monotone for squared tracking, positive ridge and sqrt marginal impact.
        coeff = (
            delta_change / self.cfg.delta_reference
            if delta_change is not None
            else 1 / max(target, 1.0)
        )
        ref = target * coeff
        ridge = self.cfg.ridge / max(target, 1.0) ** 2

        def slope(y):
            friction = 0.0
            for k, action in binding:
                leg = self.legs[k]
                side = action.split("_")[0]
                depth = float(leg[side + "_depth"])
                excess = max(0.0, float(leg.get(side + "_consumed", 0)) + y - depth)
                friction += float(leg["halfspread_cny"]) + float(leg[side + "_fee_cny"])
                friction += float(leg["tick_cny"]) * math.sqrt(excess / depth)
            return (
                friction / (self.E0 * self.cfg.cost_scale)
                + 2 * self.cfg.tracking_weight * coeff * (coeff * y - ref)
                + 2 * ridge * y
            )

        low, high = 1.0, float(maximum)
        for _ in range(36):
            mid = (low + high) / 2
            if slope(mid) > 0:
                high = mid
            else:
                low = mid
        ideal = (low + high) / 2
        paths = (tuple(binding),) if len(binding) == 1 else permutations(binding)
        best = None
        reason = "no_funded_integer_repair"
        for order in paths:

            def trial(y):
                nonlocal reason
                if (
                    delta_change is not None
                    and abs((y - target) * delta_change)
                    >= abs(target * delta_change) - self.cfg.improvement_tol
                ):
                    reason = "delta_target_not_improved"
                    return None
                seq = tuple(OrderIntent(k, a, y) for k, a in order)
                audit, peak, cause = self.legal(seq, budget)
                if audit is None:
                    reason = cause
                    return None
                obj = (
                    float(audit.cost_cny) / (self.E0 * self.cfg.cost_scale)
                    + self.cfg.tracking_weight * (coeff * y - ref) ** 2
                    + ridge * y * y
                )
                return ((obj, peak, tuple(k for k, _ in order), y), y, seq, audit, peak)

            upper = min(maximum, max(1, math.ceil(ideal)))
            probes = {1, max(1, math.floor(ideal)), upper}
            # For the ordinary permission envelope, opening cash and cost are
            # monotone for a fixed order. All retained integer plans get audited.
            if upper > 1 and trial(upper) is None:
                lo, hi = 1, upper - 1
                while lo <= hi:
                    m = (lo + hi) // 2
                    if trial(m) is not None:
                        lo = m + 1
                    else:
                        hi = m - 1
                probes.add(max(1, hi))
            for y in sorted(probes):
                item = trial(y)
                if item is not None and (best is None or item[0] < best[0]):
                    best = item
        if best is None:
            self.record(family, tier, target, 0, (), False, reason, binding=bound)
        else:
            _, q, seq, audit, peak = best
            self.record(family, tier, target, q, seq, True, audit=audit, peak=peak, binding=bound)

    def outside(self, k, short):
        return (
            self.pool(k) == self.pool(short)
            and self.typ(k) == self.typ(short)
            and (
                self.strike(k) > self.strike(short)
                if self.typ(k) == "C"
                else self.strike(k) < self.strike(short)
            )
        )

    def protective(self):
        shorts = [
            k for k in self.core if self.pos[k] < 0 and _known(self.meta.get(k, {}).get("strike"))
        ]
        remain = {k: -self.pos[k] for k in shorts}
        allocated = {
            k: max(0, self.pos[k]) for k in self.aux if _known(self.meta.get(k, {}).get("strike"))
        }
        for k in sorted(
            shorts,
            key=lambda k: (
                self.pool(k),
                self.typ(k),
                (-1 if self.typ(k) == "C" else 1) * self.strike(k),
                k,
            ),
        ):
            for aux in sorted(
                (a for a in allocated if self.outside(a, k)),
                key=lambda a: (abs(self.strike(a) - self.strike(k)), a),
            ):
                n = min(remain[k], allocated[aux])
                remain[k] -= n
                allocated[aux] -= n
        wings = {
            k: sorted(
                (a for a in self.new if self.outside(a, k)),
                key=lambda a: (abs(self.strike(a) - self.strike(k)), a),
            )[:2]
            for k in shorts
        }
        for k, n in remain.items():
            for w in wings[k]:
                self.counted(
                    "call_wing" if self.typ(k) == "C" else "put_wing",
                    [(w, "buy_open")],
                    n,
                    self.hi.get(w, 0),
                )
        for c, p in self.pairs(shorts):
            for wc, wp in zip(wings[c], wings[p]):
                self.counted(
                    "paired_wings",
                    [(wc, "buy_open"), (wp, "buy_open")],
                    min(remain[c], remain[p]),
                    min(self.hi.get(wc, 0), self.hi.get(wp, 0)),
                )

    def pairs(self, ids):
        for c in ids:
            for p in ids:
                if (
                    self.typ(c) == "C"
                    and self.typ(p) == "P"
                    and self.pool(c) == self.pool(p)
                    and self.meta[c].get("multiplier") == self.meta[p].get("multiplier")
                    and self.pos[c] * self.pos[p] > 0
                ):
                    yield c, p

    def counted(self, name, binding, n, cap=None):
        for tier in TIERS:
            self.sized(name, tier, binding, min(n, cap) if cap is not None else n, math.ceil(tier * n))

    def directions(self):
        now = self.pre[0]
        if not np.isfinite(now):
            return
        for pool in sorted({self.pool(k) for k in self.core}):
            for typ in ("C", "P"):
                choices = [
                    k
                    for k in self.new
                    if self.pool(k) == pool
                    and self.typ(k) == typ
                    and _known(self.meta[k].get("F"))
                    and float(self.meta[k]["F"]) > 0
                    and self.strike(k) > 0
                    and self.legs[k].get("unit_risk") is not None
                    and _known(self.legs[k]["unit_risk"][0])
                ]
                choices.sort(
                    key=lambda k: (
                        abs(math.log(self.strike(k) / float(self.meta[k]["F"]))),
                        self.strike(k),
                        k,
                    )
                )
                for k in choices[:3]:
                    d = float(self.legs[k]["unit_risk"][0])
                    for b in TIERS:
                        for name, t in (
                            ("delta_neutralise", (1 - b) * now),
                            ("delta_positive", b * self.cfg.delta_reference),
                            ("delta_negative", -b * self.cfg.delta_reference),
                        ):
                            if d and (t - now) / d > 0:
                                self.sized(
                                    name, b, [(k, "buy_open")], self.hi.get(k, 0), (t - now) / d, d
                                )

    def run(self):
        self.record("hold", 0, 0, 0, (), True, peak=0.0)
        self.directions()
        self.protective()
        held = sorted(k for k in self.pos if self.pos[k])
        close = lambda k: "buy_close" if self.pos[k] < 0 else "sell_close"
        closeable = lambda k: min(abs(self.pos[k]), int(self.legs[k]["closeable"] or 0))
        for k in held:
            if k in self.core and self.typ(k) not in ("C", "P"):
                continue
            name = (
                ("core_call_reduce" if self.typ(k) == "C" else "core_put_reduce")
                if k in self.core
                else "auxiliary_reduce"
            )
            self.counted(name, [(k, close(k))], closeable(k))
        for c, p in self.pairs(self.core):
            self.counted(
                "core_pair_reduce", [(c, close(c)), (p, close(p))], min(closeable(c), closeable(p))
            )
        self.exit(held, close, closeable)
        return DecisionMenu(tuple(self.out), self.E0)

    def exit(self, held, close, closeable):
        n = sum(abs(self.pos[k]) for k in held)
        if not n:
            return
        reason = "inventory_not_closeable"
        seq = ()
        if all(closeable(k) == abs(self.pos[k]) for k in held):
            remaining = list(held)
            while remaining:
                legal = []
                for k in remaining:
                    # A protection wing may be needed until its compatible short closes.
                    if (
                        k in self.aux
                        and self.pos[k] > 0
                        and any(
                            self.pos[s] < 0
                            and s in self.core
                            and self.pool(k) == self.pool(s)
                            and self.typ(k) == self.typ(s)
                            and (
                                not _known(self.meta.get(k, {}).get("strike"))
                                or not _known(self.meta.get(s, {}).get("strike"))
                                or self.outside(k, s)
                            )
                            for s in remaining
                        )
                    ):
                        continue
                    trial = seq + (OrderIntent(k, close(k), abs(self.pos[k])),)
                    audit, peak, reason = self.legal(trial, disposal=True)
                    if audit is not None:
                        legal.append((peak, self.pos[k] >= 0, k, trial, audit))
                if not legal:
                    break
                peak, _, k, seq, audit = min(legal, key=lambda x: x[:3])
                remaining.remove(k)
            if not remaining:
                self.record("full_exit", 1.0, n, n, seq, True, audit=audit, peak=peak)
                return
        self.record("full_exit", 1.0, n, 0, (), False, reason or "exit_dependency_unresolved")
