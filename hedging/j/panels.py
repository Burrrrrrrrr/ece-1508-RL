"""Read existing fixed-35 C6 market artifacts at ONE causal publication slot.

This bridge never computes new features, fits parameters, generates candidates,
or reads raw ticks. Caller identities and exact account terms remain authoritative.
Dates outside the registered C6 panel are explicitly not_computed. The adapter
does not silently carry a different product-date's artifact across a missing day.
"""

from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
import json
import math
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

VERSION = "HD-C7-4-EXISTING-MARKET-v1"
DAY_NS = 86400 * 10**9
KEY = ("product_id", "trade_date", "contract_id", "asof_ns")
RV_NAMES = (
    "return_15_bp",
    "return_60_bp",
    "log_intensity_15",
    "log_intensity_60",
    "downside_share_15",
    "downside_share_60",
    "background_1",
    "background_5",
    "background_22",
    "reopening_AM_bp",
    "reopening_PM_bp",
)
RV_COVERAGES = ("15", "60", "days_5", "days_22")
RV_SOURCE_COVERAGES = ("w15_coverage", "w60_coverage", "b5_coverage", "b22_coverage")
SURFACE_NAMES = ("tau", "level", "skew", "curvature")
META_FIELDS = (
    "product_id",
    "contract_id",
    "K",
    "strike",
    "multiplier",
    "tick_size",
    "pool_id",
    "pool_kind",
    "option_type",
    "terms_version_id",
    "compatibility_valid",
    "numeric_terms_visible_from_ns",
    "effective_from_ns",
    "known_member_from_ns",
    "expiry_date",
    "expiry_anchor_ns",
    "settlement_basis",
    "deliverable_mapping",
    "adjustment_series",
    "pool_effective_epoch",
)
LINEAGE_FIELDS = (
    "source_time_ns",
    "selection_cutoff_ns",
    "source_key",
    "source_id",
    "source_regime",
    "source_members_json",
    "c3_history_target_ns",
    "c3_current_source_time_ns",
    "c3_history_source_time_ns",
    "c3_history_segment_id",
    "c3_input_status",
    "ofi_60_window_left_ns",
    "ofi_60_window_right_ns",
    "ofi_60_last_source_time_ns",
)
POOL_LINEAGE_FIELDS = (
    "pool_quote_source_min_ns",
    "pool_quote_source_max_ns",
    "local_neighbor_ids_json",
    "spread_peer_ids_json",
    "depth_peer_ids_json",
)
REFERENCE_CLOCKS = ("09:31:01", "10:30:01", "13:01:01", "14:50:01", "15:00:01")


def civil_ns(value):
    """Exact Shanghai civil nanoseconds, consistent with accepted C6 panels."""
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    if isinstance(value, datetime):
        if value.tzinfo is not None:
            value = value.astimezone(timezone(timedelta(hours=8))).replace(tzinfo=None)
        d = value - datetime(1970, 1, 1)
        return (d.days * 86400 + d.seconds) * 10**9 + d.microseconds * 1000
    if isinstance(value, bool) or value is None:
        raise ValueError("exact decision nanoseconds required")
    integer = int(value)
    if integer != value:
        raise ValueError("fractional decision nanoseconds")
    return integer


def civil_day(value):
    return (datetime(1970, 1, 1) + timedelta(days=value // DAY_NS)).date().isoformat()


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _equal_number(a, b):
    try:
        return Decimal(str(a)) == Decimal(str(b))
    except (InvalidOperation, ValueError):
        return False


def _rows_at(table, slot):
    if table is None:
        return []
    return table.filter(pc.equal(table["asof_ns"], pa.scalar(slot, pa.int64()))).to_pylist()


def _indexed(rows, key):
    result = {}
    for row in rows:
        k = str(row[key])
        if k in result:
            raise ValueError(f"duplicate exact-slot {key}: {k}")
        result[k] = row
    return result


class ExistingMarketProvider:
    """Bounded day cache of saved C6 tensors and their original evidence tables."""

    def _paths(self, day):
        stem = day["stem"]
        paths = {
            kind: self.c6 / kind / (stem + ".parquet")
            for kind in (
                "contract_tensor",
                "contract_values",
                "pool_tensor",
                "pool_values",
                "market_rv",
            )
        }
        paths.update(
            metadata_action=self.c5 / "panel" / (stem + ".parquet"),
            chain_lineage=self.c5 / "comparisons" / (stem + ".parquet"),
            surface_lineage=self.b2 / (stem + ".parquet"),
            rv_raw=self.rv_path,
        )
        return paths

    @staticmethod
    def _read(path, *, columns=None, filters=None):
        if not path.is_file():
            return None
        return pq.read_table(path, columns=columns, filters=filters)

    def _load_day(self, product, day):
        key = (product, day)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        descriptor = self.days[key]
        paths = self._paths(descriptor)
        tables = {
            name: self._read(paths[name])
            for name in (
                "contract_tensor",
                "contract_values",
                "pool_tensor",
                "pool_values",
                "market_rv",
            )
        }
        mpath = paths["metadata_action"]
        if mpath.is_file():
            names = pq.ParquetFile(mpath).schema_arrow.names
            wanted = set(
                KEY
                + META_FIELDS
                + LINEAGE_FIELDS
                + (
                    "segment_id",
                    "closed_segment_observation",
                    "input_status",
                    "reasons_json",
                    "c5_target_member",
                )
            )
            columns = [n for n in names if n in wanted or n.startswith(("action_", "buy_", "sell_"))]
            tables["metadata_action"] = self._read(mpath, columns=columns)
        else:
            tables["metadata_action"] = None
        tables["chain_lineage"] = self._read(
            paths["chain_lineage"], filters=[("comparison", "=", "age300_r010")]
        )
        surface = self._read(
            paths["surface_lineage"],
            filters=[("age_limit_seconds", "=", 60), ("a", "=", 0.025), ("layer", "=", "research")],
        )
        if surface is not None:
            surface = surface.append_column(
                "asof_ns", pa.array([civil_ns(v) for v in surface["asof"].to_pylist()], pa.int64())
            )
        tables["surface_lineage"] = surface
        rv = self._read(
            self.rv_path,
            filters=[("product_id", "=", product), ("trade_date", "=", date.fromisoformat(day))],
        )
        if rv is not None:
            rv = rv.append_column(
                "asof_ns", pa.array([civil_ns(v) for v in rv["as_of"].to_pylist()], pa.int64())
            )
        tables["rv_raw"] = rv
        # Publication grid is saved C6 slot identity, independent of feature validity.
        grid = (
            tables["contract_tensor"] if tables["contract_tensor"] is not None else tables["market_rv"]
        )
        slots = sorted(set(grid["asof_ns"].to_pylist())) if grid is not None else []
        for name, table in tables.items():
            if table is None or name == "chain_lineage":
                continue
            if "product_id" in table.column_names and set(map(str, table["product_id"].to_pylist())) - {
                product
            }:
                raise ValueError(f"{name} has wrong product binding")
            if "trade_date" in table.column_names and set(map(str, table["trade_date"].to_pylist())) - {
                day
            }:
                raise ValueError(f"{name} has wrong date binding")
        result = {"tables": tables, "paths": paths, "slots": slots, "descriptor": descriptor}
        self._cache[key] = result
        while len(self._cache) > self.cache_days:
            self._cache.popitem(last=False)
        return result

    def _source_metadata(self, row, slot):
        meta = {k: deepcopy(row.get(k)) for k in META_FIELDS}
        basis = str(meta.get("settlement_basis", ""))
        if basis.startswith("etf_physical"):
            meta.update(price_unit="cny_per_underlying_unit", settlement_kind="physical")
        elif "index" in basis or "cash" in basis:
            meta.update(price_unit="index_points", settlement_kind="cash")
        for key in ("numeric_terms_visible_from_ns", "effective_from_ns"):
            if meta.get(key) is None or int(meta[key]) > slot:
                return meta, f"{key}_unknown_or_after_slot"
        if not meta.get("compatibility_valid"):
            return meta, "source_terms_not_compatible"
        return meta, None

    @staticmethod
    def _bind_metadata(source, external):
        """Return original exact account numbers plus only proven compatible context."""
        if external is None:
            return deepcopy(source), None
        expected = deepcopy(external)
        if expected.get("compatibility_valid") is False:
            return expected, "caller_terms_not_compatible"
        aliases = {
            "product_id": ("product_id", "product"),
            "contract_id": ("contract_id",),
            "terms_version_id": ("terms_version_id",),
            "option_type": ("option_type",),
            "expiry_date": ("expiry_date", "expiry"),
            "K": ("strike", "K"),
            "multiplier": ("multiplier",),
            "tick_size": ("tick_size",),
        }
        for field, names in aliases.items():
            present = [expected[n] for n in names if expected.get(n) is not None]
            if not present or source.get(field) is None:
                return expected, f"{field}_binding_unknown"
            for value in present:
                equal = (
                    _equal_number(value, source[field])
                    if field in ("K", "multiplier", "tick_size")
                    else str(value) == str(source[field])
                )
                if not equal:
                    return expected, f"{field}_binding_mismatch"
        for field in (
            "pool_id",
            "pool_kind",
            "deliverable_mapping",
            "adjustment_series",
            "pool_effective_epoch",
        ):
            if expected.get(field) is not None and str(expected[field]) != str(source.get(field)):
                return expected, f"{field}_binding_mismatch"
        for field in ("price_unit", "settlement_kind", "settlement_basis"):
            # Empty optional categories are unknown, not a competing unit claim.
            if expected.get(field) not in (None, ""):
                if source.get(field) in (None, ""):
                    return expected, f"{field}_binding_unknown"
                if str(expected[field]) != str(source[field]):
                    return expected, f"{field}_binding_mismatch"
        for field in (
            "known_at_ns",
            "published_ns",
            "numeric_terms_visible_from_ns",
            "effective_from_ns",
        ):
            # The caller's declared visibility is validated later against the selected slot.
            if expected.get(field) is not None and civil_ns(expected[field]) < 0:
                return expected, f"{field}_binding_invalid"
        # Never replace an external numeric/identity value, including Decimal values.
        for key, value in source.items():
            if key not in expected or expected[key] is None:
                if key not in ("K", "strike", "multiplier", "tick_size"):
                    expected[key] = deepcopy(value)
        return expected, None

    def get_snapshot(self, product_id, decision_ns, contract_ids=(), metadata=None):
        product, decision = str(product_id), civil_ns(decision_ns)
        day = civil_day(decision)
        ids = sorted(set(map(str, contract_ids)))
        external = None if metadata is None else {str(k): deepcopy(v) for k, v in metadata.items()}
        result = {
            "snapshots": [],
            "metadata": {} if external is None else deepcopy(external),
            "coverage": {
                "version": VERSION,
                "product_id": product,
                "trade_date": day,
                "decision_ns": decision,
                "requested_contract_ids": ids,
                "status": "not_computed",
                "selected_slot_ns": None,
                "publication_proxy": "saved_C6_asof_equals_published",
                "raw_supplier_arrival_time_recovered": False,
                "contracts": {},
                "components": {},
                "candidate_generation": False,
                "cross_date_fallback": False,
            },
        }
        coverage = result["coverage"]
        if (product, day) not in self.days:
            coverage["reason"] = "product_date_not_in_existing_fixed35_panel"
            return result
        loaded = self._load_day(product, day)
        tables, paths = loaded["tables"], loaded["paths"]
        coverage["source_paths"] = {k: str(v) for k, v in paths.items()}
        coverage["source_files"] = {
            k: "available" if v is not None else "source_missing" for k, v in tables.items()
        }
        if not loaded["slots"]:
            coverage.update(status="source_missing", reason="no_existing_common_slot_identity_source")
            return result
        eligible = [s for s in loaded["slots"] if s <= decision]
        if not eligible:
            coverage.update(status="not_yet_published", reason="no_saved_slot_at_or_before_decision")
            return result
        slot = max(eligible)
        coverage.update(
            status="available", selected_slot_ns=slot, snapshot_lag_seconds=(decision - slot) / 1e9
        )
        current = {k: _rows_at(v, slot) for k, v in tables.items() if k != "chain_lineage"}
        tensor = _indexed(current["contract_tensor"], "contract_id")
        raw = _indexed(current["contract_values"], "contract_id")
        meta_rows = _indexed(current["metadata_action"], "contract_id")
        chain = (
            _indexed(tables["chain_lineage"].to_pylist(), "request_id")
            if tables["chain_lineage"] is not None
            else {}
        )
        pool_rows = _indexed(current["pool_values"], "pool_id")
        pool_tensor = _indexed(current["pool_tensor"], "pool_id")
        surface_rows = _indexed(current["surface_lineage"], "pool_id")
        slot_source = next(iter(tensor.values()), next(iter(meta_rows.values()), None))
        if slot_source is None:
            coverage.update(
                status="binding_missing", reason="selected_common_slot_has_no_contract_identity_row"
            )
            return result
        snapshot = {
            "product_id": product,
            "asof_ns": slot,
            "published_ns": slot,
            "segment_id": slot_source["segment_id"],
            "closed_segment_observation": bool(slot_source["closed_segment_observation"]),
            "contracts": {},
            "pools": {},
            "source_provenance": {
                "version": VERSION,
                "source_paths": deepcopy(coverage["source_paths"]),
                "publication_rule": "existing_research_proxy_asof_equals_published",
                "supplier_arrival_time_recovered": False,
                "new_features_computed": False,
            },
        }
        for cid in ids:
            diag = {"status": "available", "natural_missing": {}, "components": {}}
            coverage["contracts"][cid] = diag
            tr, rr, mr = tensor.get(cid), raw.get(cid), meta_rows.get(cid)
            if mr is None:
                diag.update(
                    status="source_missing" if tables["metadata_action"] is None else "binding_missing",
                    reason=(
                        "metadata_file_missing"
                        if tables["metadata_action"] is None
                        else "contract_absent_at_exact_slot"
                    ),
                )
                continue
            source_meta, error = self._source_metadata(mr, slot)
            supplied = None if external is None else external.get(cid)
            if external is not None and supplied is None:
                error = "caller_contract_terms_missing"
            bound, binding_error = self._bind_metadata(source_meta, supplied)
            error = error or binding_error
            if not error and supplied is not None:
                for key in (
                    "known_at_ns",
                    "published_ns",
                    "numeric_terms_visible_from_ns",
                    "effective_from_ns",
                ):
                    if supplied.get(key) is not None and civil_ns(supplied[key]) > slot:
                        error = f"caller_{key}_after_selected_slot"
            if error:
                diag.update(status="binding_missing", reason=error)
                continue
            result["metadata"][cid] = bound
            row = {
                "asof_ns": slot,
                "published_ns": slot,
                "pool_id": source_meta["pool_id"],
                "terms_version_id": source_meta["terms_version_id"],
            }
            for name, record in (("contract_tensor", tr), ("contract_values", rr)):
                if record is not None and (
                    str(record.get("terms_version_id")) != str(source_meta["terms_version_id"])
                    or str(record.get("pool_id")) != str(source_meta["pool_id"])
                ):
                    raise ValueError(f"{name} exact terms/pool mismatch for {cid}")
            lineage = {k: deepcopy((rr or {}).get(k, mr.get(k))) for k in LINEAGE_FIELDS}
            variant = chain.get(str(mr.get("request_id")))
            lineage.update({k: deepcopy((variant or {}).get(k)) for k in POOL_LINEAGE_FIELDS})
            for name, time_value in lineage.items():
                if name.endswith("_ns") and time_value is not None and int(time_value) > slot:
                    raise ValueError(f"future market source {name} for {cid}")
            if tr is None:
                diag["components"]["micro"] = (
                    "source_missing" if tables["contract_tensor"] is None else "binding_missing"
                )
            else:
                row["micro"] = {
                    "asof_ns": slot,
                    "published_ns": slot,
                    "source_time_ns": mr.get("source_time_ns"),
                    "selection_cutoff_ns": mr.get("selection_cutoff_ns"),
                    "names": list(self.micro_names),
                    "values": [tr[n] for n in self.micro_names],
                    "source_lineage": deepcopy(lineage),
                    "source_path": str(paths["contract_tensor"]),
                    "inherited_profile": "M3",
                    "profile_selection_not_frozen_for_RL": True,
                }
                diag["components"]["micro"] = "available"
                diag["natural_missing"]["micro"] = [
                    n for n in self.micro_names if n.endswith("_valid") and not tr[n]
                ]
            if rr is None:
                diag["components"]["iv_risk"] = (
                    "source_missing" if tables["contract_values"] is None else "binding_missing"
                )
            else:
                risk = {k[3:]: deepcopy(v) for k, v in rr.items() if k.startswith("a5_")}
                if risk.get("source_time_ns") is not None and risk["source_time_ns"] > slot:
                    raise ValueError("future A5 source")
                risk.update(
                    asof_ns=slot,
                    published_ns=slot,
                    source_path=str(paths["contract_values"]),
                    original_engine="A5/B1 saved formal 60-second columns; no recomputation",
                )
                row["iv_risk"] = risk
                diag["components"]["iv_risk"] = "available"
                diag["natural_missing"]["iv_risk"] = {
                    k: risk.get(k) is None
                    for k in (
                        "F_formal",
                        "formal_mid_iv",
                        "formal_delta_f",
                        "formal_gamma_f",
                        "formal_vega_raw",
                    )
                }
                diag["natural_missing"]["research_unavailable_reason"] = risk.get(
                    "research_unavailable_reason"
                )
            action = {
                k: deepcopy(v) for k, v in mr.items() if k.startswith(("action_", "buy_", "sell_"))
            }
            action.update(
                asof_ns=slot,
                published_ns=slot,
                source_time_ns=mr.get("source_time_ns"),
                selection_cutoff_ns=mr.get("selection_cutoff_ns"),
                source_path=str(paths["metadata_action"]),
            )
            row["action_context"] = action
            row["source_lineage"] = lineage
            diag["components"]["action_context"] = "available"
            diag["source_observation_status"] = mr.get("input_status")
            diag["source_reasons_json"] = mr.get("reasons_json")
            diag["pool_id"] = source_meta["pool_id"]
            snapshot["contracts"][cid] = row
        pool_ids = sorted(
            {r["pool_id"] for r in snapshot["contracts"].values() if r["pool_id"] is not None}
        )
        for pid in pool_ids:
            pv, pt, sv = pool_rows.get(pid), pool_tensor.get(pid), surface_rows.get(pid)
            pool = {"asof_ns": slot, "published_ns": slot}
            pdg = {"status": "available", "natural_missing": {}, "components": {}}
            coverage["components"]["pool:" + pid] = pdg
            if pv is None:
                pdg.update(
                    status="source_missing" if tables["pool_values"] is None else "binding_missing",
                    reason="pool_absent_at_exact_slot",
                )
                continue
            if pt is not None:
                member_rows = [r for r in meta_rows.values() if str(r.get("pool_id")) == pid]
                member_lineage = [
                    {
                        k: chain.get(str(r.get("request_id")), {}).get(k)
                        for k in ("pool_quote_source_min_ns", "pool_quote_source_max_ns")
                    }
                    for r in member_rows
                ]
                known_source_times = [x for r in member_lineage for x in r.values() if x is not None]
                if any(x > slot for x in known_source_times):
                    raise ValueError("future pool chain source")
                pool["micro"] = {
                    "asof_ns": slot,
                    "published_ns": slot,
                    "names": list(self.pool_names),
                    "values": [pt[n] for n in self.pool_names],
                    "source_path": str(paths["pool_tensor"]),
                    "membership_scope": pv.get("source_membership"),
                    "selection_cutoff_ns": slot,
                    "source_time_ns": max(known_source_times) if known_source_times else None,
                    "source_min_ns": min(known_source_times) if known_source_times else None,
                    "source_timestamp_detail": "saved_C5_age300_r010_pool_quote_bounds",
                }
                pdg["components"]["micro"] = "available"
            else:
                pdg["components"]["micro"] = (
                    "source_missing" if tables["pool_tensor"] is None else "binding_missing"
                )
            surface = {k: pv.get(k) for f in SURFACE_NAMES for k in (f, f + "_valid")}
            selected_nodes = (
                json.loads(sv.get("selected_node_lineage_json") or "[]") if sv is not None else None
            )
            for node in selected_nodes or ():
                if node.get("source_time_ns") is not None and node["source_time_ns"] > slot:
                    raise ValueError("future source in surface node lineage")
            surface.update(
                asof_ns=slot,
                published_ns=slot,
                selection_cutoff_ns=slot,
                source_path=str(paths["pool_values"]),
                selected_node_lineage=selected_nodes,
                source_timestamp_detail=(
                    "saved_B2_nodes" if selected_nodes is not None else "lineage_source_missing"
                ),
            )
            if sv is not None:
                surface["failure_reasons"] = {
                    f: sv.get(f + "_reason") for f in ("level", "skew", "curvature")
                }
            pool["surface"] = surface
            pdg["components"]["surface"] = "available"
            pdg["natural_missing"]["surface"] = [
                f for f in SURFACE_NAMES if not surface.get(f + "_valid")
            ]
            snapshot["pools"][pid] = pool
        rvrows = current["rv_raw"]
        if len(rvrows) > 1:
            raise ValueError("duplicate exact-slot product RV")
        if rvrows:
            rv = rvrows[0]
            snapshot["rv"] = {
                "asof_ns": slot,
                "published_ns": slot,
                "selection_cutoff_ns": slot,
                "source_time_ns": None,
                "source_timestamp_detail": "individual_minute_sources_not_materialized_in_saved_summary",
                "source_path": str(self.rv_path),
                "source_as_of": clean(rv["as_of"]),
                "observation": {
                    "names": list(RV_NAMES),
                    "values": [rv[n] if rv[n + "_available"] else 0 for n in RV_NAMES],
                    "masks": [bool(rv[n + "_available"]) for n in RV_NAMES],
                    "coverage_names": list(RV_COVERAGES),
                    "coverage_values": [rv[n] for n in RV_SOURCE_COVERAGES],
                },
                "failure_reasons": {k: v for k, v in rv.items() if k.endswith(("_reason", "_reasons"))},
            }
            coverage["components"]["rv"] = {
                "status": "available",
                "natural_missing": [n for n in RV_NAMES if not rv[n + "_available"]],
            }
        else:
            coverage["components"]["rv"] = {
                "status": "source_missing" if tables["rv_raw"] is None else "binding_missing",
                "reason": "rv_absent_at_exact_common_slot",
            }
        result["snapshots"] = [snapshot]
        coverage["bound_contracts"] = len(snapshot["contracts"])
        coverage["requested_contract_count"] = len(ids)
        coverage["all_requested_contracts_bound"] = len(snapshot["contracts"]) == len(ids)
        coverage["complete_source_timestamps_claimed"] = False
        coverage["source_timestamp_limit"] = (
            "RV saved summaries do not store individual source-minute times; no times invented."
        )
        return result


from threading import RLock


class HistoricalPanels(ExistingMarketProvider):
    """Same C7 common-slot semantics, registered against newly computed panels."""

    def __init__(self, path, cache_days=1):
        self.c6 = Path(path)
        self.c5 = self.c6 / "c5"
        self.b2 = self.c6 / "surface"
        self.rv_path = self.c6 / "rv_raw.parquet"
        self.manifest_path = self.c6 / "batch_summary.json"
        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8-sig"))
        if not self.manifest.get("all_days_computed"):
            raise ValueError("M3 panel generation is incomplete")
        self.days = {(str(x["product_id"]), str(x["trade_date"])): x for x in self.manifest["daily"]}
        schema = json.loads((self.c6 / "micro_schema.json").read_text(encoding="utf-8-sig"))
        self.micro_names = schema["profiles"]["M3"]["columns"]
        self.pool_names = schema["pool"]["columns"]
        if len(self.micro_names) != 46 or len(self.pool_names) != 8:
            raise ValueError("Changed C6 schema")
        self.cache_days = max(1, int(cache_days))
        self._cache = OrderedDict()
        self._query_decision_ns = None
        self._query_lock = RLock()

    def _read(self, path, *, columns=None, filters=None):
        table = super()._read(path, columns=columns, filters=filters)
        if (
            table is not None
            and (Path(path) == self.rv_path or Path(path).parent == self.b2)
            and "asof_ns" in table.column_names
        ):
            source = "as_of" if Path(path) == self.rv_path else "asof"
            expected = [civil_ns(x) for x in table[source].to_pylist()]
            if expected != table["asof_ns"].to_pylist():
                raise ValueError("Stored publication nanoseconds disagree with source clock")
            # The inherited loader reconstructs this column. Remove only its
            # verified duplicate representation, without changing any values.
            table = table.drop(["asof_ns"])
        return table

    def _load_day(self, product, day):
        full = super()._load_day(product, day)
        decision = self._query_decision_ns
        chain = full["tables"].get("chain_lineage")
        if decision is None or chain is None or "asof_ns" not in chain.column_names:
            return full
        eligible = [s for s in full["slots"] if s <= decision]
        if not eligible:
            return full
        # The inherited bridge indexes lineage by current request_id only.
        # Filter that immutable table to the already selected slot, keeping
        # the cache itself complete for late-before-early queries.
        view = dict(full)
        view["tables"] = dict(full["tables"])
        view["tables"]["chain_lineage"] = chain.filter(
            pc.equal(chain["asof_ns"], pa.scalar(max(eligible), pa.int64()))
        )
        return view

    def get_snapshot(self, product_id, decision_ns, contract_ids=(), metadata=None):
        with self._query_lock:
            before = self._query_decision_ns
            try:
                self._query_decision_ns = civil_ns(decision_ns)
                result = super().get_snapshot(product_id, decision_ns, contract_ids, metadata)
            finally:
                self._query_decision_ns = before
        coverage = result["coverage"]
        coverage["provider_version"] = VERSION
        coverage["scope"] = "fixed_J194_complete_compatible_pools"
        coverage["offline_full_M3_panels_computed"] = True
        if coverage.get("reason") == "product_date_not_in_existing_fixed35_panel":
            coverage["reason"] = "product_date_outside_registered_J194_scope"
        for snapshot in result["snapshots"]:
            snapshot["source_provenance"].update(
                generation_version=self.manifest["version"],
                adapter_version=VERSION,
                source_generation="new_scope_full_C6_components_and_current_A5_registry",
                live_component_recomputation=False,
            )
        return result
