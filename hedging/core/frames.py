"""Portable, as-of J/H decision frames. No result, reward or next quote is loaded."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone, time
import gzip
import json
from pathlib import Path
import re

from .option_account import MissingInput


SHANGHAI = timezone(timedelta(hours=8))
SCHEMA = "hd-decision-frame/v1"


def civil(value):
    """China civil clock, retaining nanoseconds when present in the source."""
    if isinstance(value, str):
        if re.search(r"\.\d{7,}", value):
            import pandas as pd

            value = pd.Timestamp(value)
        else:
            value = datetime.fromisoformat(value)
    if not isinstance(value, datetime):
        raise ValueError("Expected an ISO-8601 market timestamp")
    return value.astimezone(SHANGHAI).replace(tzinfo=None) if value.tzinfo else value


def segment(at):
    """Within a known trading date. The data/calendar provider establishes holidays."""
    t = at.time()
    if time(9, 30) <= t < time(11, 30):
        return f"{at.date()}-AM"
    if time(13) <= t < time(15):
        return f"{at.date()}-PM"
    return None


@dataclass(frozen=True)
class DecisionFrame:
    assembled: dict
    intake: dict
    metadata: dict = field(default_factory=dict)
    _live: object = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        at = civil(self.asof)
        if self.intake:
            if self.intake["request_id"] != self.request_id or civil(self.intake["asof"]) != at:
                raise ValueError("Account intake and numerical frame have different keys")
        ids = [l["contract_id"] for l in self.assembled["snapshot"]["legs"]]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate contract in a numerical snapshot")
        for row in self.intake.get("holds", []) + self.intake.get("candidates", []):
            if row["contract_id"] not in ids:
                continue
            risk, quote = row.get("risk") or {}, row.get("quote") or {}
            for stamp in (
                quote.get("source_time"),
                risk.get("source_time"),
                risk.get("known_terms_at"),
            ):
                if stamp is not None and civil(stamp) > at:
                    raise ValueError(f"Future source timestamp for {row['contract_id']}")
            if row.get("terms_active_from") and row["terms_active_from"] > at.date().isoformat():
                raise ValueError("Future contract version")

    @property
    def request_id(self):
        return self.assembled["request_id"]

    @property
    def asof(self):
        return self.assembled["asof"]

    @property
    def product_id(self):
        return str(self.intake["product_id"])

    def account(self):
        if self._live is not None:
            from copy import deepcopy

            return deepcopy(self._live)
        from .execution import restore_account

        return restore_account(self)

    def with_account(self, account):
        """Bind the actual as-of ledger, including live orders, freezes and the risk latch."""
        from dataclasses import replace
        from .execution import verify_account

        verify_account(self, account)
        return replace(self, _live=account)

    def payload(self):
        return {
            "schema": SCHEMA,
            "assembled": self.assembled,
            "intake": self.intake,
            "metadata": self.metadata,
        }


def _rows(path):
    path = Path(path)
    suffix = path.name.removesuffix(".gz").lower()
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig") as src:
        if suffix.endswith(".jsonl"):
            yield from (json.loads(line) for line in src if line.strip())
        else:
            data = json.load(src)
            yield from (data if isinstance(data, list) else (data,))


def load_frames(path, intake_path=None):
    """Read normalized data, original decision traces, or assembled rows + intake.

    The join uses request and exact as-of time. Unavailable historical decisions
    raise MissingInput for the caller to record. No later ready snapshot replaces one.
    """
    indexed = {}
    if intake_path is not None:
        for item in _rows(intake_path):
            key = (item["request_id"], civil(item["asof"]))
            if key in indexed:
                raise ValueError(f"Duplicate intake at {key}")
            indexed[key] = item
    result = []
    for raw in _rows(path):
        if "schema" in raw and raw["schema"] != SCHEMA:
            raise ValueError(f"Unsupported decision frame schema {raw['schema']}")
        a = raw.get("assembled", raw)
        if a is None or "snapshot" not in a:
            raise MissingInput(f"Unassembled historical decision at {raw.get('at')}")
        key = (a["request_id"], civil(a["asof"]))
        intake = raw.get("intake") or indexed.get(key, {})
        # Original decision traces may lack lifecycle facts; obtain them only
        # from matching evidence, never from the earlier entry by request alone.
        if key in indexed and raw.get("intake"):
            intake = dict(intake, finance={**indexed[key]["finance"], **intake["finance"]})
        meta = dict(raw.get("metadata", {}))
        if "trajectory_id" in raw:
            meta["trajectory_id"] = raw["trajectory_id"]
        result.append(DecisionFrame(a, intake, meta))
    return result


def write_frames(frames, path):
    """Export portable JSON/JSONL, optionally gzip-compressed, without results."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    with opener(path, "wt", encoding="utf-8") as dst:
        if path.name.removesuffix(".gz").lower().endswith(".jsonl"):
            for frame in frames:
                dst.write(json.dumps(frame.payload(), ensure_ascii=False, allow_nan=False) + "\n")
        else:
            json.dump([f.payload() for f in frames], dst, ensure_ascii=False, allow_nan=False)
