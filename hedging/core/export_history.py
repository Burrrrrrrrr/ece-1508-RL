"""Export portable input evidence from the historical workbench. Never runs a policy."""

import argparse
from collections import defaultdict
from datetime import datetime, time, timedelta
import gzip
import json
from math import isfinite
from pathlib import Path

from .frames import DecisionFrame, civil, load_frames, segment, write_frames


SAMPLE_ID = "HDREQ1:train:588080:H00:20240314:00011"


def export_frames(root, output):
    checks = Path(root) / "research_checks"
    numerical = checks / "hd_c7_5_j_continuous_20261116/historical_assembled_inputs.json"
    intakes = checks / "hd_c7_5_j_intake_20261116/account_inputs.jsonl"
    path_manifest = checks / "hd_c7_5_j_episode_wiring_20261120/manifest.json"
    paths = {r["request_id"]: r for r in json.loads(path_manifest.read_text("utf-8-sig"))["paths"]}
    frames = []
    for f in load_frames(numerical, intakes):
        path = paths[f.request_id]
        intake = dict(f.intake)
        checkpoint = Path(root) / intake["checkpoint_path"]
        state = dict(json.loads(checkpoint.read_text("utf-8-sig"))["account_state"]["items"])
        if civil(state["now"]["value"]) != civil(f.asof):
            raise ValueError("Handoff accounting totals come from a different instant")
        meta = {k: path[k] for k in ("exit_at", "score_at", "sessions")}
        meta.update(
            cumulative_fees_at_start=state["total_fees"]["value"],
            cumulative_impact_at_start=state["total_impact"]["value"],
            etf_fee_mode="research",
            source="C7-5 initial approved historical input assembly",
        )
        # Raw results and future path outcomes are excluded. The historical
        # request's predetermined calendar dates are public scheduling inputs.
        frames.append(DecisionFrame(f.assembled, intake, meta))
    write_frames(frames, output)
    return frames


def export_market_tape(root, frame, output):
    """One same-day quote tape for the selected frozen universe. Clock-only export."""
    import pyarrow.parquet as pq
    import pandas as pd

    start = civil(frame.asof)
    end = civil(frame.metadata["score_at"])
    if start.date() != end.date():
        raise ValueError("This example export is for a same-day request")
    day = start.date().isoformat()
    src = (
        Path(root)
        / "research_checks/hd_c7_5_j_episode_wiring_20261120/input_cache"
        / ("product=" + frame.product_id)
        / (day + ".parquet")
    )
    ticks = pq.ParquetFile(src).read().to_pandas()
    ticks = ticks[(ticks.timestamp > start) & (ticks.timestamp <= end)]
    ticks = ticks.sort_values(["timestamp", "contract_id", "source_id", "source_row"])
    events = defaultdict(dict)
    cols = ["bid_price1", "ask_price1", "bid_size1", "ask_size1"]
    dup = ticks.duplicated(["timestamp", "contract_id"], keep=False)
    conflicts = set()
    for key, group in ticks.loc[dup].groupby(["timestamp", "contract_id"], sort=False):
        if any(group[k].nunique(dropna=False) > 1 for k in cols):
            conflicts.add(key)
    for r in ticks.drop_duplicates(["timestamp", "contract_id"]).itertuples(index=False):
        at, cid = r.timestamp, r.contract_id
        if segment(at) is None:
            continue
        values = [getattr(r, k) for k in cols]
        invalid = (at, cid) in conflicts or bool(int(r.quality_flags or 0) & (1 | 1024 | 2048))

        def price(v):
            return str(v) if not invalid and pd.notna(v) and isfinite(v) and v > 0 else None

        def depth(v):
            return (
                int(v)
                if not invalid and pd.notna(v) and isfinite(v) and v > 0 and v == int(v)
                else None
            )

        quote = dict(
            contract_id=cid,
            tick_id=f"{r.source_id}:{r.source_row}",
            source_time=at.isoformat(),
            bid=price(values[0]),
            ask=price(values[1]),
            bid_depth=depth(values[2]),
            ask_depth=depth(values[3]),
        )
        events[at].setdefault("quotes", []).append(quote)
    events[start]["decision"] = True
    at = start.replace(second=0, microsecond=0) + timedelta(minutes=1)
    while at <= end:
        if segment(at) is not None:
            events[at]["risk_check"] = True
        at += timedelta(minutes=1)
    decision = start
    while decision < civil(frame.metadata["exit_at"]):
        if segment(decision):
            events[decision]["decision"] = True
        decision += timedelta(minutes=5)
    for clock in (time(11, 30), time(13)):
        t = datetime.combine(start.date(), clock)
        if start < t <= end:
            events[t]
    events[civil(frame.metadata["exit_at"])]
    events[end]
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as dst:
        for at, event in sorted(events.items()):
            session = segment(at)
            payload = dict(
                request_id=frame.request_id,
                at=at.isoformat(),
                session=session,
                market_open=session is not None,
                **event,
            )
            dst.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
    return len(events)


def export_intraday_frames(root, frame, output):
    folder = (
        Path(root)
        / "research_checks/hd_c7_5_j_episode_wiring_20261120/decisions"
        / (frame.request_id.replace(":", "_") + "__C1")
    )
    frames = []
    missing = []
    for f in sorted(folder.glob("*.json.gz")):
        with gzip.open(f, "rt", encoding="utf8") as src:
            raw = json.load(src)
        if not raw["assembled"]:
            missing.append(raw["at"])
            continue
        frames.append(
            DecisionFrame(
                raw["assembled"],
                raw["intake"],
                dict(
                    frame.metadata,
                    source="C1 contemporaneous market template; rebase portfolio before use",
                ),
            )
        )
    write_frames(frames, output)
    return len(frames), missing


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("workspace", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    frames = export_frames(args.workspace, args.destination / "historical_frames.jsonl.gz")
    sample = next(f for f in frames if f.request_id == SAMPLE_ID)
    n = export_market_tape(args.workspace, sample, args.destination / "588080_20240314_events.jsonl.gz")
    m, missing = export_intraday_frames(
        args.workspace, sample, args.destination / "588080_20240314_market_frames.jsonl.gz"
    )
    print(
        f"{len(frames)} initial frames; {n} clock/market batches; {m} ready intraday frames; {len(missing)} unavailable"
    )


if __name__ == "__main__":
    main()
