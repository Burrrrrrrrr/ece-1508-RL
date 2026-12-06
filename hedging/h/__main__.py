"""Preview one historical H decision. No orders are placed and no learner updates run."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from ..core.frames import load_frames
from .historical import observation_vector
from .learning import MaskedLearner
from .menu import HistoricalH, MenuConfig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--frames", required=True, help="Normalized as-of JSON/JSONL[.gz], or original assembled rows"
    )
    parser.add_argument("--intake", help="Matching intake file when not embedded in frames")
    parser.add_argument("--index", type=int, default=0, help="Decision index in file, default 0")
    parser.add_argument(
        "--delta-reference", type=float, help="Frozen H direction scale, 1%%-shock CNY/E0"
    )
    parser.add_argument("--cost-scale", type=float, help="Frozen H positive friction scale, CNY/E0")
    parser.add_argument(
        "--calibration-frames",
        help="Alternative source: normalized initial training handoffs, one per request",
    )
    parser.add_argument("--calibration-cutoff", help="Exact training maturity cutoff, China time")
    parser.add_argument(
        "--packet",
        help="Optional C6 feature JSON with request_id, asof, profile, column_names, contracts",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--policy", help="H historical MenuState checkpoint produced by MaskedLearner.save_policy"
    )
    group.add_argument("--hold", action="store_true", help="Explicit HOLD comparator")
    args = parser.parse_args(argv)
    frames = load_frames(args.frames, args.intake)
    if not 0 <= args.index < len(frames):
        parser.error("Selected decision index is outside the file")
    frame = frames[args.index]
    packet = json.loads(Path(args.packet).read_text(encoding="utf-8-sig")) if args.packet else None
    if args.calibration_frames or args.calibration_cutoff:
        if (
            not args.calibration_frames
            or not args.calibration_cutoff
            or args.delta_reference is not None
            or args.cost_scale is not None
        ):
            parser.error("Provide both calibration arguments, without manual scales")
        cfg = MenuConfig.from_training_handoffs(
            load_frames(args.calibration_frames), training_cutoff=args.calibration_cutoff
        )
    else:
        if args.delta_reference is None or args.cost_scale is None:
            parser.error("Supply frozen H scales or a training-only calibration file and cutoff")
        cfg = MenuConfig(args.delta_reference, args.cost_scale)
    controller = HistoricalH(cfg)
    menu = controller.build(frame)
    state = menu.encode(observation_vector(frame, packet))
    if args.hold:
        c = next(v for v in menu.candidates if v.family == "hold")
        method = "HOLD"
    else:
        learner = MaskedLearner.load_policy(args.policy, state)
        c = menu.candidates[learner.act(state, deterministic=True).index]
        method = learner.name
    print(
        json.dumps(
            dict(
                request_id=frame.request_id,
                asof=frame.asof,
                method=method,
                projection="same-time funded order preview",
                delta_reference=cfg.delta_reference,
                cost_scale=cfg.cost_scale,
                candidate_id=c.key,
                family=c.family,
                tier=c.tier,
                eligible_count=int(state.mask.sum()),
                persistent_exit=c.persistent,
                orders=[asdict(o) for o in c.orders],
                preview_cost_cny=c.cost,
                peak_cash_use_cny=c.peak_cash,
            ),
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
