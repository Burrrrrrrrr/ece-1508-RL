"""Run historical J planning on one assembled frame or one complete PPO batch."""

import argparse
import json
from pathlib import Path


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    cmds = p.add_subparsers(dest="command", required=True)
    plan = cmds.add_parser("plan", help="Get a funded integer plan on a historical decision frame")
    plan.add_argument("frames", type=Path)
    plan.add_argument("--intake", type=Path, help="Matching account/intake records, if separate")
    plan.add_argument("--index", type=int, default=0)
    plan.add_argument(
        "--scales",
        type=Path,
        required=True,
        help="JSON dictionary with frozen risk_scales, cost_scale and stress_scale",
    )
    plan.add_argument(
        "--controls",
        nargs=6,
        type=float,
        required=True,
        metavar=("DELTA", "GAMMA", "VEGA", "INTERVENTION", "STRESS", "MARGIN"),
    )
    train = cmds.add_parser("update", help="Initialize a critic or update PPO from one approved batch")
    source = train.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path, help="Trusted historical headwise PPO checkpoint")
    source.add_argument(
        "--warm-actor",
        type=Path,
        help="Trusted effective-model warm checkpoint for critic initialization",
    )
    source.add_argument(
        "--fresh",
        action="store_true",
        help="Seed a new historical-architecture actor with the cold exit prior",
    )
    train.add_argument(
        "--profile",
        choices=("M0", "M1", "M2", "M3"),
        default="M3",
        help="New learner profile. A restored checkpoint supplies its own.",
    )
    train.add_argument(
        "--batch",
        type=Path,
        required=True,
        help="JSON array of complete packed records or paths, relative to this manifest",
    )
    train.add_argument("--output", type=Path, required=True, help="Checkpoint to write")
    train.add_argument("--stage", required=True, help="Stage label saved with the checkpoint")
    return p


def main():
    args = parser().parse_args()
    if args.command == "plan":
        from ..core import load_frames
        from .planning import continue_plan

        frames = load_frames(args.frames, intake_path=args.intake)
        scales = json.loads(args.scales.read_text(encoding="utf-8-sig"))
        result = continue_plan(frames[args.index], args.controls, scales)
    else:
        from .learner import HeadwiseLearner, read

        if args.checkpoint is not None:
            learner = HeadwiseLearner.restore(args.checkpoint)
        elif args.fresh:
            learner = HeadwiseLearner.fresh(profile=args.profile)
        else:
            learner = HeadwiseLearner({"warm_actor_checkpoint": str(args.warm_actor)}, args.profile)
        batch = read(args.batch)
        if not isinstance(batch, list) or not batch:
            raise ValueError("Expected a nonempty array of complete-episode records or paths")
        batch = [args.batch.parent / r if isinstance(r, str) else r for r in batch]
        if learner.zeta is None:
            result = learner.init_critic(batch)
        else:
            result = learner.update_batch(batch, args.stage)
        learner.checkpoint(args.output, args.stage)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
