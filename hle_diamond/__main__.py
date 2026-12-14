"""Run the HLE-Diamond experiment from the benchmark repository root."""

import argparse
import json
from pathlib import Path
import sys

from .config import Experiment
from .experiment import comparison, run_stage, run_training
from .optimizer import EXPERIMENT_METHODS
from .runtime import write_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    for name in ("baseline", "train", "test"):
        sub = stages.add_parser(name)
        sub.add_argument("--config", type=Path, required=True)
        sub.add_argument("--target", choices=("penguin", "pi", "dsh", "codex", "claude"))
        sub.add_argument("--model", help="Logical model in config.model_routes or a profile in config.profiles")
        sub.add_argument("--judge", help="Independent Judge profile name in config.profiles")
        sub.add_argument("--output", type=Path, required=True)
        if name == "train":
            sub.add_argument("--baseline", type=Path, required=True)
            sub.add_argument("--method", choices=EXPERIMENT_METHODS, required=True)
            sub.add_argument("--iterations", type=int)
            sub.add_argument("--workers", type=int, default=1, help="Concurrent Target containers for optimizer rollouts")
            sub.add_argument("--toolkit-checkout", type=Path)
        else:
            sub.add_argument("--ids", nargs="+", help="Exact HLE IDs within this stage's split")
            sub.add_argument("--limit", type=int, help="First N of the selected cases in manifest order")
            sub.add_argument("--repeat", type=int, default=1)
            sub.add_argument("--workers", type=int, default=1, help="Concurrent Target containers for this split")
            state = sub.add_mutually_exclusive_group()
            state.add_argument("--initial-state", type=Path)
            if name == "test":
                state.add_argument("--trained", type=Path, help="Completed train output with frozen.json")
            else:
                sub.set_defaults(trained=None)
    sub = stages.add_parser("compare")
    sub.add_argument("--initial", type=Path, required=True)
    sub.add_argument("--frozen", type=Path, required=True)
    sub.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.stage == "compare":
            result = comparison(args.initial, args.frozen)
            write_json(args.output, result)
            summary = {k: result[k] for k in ("initial", "frozen", "gain_percentage_points")}
            summary.update(target=result["condition"]["target"], model=result["condition"]["model"]["model"],
                           method=result["condition"]["method"])
            print(json.dumps(summary))
            return 0 if result["gain_percentage_points"] is not None else 2
        cfg = Experiment.load(args.config.resolve(), args.target, args.model, args.judge)
        if args.stage == "train":
            result = run_training(cfg, args)
            print(json.dumps({"output": str(args.output), "state_sha256": result["state_sha256"]}))
            return 0
        summary = run_stage(cfg, args)
        print(json.dumps(summary, ensure_ascii=False))
        return 0 if summary["accuracy"] is not None else 2
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        parser.exit(2, f"HLE experiment: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
