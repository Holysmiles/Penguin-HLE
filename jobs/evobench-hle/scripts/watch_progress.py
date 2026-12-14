#!/usr/bin/env python3
"""Live progress dashboard for Evo-Bench HLE runs in HelloSCM/Penguin-HLE.

Usage:
  python jobs/evobench-hle/scripts/watch_progress.py
  python jobs/evobench-hle/scripts/watch_progress.py --watch 10
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import time


def bar(done: int, total: int, width: int = 24) -> str:
    if total <= 0:
        return "[" + ("?" * width) + "]"
    ratio = min(1.0, max(0.0, done / total))
    filled = int(round(ratio * width))
    return "[" + ("█" * filled) + ("░" * (width - filled)) + "]"


def docker_active() -> list[str]:
    try:
        out = subprocess.check_output(
            ["docker", "ps", "--filter", "name=hle-", "--format", "{{.Names}}\t{{.Status}}\t{{.Image}}"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
    except Exception:
        return []
    return [line.strip() for line in out.splitlines() if line.strip()]


def render(runs_root: Path) -> str:
    lines = [
        f"=== Evo-Bench HLE Live Progress ({datetime.now().strftime('%Y-%m-%d %H:%M:%S')}) ===",
    ]
    containers = docker_active()
    if containers:
        lines.append(f"Active Containers ({len(containers)}):")
        for c in containers:
            lines.append(f"  - {c}")
    else:
        lines.append("Active Containers: none")

    lines.append("")
    if not runs_root.exists():
        lines.append(f"(No runs directory yet: {runs_root})")
        return "\n".join(lines)

    run_files = sorted(runs_root.rglob("run.json"))
    if not run_files:
        lines.append("(No runs found yet)")
        return "\n".join(lines)

    for run_json in run_files:
        d = run_json.parent
        rel = d.relative_to(runs_root).as_posix()
        try:
            meta = json.loads(run_json.read_text(encoding="utf-8"))
        except Exception:
            continue
        stage = str(meta.get("stage") or "unknown").upper()
        target = (meta.get("fixed") or {}).get("target", "?")
        model = meta.get("logical_model") or (meta.get("fixed") or {}).get("model", {}).get("model", "?")

        if stage == "TRAIN":
            frozen = (d / "frozen.json").is_file()
            method = meta.get("method", "?")
            attempts = sorted(d.glob("training-*"))
            rollouts_done = 0
            rollout_batches = 0
            if attempts:
                latest = attempts[-1]
                for req in latest.rglob("request.json"):
                    cases_dir = req.parent / "cases"
                    if not cases_dir.is_dir():
                        continue
                    rollout_batches += 1
                    rollouts_done += len(list(cases_dir.glob("*/*/result.json")))
            status_tag = "FROZEN" if frozen else "RUNNING/INCOMPLETE"
            lines.append(
                f"[TRAIN] {rel} ({target}/{model}/{method}) | {status_tag} | "
                f"batches={rollout_batches}, rollout_cases={rollouts_done}"
            )
            continue

        ids = meta.get("ids") or []
        repeat = int(meta.get("repeat") or 1)
        expected = len(ids) * repeat
        graded = 0
        correct = 0
        timeouts = 0
        errors = 0
        done_files = list((d / "cases").glob("*/*/result.json")) if (d / "cases").is_dir() else []
        for f in done_files:
            try:
                row = json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                continue
            st = row.get("status")
            if st == "graded":
                graded += 1
                if row.get("score") == 1:
                    correct += 1
                if row.get("error_type") == "AgentTimeoutError":
                    timeouts += 1
            elif st in ("execution_error", "grading_error", "unsupported"):
                errors += 1
        pct = (100.0 * graded / expected) if expected else 0.0
        acc = f"{100.0 * correct / graded:.1f}%" if graded else "-"
        done_flag = " DONE" if (d / "summary.json").is_file() else ""
        extra = f" | to={timeouts}" if timeouts else ""
        extra += f" | err={errors}" if errors else ""
        lines.append(
            f"[{stage:<8}] {rel} ({target}/{model})\n"
            f"  {bar(graded, expected)} {graded:>3}/{expected:<3} ({pct:5.1f}%) | "
            f"acc {correct}/{graded} ({acc}){extra}{done_flag}"
        )

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=Path.home() / "penguinharness-env/Penguin-HLE/jobs/evobench-hle/runs",
    )
    parser.add_argument("--watch", type=float, default=0, help="Refresh interval in seconds (0 = print once)")
    args = parser.parse_args()

    if args.watch <= 0:
        print(render(args.runs_dir))
        return

    try:
        while True:
            os.system("clear")
            print(render(args.runs_dir), flush=True)
            time.sleep(args.watch)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
