#!/usr/bin/env python3
"""Export completed Penguin-HLE runs into PenguinHarness RFC-0002 Evaluation layout.

Layout (RFC-0002):
  experiments/
  └── <leaderboard-id>/
      └── <experiment-id>/
          ├── meta_info.yaml
          ├── train-1/              (for trained methods when train summary is available)
          │   └── summary.yaml
          └── test/
              ├── attempt-1.yaml
              └── summary.yaml

Uses Python stdlib only. Never exports private HLE questions, reference answers, or raw trajectories.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re


ALGO_PLUGINS = {
    None: None,
    "skillopt": "@penguinharness/skillopt-rsi-toolkit",
    "skilladam": "@penguinharness/skilladam-rsi-toolkit",
    "rrsi": "@penguinharness/rrsi-rsi-toolkit",
    "rsiagent": "@kebbboy/rsiagent",
    "rsiagent-v3": "@kebbboy/rsiagent",
}

PROVIDERS = {
    "gemini-4-hydrogen": "google",
    "gpt-6.2-sol": "openai",
    "gpt-6-luna": "openai",
}


def ystr(val: str) -> str:
    return json.dumps(str(val), ensure_ascii=False)


def iso_utc(path: Path) -> str:
    ts = path.stat().st_mtime
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9-]+", "-", text.lower()).strip("-")
    return re.sub(r"-+", "-", s)


def extract_usage(result: dict) -> tuple[int, int, int]:
    usage = result.get("usage") or {}
    # Sum cached tokens from trajectory if present, else 0
    cache_tokens = int(usage.get("cached_input_tokens") or 0)
    if not cache_tokens and isinstance(result.get("trajectory"), list):
        for ev in result["trajectory"]:
            p = ev.get("payload") if isinstance(ev, dict) else None
            if isinstance(p, dict) and p.get("type") == "request_end":
                u = p.get("usage") or {}
                cache_tokens += int(u.get("cacheRead") or u.get("cached_input_tokens") or 0)
    input_tokens = int(usage.get("input_tokens") or 0)
    output_tokens = int(usage.get("output_tokens") or 0)
    if cache_tokens > input_tokens:
        cache_tokens = min(cache_tokens, input_tokens)
    return input_tokens, cache_tokens, output_tokens


def render_meta(
    experiment_id: str,
    submit_time: str,
    model_name: str,
    thinking: str,
    algorithm: str | None,
    train_bench: str | None,
    test_bench: str,
    judge_model: str,
    method_tag: str,
    author_name: str,
    author_email: str,
) -> str:
    lines = [
        f"experiment_id: {ystr(experiment_id)}",
        'status: "draft"',
        f"submit_time: {ystr(submit_time)}",
        'harness_name: "PenguinHarness"',
        'harness_version: "0.2.20"',
        "harness_setting:",
        f"  method: {ystr(method_tag)}",
        f"  judge_model: {ystr(judge_model)}",
        '  judge_thinking: "max"',
        "  timeout_sec: 2400",
        "  repeat: 1",
        f"model_name: {ystr(model_name)}",
        f"model_provider: {ystr(PROVIDERS.get(model_name, 'custom'))}",
        f"thinking_level: {ystr(thinking)}",
    ]
    if algorithm:
        lines.append(f"algorithm: {ystr(algorithm)}")
    if train_bench:
        lines.append("training_data:")
        lines.append(f"  - {ystr(train_bench)}")
    lines.append("test_data:")
    lines.append(f"  - {ystr(test_bench)}")
    lines.extend([
        "author:",
        f"  name: {ystr(author_name)}",
        f"  email: {ystr(author_email)}",
        '  homepage: "https://github.com/Holysmiles/Penguin-HLE"',
    ])
    return "\n".join(lines) + "\n"


def render_summary(
    when: str,
    score_mean: float,
    n_attempt: int,
    duration_ms: int,
    n_input: int,
    n_cache: int,
    n_output: int,
    summary_en: str,
    summary_zh: str,
) -> str:
    lines = [
        f"time: {ystr(when)}",
        f"summary: {ystr(summary_en)}",
        f"summary_zh: {ystr(summary_zh)}",
        f"score_mean: {round(score_mean, 4)}",
        "score_std: 0.0",
        f"n_attempt: {n_attempt}",
        "cost: 0.0",
        f"duration_ms: {duration_ms}",
        f"n_input_tokens: {n_input}",
        f"n_cache_tokens: {n_cache}",
        f"n_output_tokens: {n_output}",
    ]
    return "\n".join(lines) + "\n"


def export_one(
    out_root: Path,
    leaderboard_id: str,
    experiment_id: str,
    test_dir: Path,
    train_dir: Path | None,
    train_bench: str | None,
    test_bench: str,
    method_label: str,
    author_name: str,
    author_email: str,
) -> bool:
    run_file = test_dir / "run.json"
    sum_file = test_dir / "summary.json"
    if not (run_file.is_file() and sum_file.is_file()):
        return False

    run_meta = json.loads(run_file.read_text(encoding="utf-8"))
    summary = json.loads(sum_file.read_text(encoding="utf-8"))
    fixed = run_meta["fixed"]
    model_name = fixed["model"]["model"]
    thinking = fixed["model"].get("thinking") or "medium"
    judge_model = fixed["judge"]["model"]
    method = run_meta.get("method")
    plugin_id = ALGO_PLUGINS.get(method)

    exp_dir = out_root / leaderboard_id / experiment_id
    test_out = exp_dir / "test"
    test_out.mkdir(parents=True, exist_ok=True)

    # Read per-case test results (repeat 1)
    cases_dir = test_dir / "cases/1"
    attempt_lines = []
    tot_dur_ms = 0
    tot_in = 0
    tot_cache = 0
    tot_out = 0
    graded_count = 0

    for task_id in run_meta["ids"]:
        rpath = cases_dir / task_id / "result.json"
        if not rpath.is_file():
            continue
        r = json.loads(rpath.read_text(encoding="utf-8"))
        score_pct = 100.0 if r.get("score") == 1 else 0.0
        dur_ms = int(round(float(r.get("elapsed_seconds") or 0.0) * 1000))
        n_in, n_cache, n_out = extract_usage(r)
        err = str(r.get("error") or "")
        tot_dur_ms += dur_ms
        tot_in += n_in
        tot_cache += n_cache
        tot_out += n_out
        graded_count += 1
        attempt_lines.extend([
            "- source:",
            f"    - benchmark_id: {ystr(test_bench)}",
            f"      task_id: {ystr(task_id)}",
            f"  time: {ystr(iso_utc(rpath))}",
            f"  score: {score_pct}",
            "  cost: 0.0",
            f"  duration_ms: {dur_ms}",
            f"  n_input_tokens: {n_in}",
            f"  n_cache_tokens: {n_cache}",
            f"  n_output_tokens: {n_out}",
            f"  error_reason: {ystr(err)}",
        ])

    if graded_count == 0:
        return False

    acc_pct = float(summary.get("accuracy") or 0.0) * 100.0
    correct = int(summary.get("correct") or 0)
    expected = int(summary.get("expected") or graded_count)
    submit_time = iso_utc(sum_file)

    (exp_dir / "meta_info.yaml").write_text(
        render_meta(
            experiment_id=experiment_id,
            submit_time=submit_time,
            model_name=model_name,
            thinking=thinking,
            algorithm=plugin_id,
            train_bench=train_bench if method else None,
            test_bench=test_bench,
            judge_model=judge_model,
            method_tag=method_label,
            author_name=author_name,
            author_email=author_email,
        ),
        encoding="utf-8",
    )
    (test_out / "attempt-1.yaml").write_text("\n".join(attempt_lines) + "\n", encoding="utf-8")
    (test_out / "summary.yaml").write_text(
        render_summary(
            when=submit_time,
            score_mean=acc_pct,
            n_attempt=1,
            duration_ms=tot_dur_ms,
            n_input=tot_in,
            n_cache=tot_cache,
            n_output=tot_out,
            summary_en=f"{method_label} held-out test: {correct}/{expected} ({acc_pct:.2f}%).",
            summary_zh=f"{method_label} 留出集评测：{correct}/{expected}（{acc_pct:.2f}%）。",
        ),
        encoding="utf-8",
    )

    # Optional train-1/summary.yaml for trained runs
    if method and train_dir and (train_dir / "frozen.json").is_file():
        frozen = json.loads((train_dir / "frozen.json").read_text(encoding="utf-8"))
        train_out = exp_dir / "train-1"
        train_out.mkdir(parents=True, exist_ok=True)
        train_acc = 0.0
        train_dur_ms = 0
        note_en = f"{method_label} training completed and Skill frozen ({frozen['state_sha256'][:12]})."
        note_zh = f"{method_label} 训练完成并冻结 Skill（{frozen['state_sha256'][:12]}）。"
        v3_res = train_dir / "attempt-001/optimizer/penguin-optimizer/result.json"
        if v3_res.is_file():
            vr = json.loads(v3_res.read_text(encoding="utf-8"))
            st = vr.get("submitted_train") or {}
            train_acc = float(st.get("accuracy") or 0.0) * 100.0
            train_dur_ms = int(round(float(vr.get("training_elapsed_sec") or 0.0) * 1000))
            note_en = f"RSIAgent V3 continuous training submitted {st.get('correct')}/{st.get('expected')} ({train_acc:.2f}%)."
            note_zh = f"RSIAgent V3 连续训练最终提交 {st.get('correct')}/{st.get('expected')}（{train_acc:.2f}%）。"
        (train_out / "summary.yaml").write_text(
            render_summary(
                when=iso_utc(train_dir / "frozen.json"),
                score_mean=train_acc,
                n_attempt=1,
                duration_ms=train_dur_ms,
                n_input=0,
                n_cache=0,
                n_output=0,
                summary_en=note_en,
                summary_zh=note_zh,
            ),
            encoding="utf-8",
        )
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo",
        type=Path,
        default=Path("/home/moyer/penguinharness-env/Penguin-HLE"),
        help="Unified Penguin-HLE repository root",
    )
    parser.add_argument("--author-name", default="Holysmiles")
    parser.add_argument("--author-email", default="l15090513524@gmail.com")
    args = parser.parse_args()

    repo = args.repo.resolve()
    out_root = repo / "experiments"
    jobs = repo / "jobs"

    specs = []

    # 1. HLE-Diamond Physics Text-Only (21/19, judge 1017)
    phys_base = jobs / "hle-diamond-physics-text/runs/1017"
    phys_lb = "hle-diamond-physics-text-exp3"
    phys_tr = "hle-diamond-physics-text-train"
    phys_te = "hle-diamond-physics-text-test"
    phys_gem = phys_base / "gemini-hydrogen"
    specs.extend([
        (phys_lb, "hle-physics-baseline-penguin-gemini-4-hydrogen-medium", phys_gem / "test-initial", None, phys_tr, phys_te, "baseline"),
        (phys_lb, "hle-physics-skillopt-penguin-gemini-4-hydrogen-medium", phys_gem / "retries/skillopt-20261215-2123/test-skillopt", phys_gem / "retries/skillopt-20261215-2123/skillopt", phys_tr, phys_te, "skillopt"),
        (phys_lb, "hle-physics-skilladam-penguin-gemini-4-hydrogen-medium", phys_gem / "test-skilladam", phys_gem / "skilladam", phys_tr, phys_te, "skilladam"),
        (phys_lb, "hle-physics-rsiagent-v3-penguin-gemini-4-hydrogen-medium", phys_gem / "test-rsiagent-v3", phys_gem / "rsiagent-v3", phys_tr, phys_te, "rsiagent-v3"),
    ])
    phys_gpt = phys_base / "gpt-6.2-sol/rerun-20261216-2145"
    specs.extend([
        (phys_lb, "hle-physics-baseline-penguin-gpt-6-2-sol-max", phys_gpt / "test-initial", None, phys_tr, phys_te, "baseline"),
        (phys_lb, "hle-physics-skillopt-penguin-gpt-6-2-sol-max", phys_gpt / "test-skillopt", phys_gpt / "skillopt", phys_tr, phys_te, "skillopt"),
        (phys_lb, "hle-physics-skilladam-penguin-gpt-6-2-sol-max", phys_gpt / "test-skilladam", phys_gpt / "skilladam", phys_tr, phys_te, "skilladam"),
        (phys_lb, "hle-physics-rsiagent-v3-penguin-gpt-6-2-sol-max", phys_gpt / "test-rsiagent-v3", phys_gpt / "rsiagent-v3", phys_tr, phys_te, "rsiagent-v3"),
    ])

    # 2. Evo-Bench HLE (32/128)
    evo_base = jobs / "evobench-hle/runs"
    evo_lb = "evobench-hle-exp3"
    evo_tr = "evobench-hle-train"
    evo_te = "evobench-hle-test"
    evo_gem = evo_base / "exp3/gemini-hydrogen"
    evo_v3_gem = evo_base / "exp3-rsiagent-v3-medium/gemini-hydrogen"
    specs.extend([
        (evo_lb, "evobench-hle-baseline-penguin-gemini-4-hydrogen-medium", evo_gem / "test-initial", None, evo_tr, evo_te, "baseline"),
        (evo_lb, "evobench-hle-skillopt-penguin-gemini-4-hydrogen-medium", evo_gem / "test-skillopt", evo_gem / "skillopt", evo_tr, evo_te, "skillopt"),
        (evo_lb, "evobench-hle-skilladam-penguin-gemini-4-hydrogen-medium", evo_gem / "test-skilladam", evo_gem / "skilladam", evo_tr, evo_te, "skilladam"),
        (evo_lb, "evobench-hle-rsiagent-v1-penguin-gemini-4-hydrogen-medium", evo_gem / "test-rsiagent", evo_gem / "rsiagent", evo_tr, evo_te, "rsiagent-v1"),
        (evo_lb, "evobench-hle-rsiagent-v3-penguin-gemini-4-hydrogen-medium", evo_v3_gem / "test-rsiagent-v3", evo_v3_gem / "rsiagent-v3", evo_tr, evo_te, "rsiagent-v3"),
    ])
    evo_gpt = evo_base / "exp3/gpt-6.2-sol"
    specs.extend([
        (evo_lb, "evobench-hle-baseline-penguin-gpt-6-2-sol-max", evo_gpt / "test-initial", None, evo_tr, evo_te, "baseline"),
        (evo_lb, "evobench-hle-skillopt-penguin-gpt-6-2-sol-max", evo_gpt / "test-skillopt", evo_gpt / "skillopt", evo_tr, evo_te, "skillopt"),
        (evo_lb, "evobench-hle-skilladam-penguin-gpt-6-2-sol-max", evo_gpt / "test-skilladam", evo_gpt / "skilladam", evo_tr, evo_te, "skilladam"),
    ])

    exported = []
    for lb, exp_id, test_d, train_d, tr_b, te_b, label in specs:
        assert re.fullmatch(r"[a-z0-9-]+", exp_id), f"Invalid RFC-0002 experiment_id: {exp_id}"
        if export_one(out_root, lb, exp_id, test_d, train_d, tr_b, te_b, label, args.author_name, args.author_email):
            exported.append(f"{lb}/{exp_id}")

    print(f"Exported {len(exported)} RFC-0002 experiments under {out_root}:")
    for item in exported:
        print("  OK", item)


if __name__ == "__main__":
    main()
