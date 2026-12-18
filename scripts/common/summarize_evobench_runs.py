#!/usr/bin/env python3
"""Summarize HelloSCM/Penguin-HLE Evo-Bench runs into experiment table metrics.

Computes:
- Per-repeat accuracy and Mean +/- SD (sample ddof=1 is N/A when valid repeats < 2)
- Strict accuracy over the planned denominator (`expected`), flagging incomplete runs
- Frozen Train Core Metric merged across full + single-case patch rollouts by task ID
- Normalized token breakdown: Uncached In / Cached In / Output / Total across
  all 5 harnesses (penguin, pi, dsh, codex, claude) without silently zero-filling
  unknown cache buckets
- Pure LLM inference time (s) with request-level coverage checks (never reporting
  optimizer-only time as total Train LLM time when target rollouts lack timestamps)
- Clear timing labels distinguishing summed per-case time from Optimizer wall time
- Optional RMB cost estimate from token prices
"""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
from datetime import datetime
import json
import math
from pathlib import Path
from typing import Any


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_ts(value: str) -> float:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


def _read_session_events(events: list[dict]) -> tuple[list[dict], list[tuple[float, float]]]:
    """Read cumulative token counters and pair timed requests by full origin."""
    usage = {}
    begins = defaultdict(deque)
    intervals = []
    for event in events:
        if not isinstance(event, dict) or not isinstance(event.get("payload"), dict):
            continue
        payload = event["payload"]
        origin = tuple(event.get("origin") or ())
        kind = payload.get("type")
        if kind == "token_usage" and isinstance(payload.get("session"), dict):
            counters = payload["session"]
            if all(isinstance(counters.get(k), int) for k in ("cache_write", "cache_read", "output")):
                usage[origin] = counters
        elif kind in ("request_begin", "request_end") and isinstance(event.get("timestamp"), str):
            try:
                timestamp = parse_ts(event["timestamp"])
            except ValueError:
                continue
            if kind == "request_begin":
                begins[origin].append(timestamp)
            elif begins[origin] and begins[origin][0] <= timestamp:
                intervals.append((begins[origin].popleft(), timestamp))
    return list(usage.values()), intervals


def _interval_union_seconds(intervals: list[tuple[float, float]]) -> float | None:
    # Count overlapping calls once per case or Optimizer. Stage totals add
    # the per-case durations even when cases ran in parallel.
    if not intervals:
        return None
    elapsed = 0.0
    end = -math.inf
    for start, finish in sorted(intervals):
        elapsed += max(0.0, finish - max(start, end))
        end = max(end, finish)
    return elapsed


def extract_penguin_trajectory_metrics(
    trajectory: list[dict] | None,
) -> tuple[dict[str, int] | None, float | None, int]:
    """Read flat trajectories and execution_error session wrappers.

    Returns (tokens, union_llm_sec, timed_request_count).
    """
    if not isinstance(trajectory, list) or not trajectory:
        return None, None, 0
    flat_events = []
    streams = [flat_events]
    for item in trajectory:
        if not isinstance(item, dict):
            continue
        if isinstance(item.get("events"), list):
            # Each wrapper has a separate root session.
            streams.append(item["events"])
        else:
            flat_events.append(item)
    usages = []
    intervals = []
    for stream in streams:
        stream_usage, stream_intervals = _read_session_events(stream)
        usages.extend(stream_usage)
        intervals.extend(stream_intervals)
    tokens = None
    if usages:
        uncached = sum(u["cache_write"] for u in usages)
        cached = sum(u["cache_read"] for u in usages)
        output = sum(u["output"] for u in usages)
        total = sum(
            u["total"] if isinstance(u.get("total"), int) else u["cache_write"] + u["cache_read"] + u["output"]
            for u in usages
        )
        tokens = {"uncached_in": uncached, "cached_in": cached, "output": output, "total": total}
    return tokens, _interval_union_seconds(intervals), len(intervals)


def extract_case_llm_metrics(
    harness: str, usage: dict, trajectory: list[dict] | None
) -> tuple[float | None, int, int | None]:
    """Return (llm_sec, timed_reqs, expected_reqs) for a single target case."""
    if harness == "penguin":
        _, sec, timed_reqs = extract_penguin_trajectory_metrics(trajectory)
        expected_reqs = usage.get("requests") if isinstance(usage, dict) and isinstance(usage.get("requests"), int) else None
        return sec, timed_reqs, expected_reqs
    if harness == "claude" and isinstance(trajectory, list):
        for event in reversed(trajectory):
            if isinstance(event, dict) and event.get("type") == "result":
                ms = event.get("duration_api_ms")
                if isinstance(ms, (int, float)) and ms >= 0:
                    turns = event.get("num_turns") if isinstance(event.get("num_turns"), int) else None
                    return float(ms) / 1000.0, turns or 1, turns
                break
    return None, 0, None


def extract_optimizer_trace_llm_sec(log_dir: Path) -> tuple[float | None, int]:
    """Pair requests across rotated JSONL files for each Optimizer session."""
    traces_root = log_dir / "penguin" / "traces"
    if not traces_root.is_dir():
        return None, 0
    sessions = defaultdict(list)
    for path in sorted(traces_root.rglob("*.jsonl")):
        stem, _, part = path.stem.rpartition("_")
        session = (path.parent, stem if part.isdecimal() and stem else path.stem)
        with path.open(encoding="utf-8", errors="replace") as trace:
            for line in trace:
                try:
                    sessions[session].append(json.loads(line))
                except ValueError:
                    continue
    intervals = []
    for events in sessions.values():
        _, session_intervals = _read_session_events(events)
        intervals.extend(session_intervals)
    return _interval_union_seconds(intervals), len(intervals)


def _is_nonneg_int(val: Any) -> bool:
    return type(val) is int and val >= 0


def normalize_tokens(harness: str, usage: dict, trajectory: list[dict] | None = None) -> dict[str, int | None]:
    """Return {uncached_in, cached_in, output, total} with disjoint buckets.

    Never silently fills missing cache-split buckets with 0 when a provider omits them.
    """
    if harness == "penguin":
        traj_tok, _, _ = extract_penguin_trajectory_metrics(trajectory)
        if traj_tok is not None:
            if not isinstance(usage, dict):
                return traj_tok
            inp = usage.get("input_tokens")
            out = usage.get("output_tokens")
            tot = usage.get("total_tokens")
            if not _is_nonneg_int(inp) or not _is_nonneg_int(out):
                return traj_tok
            traced_input = traj_tok["uncached_in"] + traj_tok["cached_in"]
            # Project usage also includes standalone requests (e.g. subagent
            # titles). The adapter stores their combined input, without its
            # cache split, so keep the traced buckets and flag unknown input.
            cached = usage.get("cached_input_tokens")
            if _is_nonneg_int(cached) and cached <= inp:
                uncached = inp - cached
            elif inp >= traced_input:
                uncached = traj_tok["uncached_in"]
                cached = traj_tok["cached_in"]
            else:
                uncached = cached = None
            normalized: dict[str, int | None] = {
                "uncached_in": uncached,
                "cached_in": cached,
                "output": out,
                "total": tot if _is_nonneg_int(tot) else inp + out,
            }
            if uncached is not None and cached is not None and uncached + cached < inp:
                normalized["unallocated_in"] = inp - uncached - cached
            return normalized

    if not isinstance(usage, dict) or not usage:
        return {"uncached_in": None, "cached_in": None, "output": None, "total": None}

    if harness == "codex":
        inp = usage.get("input_tokens")
        cached = usage.get("cached_input_tokens")
        out = usage.get("output_tokens")
        tot = usage.get("total_tokens")
        if _is_nonneg_int(inp) and _is_nonneg_int(out):
            total = tot if _is_nonneg_int(tot) and tot >= inp + out else inp + out
            if _is_nonneg_int(cached) and cached <= inp:
                uncached = inp - cached
                res: dict[str, int | None] = {
                    "uncached_in": uncached,
                    "cached_in": cached,
                    "output": out,
                    "total": total,
                }
                if uncached + cached + out < total:
                    res["unallocated_in"] = total - (uncached + cached + out)
                return res
            return {
                "uncached_in": None,
                "cached_in": None,
                "output": out,
                "total": total,
                "unallocated_in": inp,
            }

    elif harness == "claude":
        inp = usage.get("input_tokens")
        cw = usage.get("cache_creation_input_tokens")
        cr = usage.get("cache_read_input_tokens")
        out = usage.get("output_tokens")
        tot = usage.get("total_tokens")
        if _is_nonneg_int(inp) and _is_nonneg_int(out):
            if _is_nonneg_int(cw) and _is_nonneg_int(cr):
                uncached = inp + cw
                total = tot if _is_nonneg_int(tot) and tot >= uncached + cr + out else uncached + cr + out
                res = {"uncached_in": uncached, "cached_in": cr, "output": out, "total": total}
                if uncached + cr + out < total:
                    res["unallocated_in"] = total - (uncached + cr + out)
                return res
            known_total = tot if _is_nonneg_int(tot) and tot >= inp + out else None
            return {
                "uncached_in": None,
                "cached_in": None,
                "output": out,
                "total": known_total,
                "unallocated_in": (known_total - out) if known_total is not None else inp,
            }

    elif harness in ("pi", "dsh"):
        if harness == "pi":
            inp, cw, cr, out, tot = (
                usage.get("input"),
                usage.get("cacheWrite"),
                usage.get("cacheRead"),
                usage.get("output"),
                usage.get("totalTokens"),
            )
        else:
            inp, cw, cr, out, tot = (
                usage.get("inputTokens"),
                usage.get("cacheWriteTokens"),
                usage.get("cacheReadTokens"),
                usage.get("outputTokens"),
                usage.get("totalTokens"),
            )
        if all(_is_nonneg_int(v) for v in (inp, cw, cr, out)):
            uncached = inp + cw
            known_sum = uncached + cr + out
            total = tot if _is_nonneg_int(tot) and tot >= known_sum else known_sum
            res = {"uncached_in": uncached, "cached_in": cr, "output": out, "total": total}
            if known_sum < total:
                res["unallocated_in"] = total - known_sum
            return res
        # Partial split (e.g. DSH reports exact totalTokens but omits cacheReadTokens/cacheWriteTokens):
        # preserve verified total/output and mark unknown input split rather than assuming 0.
        if _is_nonneg_int(tot):
            res = {
                "uncached_in": None,
                "cached_in": None,
                "output": out if _is_nonneg_int(out) else None,
                "total": tot,
            }
            if _is_nonneg_int(out) and tot >= out:
                res["unallocated_in"] = tot - out
            return res

    elif harness == "penguin":
        inp = usage.get("input_tokens")
        out = usage.get("output_tokens")
        tot = usage.get("total_tokens")
        cached = usage.get("cached_input_tokens")
        if _is_nonneg_int(inp) and _is_nonneg_int(out):
            total = tot if _is_nonneg_int(tot) and tot >= inp + out else inp + out
            if _is_nonneg_int(cached) and cached <= inp:
                uncached = inp - cached
                res = {"uncached_in": uncached, "cached_in": cached, "output": out, "total": total}
                if uncached + cached + out < total:
                    res["unallocated_in"] = total - (uncached + cached + out)
                return res
            return {
                "uncached_in": None,
                "cached_in": None,
                "output": out,
                "total": total,
                "unallocated_in": inp,
            }

    return {"uncached_in": None, "cached_in": None, "output": None, "total": None}


def add_tokens(acc: dict[str, int], item: dict[str, int | None], missing_flags: dict[str, int]) -> None:
    for key in ("uncached_in", "cached_in", "output", "total"):
        val = item.get(key)
        if _is_nonneg_int(val):
            acc[key] += val
        if not _is_nonneg_int(val) or (key in ("uncached_in", "cached_in") and item.get("unallocated_in")):
            missing_flags[key] += 1


def _mean_sd(values: list[float]) -> tuple[float | None, float | None, float | None]:
    if not values:
        return None, None, None
    mean = sum(values) / len(values)
    sd_sample = (
        math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))
        if len(values) >= 2
        else None
    )
    sd_pop = math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))
    return mean, sd_sample, sd_pop


def _is_timeout_row(row: dict) -> bool:
    error_type = str(row.get("error_type") or "").lower()
    err = str(row.get("error") or "").lower()
    return "timeout" in error_type or "exceeded" in err or "timeout" in err


def summarize_stage_dir(stage_dir: Path) -> dict:
    run_meta = read_json(stage_dir / "run.json")
    repeat = int(run_meta.get("repeat", 1))
    harness = run_meta["fixed"]["target"]
    ids = run_meta["ids"]

    per_repeat = []
    tokens = {"uncached_in": 0, "cached_in": 0, "output": 0, "total": 0}
    missing = {"uncached_in": 0, "cached_in": 0, "output": 0, "total": 0}
    elapsed_sec = 0.0
    llm_sec = 0.0
    llm_cases = 0
    llm_timed_reqs = 0
    llm_expected_reqs = 0
    llm_req_gap_cases = 0
    total_cases = 0
    expected_total_cases = len(ids) * repeat

    for rep in range(1, repeat + 1):
        correct = 0
        graded = 0
        completed = 0
        exec_errors = 0
        timeouts = 0
        for case_id in ids:
            result_path = stage_dir / "cases" / str(rep) / case_id / "result.json"
            if not result_path.is_file():
                continue
            row = read_json(result_path)
            total_cases += 1
            completed += 1
            status = row.get("status")
            if status == "graded" and row.get("score") in (0, 1):
                graded += 1
                correct += int(row["score"])
            elif status in ("execution_error", "grading_error", "unsupported"):
                exec_errors += 1
            if _is_timeout_row(row):
                timeouts += 1
            if isinstance(row.get("elapsed_seconds"), (int, float)):
                elapsed_sec += float(row["elapsed_seconds"])
            traj = row.get("trajectory")
            usage = row.get("usage") or {}
            tok = normalize_tokens(harness, usage, traj)
            add_tokens(tokens, tok, missing)
            case_llm, t_reqs, exp_reqs = extract_case_llm_metrics(harness, usage, traj)
            if case_llm is not None:
                llm_sec += case_llm
                llm_cases += 1
                llm_timed_reqs += t_reqs
            if exp_reqs is not None:
                llm_expected_reqs += exp_reqs
                if t_reqs < exp_reqs:
                    llm_req_gap_cases += 1
        acc = (correct / graded) if graded else None
        # Strict accuracy uses the planned case count (`len(ids)`), not just files on disk.
        strict_acc = (correct / len(ids)) if ids else None
        per_repeat.append({
            "repeat": rep,
            "correct": correct,
            "graded": graded,
            "completed": completed,
            "expected": len(ids),
            "exec_errors": exec_errors,
            "timeouts": timeouts,
            "accuracy": acc,
            "strict_accuracy": strict_acc,
        })

    accs = [r["accuracy"] for r in per_repeat if r["accuracy"] is not None]
    strict_accs = [r["strict_accuracy"] for r in per_repeat if r["strict_accuracy"] is not None]
    mean_acc, sd_sample, sd_pop = _mean_sd(accs)
    strict_mean, strict_sd_sample, strict_sd_pop = _mean_sd(strict_accs)
    llm_partial = (llm_cases < total_cases) or (total_cases < expected_total_cases) or (llm_req_gap_cases > 0)
    return {
        "stage": run_meta.get("stage"),
        "harness": harness,
        "model": run_meta.get("logical_model") or run_meta["fixed"]["model"]["model"],
        "method": run_meta.get("method"),
        "repeat": repeat,
        "valid_repeats": len(accs),
        "ids": ids,
        "state_sha256": run_meta.get("state_sha256"),
        "per_repeat": per_repeat,
        "mean_pct": mean_acc * 100 if mean_acc is not None else None,
        "sd_sample_pct": sd_sample * 100 if sd_sample is not None else None,
        "sd_pop_pct": sd_pop * 100 if sd_pop is not None else None,
        "strict_mean_pct": strict_mean * 100 if strict_mean is not None else None,
        "strict_sd_sample_pct": strict_sd_sample * 100 if strict_sd_sample is not None else None,
        "strict_sd_pop_pct": strict_sd_pop * 100 if strict_sd_pop is not None else None,
        "tokens": tokens,
        "missing_token_cases": missing,
        "elapsed_sec": elapsed_sec,
        "llm_sec": llm_sec if llm_cases > 0 else None,
        "llm_cases": llm_cases,
        "llm_timed_reqs": llm_timed_reqs,
        "llm_expected_reqs": llm_expected_reqs,
        "llm_req_gap_cases": llm_req_gap_cases,
        "llm_partial": llm_partial,
        "total_cases": total_cases,
        "expected_total_cases": expected_total_cases,
    }


def _find_trial_dir(result_path: Path, attempt_dir: Path) -> Path:
    cur = result_path.parent
    while cur != attempt_dir and cur.parent != cur:
        if (cur / "request.json").is_file():
            return cur
        cur = cur.parent
    return result_path.parent.parent


def summarize_train_dir(train_dir: Path, baseline_dir: Path | None = None) -> dict:
    frozen = read_json(train_dir / "frozen.json")
    train_run = read_json(train_dir / "run.json") if (train_dir / "run.json").is_file() else {}
    train_ids: list[str] = list(train_run.get("ids") or [])
    harness = frozen["fixed"]["target"]
    attempt_dir = train_dir / frozen["attempt"]
    initial_sha = frozen.get("initial_sha256")
    frozen_sha = frozen.get("state_sha256")
    rsi_run = None
    final_dir = None
    continuous = frozen.get("method") == "rsiagent-v2"
    native = frozen.get("method") == "rsiagent-v3"
    if native:
        root = attempt_dir / "optimizer/penguin-optimizer"
        rsi_run = read_json(root / "result.json")
        score = rsi_run["submitted_train"]
        if (rsi_run["variant"] != "hle-native-v3" or rsi_run["state_sha256"] != frozen_sha
                or score["expected"] != len(train_ids) or score["graded"] != len(train_ids)):
            raise ValueError("RSIAgent V3 submission mismatch")
    elif continuous:
        root = attempt_dir / "optimizer/penguin-optimizer"
        rsi_run = read_json(root / "result.json")
        final_dir = root / "measurements/locked-train/target"
        if (rsi_run["variant"] != "hle-continuous-v2" or rsi_run["state_sha256"] != frozen_sha
                or rsi_run["train_covered"] != len(train_ids) or rsi_run["final_receipt"] != "locked-train"):
            raise ValueError("Continuous RSIAgent provenance mismatch")
    elif frozen.get("method") == "rsiagent":
        root = attempt_dir / "optimizer/penguin-optimizer"
        rsi_run = read_json(root / "result.json")
        final_ref = rsi_run["final_receipt"]
        final_dir = root / "measurements" / final_ref / "target"
        if (rsi_run["state_sha256"] != frozen_sha or rsi_run["deep_used"] != len(train_ids)
                or final_ref != frozen.get("final_receipt")
                or rsi_run["memory_sha256"] != frozen.get("memory_sha256")):
            raise ValueError("RSIAgent provenance mismatch")

    tokens = {"uncached_in": 0, "cached_in": 0, "output": 0, "total": 0}
    missing = {"uncached_in": 0, "cached_in": 0, "output": 0, "total": 0}
    baseline_elapsed_sec = 0.0
    baseline_llm_sec: float | None = None
    baseline_llm_partial = False
    rollout_llm_sec = 0.0
    rollout_cases = 0
    llm_rollout_cases = 0
    rollout_timed_reqs = 0
    rollout_expected_reqs = 0
    rollout_req_gap_cases = 0

    baseline_summary = None
    baseline_matches = False
    if baseline_dir is not None and (baseline_dir / "run.json").is_file():
        baseline_summary = summarize_stage_dir(baseline_dir)
        baseline_matches = (
            (not initial_sha or baseline_summary.get("state_sha256") == initial_sha)
            and (not train_ids or baseline_summary.get("ids") == train_ids)
        )
        if rsi_run and (not baseline_matches or read_json(baseline_dir / "run.json")["fixed"] != frozen["fixed"]):
            raise ValueError("RSIAgent baseline does not match training conditions")
        for k in tokens:
            tokens[k] += baseline_summary["tokens"][k]
            missing[k] += baseline_summary["missing_token_cases"][k]
        baseline_elapsed_sec = baseline_summary["elapsed_sec"]
        baseline_llm_sec = baseline_summary["llm_sec"]
        baseline_llm_partial = baseline_summary["llm_partial"]

    if rsi_run and baseline_summary is None:
        raise ValueError("Provide the matching --baseline-dir for RSIAgent accounting")
    trial_buckets: dict[Path, list[dict]] = {}
    rollout_elapsed_sec = 0.0
    # V3 grades the learner's final answers directly. Its workspace is never a source of rollouts.
    result_paths = [] if native else sorted(attempt_dir.rglob("result.json"))
    for result_path in result_paths:
        if rsi_run and not result_path.is_relative_to(root / "measurements"):
            continue  # Never count optimizer-authored workspace copies.
        relative = result_path.relative_to(attempt_dir)
        if result_path.parent.name == "penguin-optimizer" or "attempts" in relative.parts:
            continue
        row = read_json(result_path)
        if "harness" in row and "usage" in row and "id" in row:
            rollout_cases += 1
            trial_dir = _find_trial_dir(result_path, attempt_dir)
            trial_buckets.setdefault(trial_dir, []).append(row)
            if isinstance(row.get("elapsed_seconds"), (int, float)):
                rollout_elapsed_sec += float(row["elapsed_seconds"])
            traj = row.get("trajectory")
            usage = row.get("usage") or {}
            tok = normalize_tokens(row["harness"], usage, traj)
            add_tokens(tokens, tok, missing)
            case_llm, t_reqs, exp_reqs = extract_case_llm_metrics(row["harness"], usage, traj)
            if case_llm is not None:
                rollout_llm_sec += case_llm
                llm_rollout_cases += 1
                rollout_timed_reqs += t_reqs
            if exp_reqs is not None:
                rollout_expected_reqs += exp_reqs
                if t_reqs < exp_reqs:
                    rollout_req_gap_cases += 1

    rollout_trials = []
    frozen_rows_by_id: dict[str, dict] = {}
    for trial_dir in sorted(trial_buckets.keys()):
        rows = trial_buckets[trial_dir]
        req_file = trial_dir / "request.json"
        req = read_json(req_file) if req_file.is_file() else {}
        cand_sha = req.get("state_sha256") or rows[0].get("state_sha256")
        is_frozen = bool(frozen_sha and cand_sha == frozen_sha)
        if rsi_run:
            # A practice/retry may have identical Skill bytes. Score the locked batch only.
            is_frozen = is_frozen and trial_dir == final_dir
            if trial_dir == final_dir and (not is_frozen or req["ids"] != train_ids
                    or sorted(r["id"] for r in rows) != sorted(train_ids)
                    or any(r["state_sha256"] != frozen_sha or r["status"] != "graded"
                           or r["score"] not in (0, 1) for r in rows)):
                raise ValueError("Invalid RSIAgent final training measurements")
        expected = len(req["ids"]) if isinstance(req.get("ids"), list) else len(rows)
        correct = sum(1 for r in rows if r.get("status") == "graded" and r.get("score") == 1)
        graded = sum(1 for r in rows if r.get("status") == "graded" and r.get("score") in (0, 1))
        exec_errors = sum(1 for r in rows if r.get("status") in ("execution_error", "grading_error", "unsupported"))
        timeouts = sum(1 for r in rows if _is_timeout_row(r))
        completed = len(rows)
        if is_frozen:
            for r in rows:
                cid = r.get("id")
                if not cid:
                    continue
                prev = frozen_rows_by_id.get(cid)
                # Prefer graded measurements over errors; later graded updates override earlier ones.
                if prev is None or r.get("status") == "graded" or prev.get("status") != "graded":
                    frozen_rows_by_id[cid] = r
        rollout_trials.append({
            "trial": str(trial_dir.relative_to(attempt_dir)),
            "state_sha256": cand_sha,
            "is_frozen": is_frozen,
            "expected": expected,
            "completed": completed,
            "graded": graded,
            "correct": correct,
            "exec_errors": exec_errors,
            "timeouts": timeouts,
            "accuracy": (correct / graded) if graded else None,
            "strict_accuracy": (correct / expected) if expected else None,
        })

    if continuous and (final_dir not in trial_buckets or rollout_cases != len(train_ids)):
        raise ValueError("Continuous RSIAgent locked measurement count mismatch")
    if rsi_run and not continuous and not native and (final_dir not in trial_buckets or
                    rollout_cases != 2 * len(train_ids) + len(rsi_run["baseline_repairs"])):
        raise ValueError("Incomplete RSIAgent measurements or unexpected training budget")

    # Compute Frozen State Train Core Metric by merging all rollouts of frozen_sha over train_ids.
    frozen_train = None
    expected_train_count = len(train_ids) if train_ids else len(frozen_rows_by_id)
    if frozen_rows_by_id:
        eval_ids = train_ids if train_ids else sorted(frozen_rows_by_id.keys())
        covered = sum(1 for cid in eval_ids if cid in frozen_rows_by_id)
        graded_rows = [
            frozen_rows_by_id[cid]
            for cid in eval_ids
            if cid in frozen_rows_by_id
            and frozen_rows_by_id[cid].get("status") == "graded"
            and frozen_rows_by_id[cid].get("score") in (0, 1)
        ]
        correct = sum(int(r["score"]) for r in graded_rows)
        graded = len(graded_rows)
        # Also check if there were multiple full-set evaluations of the frozen state (e.g. k > 1)
        full_eval_trials = [
            t for t in rollout_trials
            if t["is_frozen"] and t["expected"] == expected_train_count and t["graded"] == expected_train_count
        ]
        if len(full_eval_trials) >= 2:
            f_mean, f_sd_s, f_sd_p = _mean_sd([t["accuracy"] for t in full_eval_trials if t["accuracy"] is not None])
            fs_mean, fs_sd_s, _ = _mean_sd([t["strict_accuracy"] for t in full_eval_trials if t["strict_accuracy"] is not None])
            frozen_train = {
                "source": "multi_full_rollout",
                "n_trials": len(full_eval_trials),
                "expected": expected_train_count,
                "covered": covered,
                "graded": graded,
                "correct": correct,
                "mean_pct": f_mean * 100 if f_mean is not None else None,
                "sd_sample_pct": f_sd_s * 100 if f_sd_s is not None else None,
                "sd_pop_pct": f_sd_p * 100 if f_sd_p is not None else None,
                "strict_mean_pct": fs_mean * 100 if fs_mean is not None else None,
                "strict_sd_sample_pct": fs_sd_s * 100 if fs_sd_s is not None else None,
            }
        else:
            frozen_rolls = [t for t in rollout_trials if t["is_frozen"]]
            frozen_train = {
                "source": "merged_frozen_rollouts" if len(frozen_rolls) > 1 else "rollout",
                "n_trials": len(frozen_rolls),
                "expected": expected_train_count,
                "covered": covered,
                "graded": graded,
                "correct": correct,
                "mean_pct": (correct / graded) * 100 if graded else None,
                "sd_sample_pct": None,
                "sd_pop_pct": 0.0 if graded else None,
                "strict_mean_pct": (correct / expected_train_count) * 100 if expected_train_count else None,
                "strict_sd_sample_pct": None,
            }
    elif frozen_sha and initial_sha and frozen_sha == initial_sha and baseline_summary is not None and baseline_matches:
        r0 = baseline_summary["per_repeat"][0] if baseline_summary["per_repeat"] else {}
        frozen_train = {
            "source": "kept_baseline",
            "n_trials": len(baseline_summary["per_repeat"]),
            "expected": r0.get("expected", 0),
            "covered": r0.get("completed", 0),
            "graded": r0.get("graded", 0),
            "correct": r0.get("correct", 0),
            "mean_pct": baseline_summary["mean_pct"],
            "sd_sample_pct": baseline_summary["sd_sample_pct"],
            "sd_pop_pct": baseline_summary["sd_pop_pct"],
            "strict_mean_pct": baseline_summary["strict_mean_pct"],
            "strict_sd_sample_pct": baseline_summary["strict_sd_sample_pct"],
        }

    optimizer_dir = attempt_dir / "optimizer" / "penguin-optimizer"
    log_dirs = (optimizer_dir / "engine" / "penguin-logs", optimizer_dir / "diagnostics")
    cost_file = next(
        (directory / "penguin-cost-by-model.json" for directory in log_dirs
         if (directory / "penguin-cost-by-model.json").is_file()),
        None,
    )
    opt_expected_reqs = 0
    if cost_file is not None:
        data = read_json(cost_file)
        groups = data.get("groups") if isinstance(data, dict) else (data if isinstance(data, list) else [])
        for g in groups or []:
            if not isinstance(g, dict):
                continue
            cr = int(g.get("cacheRead") or 0)
            cw = int(g.get("cacheWrite") or 0)
            out = int(g.get("output") or 0)
            tot = int(g.get("total") or (cr + cw + out))
            if isinstance(g.get("requests"), int):
                opt_expected_reqs += g["requests"]
            tokens["uncached_in"] += cw
            tokens["cached_in"] += cr
            tokens["output"] += out
            tokens["total"] += tot
    else:
        for k in missing:
            missing[k] += 1

    optimizer_llm_sec: float | None = None
    optimizer_timed_reqs = 0
    for directory in log_dirs:
        opt_llm, opt_treqs = extract_optimizer_trace_llm_sec(directory)
        if opt_llm is not None:
            optimizer_llm_sec = opt_llm
            optimizer_timed_reqs = opt_treqs
            break

    # Only report a combined Train Pure LLM Time when target rollouts actually have LLM timing!
    # Never report optimizer-only time as total Train LLM time for harnesses without LLM timestamps.
    target_has_llm = (rollout_cases == 0) or (llm_rollout_cases > 0)
    combined_llm_sec: float | None = None
    llm_partial = False
    if target_has_llm:
        total_llm = 0.0
        any_llm = False
        if baseline_llm_sec is not None:
            total_llm += baseline_llm_sec
            any_llm = True
        elif baseline_summary is not None and baseline_summary["total_cases"] > 0:
            llm_partial = True
        if llm_rollout_cases > 0:
            total_llm += rollout_llm_sec
            any_llm = True
        if optimizer_llm_sec is not None:
            total_llm += optimizer_llm_sec
            any_llm = True
        else:
            llm_partial = True
        if (
            baseline_llm_partial
            or llm_rollout_cases < rollout_cases
            or rollout_req_gap_cases > 0
            or (opt_expected_reqs > 0 and optimizer_timed_reqs < opt_expected_reqs)
        ):
            llm_partial = True
        combined_llm_sec = total_llm if any_llm else None

    optimizer_elapsed_sec = None
    for directory in log_dirs:
        outcome_file = directory / "penguin-outcome.json"
        if not outcome_file.is_file():
            continue
        outcome = read_json(outcome_file)
        started = outcome.get("started_at_ms")
        finished = outcome.get("finished_at_ms")
        if isinstance(started, (int, float)) and isinstance(finished, (int, float)) and finished >= started:
            optimizer_elapsed_sec = (finished - started) / 1000.0
            break

    # RSIAgent repairs and the locked training batch run outside the Penguin session.
    training_elapsed_sec = rsi_run["training_elapsed_sec"] if rsi_run else optimizer_elapsed_sec
    # Other Target rollouts execute inside the Optimizer lifetime. In older runs
    # without outcome timestamps, summed case time is the available fallback.
    elapsed_sec = baseline_elapsed_sec + (training_elapsed_sec if training_elapsed_sec is not None else rollout_elapsed_sec)

    return {
        "stage": "train",
        "harness": harness,
        "method": frozen.get("method"),
        "initial_sha256": initial_sha,
        "state_sha256": frozen_sha,
        "rollout_cases": rollout_cases,
        "llm_rollout_cases": llm_rollout_cases,
        "rollout_timed_reqs": rollout_timed_reqs,
        "rollout_expected_reqs": rollout_expected_reqs,
        "rollout_req_gap_cases": rollout_req_gap_cases,
        "optimizer_llm_sec": optimizer_llm_sec,
        "optimizer_timed_reqs": optimizer_timed_reqs,
        "optimizer_expected_reqs": opt_expected_reqs,
        "optimizer_elapsed_sec": optimizer_elapsed_sec,
        "training_elapsed_sec": training_elapsed_sec,
        "rsiagent": rsi_run,
        "baseline_elapsed_sec": baseline_elapsed_sec,
        "baseline_summary": baseline_summary,
        "rollout_trials": rollout_trials,
        "frozen_train": frozen_train,
        "tokens": tokens,
        "missing_token_cases": missing,
        "elapsed_sec": elapsed_sec,
        "llm_sec": combined_llm_sec,
        "llm_partial": llm_partial,
    }


def fmt_tokens(tok: dict[str, int], missing: dict[str, int]) -> str:
    def f(key: str) -> str:
        s = f"{tok[key]:,}"
        return f"{s}*" if missing[key] > 0 else s

    buckets = f"{f('uncached_in')} / {f('cached_in')} / {f('output')} / {f('total')}"
    return buckets + (" (* partial coverage)" if any(missing.values()) else "")


def fmt_sd(val: float | None) -> str:
    return f"{val:.2f}%" if val is not None else "N/A (n<2)"


def estimate_cost(tok: dict[str, int], pin: float, pcache: float, pout: float) -> float:
    return (tok["uncached_in"] * pin + tok["cached_in"] * pcache + tok["output"] * pout) / 1_000_000.0


def print_stage_summary(label: str, st: dict, pricing: tuple[float, float, float] | None) -> None:
    print(f"=== {label} ({st['harness']} / {st['model']} / method={st['method']}, repeat={st['repeat']}) ===")
    any_non_full_graded = False
    for r in st["per_repeat"]:
        acc_str = f"{r['accuracy'] * 100:.2f}%" if r["accuracy"] is not None else "N/A"
        extras = []
        if r["completed"] < r["expected"]:
            any_non_full_graded = True
            extras.append(f"INCOMPLETE {r['completed']}/{r['expected']}")
        if r["exec_errors"] > 0 or r["graded"] < r["expected"]:
            any_non_full_graded = True
            strict_str = f"{r['strict_accuracy'] * 100:.2f}%" if r["strict_accuracy"] is not None else "N/A"
            extras.append(f"err={r['exec_errors']}, strict(planned)={r['correct']}/{r['expected']} ({strict_str})")
        if r["timeouts"] > 0:
            extras.append(f"timeout={r['timeouts']}")
        extra_txt = f" [{'; '.join(extras)}]" if extras else ""
        print(f"  Repeat {r['repeat']}: {r['correct']}/{r['graded']} (done {r['completed']}/{r['expected']}) = {acc_str}{extra_txt}")
    if st["mean_pct"] is not None:
        print(f"  Mean ± SD (graded, sample ddof=1):     {st['mean_pct']:.2f}% ± {fmt_sd(st['sd_sample_pct'])}")
        print(f"  Mean ± SD (graded, population ddof=0): {st['mean_pct']:.2f}% ± {fmt_sd(st['sd_pop_pct'])}")
    if any_non_full_graded and st["strict_mean_pct"] is not None:
        print(f"  Mean ± SD (strict planned, ddof=1):    {st['strict_mean_pct']:.2f}% ± {fmt_sd(st['strict_sd_sample_pct'])}")
    print(f"  Tokens (Uncached / Cached / Output / Total): {fmt_tokens(st['tokens'], st['missing_token_cases'])}")
    if st["llm_sec"] is not None:
        star = "*" if st["llm_partial"] else ""
        req_note = ""
        if st["llm_expected_reqs"] > 0:
            req_note = f"; timed {st['llm_timed_reqs']}/{st['llm_expected_reqs']} reqs"
        print(f"  Pure LLM Inference Time (s): {st['llm_sec']:.1f}{star} ({st['llm_cases']}/{st['expected_total_cases']} cases{req_note})")
    else:
        print(f"  Pure LLM Inference Time (s): N/A (harness {st['harness']!r} has no per-request LLM timestamps)")
    print(f"  Summed Case Time (s):        {st['elapsed_sec']:.1f} (sum of per-case env.run() durations; excludes Judge)")
    if pricing:
        partial = " (known buckets only)" if any(st["missing_token_cases"].values()) else ""
        print(f"  Estimated Cost:              ¥{estimate_cost(st['tokens'], *pricing):.2f}{partial}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-dir", type=Path, help="Test/Baseline stage dir (e.g. test-initial or test-skillopt)")
    parser.add_argument("--train-dir", type=Path, help="Train stage dir (e.g. skillopt)")
    parser.add_argument("--baseline-dir", type=Path, help="Optional baseline dir to inspect alone or include in Train totals")
    parser.add_argument("--price-in", type=float, default=None, help="Uncached input price per 1M tokens")
    parser.add_argument("--price-cache", type=float, default=None, help="Cached input price per 1M tokens")
    parser.add_argument("--price-out", type=float, default=None, help="Output price per 1M tokens")
    args = parser.parse_args()

    if not args.test_dir and not args.train_dir and not args.baseline_dir:
        parser.error("Provide at least --test-dir, --train-dir, or --baseline-dir")

    pricing = None
    if args.price_in is not None and args.price_cache is not None and args.price_out is not None:
        pricing = (args.price_in, args.price_cache, args.price_out)

    if args.baseline_dir and not args.train_dir:
        bs = summarize_stage_dir(args.baseline_dir)
        print_stage_summary("BASELINE", bs, pricing)

    if args.train_dir:
        tr = summarize_train_dir(args.train_dir, args.baseline_dir)
        print(f"=== TRAIN ({tr['harness']} / {tr['method']}, rollouts={tr['rollout_cases']}) ===")
        bs = tr["baseline_summary"]
        if bs is not None and bs["mean_pct"] is not None:
            r0 = bs["per_repeat"][0]
            b_extra = f" [err={r0['exec_errors']}, strict={bs['strict_mean_pct']:.2f}%]" if r0["exec_errors"] > 0 else ""
            print(f"  Baseline Train Acc:          {r0['correct']}/{r0['graded']} (done {r0['completed']}/{r0['expected']}) = {bs['mean_pct']:.2f}%{b_extra}")
        if tr["method"] == "rsiagent-v3":
            audit = tr["rsiagent"]
            submitted = audit["submitted_train"]
            delta = tr["tokens"]["total"] - bs["tokens"]["total"]
            print(f"  Incremental train tokens:    {delta:,} (known usage, excludes reused baseline and judge)")
            print(f"  Final training submissions:  {submitted['correct']}/{submitted['expected']} "
                  f"({submitted['empty']} empty), no frozen train retest")
            print(f"  Optional feedback requests:  {audit['feedback_requests']}, "
                  f"session {audit['session_wall_sec']:.1f}s, final grading {audit['final_grading_sec']:.1f}s")
        elif tr["method"] == "rsiagent-v2":
            audit = tr["rsiagent"]
            if bs:
                delta = tr["tokens"]["total"] - bs["tokens"]["total"]
                print(f"  Incremental train tokens:    {delta:,} (known usage, excludes reused baseline and judge)")
            print(f"  Plugin reads: {audit['plugin_reads']}, subagent calls: {audit['subagent_calls']}, "
                  f"turn limit: {audit['max_turns']}")
            print(f"  Continuous session: {audit['train_covered']} IDs, {audit['verified_answers']} verified answers, "
                  f"{audit['session_wall_sec']:.1f}s, locked evaluation {audit['locked_wall_sec']:.1f}s")
        elif tr["rsiagent"]:
            audit = tr["rsiagent"]
            print(f"  RSIAgent: deep={audit['deep_used']}, baseline repairs={len(audit['baseline_repairs'])}, "
                  f"locked train receipt={audit['final_receipt']}, training wall={tr['training_elapsed_sec']:.1f}s")
        for idx, t in enumerate(tr["rollout_trials"], 1):
            acc_str = f"{t['accuracy'] * 100:.2f}%" if t["accuracy"] is not None else "N/A"
            tag = " *FROZEN*" if t["is_frozen"] else ""
            extras = []
            if t["exec_errors"] > 0 or t["graded"] < t["expected"]:
                s_str = f"{t['strict_accuracy'] * 100:.2f}%" if t["strict_accuracy"] is not None else "N/A"
                extras.append(f"err={t['exec_errors']}, strict={s_str}")
            if t["timeouts"] > 0:
                extras.append(f"timeout={t['timeouts']}")
            extra_txt = f" [{'; '.join(extras)}]" if extras else ""
            sha_short = (t["state_sha256"] or "unknown")[:8]
            print(
                f"  Rollout #{idx} (@{sha_short}{tag}): "
                f"{t['correct']}/{t['graded']} (done {t['completed']}/{t['expected']}) = {acc_str}{extra_txt}"
            )
        ft = tr["frozen_train"]
        if ft is not None and ft["mean_pct"] is not None:
            cov_note = f"{ft['correct']}/{ft['graded']}, covered {ft['covered']}/{ft['expected']}"
            if ft["source"] == "multi_full_rollout":
                print(f"  Frozen Train Core Metric:    {ft['mean_pct']:.2f}% ± {fmt_sd(ft['sd_sample_pct'])} ({ft['n_trials']} full rollouts, n={ft['expected']})")
            else:
                print(f"  Frozen Train Core Metric:    {ft['mean_pct']:.2f}% ({cov_note}; source={ft['source']})")
            if ft["strict_mean_pct"] is not None and abs(ft["strict_mean_pct"] - ft["mean_pct"]) > 1e-6:
                print(f"  Frozen Train (strict plan):  {ft['strict_mean_pct']:.2f}% ({ft['correct']}/{ft['expected']})")
        print(f"  Tokens (Uncached / Cached / Output / Total): {fmt_tokens(tr['tokens'], tr['missing_token_cases'])}")
        if tr["llm_sec"] is not None:
            star = "*" if tr["llm_partial"] else ""
            req_info = []
            if tr["rollout_expected_reqs"] > 0:
                req_info.append(f"rollout reqs {tr['rollout_timed_reqs']}/{tr['rollout_expected_reqs']}")
            if tr["optimizer_expected_reqs"] > 0:
                req_info.append(f"opt reqs {tr['optimizer_timed_reqs']}/{tr['optimizer_expected_reqs']}")
            suffix = f" ({'; '.join(req_info)})" if req_info else ""
            print(f"  Pure LLM Inference Time (s): {tr['llm_sec']:.1f}{star}{suffix}")
        else:
            opt_note = f"; optimizer-only: {tr['optimizer_llm_sec']:.1f}s" if tr["optimizer_llm_sec"] is not None else ""
            print(f"  Pure LLM Inference Time (s): N/A (target harness {tr['harness']!r} has no per-request LLM timestamps{opt_note})")
        if tr["training_elapsed_sec"] is not None:
            print(
                f"  Combined Stage Time (s):     {tr['elapsed_sec']:.1f} "
                f"(baseline summed {tr['baseline_elapsed_sec']:.1f}s + training wall {tr['training_elapsed_sec']:.1f}s)"
            )
        else:
            print(f"  Summed Case Time (s):        {tr['elapsed_sec']:.1f}")
        if pricing:
            partial = " (known buckets only)" if any(tr["missing_token_cases"].values()) else ""
            print(f"  Estimated Cost:              ¥{estimate_cost(tr['tokens'], *pricing):.2f}{partial}")

    if args.test_dir:
        te = summarize_stage_dir(args.test_dir)
        print_stage_summary("TEST", te, pricing)


if __name__ == "__main__":
    main()
