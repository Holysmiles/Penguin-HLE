"""Host-only V3 telemetry. Never mounted in Penguin or consumed by the evaluator."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import signal
import sys
import threading
import time

from ..runtime import digest_file, write_json
from ..experiment import read
from .audit_rsiagent_v3 import audit, observe_tools
from .rsiagent_v3 import ATTEMPT, METHOD, SKILL, selection
from .v3_snapshots import archive_drafts, draft_stats, MIN_FREE

INTERVAL = 30
SNAPSHOT_INTERVAL = 300


def optional(path):
    return read(path) if path.is_file() else {}


def grades(folder):
    """One read of each private receipt. Report only aggregates."""
    counts, seen, missed, improved = Counter(), set(), set(), set()
    last = 0
    for file in sorted(folder.glob("*.json")):
        row = read(file)
        grade = row["grade"]
        key = row["id"]
        seen.add(key)
        last = max(last, file.stat().st_mtime)
        counts["requests"] += 1
        if grade.get("error_type") == "VerifierTimeoutError":
            counts["timeouts"] += 1
        if grade.get("status") != "graded" or grade.get("reward") not in (0, 1):
            counts["errors"] += 1
        else:
            counts["graded"] += 1
            if grade.get("method") == "verifier_timeout":
                continue
            if grade["reward"] == 0:
                missed.add(key)
            elif key in missed:
                improved.add(key)
    return {"requests": counts["requests"], "graded": counts["graded"], "errors": counts["errors"],
            "timeouts": counts["timeouts"], "distinct_ids": len(seen),
            "ids_with_later_pass": len(improved), "last_receipt": last}


def tests(folder, detailed=False):
    header = optional(folder / "run.json")
    counts = Counter()
    for key in header.get("ids", []):
        case = folder / "cases/1" / key
        receipt = optional(case / "verifier/grading.json")
        if receipt.get("status") == "graded":
            counts["graded"] += 1
            counts["correct"] += int(receipt.get("reward") == 1)
        if detailed or receipt.get("status") != "graded":
            row = optional(case / "result.json")
            if row.get("status") in ("execution_error", "grading_error", "unsupported"):
                counts["errors"] += 1
            if detailed:
                if row.get("metadata", {}).get("skill_reads", {}).get("status") == "verified":
                    counts["skill_verified"] += 1
                counts["agent_timeouts"] += int(bool(row.get("agent_timeout_count")))
                counts["verifier_timeouts"] += int(bool(row.get("verifier_timeout_count")))
    result = {"expected": len(header.get("ids", [])), "graded": counts["graded"],
              "correct": counts["correct"], "errors": counts["errors"]}
    if detailed:
        result.update({k: counts[k] for k in ("skill_verified", "agent_timeouts", "verifier_timeouts")})
    return result


def review(train, observations=None):
    """Post-training diagnostics do not decide which Skill or answers are evaluated."""
    root = train / ATTEMPT
    meta = read(root / "result.json")
    feedback = grades(root / "feedback")
    logs = root / "engine/penguin-logs"
    observed = observations if observations is not None else observe_tools(root)
    requests = read(logs / "model-requests.json")
    http = Counter(str(r.get("status") or "no_response") for r in requests)
    entry = train / "state" / SKILL
    files = [p for p in entry.parent.rglob("*") if p.is_file() and not p.is_symlink()]
    answer_stats = meta["submitted_train"]
    answers = read(root / "answers.json")
    ids = read(train / "run.json")["ids"]
    missing = [k for k in ids if not answers[k].strip()]
    warnings = []
    if missing:
        warnings.append(f"{len(missing)}/{len(ids)} final answers empty (scored as submitted)")
    if len(missing) == len(ids):
        warnings.append("ALL ANSWERS EMPTY. Inspect the training trace.")
    if not observed["main_tool_outputs_with_plugin_heading"]:
        warnings.append("No plugin heading observed in main tool outputs. Check invocation in trace.")
    if not observed["main_subagent_calls"]:
        warnings.append("No main-session subagent call observed. Roles are unconfirmed.")
    if not feedback["requests"]:
        warnings.append("No optional feedback observed (allowed).")
    if feedback["errors"] or feedback["timeouts"] or answer_stats.get("verifier_timeout_zeros"):
        warnings.append("Check verifier errors or timeouts.")
    if any(s != "200" for s in http):
        warnings.append("Some model requests did not return HTTP 200.")
    try:
        text = entry.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        text = ""
        warnings.append("SKILL.md is not readable as UTF-8.")
    if len(text.splitlines()) > 500 or entry.stat().st_size > 32 * 1024:
        warnings.append("Long SKILL.md. Inspect complete-read receipts during testing.")
    if "/work/" in text or "/toolkit/" in text or "/bridge/" in text:
        warnings.append("SKILL.md mentions training paths. Check portability.")
    if any(k in text for k in ids):
        warnings.append("SKILL.md mentions training IDs. Review exported content.")
    return {"state_sha256": meta["state_sha256"], "submitted_train": answer_stats,
            "empty_ids": missing, "feedback": feedback, "observations": observed,
            "model_http_statuses": dict(http), "skill": {"entry_bytes": entry.stat().st_size,
            "entry_lines": len(text.splitlines()), "files": len(files),
            "total_bytes": sum(p.stat().st_size for p in files)}, "warnings": warnings}


def process_start(pid):
    if not pid:
        return None
    try:
        return Path(f"/proc/{int(pid)}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except (IndexError, OSError, ValueError):
        return None


def status(run):
    train, ops = run / METHOD, run / "ops"
    root = train / ATTEMPT
    header = optional(train / "run.json")
    event = optional(ops / "stage.json")
    phase = event.get("stage", "not_started" if not header else "unmonitored")
    locked = (root / "selection.json").is_file()
    frozen = (train / "frozen.json").is_file()
    if phase == "train" and locked and not frozen:
        phase = "final_grading"
    if event.get("pid") and (not event.get("start") or process_start(event["pid"]) != event["start"]):
        phase = "interrupted"
    ids = header.get("ids", [])
    now = time.time()
    hints = []
    if root.exists() and not locked and phase in ("interrupted", "failed", "unmonitored"):
        hints.append("No selection lock. Never restart training from a draft.")
    if locked and phase in ("failed", "interrupted", "unmonitored"):
        hints.append("Use --resume with the same configuration to verify the selection and continue.")
    draft = draft_stats(root / "workspace", ids) if not locked else {}
    feedback = grades(root / "feedback")
    final = grades(root / "final")
    held = tests(run / ("test-" + METHOD))
    empty = None
    review_data = optional(ops / "training.json") if frozen else {}
    if locked:
        answers = read(root / "answers.json")
        empty = sum(not answers[k].strip() for k in ids)
        if empty:
            hints.append(f"{empty}/{len(ids)} final answers empty.")
    if feedback["errors"] or final["errors"] or held["errors"]:
        hints.append("Errors observed. Inspect stage logs.")
    if feedback["timeouts"] or final["timeouts"]:
        hints.append("Verifier timeout observed.")
    if draft.get("unavailable"):
        hints.append("Draft unavailable or unsafe path.")
    elapsed = 0
    budget = header.get("settings", {}).get("timeout", 0)
    if locked:
        elapsed = read(root / "selection.json")["session_wall_sec"]
    elif header and root.exists():
        start = (train / "run.json").stat().st_mtime
        end = event.get("at", now) if phase == "failed" else now
        if phase == "interrupted":
            end = optional(ops / "heartbeat.json").get("at", start)
        elapsed = max(0, end - start)
        last = max(start, feedback["last_receipt"], draft.get("last_write", 0))
        if phase == "train" and now - last > 1800:
            hints.append("No draft or feedback change in 30 min. Reasoning may still be active.")
        if phase == "train" and budget and elapsed >= 0.9 * budget:
            hints.append("Training near time limit.")
    free = shutil.disk_usage(run if run.exists() else Path.cwd()).free
    if free < MIN_FREE:
        hints.append("Low disk space. Draft snapshots suspended.")
    levels = {}
    if header.get("settings", {}).get("gemini_policy"):
        from .gemini_medium import audit_levels
        for stage, folder in (("train", root / "engine"), ("test", run / ("test-" + METHOD))):
            ledger = folder / "gemini-medium.jsonl"
            if ledger.exists():
                try:
                    levels[stage] = audit_levels(ledger)
                except (ValueError, OSError, KeyError):
                    hints.append(f"Could not verify Gemini {stage} effort ledger.")
    return {"gemini_levels": levels, "at": int(now), "stage": phase, "last_stage": event.get("last_stage"),
            "skill_bytes": review_data.get("skill", {}).get("entry_bytes", draft.get("skill_bytes")),
            "training_warnings": review_data.get("warnings", []),
            "exit_code": event.get("exit_code"), "elapsed_s": int(elapsed), "budget_s": budget,
            "train_ids": len(ids), "draft": draft, "feedback": feedback, "final": final, "test": held,
            "empty_answers": empty, "selection_saved": locked, "frozen": frozen,
            "free_gib": round(free / 1024**3, 1), "warnings": hints}


def show(data):
    f, g, t = data["feedback"], data["final"], data["test"]
    if data["stage"] == "not_started":
        print("[V3] No experiment started for this model.", flush=True)
        return
    live = data["draft"]
    was = f" (after {data['last_stage']})" if data["last_stage"] else ""
    if data.get("exit_code") is not None:
        was += f" rc={data['exit_code']}"
    empty = data["empty_answers"] if data["empty_answers"] is not None else "-"
    skill_bytes = data["skill_bytes"] if data["skill_bytes"] is not None else "-"
    print(f"[V3] {data['stage']}{was} | session {data['elapsed_s']}/{data['budget_s']}s"
          f" | locked={data['selection_saved']} frozen={data['frozen']} | free {data['free_gib']} GiB")
    print(f"  Draft files {live.get('answer_files', '-')} | SKILL.md {skill_bytes} bytes"
          f" | feedback {f['requests']} on {f['distinct_ids']} IDs ({f['errors']} errors)")
    print(f"  Final grades {g['graded']}/{data['train_ids']} | empty {empty}"
          f" | test graded {t['graded']}/{t['expected']} correct {t['correct']} errors {t['errors']}", flush=True)
    for phase, counts in data["gemini_levels"].items():
        print(f"  Gemini {phase}: outbound {counts['outbound']} x {counts['count']} "
              f"(normalized {counts['overrides']})", flush=True)
    warn(data["warnings"] + data["training_warnings"])


def warn(messages):
    for msg in messages:
        print(f"[V3 warning] {msg}", file=sys.stderr, flush=True)


def sample(run, backup=False):
    ops = run / "ops"
    data = status(run)
    if backup and not data["selection_saved"]:
        train = run / METHOD
        workspace = train / ATTEMPT / "workspace"
        if (workspace / "submission").is_dir():
            try:
                data["snapshot"] = archive_drafts(workspace, ops, read(train / "run.json")["ids"],
                                                  digest_file(train / "run.json"))
                if data["snapshot"].get("omitted"):
                    data["warnings"].append("Draft copy partial. Original submission unchanged.")
            except Exception as exc:
                data["warnings"].append(f"Skipped draft copy ({type(exc).__name__}).")
    write_json(ops / "heartbeat.json", data)
    with (ops / "events.jsonl").open("a") as stream:
        stream.write(json.dumps(data) + "\n")
    return data


def monitor(run, parent):
    # The observer is expendable. Never alter, retry, or terminate the learner.
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    identity = process_start(parent)
    previous = set()
    next_copy = 0
    while not stop.is_set() and identity and process_start(parent) == identity:
        try:
            data = sample(run, time.monotonic() >= next_copy)
            if data.get("snapshot", {}).get("files"):
                next_copy = time.monotonic() + SNAPSHOT_INTERVAL
            messages = set(data["warnings"])
            warn(sorted(messages - previous))
            previous = messages
        except Exception as exc:
            warn([f"Monitor sample unavailable ({type(exc).__name__})."])
        stop.wait(INTERVAL)


def mark(run, phase, parent, code):
    ops = run / "ops"
    event = {"stage": phase, "at": int(time.time())}
    if code is not None:
        event.update(exit_code=code, last_stage=optional(ops / "stage.json").get("stage"))
    else:
        event.update(pid=parent, start=process_start(parent))
    write_json(ops / "stage.json", event)
    data = sample(run, phase == "failed")
    if phase == "failed":
        show(data)


def check_resume(run):
    train = run / METHOD
    if not (train / ATTEMPT / "selection.json").is_file():
        raise SystemExit("No locked submission. --resume refuses to start a new training session.")
    selection(train, train / ATTEMPT)


def training_report(run, observations=None, announce=True):
    report = review(run / METHOD, observations)
    write_json(run / "ops/training.json", report)
    if announce:
        print(f"[V3 review] final empty {len(report['empty_ids'])}/{report['submitted_train']['expected']}"
              f" | feedback IDs {report['feedback']['distinct_ids']}"
              f" | Skill {report['skill']['entry_bytes']} bytes | warnings {len(report['warnings'])}")
        warn(report["warnings"])
    return report


def final_audit(run, initial):
    # The original strict checks still decide success. Extra observations never change scores.
    test = run / ("test-" + METHOD)
    report = audit(run / METHOD, initial, test, run / ("compare-" + METHOD + ".json"))
    try:
        report["training_review"] = training_report(run, report["observations"], announce=False)
        report["held_out_review"] = tests(test, detailed=True)
        write_json(run / "ops/audit.json", report)
    except Exception as exc:
        warn([f"Additional audit fields unavailable ({type(exc).__name__})."])
    print(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("action", choices=("status", "watch", "monitor", "mark", "review", "resume", "audit"))
    parser.add_argument("--parent", type=int)
    parser.add_argument("--stage")
    parser.add_argument("--code", type=int)
    parser.add_argument("--initial", type=Path)
    args = parser.parse_args()
    run = args.run
    if args.action in ("status", "watch"):
        while True:
            data = status(run)
            show(data)
            if args.action == "status" or data["stage"] in ("failed", "complete", "interrupted"):
                break
            time.sleep(10)
    elif args.action == "resume":
        check_resume(run)
    elif args.action == "monitor":
        monitor(run, args.parent)
    elif args.action == "mark":
        mark(run, args.stage, args.parent, args.code)
    elif args.action == "review":
        training_report(run)
    elif args.action == "audit":
        final_audit(run, args.initial)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
