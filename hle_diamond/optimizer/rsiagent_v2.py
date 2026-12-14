"""Continuous Penguin RSIAgent training with host-only HLE verification."""
import argparse
import json
from pathlib import Path
import re
import shutil
import tempfile
import time

from agents.agent_state import state_digest
from ..data.grade import grade_with_retries
from ..data.verify import task_verifier_timeout
from ..experiment import locked_run, read, require_match, run_stage, select, snapshot
from ..runtime import digest_file, image_id, public_file, task_directory, write_json
from .bridge import SocketBridge
from .engine import run_penguin
from .rsiagent import (ARCHIVE_SHA, DEFAULT_ARCHIVE, VERSION, SKILL, require,
                       check_baseline, verify_rows)
from .rsiagent_assets import export_skill, pack_tar, read_text, stage_toolkit

METHOD = "rsiagent-v2"
VARIANT = "hle-continuous-v2"
ATTEMPT = Path("attempt-001/optimizer/penguin-optimizer")
FINAL = "locked-train"
HERE = Path(__file__).parent
BRIEF = HERE / "rsiagent_v2.md"
CLIENT = HERE / "rsiagent_v2_client.py"


def settings_for(cfg):
    options = cfg.optimizer.get("parameters", {}).get(METHOD, {})
    budget = options.get("timeout", 21600)
    require(set(options) <= {"timeout"} and type(budget) is int and 1 <= budget <= 21600,
            "Use optimizer.parameters.rsiagent-v2.timeout in 1..21600 seconds")
    require(digest_file(DEFAULT_ARCHIVE) == ARCHIVE_SHA, "Unexpected plugin archive")
    files = (Path(__file__), CLIENT, BRIEF, HERE / "rsiagent_assets.py", HERE / "engine.py",
             HERE / "rsiagent.py", HERE / "bridge.py", HERE.parent / "experiment.py")
    return {"variant": VARIANT, "timeout": budget, "max_turns": -1, "iterations": 1,
            "docker_image": image_id(cfg.optimizer.get("docker_image", cfg.runtime["docker_image"])),
            "toolkit_revision": VERSION, "archive_sha256": ARCHIVE_SHA,
            "adapter_sha256": {p.name: digest_file(p) for p in files}}


def train_inputs(cfg, manifest):
    tasks = select(manifest, "train", None, None)
    ids = [t["id"] for t in tasks]
    require(ids and len(set(ids)) == len(ids) and all(re.fullmatch(r"[A-Za-z0-9_-]+", i) for i in ids)
            and not set(ids).intersection(t["id"] for t in manifest["tasks"] if t["split"] != "train"),
            "Invalid or overlapping train split")
    questions, private = {}, {}
    for task in tasks:
        key = task["id"]
        require(not task.get("has_image") and not task.get("image_path"), "Only text HLE training is supported")
        root = task_directory(cfg.dataset, task)
        questions[key] = public_file(root / "environment", "question.md").read_text()
        ref = read(public_file(root, "tests/reference.json"))
        require((ref["id"], ref["answer_type"]) == (key, task["answer_type"]), "Mismatched HLE verifier")
        private[key] = (ref, task_verifier_timeout(root))
    return questions, private


def valid(grade):
    return (grade.get("status") == "graded" and grade.get("reward") in (0, 1)
            and grade.get("method") != "verifier_timeout")


class Verifier:
    """No workspace paths, model keys, reference facts or raw errors on the wire."""

    def __init__(self, directory, private, judge):
        self.directory, self.private, self.judge = directory, private, judge
        self.done, self.cache, self.pending = set(), {}, set()
        self.count = 0

    def dispatch(self, msg):
        if msg == {"action": "status"}:
            return {"remaining": sorted(self.private.keys() - self.done), "pending": len(self.pending),
                    "verified": len(self.cache)}
        if not isinstance(msg, dict) or msg.get("action") != "grade":
            return {"error": "Unknown action"}
        key, answer = msg.get("id"), msg.get("answer")
        if not isinstance(key, str) or key not in self.private or not isinstance(answer, str):
            return {"error": "Expected a training ID and an answer"}
        answer = answer.strip()
        if not answer or len(answer) > 16384:
            return {"error": "Answer must have 1..16384 characters"}
        pair = key, answer
        if pair in self.cache:
            return self.cache[pair]
        ref, timeout = self.private[key]
        try:
            grade = grade_with_retries(ref, answer, self.judge, initial_timeout=timeout)
            self.count += 1
            name = f"g{self.count:06d}"
            write_json(self.directory / (name + ".json"), {"id": key, "answer": answer, "grade": grade})
        except Exception:
            self.pending.add(pair)
            return {"id": key, "verdict": "UNVERIFIED"}
        if not valid(grade):
            self.pending.add(pair)
            return {"id": key, "verdict": "UNVERIFIED"}
        self.pending.discard(pair)
        self.done.add(key)
        print(f"[TRAIN {VARIANT}] {name} verified, coverage {len(self.done)}/{len(self.private)}", flush=True)
        result = {"id": key, "receipt": name, "verdict": "PASS" if grade["reward"] else "FAIL"}
        self.cache[pair] = result
        return result


def coverage(root, ids):
    latest = {}
    receipts = sorted((root / "receipts").glob("*.json"))
    for path in receipts:
        row = read(path)
        require(row["id"] in ids, "Unexpected training receipt")
        latest[row["id"], row["answer"]] = valid(row["grade"])
    require(all(latest.values()) and {i for i, _ in latest} == set(ids), "Unverified training evidence")
    return {"verified_answers": len(latest), "train_covered": len(ids),
            "verifier_attempts": len(receipts), "receipts_sha256": state_digest(root / "receipts")}


def session_evidence(root):
    """Check the actual native instruction read, not merely the presence of a mount."""
    logs = root / "engine/penguin-logs"
    outcome = read(logs / "penguin-outcome.json")
    turns = read(logs / "penguin/max-turns.json")
    require(outcome["status"] == "completed" and turns.get("max_turns") == -1,
            "Incomplete continuous session or wrong turn limit")
    main = outcome["session_id"]
    reads, outputs, branches = set(), set(), set()
    for path in (logs / "penguin/traces").rglob("*.jsonl"):
        session = None
        with path.open() as stream:
            for line in stream:
                event = json.loads(line)
                data = event.get("payload", {})
                if event["type"] == "session_meta":
                    session = data.get("session_id")
                if session != main:
                    continue
                call_id = data.get("tool_call_id")
                if data.get("type") == "tool_call":
                    if data.get("name") == "read_file":
                        args = data["arguments"]
                        if isinstance(args, str):
                            try:
                                args = json.loads(args)
                            except ValueError:
                                continue
                        if isinstance(args, dict) and args.get("file_path") == "/toolkit/SKILL.md":
                            reads.add(call_id)
                    elif data.get("name") == "run_subagent":
                        branches.add(call_id)
                elif data.get("type") == "tool_call_output" and data.get("status") == "completed":
                    if "Continuous-training benchmark adaptation" in str(data.get("output")):
                        outputs.add(call_id)
    require(bool(reads & outputs), "No successful top-level read of continuous training instructions")
    return {"session_id": main, "max_turns": -1, "plugin_reads": len(reads & outputs),
            "subagent_calls": len(branches), "traces_sha256": state_digest(logs / "penguin/traces")}


def learn(root, settings, model, questions, private, judge):
    print(f"[TRAIN {VARIANT}] One session, {len(questions)} IDs, budget {settings['timeout']}s", flush=True)
    started = time.monotonic()
    workspace = root / "workspace"
    (workspace / "questions").mkdir(parents=True)
    for key, text in questions.items():
        (workspace / "questions" / (key + ".md")).write_text(text)
    write_json(workspace / "train-ids.json", list(questions))
    write_json(workspace / "training-request.json", {"method": METHOD, "seconds": settings["timeout"]})
    shutil.copyfile(BRIEF, workspace / "benchmark-training.md")
    shutil.copyfile(CLIENT, workspace / "hle.py")
    toolkit = root / "toolkits/rsiagent"
    stage_toolkit(DEFAULT_ARCHIVE, toolkit)
    bridge = Verifier(root / "receipts", private, judge)
    prompt = ("Run continuous RSIAgent training now. First use read_file on /toolkit/SKILL.md in full, then read "
              "/work/benchmark-training.md, use python3 /work/hle.py for HLE verification, "
              "cover all training IDs, write training-log.md and export the reusable Skill.")
    with tempfile.TemporaryDirectory(prefix="hle-continuous-") as tmp:
        with SocketBridge(Path(tmp) / "rollout.sock", bridge):
            run_penguin(workspace=workspace, toolkit=toolkit, socket_directory=Path(tmp),
                        model=model, settings=settings, prompt=prompt, output=root / "engine")
    require(not bridge.pending, "Unresolved training verifier failures")
    stats = {**coverage(root, list(questions)), **session_evidence(root)}
    journal = read_text(workspace / "training-log.md", 2 * 1024 * 1024)
    (root / "training-log.md").write_text(journal)
    state = root / "selected"
    digest = export_skill(workspace, state, questions)
    pack_tar(state, root / "agent_state.tar.gz")
    lock = {**stats, "variant": VARIANT, "state_sha256": digest,
            "session_wall_sec": round(time.monotonic() - started, 3),
            "tar_sha256": digest_file(root / "agent_state.tar.gz"),
            "journal_sha256": digest_file(root / "training-log.md")}
    write_json(root / "selection.json", lock)
    return lock


def verify_selection(root, ids):
    lock = read(root / "selection.json")
    require(lock["state_sha256"] == state_digest(root / "selected")
            and digest_file(root / "training-log.md") == lock["journal_sha256"]
            and digest_file(root / "agent_state.tar.gz") == lock["tar_sha256"]
            and all(lock[k] == v for k, v in coverage(root, ids).items())
            and all(lock[k] == v for k, v in session_evidence(root).items()),
            "Selected Skill or training evidence changed")
    return lock


def verify_locked(final, header, digest):
    ids = header["ids"]
    meta = read(final / "run.json")
    require(meta["fixed"] == header["fixed"] and meta["ids"] == ids and meta["repeat"] == 1
            and meta["split"] == "train" and state_digest(final / "state") == meta["state_sha256"] == digest,
            "Locked training evaluation mismatch")
    cases = final / "cases/1"
    verify_rows(cases, [read(cases / key / "result.json") for key in ids], ids, digest,
                digest_file(final / "state" / SKILL))
    return state_digest(cases)


def verify_export(directory, frozen):
    root = directory / ATTEMPT
    header = read(directory / "run.json")
    lock = verify_selection(root, header["ids"])
    digest = lock["state_sha256"]
    require(frozen["method"] == header["method"] == METHOD and frozen["attempt"] == ATTEMPT.parts[0]
            and frozen["initial_sha256"] == header["initial_sha256"] == state_digest(None)
            and frozen["fixed"] == header["fixed"]
            and frozen["optimizer_model"] == header["optimizer_model"] == header["fixed"]["model"]
            and frozen["state_sha256"] == state_digest(directory / "state") == digest
            and frozen["header_sha256"] == digest_file(directory / "run.json")
            and frozen["selection_sha256"] == digest_file(root / "selection.json")
            and frozen["result_sha256"] == digest_file(root / "result.json"),
            "Continuous export provenance mismatch")
    final = root / "measurements" / FINAL / "target"
    require(frozen["locked_sha256"] == verify_locked(final, header, digest), "Locked receipts changed")


def train_continuous(cfg, args, manifest, baseline, rows, evidence):
    model = cfg.optimizer_model()
    require(cfg.target == "penguin" and model.public == cfg.model.public,
            "V2 continuous training requires matched Penguin training and test profiles")
    require(args.iterations in (None, 1) and args.workers >= 1 and not args.toolkit_checkout,
            "Use a single continuous session, positive workers and the pinned plugin")
    check_baseline(args.baseline, baseline, rows)
    questions, private = train_inputs(cfg, manifest)
    require(list(questions) == baseline["ids"], "Supply the entire training split in order")
    settings = settings_for(cfg)
    header = {"stage": "train", "method": METHOD, "fixed": baseline["fixed"],
              "initial_sha256": baseline["state_sha256"], "logical_model": cfg.logical_model,
              "optimizer_model": model.public, "ids": list(questions), "settings": settings,
              "baseline_rows_sha256": evidence}
    out = args.output
    root = out / ATTEMPT
    with locked_run(out):
        require_match(out / "run.json", header)
        if (out / "frozen.json").exists():
            saved = read(out / "frozen.json")
            verify_export(out, saved)
            return saved
        if not (root / "selection.json").exists():
            require(not root.exists(), "Incomplete learning session preserved. Review it before a new run.")
            learn(root, settings, {**model.public, "api_key": model.key}, questions, private,
                  {**cfg.judge.public, "api_key": cfg.judge.key})
        lock = verify_selection(root, list(questions))
        state = out / "state"
        digest = snapshot(root / "selected", state)
        final = root / "measurements" / FINAL / "target"
        require_match(final / "request.json", {"state_sha256": digest, "ids": list(questions)})
        timer = root / "locked-time.json"
        elapsed = read(timer)["seconds"] if timer.exists() else 0
        start = time.monotonic()
        try:
            print(f"[LOCKED TRAIN] Frozen State {digest[:12]} on {len(questions)} IDs", flush=True)
            run_stage(cfg, argparse.Namespace(stage="baseline", initial_state=state, trained=None,
                      workers=args.workers, ids=None, limit=None, repeat=1, output=final))
        finally:
            elapsed += time.monotonic() - start
            write_json(timer, {"seconds": elapsed})
        locked_hash = verify_locked(final, header, digest)
        result = {**lock, "final_receipt": FINAL, "locked_wall_sec": elapsed,
                  "training_elapsed_sec": lock["session_wall_sec"] + elapsed}
        write_json(root / "result.json", result)
        saved = {k: header[k] for k in ("method", "fixed", "optimizer_model", "initial_sha256", "logical_model")}
        saved.update(attempt=ATTEMPT.parts[0], state_sha256=digest, final_receipt=FINAL,
                     locked_sha256=locked_hash, selection_sha256=digest_file(root / "selection.json"),
                     header_sha256=digest_file(out / "run.json"), result_sha256=digest_file(root / "result.json"))
        verify_export(out, saved)
        write_json(out / "frozen.json", saved)
        return saved
