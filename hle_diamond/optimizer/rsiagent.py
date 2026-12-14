"""Host-controlled RSIAgent 0.2.0 adaptation for a fixed, offline HLE split.

Execute the pinned protocol's atomic wave on host-issued receipts. Deep practice
is batched across targets, with fresh Actor sessions and an independent HLE
verifier. The optimizer can propose lessons and curriculum, never raw states,
scores, arbitrary rollouts or a choice of final checkpoints.
"""
from __future__ import annotations

import base64
import hashlib
import importlib.util
import io
import json
import re
import shutil
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from contextlib import contextmanager

from agents.agent_state import state_digest
from .bridge import Bridge, SocketBridge, feedback, public_route, write_json
from .client import pack_state

VERSION = "kebbboy-rsiagent-0.2.0"
ARCHIVE_SHA = "a31ec8b3914fce3bd2a4bf149fe9016de7742982f780e881b37c6d3dbd5afd97"
DEFAULT_ARCHIVE = Path(__file__).resolve().parents[3] / "rsi-toolkits" / (VERSION + ".tgz")
SLOT = "hle-solver"
SKILL = f"skills/{SLOT}/SKILL.md"
HERE = Path(__file__).parent
BRIEF = HERE / "rsiagent.md"
CLIENT = HERE / "rsiagent_step.py"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def configure(settings, base, n):
    """Pin the executable plugin and training policy in run.json before any work."""
    options = settings.get("parameters", {})
    require(isinstance(options, dict) and not options.keys() - {"archive"},
            "Only the pinned RSIAgent archive path may be configured")
    archive = (base / Path(options.get("archive", DEFAULT_ARCHIVE)).expanduser()).resolve()
    require(sha(archive.read_bytes()) == ARCHIVE_SHA, "Unexpected RSIAgent release digest")
    require(type(settings.get("iterations")) is int and settings["iterations"] == 1,
            "Experiment 3 uses exactly one RSIAgent training cycle")
    require(3 <= n <= 32, "RSIAgent needs 3..32 training IDs (32 for formal runs)")
    settings.update(toolkit_revision=VERSION, parameters={
        "archive": str(archive), "archive_sha256": ARCHIVE_SHA,
        "deep_budget": n, "final_budget": n, "variant": "hle-batched-v1",
        "adapter_sha256": {p.name: sha(p.read_bytes()) for p in (Path(__file__), CLIENT, BRIEF)},
    })


def check_baseline(base, header, rows):
    require(header.get("repeat") == 1 and header.get("state_role") == "initial"
            and header["state_sha256"] == state_digest(None), "Expected a single empty-State training baseline")
    for row in rows:
        require(row.get("repeat") == 1 and row["id"] in header["ids"]
                and row["state_sha256"] == header["state_sha256"], "Baseline identity mismatch")
        if row["status"] == "graded":
            grading = base / "cases" / "1" / row["id"] / "verifier" / "grading.json"
            receipt = json.loads(grading.read_text())
            require(receipt.get("status") == "graded" and receipt.get("reward") == row["score"]
                    and row["score"] in (0, 1), "Baseline grade and verifier receipt disagree")
        else:
            require(row["status"] == "execution_error" and row["score"] is None and not row.get("answer")
                    and row.get("error_type") != "AgentTimeoutError",
                    "Repair unresolved baseline grading without rerunning the Actor")


def stage(archive, toolkit):
    """Extract only the release's method files. Never execute a mutable checkout."""
    data = Path(archive).read_bytes()
    require(sha(data) == ARCHIVE_SHA, "RSIAgent archive changed")
    scripts = toolkit / "scripts"
    scripts.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as src:
        for name in ("SKILL.md", "scripts/rsi.py", "scripts/practice_journal.py"):
            entry = src.getmember("package/skills/rsiagent/" + name)
            require(entry.isfile(), "Invalid toolkit member")
            (toolkit / name).write_bytes(src.extractfile(entry).read())
    shutil.copyfile(CLIENT, toolkit / "step.py")
    shutil.copyfile(BRIEF, toolkit / "benchmark-training.md")

    @contextmanager
    def temporary_module(name, module):
        previous = sys.modules.get(name)
        sys.modules[name] = module
        try:
            yield
        finally:
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous

    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        with temporary_module(name, module):
            spec.loader.exec_module(module)
        return module

    journal = load("practice_journal", scripts / "practice_journal.py")
    with temporary_module("practice_journal", journal):
        return load("_hle_rsiagent", scripts / "rsi.py")


def verdict(row):
    if row.get("status") == "graded" and row.get("score") in (0, 1):
        return "PASS" if row["score"] == 1 else "FAIL"
    raise ValueError("Incomplete verification: no memory or checkpoint may be committed")


class Wave:
    """Replay one immutable batch. All grade decisions come from the organizer."""

    def __init__(self, rows, lessons, source):
        self.rows = {r["id"]: r for r in rows}
        self.lessons = lessons
        self.source = source

    def run_actor(self, task, snapshot):
        # The real Actor already ran with the same snapshot in Bridge.rollout.
        return SimpleNamespace(public={"answer": self.rows[task]["answer"]})

    def verify(self, task, public):
        row = self.rows[task]
        require(row["answer"] == public["answer"], "Candidate mismatch")
        return verdict(row)

    def consolidate(self, memory, task, candidate, outcome):
        # Multi-case lessons are appended only once, in manifest/batch order.
        for lesson in self.lessons:
            if lesson["ids"][0] == task:
                evidence = {i: verdict(self.rows[i]) for i in lesson["ids"]}
                memory.append({**lesson, "source": self.source, "verdicts": evidence})
        return memory


def render(memory):
    """Only generic condition/action text crosses the train -> solver boundary."""
    rules = list(dict.fromkeys((r["when"], r["action"]) for r in memory))
    require(rules, "A nonempty learned Skill is required")
    text = ("---\nname: hle-solver\ndescription: Solve expert questions and verify the requested result.\n"
            "---\n\n# Solving guidance\n\n" +
            "".join(f"- When {when}, {action}\n" for when, action in rules))
    require(len(text.encode()) <= 12000, "Shorten the new rules: Skill exceeds 12000 bytes")
    return {SKILL: {"executable": False, "data": base64.b64encode(text.encode()).decode()}}


def plain(value, size):
    require(isinstance(value, str) and 1 <= len(value.strip()) <= size and value.isprintable(),
            f"Expected one plain line, 1..{size} characters")
    return value.strip()


def parse_lessons(items, rows, baseline):
    require(isinstance(items, list) and 1 <= len(items) <= min(8, len(rows)),
            "Provide 1..8 lessons, at most one per case")
    order = [row["id"] for row in rows]
    lessons = []
    for item in items:
        require(isinstance(item, dict) and set(item) == {"ids", "when", "action"},
                "Each lesson needs ids, when and action")
        ids = item["ids"]
        require(isinstance(ids, list) and ids and all(i in order for i in ids)
                and len(set(ids)) == len(ids), "Cite only IDs in the current wave")
        when, action = plain(item["when"], 110), plain(item["action"], 220)
        text = (when + " " + action).casefold()
        require(not re.search(r"hle-[0-9a-z]+|/work/|reference\.json|https?://|answer\.txt\s*=|"
                              r"\b(?:correct answer|answer key|gold answer)\b|[a-f0-9]{24,}", text),
                "Remove identifiers, private material or answer keys from lessons")
        for r in baseline + rows:
            for key in ("question", "answer"):
                value = str(r.get(key) or "").strip().casefold()
                require(len(value) < 16 or value not in text, "Do not copy a case or its submission")
        lessons.append({"ids": sorted(ids, key=order.index), "when": when, "action": action})
    return lessons


class Curriculum:
    """Sole socket exposed to Penguin. No pass-through to the unrestricted bridge."""

    def __init__(self, bridge, toolkit, baseline):
        self.bridge = bridge
        self.kit = toolkit
        self.ids = [row["id"] for row in baseline]
        self.audit = bridge.output / "curriculum"
        self.audit.mkdir()
        self.spent = 0
        self.memory = []
        self.steps = []
        self.cache = {}
        self.locked = False
        self.phase = "broad"
        self.source = "baseline"
        self.targets = []
        self.retry = []
        self.repairs = [r["id"] for r in baseline if r["score"] is None]
        if self.repairs:
            require(all(r["status"] == "execution_error" for r in baseline if r["score"] is None),
                    "Only a missing execution can be repaired from the starting State")
            repair = self.measure({}, self.repairs)
            replacements = {r["id"]: r for r in repair["rows"]}
            baseline = [replacements.get(r["id"], r) for r in baseline]
            self.source = "baseline+" + repair["receipt"]
        self.baseline = self.rows = baseline
        for row in baseline:
            verdict(row)

    def measure(self, files, ids):
        rec = self.bridge.dispatch({"action": "rollout", "state": files, "ids": ids})
        by_id = {r["id"]: r for r in rec["rows"]}
        rec["rows"] = [by_id[i] for i in ids]
        for row in rec["rows"]:
            verdict(row)
        skill = self.bridge.states / rec["state_sha256"] / SKILL
        verify_rows(self.bridge.measurements / rec["receipt"] / "target/cases/1",
                    rec["rows"], ids, rec["state_sha256"],
                    sha(skill.read_bytes()) if skill.is_file() else None)
        return rec

    def validate_id(self, task):
        require(task in self.bridge.ids, "Only authorized training IDs may be used")

    def next_wave(self):
        left = len(self.ids) - self.spent
        if self.phase == "practice":
            return "retry", len(self.retry), self.retry
        if self.phase == "target":
            fails = [row["id"] for row in self.rows if verdict(row) == "FAIL"]
            if fails and left >= 2:
                return "practice", min(len(fails), left // 2), fails
        if not left:
            return "lock", 0, []
        # Reserve room for a practice and unchanged retry whenever possible.
        available = [i for i in self.ids if i not in self.targets]
        count = max(1, left // 3) if left >= 3 else left
        return "target", count, available

    def summary(self):
        if self.locked:
            return {"phase": "locked", "step": len(self.steps), "deep_used": self.spent}
        phase, count, eligible = self.next_wave()
        return {"phase": self.phase, "step": len(self.steps), "source": self.source,
                "deep_used": self.spent, "deep_budget": len(self.ids),
                "scores": {row["id"]: row["score"] for row in self.rows},
                "next": phase, "count": count, "eligible": eligible}

    def dispatch(self, msg):
        require(isinstance(msg, dict), "Send a step object")
        if msg == {"action": "status"}:
            return self.summary()
        require(set(msg) == {"step", "lessons", "choice", "reason"} and type(msg["step"]) is int,
                "Expected step, lessons, choice and reason")
        step = msg["step"]
        fingerprint = self.kit.digest(msg)
        if step in self.cache:
            stored, path = self.cache[step]
            require(fingerprint == stored, "A committed step cannot be changed")
            return json.loads(path.read_text())
        require(not self.locked and not self.bridge.error and step == len(self.steps),
                "Incorrect step or training closed")
        phase, count, eligible = self.next_wave()
        choice = msg["choice"]
        require(isinstance(choice, list) and all(isinstance(i, str) for i in choice)
                and len(choice) == len(set(choice)), "choice must list distinct IDs")
        retry = []
        if phase == "practice":
            # Pairs are target, practice, target, practice... Closing other targets is explicit.
            require(len(choice) == count * 2, f"Need {count} alternating failed-target/practice pairs")
            retry, ids = choice[::2], choice[1::2]
            require(set(retry) <= set(eligible) and set(ids) <= self.bridge.ids,
                    "Pair a failed target with a different authorized training task")
        elif phase == "target":
            require(len(choice) == count and set(choice) <= set(eligible),
                    f"Choose {count} distinct unused training targets")
            ids = choice
        else:
            require(not choice, "Use [] for automatic retry or lock")
            ids = eligible
        require(self.spent + len(ids) <= len(self.ids), "Deep budget exceeded")
        reason = plain(msg["reason"], 600)
        lessons = parse_lessons(msg["lessons"], self.rows, self.baseline)
        require(not self.bridge.credential or self.bridge.credential not in json.dumps(msg, ensure_ascii=False).encode(),
                "Remove credentials")
        adapter = Wave(self.rows, lessons, self.source)
        protocol = self.kit.Protocol(adapter, memory=self.memory, training_validator=self.validate_id)
        order = [r["id"] for r in self.rows]
        outcomes = protocol.broad_wave(order)
        snapshot = protocol.freeze()
        memory = snapshot.read()
        files = render(memory)
        event = {"step": step, "phase": self.phase, "source": self.source,
                 "outcomes": dict(zip(order, outcomes)), "memory_sha256": snapshot.sha256,
                 "lessons": lessons, "reason": reason, "next": phase, "ids": ids,
                 "retry_targets": retry}
        if self.phase == "target":
            event["unpractised_failures"] = [i for i, v in event["outcomes"].items()
                                              if v == "FAIL" and i not in retry]
        # After dispatching real work never reissue it on a malformed or dropped reply.
        try:
            write_json(self.audit / f"step-{step:03d}.json", event)
            self.steps.append(event)
            self.memory = memory
            if phase == "lock":
                snapshot.save(self.audit / "memory.json")
                self.locked = True
                reply = self.summary()
            else:
                self.spent += len(ids)
                if phase == "target":
                    self.targets.extend(ids)
                self.retry = retry
                rec = self.measure(files, ids)
                self.source, self.rows, self.phase = rec["receipt"], rec["rows"], phase
                reply = {**self.summary(), "rows": self.rows}
            path = self.audit / f"reply-{step:03d}.json"
            write_json(path, reply)
            self.cache[step] = (fingerprint, path)
            return reply
        except Exception as exc:
            self.bridge.error = exc
            raise RuntimeError("Training stopped; inspect the host measurement and audit log") from exc

    def finish(self):
        # Only the host can call this, after terminating the learning session.
        require(self.locked and self.spent == len(self.ids) and not self.bridge.error,
                "Optimizer did not finish the deep budget and lock a verified memory")
        frozen = self.kit.FrozenMemory.load(self.audit / "memory.json")
        require(frozen.sha256 == self.steps[-1]["memory_sha256"], "Memory digest mismatch")
        files = render(frozen.read())
        rec = self.measure(files, self.ids)
        report = {"method": "rsiagent", "variant": "hle-batched-v1",
                  "baseline_repairs": self.repairs, "deep_used": self.spent,
                  "memory_sha256": frozen.sha256, "final_receipt": rec["receipt"],
                  "train_correct": sum(r["score"] for r in rec["rows"]), "train_n": len(self.ids),
                  "decisions": [{"iteration": 1, "reason": "Use the last locked memory; no score selection",
                                 "receipts": list(self.bridge.receipts), "waves": self.steps}]}
        export = self.bridge.dispatch({"action": "freeze", "state": files, "report": report})
        require(rec["state_sha256"] == export["state_sha256"], "Final receipt disagrees with State")
        return report


def train_rsiagent(*, model, target, target_route, baseline, initial_state, output,
                   rollout, settings, runner):
    require(target == "penguin" and state_digest(initial_state) == state_digest(None),
            "The RSIAgent experiment uses Penguin and an empty initial State")
    ids = [r["id"] for r in baseline]
    require(len(set(ids)) == len(ids) and all(re.fullmatch(r"[a-zA-Z0-9_-]+", i) for i in ids),
            "Invalid or duplicate training IDs")
    params = settings["parameters"]
    require(settings["iterations"] == 1 and params["deep_budget"] == params["final_budget"] == len(ids)
            and 3 <= len(ids) <= 32, "Incorrect RSIAgent training budget")
    run = output / "penguin-optimizer"
    workspace = run / "workspace"
    workspace.mkdir(parents=True)
    initial = workspace / "initial-state"
    initial.mkdir()
    toolkit = run / "toolkits" / "rsiagent"
    kit = stage(params["archive"], toolkit)
    route = public_route(model)
    bridge = Bridge(run, initial, SLOT, "rsiagent", ids, target, target_route["model"], params, 1,
                    rollout, credential=model.get("api_key"), model_profile=target_route,
                    optimizer_profile=route)
    start = time.monotonic()
    rows = feedback(baseline, ids, state_digest(initial), target, target_route["model"], target_route)
    controller = Curriculum(bridge, kit, rows)
    (workspace / "baseline").mkdir()
    (workspace / "records").mkdir()
    for row in controller.baseline:
        write_json(workspace / "baseline" / (row["id"] + ".json"), row)
    spec = {"method": "rsiagent", "optimizer_harness": "penguin", "target_harness": target,
            "model": route, "target_model": target_route, "parameters": params, "iterations": 1,
            "toolkit_revision": VERSION, "train_ids": ids, "baseline_repairs": controller.repairs,
            "initial_state_sha256": state_digest(initial), "harness_mode": "state"}
    write_json(run / "request.json", spec)
    write_json(workspace / "training-request.json", spec)
    write_json(workspace / "train-ids.json", ids)
    shutil.copyfile(BRIEF, workspace / "benchmark-training.md")
    prompt = ("Run the RSIAgent HLE training now. Read /toolkit/SKILL.md and "
              "/work/benchmark-training.md. Follow the fixed HLE adaptation exactly. Use "
              "python3 /toolkit/step.py for each transition until the host confirms locked.")
    with tempfile.TemporaryDirectory(prefix="hle-rsiagent-") as tmp:
        with SocketBridge(Path(tmp) / "rollout.sock", controller):
            runner(workspace=workspace, toolkit=toolkit, socket_directory=Path(tmp),
                   model=model, settings=settings, prompt=prompt, output=run / "engine")
    if bridge.error:
        raise RuntimeError("RSIAgent training measurement failed") from bridge.error
    report = controller.finish()
    frozen = bridge.states / bridge.selected
    require(state_digest(frozen) == bridge.selected, "RSIAgent export changed")
    write_json(run / "result.json", {"method": "rsiagent", "state_sha256": bridge.selected,
                                     "host_provenance": bridge.provenance(), "toolkit_revision": VERSION,
                                     "training_elapsed_sec": time.monotonic() - start,
                                     **{k: report[k] for k in ("memory_sha256", "final_receipt",
                                                              "deep_used", "baseline_repairs")}})
    return frozen


def verify_rows(case_root, rows, ids, digest, skill_hash=None):
    """Check only host-owned files. Never send private verifier receipts to the learner."""
    require([r["id"] for r in rows] == ids, "Wrong receipt IDs or order")
    for row in rows:
        case = case_root / row["id"]
        result = json.loads((case / "result.json").read_text())
        grade = json.loads((case / "verifier/grading.json").read_text())
        require(result["repeat"] == 1 and result["state_sha256"] == digest
                and result["status"] == grade["status"] == "graded"
                and result["score"] == grade["reward"] and result["score"] in (0, 1)
                and all(row[k] == result[k] for k in ("id", "answer", "model", "harness", "score",
                                                        "state_sha256", "status")),
                "Measurement, answer and grade disagree")
        if skill_hash and not result.get("agent_timeout_count"):
            reads = result.get("metadata", {}).get("skill_reads", {})
            require(reads.get("status") == "verified" and any(
                item.get("path") == SKILL and item.get("sha256") == skill_hash
                and item.get("event_index") is not None for item in reads.get("files", [])),
                "Missing or inconsistent learned Skill read")


def verify_export(directory, frozen):
    """Revalidate the chain from frozen memory to the single final training receipt."""
    header = json.loads((directory / "run.json").read_text())
    require(header["method"] == "rsiagent" and header["fixed"] == frozen["fixed"]
            and header["initial_sha256"] == frozen["initial_sha256"] == state_digest(None)
            and header["optimizer_model"] == frozen["optimizer_model"], "Training conditions differ")
    require(re.fullmatch(r"training-[a-zA-Z0-9_-]+", frozen["attempt"]), "Invalid attempt")
    run = directory / frozen["attempt"] / "optimizer/penguin-optimizer"
    result = json.loads((run / "result.json").read_text())
    decision = json.loads((run / "decision.json").read_text())
    report = decision["report"]
    ids = header["ids"]
    digest = state_digest(directory / "state")
    require(result["toolkit_revision"] == VERSION and report["method"] == "rsiagent"
            and result["state_sha256"] == frozen["state_sha256"] == decision["state_sha256"] == digest,
            "Invalid frozen RSIAgent receipt")
    memory = json.loads((run / "curriculum/memory.json").read_text())
    encoded = base64.b64decode(memory["data_base64"], validate=True)
    require(sha(encoded) == memory["sha256"] == result["memory_sha256"] == report["memory_sha256"]
            == frozen["memory_sha256"] and render(json.loads(encoded)) == pack_state(directory / "state"),
            "Frozen memory and Skill differ")
    final = frozen["final_receipt"]
    require(final == report["final_receipt"] == result["final_receipt"] and re.fullmatch(r"r\d{5}", final),
            "Invalid final receipt")
    steps = report["decisions"][0]["waves"]
    require(steps[-1]["next"] == "lock" and steps[-1]["memory_sha256"] == memory["sha256"]
            and sum(len(s["ids"]) for s in steps) == report["deep_used"] == len(ids),
            "Invalid training budget or memory lock")
    for j, step in enumerate(steps):
        disk = json.loads((run / "curriculum" / f"step-{j:03d}.json").read_text())
        require(disk == step and step["step"] == j, "Curriculum log changed")
        if j:
            require(steps[j-1]["next"] == step["phase"]
                    and steps[j-1]["ids"] == list(step["outcomes"]), "Curriculum transition mismatch")
    refs = {step["source"]: step["outcomes"] for step in steps[1:]}
    if report["baseline_repairs"]:
        refs["r00001"] = {i: steps[0]["outcomes"][i] for i in report["baseline_repairs"]}
    refs[final] = dict.fromkeys(ids)
    require(set(refs) == {p.name for p in (run / "measurements").iterdir()},
            "Unexpected or missing training receipts")
    for ref, outcomes in refs.items():
        require(re.fullmatch(r"r[0-9]{5}", ref), "Invalid measurement name")
        folder = run / "measurements" / ref
        rec = json.loads((folder / "measurement.json").read_text())
        sha_state = rec["state_sha256"]
        require(rec["receipt"] == ref and set(outcomes) <= set(ids)
                and re.fullmatch(r"[a-f0-9]{64}", sha_state)
                and state_digest(run / "states" / sha_state) == sha_state, "Invalid state or task")
        skill = run / "states" / sha_state / SKILL
        verify_rows(folder / "target/cases/1", rec["rows"], list(outcomes), sha_state,
                    sha(skill.read_bytes()) if skill.is_file() else None)
        if ref == final:
            require(sha_state == digest and sum(r["score"] for r in rec["rows"]) == report["train_correct"],
                    "Invalid locked training score")
        else:
            require({r["id"]: verdict(r) for r in rec["rows"]} == outcomes, "Invalid learning feedback")
