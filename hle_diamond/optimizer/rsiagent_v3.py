"""Native RSIAgent group learning under the existing Penguin-HLE experiment runner."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import threading
import time

from agents.agent_state import state_digest
from ..data.grade import grade_with_retries
from ..data.verify import task_verifier_timeout
from ..experiment import locked_run, read, require_match, select, snapshot, summarize
from ..runtime import digest_file, image_id, public_file, task_directory, write_json
from ..config import Profile
from . import gemini_medium
from .bridge import SocketBridge
from .engine import run_penguin
from .rsiagent import ARCHIVE_SHA, DEFAULT_ARCHIVE, VERSION, SKILL, require
from .rsiagent_assets import stage_toolkit

METHOD = "rsiagent-v3"
VARIANT = "hle-native-v3"
ATTEMPT = Path("attempt-001/optimizer/penguin-optimizer")
HERE = Path(__file__).parent
BRIEF = HERE / "rsiagent_v3.md"
CLIENT = HERE / "rsiagent_v3_feedback.py"


def settings_for(cfg):
    require(digest_file(DEFAULT_ARCHIVE) == ARCHIVE_SHA, "Unexpected RSIAgent release")
    files = (Path(__file__), CLIENT, BRIEF, HERE / "engine.py", HERE / "bridge.py",
             HERE / "rsiagent_assets.py", HERE / "rsiagent.py", HERE.parent / "experiment.py")
    return {"gemini_policy": gemini_medium.policy(cfg.model),
            "variant": VARIANT, "iterations": 1, "timeout": cfg.optimizer["timeout"], "max_turns": -1,
            "docker_image": image_id(cfg.optimizer.get("docker_image", cfg.runtime["docker_image"])),
            "toolkit_revision": VERSION, "archive_sha256": ARCHIVE_SHA,
            "adapter_sha256": {p.name: digest_file(p) for p in files}}


def inputs(cfg, manifest):
    questions, private = {}, {}
    for task in select(manifest, "train", None, None):
        key = task["id"]
        require(not task.get("has_image") and not task.get("image_path"), "Expected text HLE training tasks")
        root = task_directory(cfg.dataset, task)
        text = public_file(root, "instruction.md").read_text()
        questions[key] = text.replace("/app/answer.txt", f"/work/submission/answers/{key}.txt")
        ref = read(public_file(root, "tests/reference.json"))
        require((ref["id"], ref["answer_type"]) == (key, task["answer_type"]), "Mismatched HLE verifier")
        private[key] = (ref, task_verifier_timeout(root))
    return questions, private


def grade(private, judge, key, answer):
    ref, timeout = private[key]
    return grade_with_retries(ref, answer, judge, initial_timeout=timeout)


class Feedback:
    """A training-only /api/judge. No curriculum, answer cache or required checks."""

    def __init__(self, folder, private, judge):
        self.folder, self.private, self.judge = folder, private, judge
        self.count = 0
        self.lock = threading.Lock()

    def dispatch(self, request):
        try:
            key, answer = request["task_id"], request["answer"]
            if key not in self.private or not isinstance(answer, str):
                return {"error": "Expected a training ID and a text answer"}
            receipt = grade(self.private, self.judge, key, answer)
            with self.lock:
                self.count += 1
                number = self.count
            write_json(self.folder / f"{number:06d}.json",
                       {"id": key, "answer": answer, "grade": receipt})
            if receipt.get("status") == "graded" and receipt.get("reward") in (0, 1):
                print(f"[TRAIN] Optional feedback #{number} for {key}", flush=True)
                return {"score": receipt["reward"], "correct": bool(receipt["reward"])}
        except (KeyError, TypeError, OSError, ValueError, RuntimeError):
            pass
        return {"error": "Invalid request or unavailable training grade"}


def export_submission(workspace, out, ids):
    """Freeze the submitted bytes before final grading. Never import learner code here."""
    submission = workspace / "submission"
    skill, answers = submission / "skill", submission / "answers"
    for folder in (submission, skill):
        require(not folder.is_symlink() and folder.is_dir(), "Missing or linked submission/skill")
    state_digest(skill)  # Reject links, devices and FIFOs before reading the tree.
    entry = skill / "SKILL.md"
    require(entry.is_file() and entry.read_bytes().strip(), "Missing or empty Skill")
    require(not answers.is_symlink(), "Linked answer folder")
    texts = {}
    for key in ids:
        path = answers / (key + ".txt")
        require(not path.is_symlink() and (not path.exists() or path.is_file()), "Invalid answer file")
        texts[key] = path.read_text().strip() if path.is_file() else ""
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        staged = Path(tmp) / "state"
        shutil.copytree(skill, staged / Path(SKILL).parent)
        digest = snapshot(staged, out / "state")
    return digest, texts


def learn(out, root, settings, model, questions, private, judge):
    started = time.monotonic()
    work = root / "workspace"
    for key, text in questions.items():
        dest = work / "train_tasks" / key
        dest.mkdir(parents=True)
        (dest / "instruction.md").write_text(text)
    (work / "submission/answers").mkdir(parents=True)
    (work / "submission/skill").mkdir()
    toolkit = root / "toolkits/rsiagent"
    stage_toolkit(DEFAULT_ARCHIVE, toolkit)
    (root / "feedback").mkdir()
    feedback = Feedback(root / "feedback", private, judge)
    print(f"[TRAIN] One RSIAgent session, {len(questions)} tasks, {settings['timeout']}s", flush=True)
    with tempfile.TemporaryDirectory(prefix="hle-rsia-") as tmp:
        shutil.copyfile(CLIENT, Path(tmp) / "feedback.py")
        profile = Profile({k: v for k, v in model.items() if k != "api_key"}, model["api_key"])
        prompt = BRIEF.read_text().format(count=len(questions))
        evidence = root / "engine/gemini-medium.jsonl"
        if settings["gemini_policy"]:
            prompt += "\n" + gemini_medium.BUDGET
        with SocketBridge(Path(tmp) / "judge.sock", feedback, concurrent=True), \
                gemini_medium.transport(profile, settings["timeout"], evidence) as route:
            run_penguin(workspace=work, toolkit=toolkit, socket_directory=Path(tmp),
                        model={**route.public, "api_key": route.key}, settings=settings, prompt=prompt,
                        output=root / "engine")
    if settings["gemini_policy"]:
        requests = read(root / "engine/penguin-logs/model-requests.json")
        print("[TRAIN] Gemini levels", gemini_medium.audit_levels(evidence, len(requests)), flush=True)
    digest, answers = export_submission(work, out, list(questions))
    write_json(root / "answers.json", answers)
    write_json(root / "selection.json", {
        "state_sha256": digest, "answers_sha256": digest_file(root / "answers.json"),
        "feedback_requests": feedback.count, "session_wall_sec": time.monotonic() - started,
        "header_sha256": digest_file(out / "run.json"),
        "feedback_sha256": state_digest(root / "feedback"),
        "plugin_sha256": state_digest(toolkit), "engine_sha256": state_digest(root / "engine"),
    })


def selection(out, root):
    lock = read(root / "selection.json")
    require(lock["header_sha256"] == digest_file(out / "run.json")
            and lock["state_sha256"] == state_digest(out / "state")
            and lock["answers_sha256"] == digest_file(root / "answers.json")
            and lock["feedback_sha256"] == state_digest(root / "feedback")
            and lock["plugin_sha256"] == state_digest(root / "toolkits/rsiagent")
            and lock["engine_sha256"] == state_digest(root / "engine"), "Selection or training evidence changed")
    return lock


def grade_answers(root, private, judge, workers):
    """Each final answer gets its own receipt, regardless of earlier optional feedback."""
    answers = read(root / "answers.json")
    require(set(answers) == set(private), "Different final task list")

    def one(key):
        path = root / "final" / (key + ".json")
        if path.exists():
            previous = read(path)
            require(previous["id"] == key and previous["answer"] == answers[key], "Changed final answer")
            if previous["grade"].get("status") == "graded":
                return
        receipt = grade(private, judge, key, answers[key])
        write_json(path, {"id": key, "answer": answers[key], "grade": receipt})

    with ThreadPoolExecutor(max_workers=min(workers, len(answers))) as pool:
        list(pool.map(one, answers))


def submitted_score(root, ids):
    rows = []
    answers = read(root / "answers.json")
    for key in ids:
        row = read(root / "final" / (key + ".json"))
        receipt = row["grade"]
        require(row["id"] == key and row["answer"] == answers[key], "Final answer mismatch")
        require(receipt.get("status") == "graded" and receipt.get("reward") in (0, 1),
                f"Final grading incomplete for {key}. Re-run to grade the saved submission.")
        rows.append({"score": receipt["reward"], "status": "graded", "error_type": receipt.get("error_type")})
    return {**summarize(rows), "empty": sum(not answers[k] for k in ids)}


def verify_export(out, frozen):
    header = read(out / "run.json")
    root = out / ATTEMPT
    lock = selection(out, root)
    result = read(root / "result.json")
    require(frozen["method"] == header["method"] == METHOD
            and frozen["attempt"] == ATTEMPT.parts[0]
            and frozen["initial_sha256"] == header["initial_sha256"] == state_digest(None)
            and frozen["fixed"] == header["fixed"]
            and frozen["optimizer_model"] == header["optimizer_model"] == header["fixed"]["model"]
            and frozen["state_sha256"] == result["state_sha256"] == lock["state_sha256"]
            and frozen["selection_sha256"] == digest_file(root / "selection.json")
            and frozen["result_sha256"] == digest_file(root / "result.json")
            and all(result[k] == v for k, v in lock.items())
            and result["final_sha256"] == state_digest(root / "final")
            and result["submitted_train"] == submitted_score(root, header["ids"]),
            "Changed RSIAgent export or final receipt")


def train_native(cfg, args, manifest, baseline, evidence):
    model = cfg.optimizer_model()
    require(cfg.target == "penguin" and model.public == cfg.model.public,
            "Experiment 3 uses matched Penguin training and test profiles")
    require(args.workers > 0 and args.iterations in (None, 1) and not args.toolkit_checkout,
            "Use one session, positive workers and the pinned plugin")
    questions, private = inputs(cfg, manifest)
    require(baseline["ids"] == list(questions) and baseline["repeat"] == 1
            and baseline["state_role"] == "initial" and baseline["state_sha256"] == state_digest(None),
            "Need a matching full training reference with empty State")
    settings = settings_for(cfg)
    judge = {**cfg.judge.public, "api_key": cfg.judge.key}
    out, root = args.output, args.output / ATTEMPT
    header = {"stage": "train", "method": METHOD, "fixed": baseline["fixed"],
              "logical_model": cfg.logical_model, "optimizer_model": model.public,
              "settings": settings, "initial_sha256": baseline["state_sha256"],
              "ids": list(questions), "baseline_rows_sha256": evidence,
              "train_inputs_sha256": hashlib.sha256(json.dumps([questions, private], sort_keys=True).encode()).hexdigest()}
    with locked_run(out):
        require_match(out / "run.json", header)
        if (out / "frozen.json").exists():
            saved = read(out / "frozen.json")
            verify_export(out, saved)
            return saved
        if not (root / "selection.json").exists():
            require(not root.exists(), "Incomplete learning session preserved. Use a fresh output for a new attempt.")
            learn(out, root, settings, {**model.public, "api_key": model.key}, questions, private, judge)
        lock = selection(out, root)
        print(f"[FINAL] Grade {len(questions)} saved answers. No additional rollouts.", flush=True)
        timer = root / "grading-time.json"
        elapsed = read(timer)["seconds"] if timer.exists() else 0
        start = time.monotonic()
        try:
            grade_answers(root, private, judge, args.workers)
        finally:
            elapsed += time.monotonic() - start
            write_json(timer, {"seconds": elapsed})
        scores = submitted_score(root, header["ids"])
        result = {**lock, "variant": VARIANT, "final_sha256": state_digest(root / "final"),
                  "submitted_train": scores, "final_grading_sec": elapsed,
                  "training_elapsed_sec": lock["session_wall_sec"] + elapsed}
        write_json(root / "result.json", result)
        saved = {k: header[k] for k in ("method", "fixed", "logical_model", "optimizer_model", "initial_sha256")}
        saved.update(attempt=ATTEMPT.parts[0], state_sha256=lock["state_sha256"],
                     selection_sha256=digest_file(root / "selection.json"), result_sha256=digest_file(root / "result.json"))
        verify_export(out, saved)
        write_json(out / "frozen.json", saved)
        return saved
