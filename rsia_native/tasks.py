"""Map one HLE split to one grouped train task and independent Harbor test tasks."""
import json
from pathlib import Path
import secrets
import shutil
import socketserver
import threading
from contextlib import contextmanager

from hle_diamond.data.grade import grade_with_retries
from hle_diamond.data.verify import task_verifier_timeout
from hle_diamond.runtime import public_file, task_directory, write_json

HERE = Path(__file__).parent
TRAIN = """Learn a reusable Skill for offline HLE questions in this one continuing session.
All {count} training problems are in /app/train_tasks/<task_id>/instruction.md.
The task IDs are the directory names. You choose the order, grouping, attempts,
experiments and when to revise your Skill. Your session and files persist.

Optional training feedback: POST JSON to http://127.0.0.1:9014/api/judge
using {{"task_id": "<training ID>", "answer": "<candidate final answer>"}}.
The judge returns the HLE score and correctness for training questions only.

At the end, put the final answer for each task in /app/submission/answers/<task_id>.txt.
Put your reusable Skill in /app/submission/skill/SKILL.md and any supporting files
in the same skill/ directory. The final answers are graded separately and their
mean is the training score. Held-out tasks will run in fresh environments.
"""


def load_split(dataset, split):
    manifest = json.loads((dataset / "manifest.json").read_text())
    ids = [r["id"] for r in manifest["tasks"]]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate task identity")
    tasks = {}
    for row in manifest["tasks"]:
        if row["split"] != split:
            continue
        root = task_directory(dataset, row)
        if row.get("has_image") or row.get("image_path"):
            raise ValueError("Expected the Evo-Bench text split")
        ref = json.loads(public_file(root, "tests/reference.json").read_text())
        if ref["id"] != row["id"] or ref["answer_type"] != row["answer_type"]:
            raise ValueError("HLE reference mismatch")
        tasks[row["id"]] = (public_file(root, "instruction.md").read_text(), ref, task_verifier_timeout(root))
    return tasks


def emit_task(root, tasks, tickets, train, test_timeout):
    env = root / "environment"
    tests = root / "tests"
    tests.mkdir(parents=True)
    app = env / "app"
    app.mkdir(parents=True)
    group = "train" if train else "test"
    if train:
        for key, (text, _, _) in tasks.items():
            folder = app / "train_tasks" / key
            folder.mkdir(parents=True)
            (folder / "instruction.md").write_text(text.replace("/app/answer.txt", f"/app/submission/answers/{key}.txt"))
        (app / "submission/answers").mkdir(parents=True)
        (app / "submission/skill").mkdir()
        instruction = TRAIN.format(count=len(tasks))
        artifacts = ("/app/submission", "submission")
    else:
        instruction = next(iter(tasks.values()))[0]
        (app / "question.md").write_text(instruction)
        artifacts = ("/app/answer.txt", "answer.txt")
    (root / "instruction.md").write_text(instruction)
    (root / "task.toml").write_text(f'''schema_version = "1.4"
artifacts = [{{source = "{artifacts[0]}", destination = "{artifacts[1]}"}}]
[agent]
timeout_sec = {(21600 if train else test_timeout) + 210}
user = "agent"
[verifier]
timeout_sec = {8460 * len(tasks)}
environment_mode = "shared"
[environment]
cpus = 2
memory_mb = 4096
storage_mb = 10240
''')
    # Use HLE's existing networkless inference relay and no real key inside the trial.
    shutil.copyfile(HERE / "environment.py", env / "environment.py")
    shutil.copyfile(HERE.parent / "hle_diamond/model_forward.py", env / "model_forward.py")
    (env / "Dockerfile").write_text("""FROM penguin-hle-diamond:local
USER root
RUN id agent >/dev/null 2>&1 || useradd -m -s /bin/bash agent
COPY environment.py model_forward.py /opt/hle/
COPY --chown=agent:agent app/ /app/
WORKDIR /app
RUN chown agent:agent /app
""")
    (env / "docker-compose.yaml").write_text(f'''services:
  main:
    network_mode: none
    command: ["python3", "/opt/hle/environment.py", "{group}"]
''')
    write_json(tests / "tasks.json", {"train": train, "tasks": {k: tickets[k] for k in tasks}})
    shutil.copyfile(HERE / "verify.py", tests / "verify.py")
    (tests / "test.sh").write_text("#!/bin/sh\nset -eu\npython3 -I /tests/verify.py\n")
    (tests / "test.sh").chmod(0o755)


def prepare(root, tasks, train, timeout):
    tickets = {k: secrets.token_hex(32) for k in tasks}
    if train:
        emit_task(root / "train_tasks", tasks, tickets, True, timeout)
    else:
        for key, value in tasks.items():
            emit_task(root / key, {key: value}, tickets, False, timeout)
    return tickets


@contextmanager
def judge_service(sockdir, tasks, judge, tickets, train, log):
    """Only train IDs have public feedback. Final grading tokens arrive with /tests."""
    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            try:
                msg = json.loads(self.rfile.readline(2 ** 22))
                key, answer = msg["task_id"], msg["answer"]
                final = "ticket" in msg
                if not (key in tasks and isinstance(answer, str) and (
                        secrets.compare_digest(msg["ticket"], tickets[key]) if final else train)):
                    raise ValueError()
                _, ref, timeout = tasks[key]
                receipt = grade_with_retries(ref, answer, judge, initial_timeout=timeout)
                section = "final" if final else "feedback"
                write_json(log / section / key / (secrets.token_hex(8) + ".json"),
                           {"id": key, "answer": answer, "grade": receipt})
                if receipt.get("status") != "graded" or receipt.get("reward") not in (0, 1):
                    raise ValueError()
                score = receipt["reward"]
                reply = {"score": score, "correct": bool(score)}
            except Exception:
                reply = {"error": "Unknown training ID, invalid request or grading unavailable"}
            self.wfile.write(json.dumps(reply).encode())

    path = sockdir / "judge.sock"
    with socketserver.ThreadingUnixStreamServer(str(path), Handler) as server:
        path.chmod(0o666)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            yield
        finally:
            server.shutdown()
            worker.join()
