#!/usr/bin/env python3
"""Exercise both real Penguin Docker images against a scripted loopback provider.

No experiment credentials, benchmark material, or external model services.
"""
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import threading


def driver():
    commands = []
    for step, (ids, choice) in enumerate([(["toy-a", "toy-b", "toy-c"], ["toy-a"]),
                                          (["toy-a"], ["toy-a", "toy-b"]),
                                          (["toy-b"], []), (["toy-a"], [])]):
        record = {"step": step, "lessons": [{"ids": ids, "when": "checking the calculation",
                  "action": ["verify inputs.", "check units.", "verify signs.", "recheck the result."][step]}],
                  "choice": choice, "reason": "Synthetic training example"}
        commands.append("printf '%s' " + shlex.quote(json.dumps(record)) +
                        " > /work/request.json && python3 /toolkit/step.py /work/request.json")
    return " && ".join(commands)


class Endpoint(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        turns = body["contents"]
        wire = json.dumps(turns, ensure_ascii=False)
        calls = [p["functionCall"] for t in turns for p in t["parts"] if "functionCall" in p]
        names = [call["name"] for call in calls]
        optimizer = "/toolkit/step.py" in wire
        if optimizer and "holdout-marker" in wire:
            self.server.leak = True
        if not optimizer and "VERIFIER-ONLY" in wire:
            self.server.leak = True
        def call(name, **args):
            return {"functionCall": {"name": name, "args": args, "id": f"tool_{len(calls)}"},
                    "thoughtSignature": "c2lnbmF0dXJl"}
        if optimizer:
            if not calls:
                part = call("exec_command", cmd=driver(), description="Run local protocol fixture",
                            yield_time_ms=120000)
            else:
                last = json.dumps(turns[-1], ensure_ascii=False)
                import re
                match = re.search(r"process (?:ID|id)[: ]+(\d+)", last, re.I)
                if match and len(calls) < 15:
                    part = call("input_command", process_id=int(match[1]), yield_time_ms=60000,
                                description="Wait for the test driver")
                else:
                    if "locked" not in last:
                        print("Unexpected optimizer result:", last[-650:], flush=True)
                    part = {"text": "Completed."}
        elif "skills/hle-solver/SKILL.md" in wire and "read_file" not in names:
            part = call("read_file", file_path="/app/skills/hle-solver/SKILL.md")
        elif "write_file" not in names:
            answer = "B" if "verify signs." in wire else "A"
            part = call("write_file", file_path="/app/answer.txt", content=answer)
        else:
            part = {"text": "Done."}
        chunk = {"candidates": [{"content": {"role": "model", "parts": [part]}, "finishReason": "STOP"}],
                 "usageMetadata": {"promptTokenCount": 20, "cachedContentTokenCount": 5,
                                   "thoughtsTokenCount": 2, "candidatesTokenCount": 1, "totalTokenCount": 23}}
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())


@contextmanager
def provider():
    with ThreadingHTTPServer(("127.0.0.1", 0), Endpoint) as server:
        server.leak = False
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            yield server
        finally:
            server.shutdown()
            t.join()


def run(root, port):
    def write(p, value):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(value))

    tasks = []
    for i in ["toy-a", "toy-b", "toy-c", "holdout-marker"]:
        split = "test" if i.startswith("hold") else "train"
        task = root / "tasks" / split / i
        (task / "environment").mkdir(parents=True)
        prompt = f"Toy {i}. Submit one letter to /app/answer.txt."
        (task / "instruction.md").write_text(prompt)
        (task / "environment/question.md").write_text(prompt)
        write(task / "tests/reference.json", {"id": i, "answer_type": "multipleChoice",
              "question": "VERIFIER-ONLY", "answer": "B"})
        tasks.append({"id": i, "split": split, "task_path": f"{split}/{i}", "answer_type": "multipleChoice",
                      "image_path": None, "has_image": False})
    write(root / "tasks/manifest.json", {"source_sha256": "toy", "split_sha256": "fixture", "tasks": tasks})
    profile = {"model": "gemini-4-hydrogen", "thinking": "medium", "protocol": "google-generative-ai",
               "api_key_env": "FIXTURE_KEY", "base_url": f"http://127.0.0.1:{port}"}
    write(root / "config.json", {"dataset": "tasks", "target": "penguin", "model": "fixture",
          "judge": "fixture", "profiles": {"fixture": profile}, "runtime": {
          "docker_image": "penguin-hle-diamond:local", "timeout": 120},
          "optimizer": {"iterations": 1, "timeout": 420}})
    def stage(name, out, *args):
        subprocess.run([sys.executable, "-B", "-m", "hle_diamond", name, "--output", root / out,
                        "--config", root / "config.json", "--workers", "3", *args],
                       env={**os.environ, "FIXTURE_KEY": "fixture-only-local-81364"}, check=True)
    stage("baseline", "baseline")
    stage("test", "initial")
    stage("train", "rsiagent", "--method", "rsiagent", "--baseline", root / "baseline")
    stage("test", "frozen", "--trained", root / "rsiagent")
    subprocess.run([sys.executable, "-B", "-m", "hle_diamond", "compare", "--initial", root / "initial",
                    "--frozen", root / "frozen", "--output", root / "comparison.json"], check=True)
    doc = json.loads((root / "comparison.json").read_text())
    assert doc["gain_percentage_points"] == 100 and doc["condition"]["method"] == "rsiagent"
    meta = json.loads((root / "frozen/cases/1/holdout-marker/result.json").read_text())
    assert meta["metadata"]["skill_reads"]["status"] == "verified"
    from importlib.util import spec_from_file_location, module_from_spec
    spec = spec_from_file_location("metrics", Path(__file__).with_name("summarize_evobench_runs.py"))
    metrics = module_from_spec(spec)
    spec.loader.exec_module(metrics)
    tr = metrics.summarize_train_dir(root / "rsiagent", root / "baseline")
    assert tr["rollout_cases"] == 6 and tr["frozen_train"]["correct"] == 3
    assert sum(t["is_frozen"] for t in tr["rollout_trials"]) == 1
    assert tr["training_elapsed_sec"] >= tr["optimizer_elapsed_sec"]
    assert tr["tokens"]["total"] > 0
    subprocess.run([sys.executable, "-B", "jobs/evobench-hle/scripts/summarize_evobench_runs.py",
                    "--baseline-dir",root / "baseline", "--train-dir",root / "rsiagent",
                    "--test-dir",root / "frozen"], check=True)


    sys.path.insert(0, str(Path.cwd()))
    from hle_diamond.experiment import comparison
    from hle_diamond.optimizer.rsiagent import verify_export
    frozen = json.loads((root / "rsiagent/frozen.json").read_text())
    verify_export(root / "rsiagent", frozen)
    receipt = root / "frozen/cases/1/holdout-marker/verifier/grading.json"
    grade = json.loads(receipt.read_text())
    write(receipt, dict(grade, reward=0))
    try:
        comparison(root / "initial", root / "frozen")
    except ValueError as e:
        assert "grade disagree" in str(e)
    else:
        raise AssertionError("Tampered holdout grade accepted")
    write(root / "rsiagent" / frozen["attempt"] /
          "optimizer/penguin-optimizer/curriculum/step-000.json", {})
    try:
        verify_export(root / "rsiagent", frozen)
    except ValueError as e:
        assert "log changed" in str(e)
    else:
        raise AssertionError("Tampered training evidence accepted")


if __name__ == "__main__":
    with provider() as server, tempfile.TemporaryDirectory(prefix="hle-rsiagent-smoke-") as tmp:
        run(Path(tmp), server.server_port)
        assert not server.leak
        print("PASS offline RSIAgent Docker smoke (synthetic fixtures only)")
