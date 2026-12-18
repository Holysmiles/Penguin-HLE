#!/usr/bin/env python3
"""Exercise both real Penguin Docker images against a scripted loopback provider.

No experiment credentials, benchmark material, or external model services.
"""
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading


def driver():
    return """set -eu
cd /work
test -r /toolkit/scripts/rsi.py
head -n 3 /toolkit/SKILL.md
cat train_tasks/*/instruction.md
test ! -e /work/baseline
python3 - <<'CHECK'
import json, urllib.request
url = "http://127.0.0.1:9014/api/judge"
for _ in range(2):
    with urllib.request.urlopen(url, json.dumps(dict(task_id="toy-a", answer="A")).encode()) as response:
        assert json.load(response) == {"score": 0, "correct": False}
CHECK
for tid in toy-a toy-b toy-c; do echo B > submission/answers/$tid.txt; done
d=submission/skill
mkdir -p "$d/scripts"
echo raw > "$d/extra.dat"
printf '%s\\n' '---' 'name: hle-solver' 'description: Synthetic checks.' '---' 'verify signs.' > "$d/SKILL.md"
echo 'print("helper-ok")' > "$d/scripts/check.py"
echo session-ok"""


class Endpoint(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert body["generationConfig"]["thinkingConfig"]["thinkingLevel"] == "MEDIUM"
        turns = body["contents"]
        wire = json.dumps(turns, ensure_ascii=False)
        calls = [p["functionCall"] for t in turns for p in t["parts"] if "functionCall" in p]
        names = [call["name"] for call in calls]
        optimizer = "/work/train_tasks/" in wire
        if optimizer and "holdout-marker" in wire:
            self.server.leak = True
        if "VERIFIER-ONLY" in wire:
            self.server.leak = True
        def call(name, **args):
            return {"functionCall": {"name": name, "args": args, "id": f"tool_{len(calls)}"},
                    "thoughtSignature": "c2lnbmF0dXJl"}
        if "medium-child-probe" in wire and not optimizer:
            part = {"text": "Probe complete."}
        elif optimizer:
            if "run_subagent" not in names:
                part = call("run_subagent", description="Test requested high effort", thinking_level="high",
                            prompt="medium-child-probe. Reply with Probe complete.")
            elif "read_file" not in names:
                part = call("read_file", file_path="/toolkit/SKILL.md")
            elif "exec_command" not in names:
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
                    if "session-ok" not in last:
                        print("Unexpected optimizer result:", last[-650:], flush=True)
                    part = {"text": "Completed."}
        elif "skills/hle-solver/SKILL.md" in wire and "read_file" not in names:
            part = call("read_file", file_path="/app/skills/hle-solver/SKILL.md")
        elif "verify signs." in wire and "exec_command" not in names:
            part = call("exec_command", cmd="python3 /app/skills/hle-solver/scripts/check.py",
                        description="Check frozen helper")
        elif "write_file" not in names:
            answer = "B" if "helper-ok" in wire else "A"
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
    stage("test", "test-initial")
    # Run the same post-preflight launcher on isolated data, with no upstream credentials.
    def pipeline(mode):
        subprocess.run(["bash", "-euo", "pipefail", "-c", """
            py=$1
            run=$2
            shared=$run
            mode=$3
            model=fixture
            workers=3
            settings=(--config "$run/config.json")
            prices=()
            source jobs/evobench-hle/scripts/v3_pipeline.bash
        """, "smoke", sys.executable, root, mode], check=True,
                       env={**os.environ, "FIXTURE_KEY": "fixture-only-local-81364"})

    pipeline("--run")
    assert json.loads((root / "ops/stage.json").read_text())["stage"] == "complete"
    check = json.loads((root / "ops/audit.json").read_text())
    assert check["gemini_medium"]["train"]["count"] >= 1
    assert check["gemini_medium"]["test"]["count"] >= 1
    assert check["gemini_medium"]["train"]["requested"].get("HIGH", 0) >= 1
    print("HIGH child request overridden, received upstream as MEDIUM.", check["gemini_medium"])
    assert check["training_review"]["feedback"]["distinct_ids"] == 1
    assert check["held_out_review"]["skill_verified"] == 1
    watched = [root / name for name in ("rsiagent-v3/frozen.json", "test-rsiagent-v3/cases/1/holdout-marker/result.json",
                                        "test-rsiagent-v3/cases/1/holdout-marker/verifier/grading.json")]
    originals = [(p.stat().st_mtime_ns, p.read_bytes()) for p in watched]
    paired = (root / "compare-rsiagent-v3.json").read_bytes()
    pipeline("--resume")
    assert originals == [(p.stat().st_mtime_ns, p.read_bytes()) for p in watched]
    assert paired == (root / "compare-rsiagent-v3.json").read_bytes()
    print("Guarded resume preserved the frozen record, held-out answer, grade and paired comparison.")
    doc = json.loads((root / "compare-rsiagent-v3.json").read_text())
    assert doc["gain_percentage_points"] == 100 and doc["condition"]["method"] == "rsiagent-v3"
    meta = json.loads((root / "test-rsiagent-v3/cases/1/holdout-marker/result.json").read_text())
    assert meta["metadata"]["skill_reads"]["status"] == "verified"
    from importlib.util import spec_from_file_location, module_from_spec
    spec = spec_from_file_location("metrics", Path(__file__).with_name("summarize_evobench_runs.py"))
    metrics = module_from_spec(spec)
    spec.loader.exec_module(metrics)
    tr = metrics.summarize_train_dir(root / "rsiagent-v3", root / "baseline")
    assert tr["rollout_cases"] == 0 and tr["frozen_train"] is None
    assert tr["training_elapsed_sec"] >= tr["optimizer_elapsed_sec"]
    assert tr["tokens"]["total"] > 0
    assert tr["rsiagent"]["submitted_train"]["correct"] == 3
    assert tr["rsiagent"]["feedback_requests"] == 2
    subprocess.run([sys.executable, "-B", "jobs/evobench-hle/scripts/summarize_evobench_runs.py",
                    "--baseline-dir",root / "baseline", "--train-dir",root / "rsiagent-v3",
                    "--test-dir",root / "test-rsiagent-v3"], check=True)

    sys.path.insert(0, str(Path.cwd()))
    from hle_diamond.experiment import comparison
    from hle_diamond.optimizer.audit_rsiagent_v3 import audit
    report = audit(root / "rsiagent-v3", root / "test-initial", root / "test-rsiagent-v3", root / "compare-rsiagent-v3.json")
    assert report["wrong_to_right"] == 1 and report["right_to_wrong"] == 0 and report["feedback_requests"] == 2
    assert report["observations"]["main_tool_outputs_with_plugin_heading"] >= 1
    assert report["observations"]["main_subagent_calls"] == 1
    print("Paired audit passed.")
    traces = sorted((root / "rsiagent-v3/attempt-001/optimizer/penguin-optimizer/engine/penguin-logs/penguin/traces").rglob("*.jsonl"))
    assert traces, "Missing Penguin training traces"
    system_prompts = [json.loads(line)["payload"]["system_prompt"] for path in traces for line in path.read_text().splitlines()
                      if line and json.loads(line).get("type") == "session_meta"]
    assert any("`rsiagent`" in sp for sp in system_prompts), "Native Penguin system_prompt did not register rsiagent Skill"
    print("Native Penguin system_prompt registered rsiagent Skill.")
    from hle_diamond.optimizer.rsiagent_v3 import verify_export
    frozen = json.loads((root / "rsiagent-v3/frozen.json").read_text())
    verify_export(root / "rsiagent-v3", frozen)
    receipt = root / "test-rsiagent-v3/cases/1/holdout-marker/verifier/grading.json"
    grade = json.loads(receipt.read_text())
    write(receipt, dict(grade, reward=0))
    try:
        comparison(root / "test-initial", root / "test-rsiagent-v3")
    except ValueError as e:
        assert "grade disagree" in str(e)
    else:
        raise AssertionError("Tampered holdout grade accepted")
    extra = root / "rsiagent-v3/state/skills/hle-solver/extra.dat"
    assert extra.read_text().strip() == "raw"
    extra.write_text("changed")
    try:
        verify_export(root / "rsiagent-v3", frozen)
    except ValueError as e:
        assert "evidence changed" in str(e)
    else:
        raise AssertionError("Tampered training evidence accepted")


if __name__ == "__main__":
    with provider() as server, tempfile.TemporaryDirectory(prefix="hle-rsiagent-smoke-") as tmp:
        run(Path(tmp), server.server_port)
        assert not server.leak
        print("PASS offline continuous RSIAgent V3 Docker smoke (synthetic fixtures only)")
