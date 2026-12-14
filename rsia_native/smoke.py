"""Real Harbor + pinned PenguinAgent, loopback model script and toy answers only."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

from hle_diamond.config import Profile
from .run import run, preflight

DRIVER = """set -eu
cd /app
cat train_tasks/*/instruction.md
python3 - <<'PY'
import json, urllib.request
data=json.dumps(dict(task_id="one",answer="A")).encode()
r=urllib.request.urlopen("http://127.0.0.1:9014/api/judge",data)
assert json.load(r)["score"]==0
PY
echo B > submission/answers/one.txt
echo B > submission/answers/two.txt
printf '%s\\n' '---' 'name: hle' 'description: Recheck signs before answering.' '---' 'synthetic-skill-marker' > submission/skill/SKILL.md
echo 'supporting file' > submission/skill/extra.dat
echo 'exported-ok'
"""


class Endpoint(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        turns = body["contents"]
        wire = json.dumps(body)
        calls = [p["functionCall"] for t in turns for p in t["parts"] if "functionCall" in p]
        train = "/app/train_tasks/" in wire
        learned = "Use the hle Skill" in wire
        if "PRIVATE-GOLD" in wire or (train and "OUT-OF-SAMPLE" in wire):
            self.server.leak = True

        def tool(name, **args):
            return {"functionCall": {"name": name, "args": args, "id": f"tool_{len(calls)}"},
                    "thoughtSignature": "c2lnbmF0dXJl"}
        if train and not calls:
            self.server.seen_train = "continuous-training benchmark adaptation" in wire
            part = tool("exec_command", cmd=DRIVER, description="Execute toy submission", yield_time_ms=60000)
        elif train:
            self.server.exported = "exported-ok" in wire
            if not self.server.exported:
                print(str(turns[-1])[-800:], flush=True)
            part = {"text": "Done."}
        elif not calls:
            part = tool("write_file", file_path="/app/answer.txt", content="B" if learned else "A")
        else:
            part = {"text": "Done."}
        chunk = {"candidates": [{"content": {"role": "model", "parts": [part]}, "finishReason": "STOP"}],
                 "usageMetadata": {"promptTokenCount": 20, "cachedContentTokenCount": 5,
                                   "thoughtsTokenCount": 2, "candidatesTokenCount": 1, "totalTokenCount": 23}}
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())


def main(out):
    preflight()
    with ThreadingHTTPServer(("127.0.0.1", 0), Endpoint) as server:
        server.seen_train = server.leak = server.exported = False
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            model = Profile({"model": "gemini-4-hydrogen", "thinking": "medium", "protocol": "google-generative-ai",
                             "base_url": f"http://127.0.0.1:{server.server_port}"}, "fixture-only-local-81364")
            cfg = SimpleNamespace(model=model, judge=model)
            def toy(name):
                return (name + " submit one letter to /app/answer.txt.",
                        {"id": name, "question": "PRIVATE-GOLD", "answer_type": "multipleChoice", "answer": "B"}, 10)
            run(out, cfg, {"one": toy("one"), "two": toy("two")}, {"held": toy("OUT-OF-SAMPLE")}, 2400)
            summary = json.loads((out / "compare.json").read_text())
            assert not server.leak and server.exported and server.seen_train
            assert summary["initial"] == 0 and summary["frozen"] == 1
            assert len(list((out/"receipts/train/feedback").glob("*/*.json"))) == 1
            assert len(list((out/"receipts/train/final").glob("*/*.json"))) == 2
            assert json.loads((out/"train.json").read_text()) == {"one": 1, "two": 1}
            stock = next((out/"jobs/baseline").glob("*/agent"))
            assert not (stock/"penguin-agent-state.txt").exists()
            files = next((out/"jobs/frozen").glob("*/agent/penguin-agent-state.txt")).read_text()
            assert "skills/hle/extra.dat" in files and "rsiagent" not in files
            print("PASS Harbor train, stock test, frozen test. Synthetic fixture only.")
        finally:
            server.shutdown()
            thread.join()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
