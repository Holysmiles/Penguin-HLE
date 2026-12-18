"""Exercise the scoped host relay with and without the actual Docker network boundary."""

from contextlib import contextmanager
import json
import os
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import socket
import subprocess
import tempfile
import threading
import unittest

from .config import Profile
from .egress import ModelRelay, forwarder_path


class UnixHTTP(HTTPConnection):
    def __init__(self, path):
        self.path = path
        super().__init__("localhost", timeout=5)

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.connect(str(self.path))


@contextmanager
def upstream():
    calls = []

    class Answer(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            calls.append((self.path, dict(self.headers), json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"choices":[]}')

    with ThreadingHTTPServer(("127.0.0.1", 0), Answer) as http:
        thread = threading.Thread(target=http.serve_forever, daemon=True)
        thread.start()
        try:
            yield Profile({"model": "test", "base_url": f"http://127.0.0.1:{http.server_port}/v1",
                           "protocol": "openai-responses"}, "upstream-only"), calls
        finally:
            http.shutdown()
            thread.join()


class EgressTests(unittest.TestCase):
    def test_fixed_effort_for_experiment_3(self):
        for model, protocol, level, path in (
            ("gpt-6.2-sol", "openai-responses", "max", "/v1/responses"),
            ("gemini-4-hydrogen", "google-generative-ai", "medium",
             "/v1/models/gemini-4-hydrogen:streamGenerateContent?alt=sse"),
        ):
            with self.subTest(model=model), tempfile.TemporaryDirectory() as work, upstream() as (fixture, calls):
                profile = Profile({**fixture.public, "model": model, "protocol": protocol,
                                   "thinking": level, "pin_thinking": True}, fixture.key)
                with ModelRelay(work, profile, 8) as relay:
                    for child in ("low", "high", None):
                        if protocol == "openai-responses":
                            body = {"model": model, "input": "fixture"}
                            if child:
                                body["reasoning"] = {"effort": child, "summary": "auto"}
                        else:
                            body = {"contents": []}
                            if child:
                                body["generationConfig"] = {"thinkingConfig": {
                                    "thinkingLevel": child.upper(), "thinkingBudget": 128, "includeThoughts": True}}
                        conn = UnixHTTP(relay.socket_path)
                        conn.request("POST", path, json.dumps(body), {
                            "Authorization": "Bearer " + relay.profile.key, "Content-Type": "application/json"})
                        response = conn.getresponse()
                        response.read()
                        conn.close()
                        self.assertEqual(response.status, 200)
                        sent = calls[-1][2]
                        if protocol == "openai-responses":
                            self.assertEqual(sent["model"], model)
                            self.assertEqual(sent["reasoning"]["effort"], "max")
                            if child:
                                self.assertEqual(sent["reasoning"]["summary"], "auto")
                        else:
                            cfg = sent["generationConfig"]["thinkingConfig"]
                            self.assertEqual(cfg["thinkingLevel"], "MEDIUM")
                            self.assertNotIn("thinkingBudget", cfg)
                            if child:
                                self.assertTrue(cfg["includeThoughts"])
                    self.assertEqual(len(calls), 3)
                    self.assertTrue(all(v["thinking_level"].lower() == level for v in relay.receipts))

    def test_allow_only_authenticated_inference_on_selected_model_route(self):
        with tempfile.TemporaryDirectory() as work, upstream() as (profile, calls), ModelRelay(work, profile, 8) as relay:
            def call(path, body, token=None):
                with_conn = UnixHTTP(relay.socket_path)
                with_conn.request("POST", path, body=json.dumps(body), headers={
                    "Authorization": "Bearer " + (token or relay.profile.key), "X-Forwarded-Host": "elsewhere.invalid",
                    "Host": "elsewhere.invalid", "Content-Type": "application/json"})
                reply = with_conn.getresponse()
                reply.read()
                with_conn.close()
                return reply.status

            self.assertEqual(call("/v1/responses", {"model": "test", "input": "task"}), 200)
            self.assertEqual(call("/v1/responses", {"model": "test", "input": "task"}, token=profile.key), 403)
            self.assertEqual(call("/v1/responses", {"model": "another-model"}), 403)
            self.assertEqual(call("/v1/responses", {"model": "test", "tools": [{"type": "web_search"}]}), 400)
            self.assertEqual(call("/v1/responses", {"model": "test", "api_base": "https://elsewhere.invalid"}), 400)
            self.assertEqual(call("/v1/models", {"model": "test"}), 403)
            self.assertEqual(call("/v1/responses?route=elsewhere", {"model": "test"}), 403)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][1]["Authorization"], "Bearer upstream-only")
            self.assertNotIn("X-Forwarded-Host", calls[0][1])
            self.assertNotEqual(calls[0][1]["Host"], "elsewhere.invalid")
            self.assertEqual([entry["status"] for entry in relay.receipts], [200])

    def test_gemini_hydrogen_xhigh_is_preserved_across_the_relay(self):
        with tempfile.TemporaryDirectory() as work, upstream() as (fixture, calls):
            profile = Profile({**fixture.public, "model": "gemini-4-hydrogen",
                               "protocol": "google-generative-ai", "thinking": "xhigh"}, fixture.key)
            with ModelRelay(work, profile, 8) as relay:
                self.assertTrue(relay.profile.public["google_xhigh_via_relay"])
                path = "/v1/models/gemini-4-hydrogen:streamGenerateContent?alt=sse"
                for level, expected_status in (("HIGH", 200), ("XHIGH", 200), ("LOW", 400)):
                    thinking = {"thinkingLevel": level, "includeThoughts": True}
                    body = {"contents": [], "generationConfig": {"thinkingConfig": thinking}}
                    conn = UnixHTTP(relay.socket_path)
                    try:
                        conn.request("POST", path, body=json.dumps(body), headers={
                            "x-goog-api-key": relay.profile.key, "Content-Type": "application/json",
                        })
                        response = conn.getresponse()
                        self.assertEqual(response.status, expected_status)
                        response.read()
                    finally:
                        conn.close()
                self.assertEqual(len(calls), 2)
                for _, _, body in calls:
                    self.assertEqual(body["generationConfig"]["thinkingConfig"],
                                     {"thinkingLevel": "XHIGH", "includeThoughts": True})
                self.assertEqual([entry["thinking_level"] for entry in relay.receipts], ["XHIGH", "XHIGH"])

    @unittest.skipUnless(os.environ.get("HLE_TEST_DOCKER_EGRESS_IMAGE"), "requires a local Docker image")
    def test_unprivileged_process_and_children_only_reach_selected_model(self):
        # Use documentation and Docker bridge addresses. No packet should leave the namespace.
        probe = """
import http.client, json, os, socket, subprocess, sys, time
assert set(os.listdir('/sys/class/net')) == {'lo'}
assert open('/proc/net/route').read().strip().count('\\n') == 0
for ip in ('192.0.2.1', '172.17.0.1'):
    try: socket.create_connection((ip, 443), timeout=1)
    except OSError: pass
    else: raise ValueError('An external socket was reachable')
proc = subprocess.Popen([sys.executable, '-B', '/opt/model_forward.py'])
try:
    for i in range(100):
        try:
            with socket.create_connection(('127.0.0.1', 4851), timeout=.5): break
        except ConnectionRefusedError: time.sleep(.05)
    conn = http.client.HTTPConnection('127.0.0.1', 4851, timeout=4)
    conn.request('POST', '/v1/responses', json.dumps({'model':'test','input':'task'}),
                 {'Authorization': 'Bearer ' + os.environ['HLE_TEST_CAP'], 'Content-Type': 'application/json'})
    response = conn.getresponse()
    assert response.status == 200, response.status
    assert json.load(response) == {'choices': []}
    assert 'upstream-only' not in str(dict(os.environ))
finally:
    proc.terminate()
    proc.wait()
"""
        with tempfile.TemporaryDirectory() as work, upstream() as (profile, calls), ModelRelay(work, profile, 10) as relay:
            args = ["docker", "run", "--rm", "--network=none", "--read-only", "--cap-drop=ALL",
                    "--security-opt=no-new-privileges", "--user", f"{os.getuid()}:{os.getgid()}",
                    "-v", f"{work}:/run/hle-model:ro", "-v", f"{forwarder_path()}:/opt/model_forward.py:ro",
                    "-e", "HLE_TEST_CAP", "--entrypoint", "python3", os.environ["HLE_TEST_DOCKER_EGRESS_IMAGE"],
                    "-B", "-c", probe]
            subprocess.run(args, env={**os.environ, "HLE_TEST_CAP": relay.profile.key}, timeout=30, check=True)
            self.assertEqual(len(calls), 1)
            self.assertEqual(relay.receipts[0]["status"], 200)


if __name__ == "__main__":
    unittest.main()
