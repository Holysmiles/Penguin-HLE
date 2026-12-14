"""Exercise native Penguin wire requests, State loading, traces and accounting."""

import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import shutil
import tempfile
import threading
import tomllib
import unittest

from . import run_target
from .penguin import parse, write_project_config
from .test_codex_claude import stream_events


class PenguinTest(unittest.TestCase):
    def test_private_model_entry_and_unrepresentable_effort(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = {"model": "model", "protocol": "openai-completions", "base_url": "http://localhost"}
            with self.assertRaisesRegex(ValueError, "thinking"):
                write_project_config(root, {**model, "thinking": "high"}, "dummy")
            with self.assertRaisesRegex(ValueError, "Unknown Penguin thinking level"):
                write_project_config(root, {**model, "protocol": "openai-responses", "thinking": "ultra"}, "dummy")
            for protocol, model_id, thinking in (
                ("google-generative-ai", "gemini-4-hydrogen", "xhigh"),
                ("google-generative-ai", "gemini-4-hydrogen", "none"),
                ("openai-responses", "gpt-6.2-sol", "none"),
            ):
                with self.subTest(model=model_id, thinking=thinking), self.assertRaisesRegex(ValueError, "maps"):
                    write_project_config(root, {**model, "protocol": protocol, "model": model_id, "thinking": thinking}, "dummy")
            path = write_project_config(root, model, 'key-with-"quotes"')
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            entry, = tomllib.loads(path.read_text())["models"]
            self.assertEqual(entry["api_key"], 'key-with-"quotes"')
            self.assertEqual(entry["client_type"], "openai-chat")

    def test_unclosed_task_is_execution_failure(self):
        with self.assertRaisesRegex(ValueError, "did not reach"):
            parse(None, json.dumps({"events": []}), "")

    def exercise(self, protocol, model_id, thinking=None):
        observed = []

        class Provider(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                observed.append((self.path, body))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                if protocol == "openai-completions":
                    for delta, reason in (({"role": "assistant", "content": "OK"}, None), ({}, "stop")):
                        chunk = {"id": "fixture", "object": "chat.completion.chunk", "model": body["model"],
                                 "choices": [{"index": 0, "delta": delta, "finish_reason": reason}],
                                 "usage": {"prompt_tokens": 20, "completion_tokens": 3, "total_tokens": 23}}
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    self.wfile.write(b"data: [DONE]\n\n")
                elif protocol == "google-generative-ai":
                    chunk = {"candidates": [{"content": {"role": "model", "parts": [{"text": "OK"}]}, "finishReason": "STOP"}],
                             "usageMetadata": {"promptTokenCount": 20, "cachedContentTokenCount": 5,
                                               "thoughtsTokenCount": 2, "candidatesTokenCount": 1, "totalTokenCount": 23}}
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                else:
                    events = stream_events(self.path.split("?")[0], model_id)
                    for event in events:
                        if event["type"] == "response.completed":
                            event["response"]["usage"].update(input_tokens_details={"cached_tokens": 5},
                                output_tokens=3, output_tokens_details={"reasoning_tokens": 2}, total_tokens=23)
                        elif event["type"] == "message_start":
                            event["message"]["usage"].update(input_tokens=12, cache_read_input_tokens=5, cache_creation_input_tokens=3)
                        elif event["type"] == "message_delta":
                            event["usage"].update(output_tokens=3, output_tokens_details={"thinking_tokens": 2})
                        self.wfile.write(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode())

        with ThreadingHTTPServer(("127.0.0.1", 0), Provider) as server, tempfile.TemporaryDirectory() as directory:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                base = Path(directory)
                work = base / "work"
                work.mkdir()
                picture = work / "pixel.png"
                pixel = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
                picture.write_bytes(base64.b64decode(pixel))
                state = base / "state"
                skill = state / "skills" / "test-skill"
                skill.mkdir(parents=True)
                (state / "AGENTS.md").write_text("TEST-INSTRUCTION-MARKER")
                (skill / "SKILL.md").write_text("---\nname: test-skill\ndescription: TEST-SKILL-MARKER\n---\nInspect the picture.")
                suffix = "/v1beta" if protocol == "google-generative-ai" else "/v1"
                model = {"model": model_id, "thinking": thinking, "protocol": protocol,
                         "base_url": f"http://127.0.0.1:{server.server_port}{suffix}"}
                result = run_target("penguin", work_dir=work, state_dir=state, output_dir=base / "out",
                                    prompt="What color?", images=[picture], model=model, api_key="fixture-key", timeout=45)
            finally:
                server.shutdown()
                thread.join()
            # This one-turn provider sees the catalog and answers without reading its Skill.
            self.assertEqual(result["status"], "execution_error")
            self.assertEqual(result["metadata"]["skill_reads"]["status"], "missing")
            self.assertEqual(result["answer"], "OK")
            self.assertEqual(result["usage"], {"input_tokens": 20, "output_tokens": 3, "total_tokens": 23, "requests": 1})
            self.assertTrue((base / "out" / "trace.jsonl").stat().st_size)
            (path, body), = observed
            solver_request = json.dumps(body)
            self.assertIn(pixel, solver_request)
            self.assertIn("TEST-INSTRUCTION-MARKER", solver_request)
            self.assertIn("TEST-SKILL-MARKER", solver_request)
            if protocol == "google-generative-ai":
                self.assertEqual(path, f"/v1beta/models/{model_id}:streamGenerateContent?alt=sse")
                self.assertEqual(body["generationConfig"]["thinkingConfig"]["thinkingLevel"], thinking.upper())
                image, = [part["inlineData"] for message in body["contents"] for part in message["parts"] if "inlineData" in part]
                self.assertEqual(image["data"], pixel)
                self.assertEqual(image["mimeType"], "image/png")
            else:
                self.assertTrue(body["stream"])
                self.assertEqual(body["model"], model_id)
                if protocol == "openai-responses":
                    self.assertEqual(path, "/v1/responses")
                    self.assertEqual(body["reasoning"]["effort"], thinking)
                    image, = [part for item in body["input"] for part in item.get("content", [])
                              if isinstance(part, dict) and part["type"] == "input_image"]
                    self.assertEqual(image["image_url"], "data:image/png;base64," + pixel)
                elif protocol == "anthropic-messages":
                    self.assertEqual(path.split("?")[0], "/v1/messages")
                    self.assertEqual(body["thinking"]["type"], "adaptive")
                    self.assertEqual(body["output_config"]["effort"], thinking)
                    image, = [part["source"] for item in body["messages"] for part in item["content"]
                              if isinstance(part, dict) and part["type"] == "image"]
                    self.assertEqual(image["data"], pixel)
                    self.assertEqual(image["media_type"], "image/png")

    @unittest.skipUnless(shutil.which("penguin"), "install Penguin CLI to exercise the native server")
    def test_native_vision_state_usage_and_trace(self):
        self.exercise("openai-completions", "fixture")

    @unittest.skipUnless(shutil.which("penguin"), "install Penguin CLI to exercise the native server")
    def test_native_routes_and_effort(self):
        for protocol, model_id, thinking in (
            ("openai-responses", "deepseek-flash", "max"),
            ("openai-responses", "gpt-6.2-sol", "max"),
            ("openai-responses", "gpt-6-luna", "max"),
            ("google-generative-ai", "gemini-4-hydrogen", "low"),
            ("google-generative-ai", "gemini-4-hydrogen", "high"),
            ("anthropic-messages", "deepseek-flash", "max"),
        ):
            with self.subTest(protocol=protocol, model=model_id, thinking=thinking):
                self.exercise(protocol, model_id, thinking)
