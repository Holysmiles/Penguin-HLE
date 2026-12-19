"""Regression tests for the unified HelloSCM + local hardening patches."""

import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import urllib.error

from agents.target_harnesses import dsh, pi
from agents.target_harnesses.common import TargetRequest
from hle_diamond.config import Experiment, FIXED_THINKING_PROFILES
from hle_diamond.data.grade import VERIFIER_TIMEOUT_MULTIPLIERS, grade
from hle_diamond.egress import _pin_thinking, record_signal
from hle_diamond.experiment import MAX_AGENT_TIMEOUT_RETRIES
from hle_diamond.optimizer import METHODS, TOOLKIT_REVISION, make_brief, rsiagent, stage_toolkit
from hle_diamond.optimizer.engine import BOOT, request_timeout
from hle_diamond.refusal import kind as refusal_kind


class UnifiedPatchTests(unittest.TestCase):
    def test_helloscm_contract_alignment(self):
        self.assertEqual(MAX_AGENT_TIMEOUT_RETRIES, 2)
        self.assertEqual(VERIFIER_TIMEOUT_MULTIPLIERS, (1, 2, 3))
        self.assertEqual(METHODS, ("skillopt", "skilladam", "rrsi", "rsiagent"))
        self.assertNotIn("rsiagent-v3", METHODS)
        self.assertEqual(request_timeout({}), 2400)
        self.assertIn('cp -R /toolkit/. "$skills/$HLE_OPTIMIZER_SKILL/"', BOOT)
        self.assertNotIn('ln -s /toolkit', BOOT)

    def test_batch_brief_and_modes(self):
        brief = make_brief("skillopt", "hle-solver", 1, workers=10)
        self.assertIn("--ids /work/train-ids.json", brief)
        self.assertIn("up to\n10 Target cases concurrently", brief)
        self.assertIn("shell yield", brief)

        rsi_brief = make_brief("rsiagent", "hle-solver", 1, workers=6)
        self.assertIn("## RSIAgent HLE adaptation", rsi_brief)
        self.assertIn("/toolkit/SKILL.md", rsi_brief)

        rrsi_src = make_brief("rrsi", "rrsi-harness", 1, mode="source", workers=6)
        self.assertIn("--source /work/source", rrsi_src)
        self.assertIn("This run uses Source mode", rrsi_src)

    def test_vendor_toolkits_stage_cleanly(self):
        repo = Path(__file__).resolve().parents[1]
        platform = repo / ".vendor-cache/penguin-harness-rsi-platform"
        agent = repo / ".vendor-cache/rsiagent-rsi-toolkit"
        if not platform.is_dir() or not agent.is_dir():
            self.skipTest("Vendor caches not present")
        with tempfile.TemporaryDirectory() as tmp:
            for method in ("skillopt", "skilladam", "rrsi"):
                hashes = stage_toolkit(platform, method, TOOLKIT_REVISION, Path(tmp) / method)
                self.assertIn("SKILL.md", hashes)
                self.assertIn("references/training.md", hashes)
            hashes = stage_toolkit(agent, "rsiagent", rsiagent.REVISION, Path(tmp) / "rsiagent")
            self.assertTrue({"SKILL.md", "scripts/rsi.py", "scripts/practice_journal.py"}.issubset(hashes))

    def test_pin_thinking_and_mixed_models(self):
        self.assertIn(("google-generative-ai", "gemini-3.8-flash", "medium"), FIXED_THINKING_PROFILES)
        self.assertIn(("google-generative-ai", "gemini-3.6-flash", "medium"), FIXED_THINKING_PROFILES)
        self.assertIn(("openai-responses", "gpt-6.2-sol", "max"), FIXED_THINKING_PROFILES)

        body = {"generationConfig": {"thinkingConfig": {"thinkingLevel": "HIGH", "includeThoughts": True}}}
        level = _pin_thinking(
            {"protocol": "google-generative-ai", "model": "gemini-3.8-flash", "thinking": "medium", "pin_thinking": True},
            body,
        )
        self.assertEqual(level, "MEDIUM")
        self.assertEqual(body["generationConfig"]["thinkingConfig"], {"thinkingLevel": "MEDIUM", "includeThoughts": True})

        gpt_body = {"model": "gpt-6.2-sol", "input": []}
        self.assertEqual(
            _pin_thinking({"protocol": "openai-responses", "model": "gpt-6.2-sol", "thinking": "max", "pin_thinking": True}, gpt_body),
            "max",
        )
        self.assertEqual(gpt_body["reasoning"]["effort"], "max")

        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "cfg.json"
            base_cfg = {
                "dataset": tmp,
                "target": "penguin",
                "model": "mixed",
                "judge": "judge",
                "runtime": {"docker_image": "penguin-hle-diamond:local", "timeout": 2400},
                "model_routes": {
                    "mixed": {"optimizer": "opt", "default": "exec", "targets": {"claude": "gw"}, "allow_mixed_models": True},
                    "strict": {"optimizer": "opt", "default": "exec"},
                },
                "profiles": {
                    "opt": {"model": "gemini-4-hydrogen", "protocol": "google-generative-ai", "base_url": "https://example.invalid", "thinking": "medium", "pin_thinking": True, "api_key_env": "TEST_KEY"},
                    "exec": {"model": "gemini-3.8-flash", "protocol": "google-generative-ai", "base_url": "https://example.invalid", "thinking": "medium", "pin_thinking": True, "api_key_env": "TEST_KEY"},
                    "gw": {"protocol": "anthropic-messages", "base_url": "http://127.0.0.1:4999/v1", "api_key_env": "TEST_KEY"},
                    "judge": {"model": "deepseek-v4.1-flash-1017", "protocol": "openai-completions", "base_url": "https://example.invalid", "thinking": "max", "api_key_env": "TEST_KEY"},
                },
            }
            cfg_path.write_text(json.dumps(base_cfg))
            with patch.dict("os.environ", {"TEST_KEY": "secret"}):
                exp = Experiment.load(cfg_path, "penguin", "mixed")
                self.assertTrue(exp.allow_mixed_models)
                self.assertEqual(exp.model.public["model"], "gemini-3.8-flash")
                self.assertEqual(exp.optimizer_model().public["model"], "gemini-4-hydrogen")
                claude_exp = Experiment.load(cfg_path, "claude", "mixed")
                self.assertEqual(claude_exp.model.public["model"], "gemini-3.8-flash")
                self.assertEqual(claude_exp.optimizer_model().public["model"], "gemini-4-hydrogen")
                with self.assertRaisesRegex(ValueError, "same model ID"):
                    Experiment.load(cfg_path, "penguin", "strict")

    def test_dsh_and_pi_flash_max_tokens(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for model_id in ("gemini-3.1-flash-lite", "gemini-3.5-flash-lite", "gemini-3.6-flash", "gemini-3.8-flash"):
                req = TargetRequest(
                    harness="dsh",
                    executable="/bin/true",
                    prompt="Solve",
                    images=(),
                    state_dir=None,
                    work_dir=root / f"work-{model_id}",
                    output_dir=root / f"out-{model_id}",
                    home=root / f"home-{model_id}",
                    model={"model": model_id, "protocol": "google-generative-ai", "base_url": "https://example.invalid", "thinking": "medium"},
                    api_key="k",
                    env={},
                    timeout=60,
                )
                req.work_dir.mkdir()
                req.output_dir.mkdir()
                req.home.mkdir()
                dsh.prepare(req)
                patch_doc = json.loads((req.home / ".dsh/target.patch.yml").read_text())
                self.assertEqual(patch_doc[0]["config"]["providers"]["hle"]["models"][0]["maxTokens"], 65536)
                pi.prepare(req)
                pi_doc = json.loads((req.home / ".pi/agent/models.json").read_text())
                self.assertEqual(pi_doc["providers"]["hle"]["models"][0]["maxTokens"], 65536)

    def test_refusal_and_sse_signal(self):
        self.assertEqual(
            refusal_kind({
                "status": "execution_error", "harness": "dsh", "answer": "", "score": None,
                "trajectory": [{"type": "final", "reason": {"kind": "error", "error": {"message": "Google prompt blocked: SAFETY"}}}],
            }),
            "google_safety",
        )
        entry = {}
        record_signal(b'data: {"promptFeedback":{"blockReason":"SAFETY"}}', entry)
        self.assertEqual(entry.get("block"), "SAFETY")

    @patch("hle_diamond.data.grade.time.sleep")
    @patch("urllib.request.urlopen")
    def test_grade_sse_and_retry(self, send, _sleep):
        class FakeSSE(io.BytesIO):
            headers = {"Content-Type": "text/event-stream"}

        sse = (
            b'data: {"model":"judge-m","choices":[{"delta":{"content":"{\\"correct\\":true,"}}]}\n'
            b'data: {"choices":[{"delta":{"content":"\\"explanation\\":\\"ok\\"}"}}]}\n'
            b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"total_tokens":5}}\n'
            b"data: [DONE]\n"
        )
        send.side_effect = [
            urllib.error.HTTPError("https://example.invalid", 429, "Too Many Requests", {}, None),
            FakeSSE(sse),
        ]
        res = grade(
            {"question": "q", "answer": "1/2", "answer_type": "exactMatch"},
            "0.5",
            {"model": "judge-m", "base_url": "https://example.invalid", "protocol": "openai-completions", "api_key": "k"},
        )
        self.assertEqual(res["status"], "graded")
        self.assertEqual(res["reward"], 1)
        self.assertEqual(send.call_count, 2)


if __name__ == "__main__":
    unittest.main()
