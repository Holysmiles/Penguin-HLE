"""Verify Gemini effort on the wire through the real HLE relay and a loopback upstream."""
from contextlib import closing
from pathlib import Path
import json
import tempfile
import unittest

from ..config import Profile
from ..egress import ModelRelay
from ..test_egress import UnixHTTP, upstream
from .gemini_medium import MODEL, PROTOCOL, transport, audit_levels


class MediumTests(unittest.TestCase):
    def test_every_level_with_real_relay_and_stream(self):
        with tempfile.TemporaryDirectory() as tmp, upstream() as (fixture, calls):
            model = Profile({**fixture.public, "model": MODEL, "protocol": PROTOCOL, "thinking": "medium"},
                            fixture.key)
            log = Path(tmp) / "levels.jsonl"
            with transport(model, 5, log) as route, ModelRelay(tmp, route, 5) as relay:
                for lev in ("HIGH", "LOW", "MEDIUM", "XHIGH", "MINIMAL", None, "budget", "alias", "both"):
                    data = {"contents": [{"role": "user", "parts": [{"text": "fixture-only"}]}]}
                    if lev == "alias":
                        data["generation_config"] = {"thinking_config": {"thinking_level": "HIGH"}}
                    elif lev == "budget":
                        data["generationConfig"] = {"thinkingConfig": {"thinkingBudget": 8192}}
                    elif lev == "both":
                        data.update(generation_config={}, generationConfig={})
                    elif lev:
                        data["generationConfig"] = {"thinkingConfig": {"thinkingLevel": lev,
                                                                       "includeThoughts": True}}
                    endpoint = f"/v1/models/{MODEL}:" + ("generateContent" if lev == "LOW" else
                                                        "streamGenerateContent?alt=sse")
                    with closing(UnixHTTP(relay.socket_path)) as conn:
                        conn.request("POST", endpoint, body=json.dumps(data), headers={
                            "x-goog-api-key": relay.profile.key, "Content-Type": "application/json"})
                        response = conn.getresponse()
                        response.read()
                        self.assertEqual(response.status, 400 if lev == "both" else 200)
            self.assertEqual(len(calls), 8)
            for _, headers, data in calls:
                self.assertEqual(headers["x-goog-api-key"], fixture.key)
                self.assertNotIn("generation_config", data)
                value = data["generationConfig"]["thinkingConfig"]
                self.assertEqual(value["thinkingLevel"], "MEDIUM")
                self.assertNotIn("thinkingBudget", value)
            self.assertTrue(calls[0][2]["generationConfig"]["thinkingConfig"]["includeThoughts"])
            self.assertEqual(audit_levels(log, 8)["overrides"], 7)
            self.assertNotIn("fixture-only", log.read_text())
            self.assertNotIn(fixture.key, log.read_text())
            log.write_text(log.read_text().replace('"outbound": "MEDIUM"', '"outbound": "HIGH"'))
            with self.assertRaises(ValueError):
                audit_levels(log)

    def test_judge_does_not_change(self):
        judge = Profile({"model": "deepseek-flash", "protocol": "openai-completions",
                         "thinking": "max"}, "fixture")
        with transport(judge, 5, None) as route:
            self.assertIs(route, judge)
            self.assertEqual(route.public["thinking"], "max")
