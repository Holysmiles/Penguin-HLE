"""Offline protocol boundary tests. No paid requests or Harbors."""
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from . import rsiagent_v2 as v2
from .rsiagent_assets import export_skill, pack_tar, stage_toolkit

MAIN = "---\nname: hle-solver\ndescription: Check signs\n---\nVerify the sign."


class ContinuousTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.work = self.root / "work"
        self.main = self.work / "export" / v2.SKILL
        self.main.parent.mkdir(parents=True)
        self.main.write_text(MAIN)
        self.state = self.root / "state"
        self.verifier = v2.Verifier(self.root / "receipts", {"train-a": ({"answer": "hidden"}, 15)}, {})
        self.req = {"action": "grade", "id": "train-a", "answer": "try"}

    def test_private_references_and_out_of_split_are_unreachable(self):
        for obj in (None, {}, {"action": "rollout"}, dict(self.req, id="held-out"),
                    dict(self.req, id="../train-a"), dict(self.req, id=[]), dict(self.req, answer=" ")):
            self.assertIn("error", self.verifier.dispatch(obj))
        self.assertFalse((self.root / "receipts").exists())

    def test_single_verdict_per_candidate(self):
        with patch.object(v2, "grade_with_retries", return_value={
                "status": "graded", "reward": 0, "answer": "hidden"}) as grade:
            reply = self.verifier.dispatch(self.req)
            self.assertEqual(reply, {"id": "train-a", "receipt": "g000001", "verdict": "FAIL"})
            self.assertEqual(self.verifier.dispatch(dict(self.req, answer=" try ")), reply)
            self.assertEqual(grade.call_count, 1)
        self.assertEqual(v2.coverage(self.root, ["train-a"])["verified_answers"], 1)
        with self.assertRaises(ValueError):
            v2.coverage(self.root, ["train-a", "train-b"])

    def test_timeout_cannot_count_as_verified_failure(self):
        with patch.object(v2, "grade_with_retries", side_effect=[
                {"status": "graded", "method": "verifier_timeout", "reward": 0},
                {"status": "graded", "reward": 1}]):
            self.assertEqual(self.verifier.dispatch(self.req)["verdict"], "UNVERIFIED")
            with self.assertRaises(ValueError):
                v2.coverage(self.root, ["train-a"])
            self.assertEqual(self.verifier.dispatch(self.req)["verdict"], "PASS")
            self.assertFalse(self.verifier.pending)
            self.assertEqual(v2.coverage(self.root, ["train-a"])["verifier_attempts"], 2)

    def test_no_verifier_exception_detail(self):
        with patch.object(v2, "grade_with_retries", side_effect=RuntimeError("secret")):
            self.assertNotIn("secret", json.dumps(self.verifier.dispatch(self.req)))
            self.assertTrue(self.verifier.pending)

    def test_pinned_plugin_required(self):
        self.main.write_text("not a toolkit")
        with self.assertRaisesRegex(ValueError, "digest"):
            stage_toolkit(self.main, self.root / "toolkit")

    def test_reproducible_helper_export_only(self):
        (self.work / "training-log.md").write_text("private notes")
        (self.main.parent / "helper.py").write_text("print('ok')")
        export_skill(self.work, self.state, {})
        for out in ("a.gz", "b.gz"):
            pack_tar(self.state, self.root / out)
        self.assertEqual((self.root / "a.gz").read_bytes(), (self.root / "b.gz").read_bytes())
        with tarfile.open(self.root / "a.gz") as tar:
            self.assertEqual(tar.getnames(), [v2.SKILL, "skills/hle-solver/helper.py"])

    def test_no_private_or_empty_content(self):
        for bad in ("", "bad metadata", MAIN + " /work/notes", MAIN + " train-a",
                    MAIN + " " + "z" * 120, MAIN + " [REDACTED]", MAIN + "x" * 524288):
            self.main.write_text(bad)
            with self.assertRaises(ValueError):
                export_skill(self.work, self.state, {"train-a": "z" * 100})

    def test_no_symlink_ancestor(self):
        (self.work / "export").rename(self.root / "outside")
        (self.work / "export").symlink_to(self.root / "outside")
        with self.assertRaises(ValueError):
            export_skill(self.work, self.state, {})

    def test_no_bootstrap_or_linked_files(self):
        extra = self.main.parent / "AGENTS.md"
        extra.write_text("must not run")
        with self.assertRaises(ValueError):
            export_skill(self.work, self.state, {})
        extra.unlink()
        (self.main.parent / "alias.md").symlink_to(self.main)
        with self.assertRaises(ValueError):
            export_skill(self.work, self.state, {})

    def test_wrong_session_plugin_read_rejected(self):
        logs = self.root / "engine/penguin-logs"
        traces = logs / "penguin/traces"
        traces.mkdir(parents=True)
        v2.write_json(logs / "penguin-outcome.json", {"status": "completed", "session_id": "main"})
        v2.write_json(logs / "penguin/max-turns.json", {"max_turns": -1})
        events = [{"type": "session_meta", "payload": {"session_id": "child"}},
                  {"type": "model_msg", "payload": {"type": "tool_call", "name": "read_file",
                   "arguments": {"file_path": "/toolkit/SKILL.md"}, "tool_call_id": "a"}},
                  {"type": "model_msg", "payload": {"type": "tool_call_output", "status": "completed",
                   "output": "Continuous-training benchmark adaptation", "tool_call_id": "a"}}]
        (traces / "events.jsonl").write_text("\n".join(map(json.dumps, events)))
        with self.assertRaisesRegex(ValueError, "top-level"):
            v2.session_evidence(self.root)
