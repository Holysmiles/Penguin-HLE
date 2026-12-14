"""Run offline with the pinned toolkit release and no API credentials."""
import json
from pathlib import Path
import tempfile
import unittest

from agents.agent_state import state_digest
from hle_diamond.runtime import write_json
from . import rsiagent as r
from .bridge import Bridge


@unittest.skipUnless(r.DEFAULT_ARCHIVE.is_file(), "local RSIAgent release not installed")
class RSIAgentTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.initial = self.directory / "state"
        self.initial.mkdir()
        self.kit = r.stage(r.DEFAULT_ARCHIVE, self.directory / "plugin")
        self.calls = []
        self.score = 0
        self.fail = False
        self.rows = [{"id": f"train-{i}", "answer": "A", "status": "graded", "score": 0}
                     for i in range(32)]

    def rollout(self, state, ids, out):
        digest = state_digest(state)
        self.calls.append((ids, digest))
        rows = []
        write_json(out / "request.json", {"ids": ids, "state_sha256": digest})
        for i in ids:
            score = None if self.fail else self.score
            row = dict(id=i, model="fixture", state_sha256=digest, harness="penguin",
                       score=score, status="graded" if score is not None else "grading_error",
                       usage={}, trajectory=[], answer="A", repeat=1, private_verifier="hidden")
            if (state / r.SKILL).exists():
                row["metadata"] = {"skill_reads": {"status": "verified", "files": [
                    {"sha256": r.sha((state / r.SKILL).read_bytes()), "path": r.SKILL, "event_index": 3}]}}
            case = out / "cases/1" / i
            write_json(case / "result.json", row)
            write_json(case / "verifier/grading.json", {"reward": score, "status": row["status"]})
            rows.append(row)
        return rows

    def setup_controller(self, n=32):
        self.run = self.directory / "run"
        self.run.mkdir()
        rows = self.rows[:n]
        self.bridge = Bridge(self.run, self.initial, r.SLOT, "rsiagent",
                             [row["id"] for row in rows], "penguin", "fixture", {}, 1, self.rollout)
        self.control = r.Curriculum(self.bridge, self.kit, rows)

    def message(self):
        s = self.control.summary()
        ids = s["eligible"][:s["count"]]
        if s["next"] == "practice":
            others = sorted(self.bridge.ids - set(ids))
            choice = [i for pair in zip(ids, others) for i in pair]
        else:
            choice = ids if s["next"] == "target" else []
        return {"step": s["step"], "choice": choice, "reason": "fixture",
                "lessons": [{"when": "checking quantities", "action": "check sign and units",
                             "ids": list(s["scores"])}]}

    def complete(self):
        for _ in range(34):
            msg = self.message()
            response = self.control.dispatch(msg)
            self.assertNotIn("private_verifier", json.dumps(response))
            self.assertEqual(response, self.control.dispatch(msg))
            if response["phase"] == "locked":
                break
        self.assertTrue(self.control.locked)

    def test_budget_duplicate_requests_and_final_cohort(self):
        self.setup_controller()
        self.complete()
        self.assertEqual(sum(len(ids) for ids, _ in self.calls), 32)
        self.assertEqual(self.calls[0], self.calls[2])  # retry same targets, unchanged rendered lessons
        self.assertEqual(self.control.steps[0]["phase"], "broad")
        self.assertEqual(self.control.steps[2]["phase"], "practice")
        with self.assertRaises(ValueError):
            self.control.dispatch({"step": len(self.control.steps), "choice": [], "lessons": [], "reason": "x"})
        self.score = 1
        report = self.control.finish()
        self.assertEqual(report["train_correct"], 32)
        self.assertEqual(self.calls[-1][0], [row["id"] for row in self.rows])
        self.assertEqual(sum(len(i) for i, _ in self.calls), 64)
        self.assertEqual(len(self.bridge.receipts), len(self.calls))
        self.assertEqual(len({digest for _, digest in self.calls}), 1)
        with self.assertRaises(ValueError):
            self.control.finish()

    def test_all_pass_uses_distinct_targets(self):
        self.score = 1
        self.setup_controller()
        self.complete()
        self.assertEqual(len(set(self.control.targets)), 32)
        self.assertEqual(self.control.spent, 32)

    def test_missing_baseline_repaired_in_separate_empty_state(self):
        self.rows[0].update(status="execution_error", score=None)
        self.setup_controller()
        self.assertEqual(self.calls, [(["train-0"], state_digest(None))])
        self.assertIsNone(self.rows[0]["score"])
        self.assertEqual(self.control.baseline[0]["score"], 0)
        self.complete()
        self.assertEqual(self.control.finish()["baseline_repairs"], ["train-0"])
        self.assertEqual(sum(len(i) for i, _ in self.calls), 65)

    def test_reject_untrusted_actions_leaks_and_wrong_ids(self):
        self.setup_controller(3)
        msg = self.message()
        for invalid in [{"action": "freeze"}, {"action": "rollout"},
                        dict(msg, choice=["held"]), dict(msg, state={}), dict(msg, step=8),
                        dict(msg, choice=[]), dict(msg, lessons=[]),
                        dict(msg, lessons=[dict(msg["lessons"][0], ids=["held"])]),
                        dict(msg, lessons=[dict(msg["lessons"][0], action="hle-abc answer key")])]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.control.dispatch(invalid)
        self.assertFalse(self.calls)
        self.control.dispatch(msg)
        with self.assertRaises(ValueError):
            self.control.dispatch(dict(msg, choice=["train-1"]))
        with self.assertRaises(ValueError):
            self.control.dispatch(dict(self.message(), choice=["train-0", "train-0"]))
        with self.assertRaises(ValueError):
            self.control.finish()

    def test_missing_verdict_blocks_learning_and_freeze(self):
        self.setup_controller(3)
        self.fail = True
        with self.assertRaises(RuntimeError):
            self.control.dispatch(self.message())
        self.assertFalse(self.bridge.selected)
        self.assertFalse(self.control.locked)
        with self.assertRaises(ValueError):
            self.control.finish()

    def test_corrupt_memory_blocks_final_measurement(self):
        self.setup_controller(3)
        self.complete()
        path = self.control.audit / "memory.json"
        payload = json.loads(path.read_text())
        write_json(path, dict(payload, sha256="bad"))
        with self.assertRaises(ValueError):
            self.control.finish()
        self.assertEqual(len(self.calls), 3)
        self.assertFalse(self.bridge.selected)

    def test_pinned_archive_and_budget(self):
        f = self.directory / "other.tgz"
        f.write_bytes(b"unapproved")
        with self.assertRaises(ValueError):
            r.stage(f, self.directory / "other")
        with self.assertRaises(ValueError):
            r.configure({"iterations": 2}, self.directory, 32)
        with self.assertRaises(ValueError):
            r.configure({"iterations": 1, "parameters": {"deep_budget": 100}}, self.directory, 32)
