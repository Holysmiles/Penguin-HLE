"""Offline checks for telemetry, read-only snapshots and safe recovery."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from agents.agent_state import state_digest
from . import v3_operations as ops, v3_snapshots as snapshots
from .rsiagent_v3 import ATTEMPT, METHOD, SKILL
from ..runtime import write_json


class OperationsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run_dir = Path(tmp.name)
        self.ops = self.run_dir / "ops"
        self.ops.mkdir(mode=0o700)
        self.train = self.run_dir / METHOD
        self.root = self.train / ATTEMPT
        self.sub = self.root / "workspace/submission"
        (self.sub / "skill").mkdir(parents=True)
        (self.sub / "answers").mkdir()
        (self.sub / "skill/SKILL.md").write_text("private draft")
        (self.sub / "answers/a.txt").write_text("private answer")
        write_json(self.train / "run.json", {"ids": ["a", "b"], "settings": {"timeout": 28800}})

    def feedback(self, n, reward, status="graded"):
        write_json(self.root / "feedback" / f"{n}.json", {"id": "a", "answer": "private answer",
                   "grade": {"status": status, "reward": reward, "explanation": "private reason"}})

    def test_snapshots_rotate_without_changing_inputs_or_logging_answers(self):
        self.feedback(1, 0)
        self.feedback(2, 1)
        self.feedback(3, None, "grading_error")
        before = state_digest(self.train)
        for _ in range(5):
            sample = ops.sample(self.run_dir, True)
        self.assertEqual(state_digest(self.train), before)
        self.assertEqual(sample["draft"]["answer_files"], 1)
        self.assertEqual(sample["feedback"]["distinct_ids"], 1)
        self.assertEqual(sample["feedback"]["ids_with_later_pass"], 1)
        self.assertEqual(sample["feedback"]["errors"], 1)
        self.assertNotIn("private", (self.ops / "events.jsonl").read_text())
        copies = list((self.ops / "drafts").glob("*.zip"))
        self.assertEqual(len(copies), 3)
        for path in copies:
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            with zipfile.ZipFile(path) as z:
                doc = json.loads(z.read("manifest.json"))
                self.assertTrue(doc["diagnostic_only"])
                self.assertEqual({z.read(row["member"]) for row in doc["files"]},
                                 {b"private draft", b"private answer"})

    def test_no_links_fifos_or_unexpected_answer_files(self):
        secret = self.run_dir / "untouchable"
        secret.write_text("outside")
        (self.sub / "skill/link").symlink_to(secret)
        (self.sub / "skill/dir").symlink_to(self.run_dir)
        (self.sub / "answers/unknown.txt").write_text("outside")
        os.mkfifo(self.sub / "skill/pipe")
        data = ops.sample(self.run_dir, True)
        self.assertEqual(data["snapshot"]["files"], 2)
        with zipfile.ZipFile(next((self.ops / "drafts").glob("*.zip"))) as archive:
            self.assertNotIn(b"outside", b"".join(archive.read(k) for k in archive.namelist()))
        self.sub.rename(self.sub.with_name("old"))
        self.sub.symlink_to(self.run_dir)
        self.assertTrue(ops.sample(self.run_dir, True)["draft"]["unavailable"])

    def test_low_disk_and_copy_errors_do_not_break_observation(self):
        with patch.object(snapshots, "MIN_FREE", 10**20):
            self.assertEqual(ops.sample(self.run_dir, True)["snapshot"]["skipped"], "low_disk")
        with patch.object(ops, "archive_drafts", side_effect=OSError("private")):
            self.assertIn("Skipped draft", str(ops.sample(self.run_dir, True)["warnings"]))
        self.assertNotIn("private", (self.ops / "heartbeat.json").read_text())

    def test_stage_crash_is_not_a_resumable_checkpoint(self):
        ops.mark(self.run_dir, "train", os.getpid(), None)
        self.assertEqual(ops.status(self.run_dir)["stage"], "train")
        write_json(self.ops / "stage.json", {"stage": "train", "pid": os.getpid(), "start": "stale"})
        self.assertEqual(ops.status(self.run_dir)["stage"], "interrupted")
        with self.assertRaisesRegex(SystemExit, "refuses"):
            ops.check_resume(self.run_dir)

    def test_review_empty_answers_and_portability_warnings_only(self):
        entry = self.train / "state" / SKILL
        entry.parent.mkdir(parents=True)
        entry.write_text("/work/old\n" * 510)
        write_json(self.root / "result.json", {"state_sha256": "fixture",
                   "submitted_train": {"expected": 2, "empty": 2}})
        write_json(self.root / "answers.json", {"a": "", "b": ""})
        write_json(self.root / "engine/penguin-logs/model-requests.json", [{"status": 503}])
        before = state_digest(self.train)
        data = ops.review(self.train, {"main_tool_outputs_with_plugin_heading": 0, "main_subagent_calls": 0})
        self.assertEqual(data["empty_ids"], ["a", "b"])
        for marker in ("ALL ANSWERS EMPTY", "Long SKILL", "training paths", "HTTP 200", "No optional"):
            self.assertIn(marker, str(data["warnings"]))
        self.assertEqual(state_digest(self.train), before)

    def shell(self, mode):
        return subprocess.run(["bash", "-euo", "pipefail", "-c", """
            py=$1
            run=$2
            mode=$3
            model=fixture
            shared=$run
            workers=1
            settings=(--config "$run/does-not-exist.json")
            source jobs/evobench-hle/scripts/v3_pipeline.bash
        """, "fixture", sys.executable, self.run_dir, mode],
            cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True, timeout=20)

    def test_pipeline_lock_and_resume_refusal(self):
        with (self.ops / "pipeline.lock").open("a") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            result = self.shell("--run")
            self.assertIn("Another V3 pipeline", result.stderr)
            self.assertNotEqual(result.returncode, 0)
        result = self.shell("--resume")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("No locked submission", result.stderr)
        self.assertFalse((self.ops / "stage.json").exists())

    def test_failed_training_preserves_exit_and_snapshots_but_never_restarts(self):
        before = state_digest(self.train)
        result = self.shell("--run")
        self.assertNotEqual(result.returncode, 0)
        event = ops.status(self.run_dir)
        self.assertEqual((event["stage"], event["last_stage"]), ("failed", "train"))
        self.assertEqual(event["exit_code"], result.returncode)
        self.assertTrue(list((self.ops / "drafts").glob("*.zip")))
        self.assertNotEqual(self.shell("--resume").returncode, 0)
        self.assertEqual(state_digest(self.train), before)
