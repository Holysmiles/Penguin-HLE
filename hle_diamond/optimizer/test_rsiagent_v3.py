"""Regression checks for the native training contract and HLE State handoff."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import rsiagent_v3 as v3


class NativeTrainingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.work = self.root / "work"
        self.skill = self.work / "submission/skill"
        self.skill.mkdir(parents=True)
        (self.skill / "SKILL.md").write_text("Inspect signs and units.")
        self.private = {key: ({"id": key, "answer_type": "multipleChoice", "answer": "B"}, 10)
                        for key in ("train-a", "train-b")}
        self.feedback = v3.Feedback(self.root / "feedback", self.private, {})

    def test_out_of_split_and_malformed_requests_are_rejected(self):
        with patch.object(v3, "grade") as grade:
            for request in (None, {}, {"task_id": "test", "answer": "x"},
                            {"task_id": "train-a", "answer": ["B"]}, {"task_id": "../train-a", "answer": "B"}):
                self.assertIn("error", self.feedback.dispatch(request))
            grade.assert_not_called()
        self.assertEqual(self.feedback.count, 0)

    def test_feedback_is_optional_uncached_and_private(self):
        with patch.object(v3, "grade", return_value={"status": "graded", "reward": 1,
                                                    "private": "secret"}) as grade:
            for _ in range(2):
                reply = self.feedback.dispatch({"task_id": "train-a", "answer": "B"})
                self.assertEqual(reply, {"score": 1, "correct": True})
            self.assertEqual(grade.call_count, 2)
        self.assertEqual(self.feedback.count, 2)

    def test_no_feedback_or_journal_required_and_empty_answer_scores_zero(self):
        answer = self.work / "submission/answers/train-a.txt"
        answer.parent.mkdir()
        answer.write_text("B\n")
        _, answers = v3.export_submission(self.work, self.root, self.private)
        self.assertEqual(answers, {"train-a": "B", "train-b": ""})
        v3.write_json(self.root / "answers.json", answers)
        v3.grade_answers(self.root, self.private, {}, 2)
        result = v3.submitted_score(self.root, self.private)
        self.assertEqual((result["empty"], result["graded"], result["accuracy"]), (1, 2, 0.5))
        self.assertEqual(self.feedback.count, 0)

    def test_partial_grading_retries_only_failed_answer(self):
        v3.write_json(self.root / "answers.json", dict.fromkeys(self.private, "B"))
        ok = {"status": "graded", "reward": 1}
        with patch.object(v3, "grade", side_effect=[ok, {"status": "grading_error"}]):
            v3.grade_answers(self.root, self.private, {}, 1)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            v3.submitted_score(self.root, self.private)
        with patch.object(v3, "grade", return_value=ok) as grade:
            v3.grade_answers(self.root, self.private, {}, 2)
            grade.assert_called_once_with(self.private, {}, "train-b", "B")
        self.assertEqual(v3.submitted_score(self.root, self.private)["correct"], 2)

    def test_full_skill_tree_and_no_sibling_artifacts(self):
        payload = bytes(range(256)) * 2049
        helper = self.skill / "nested/extra.dat"
        helper.parent.mkdir()
        helper.write_bytes(payload)
        (self.work / "notes.txt").write_text("private scratch")
        digest, _ = v3.export_submission(self.work, self.root, self.private)
        state = self.root / "state"
        self.assertEqual(digest, v3.state_digest(state))
        folder = (state / v3.SKILL).parent
        self.assertEqual((folder / "nested/extra.dat").read_bytes(), payload)
        self.assertFalse(list(state.rglob("notes.txt")))

    def test_links_cannot_escape_skill_or_answer_folder(self):
        link = self.skill / "link"
        link.symlink_to(self.root)
        with self.assertRaises(ValueError):
            v3.export_submission(self.work, self.root, self.private)
        link.unlink()
        (self.work / "submission/answers").symlink_to(self.root)
        with self.assertRaises(ValueError):
            v3.export_submission(self.work, self.root, self.private)

    def test_invalid_manifest_is_rejected_before_questions_are_read(self):
        for key in ["../bad", "train-a"]:
            manifest = {"tasks": [{"id": key, "split": "train"}, {"id": "train-a", "split": "test"}]}
            with self.assertRaises(ValueError):
                v3.inputs(None, manifest)
