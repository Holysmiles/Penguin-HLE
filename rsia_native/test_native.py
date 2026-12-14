"""Dataset and transport checks, with no paid requests."""
import json
from pathlib import Path
import socket
import tarfile
import tempfile
import tomllib
import unittest

from .state import PLUGIN, STOCK, freeze, train_tar
from .tasks import prepare, judge_service
from .run import command


class NativeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.tasks = {k: (k + " write to /app/answer.txt", {"answer": "B",
                         "question": "PRIVATE-REF", "id": k, "answer_type": "multipleChoice"}, 10)
                      for k in ("one", "two")}

    def test_native_command(self):
        baseline = command(self.base, "baseline", self.base, "abc/model", "medium",
                           self.base, self.base, None)
        self.assertIn("penguin_agent:PenguinAgent", baseline)
        self.assertIn("max_turns=-1", baseline)
        self.assertIn("run_timeout=task", baseline)
        self.assertNotIn("agent_state_tar=", " ".join(baseline))
        self.assertEqual(baseline[baseline.index("-n") + 1], "1")
        self.assertEqual(baseline[baseline.index("-k") + 1], "1")

    def test_harbor_split_and_budgets(self):
        for train in (True, False):
            root = self.base / str(train)
            prepare(root, self.tasks, train, 2400)
            trials = list(root.iterdir())
            self.assertEqual(len(trials), 1 if train else 2)
            for trial in trials:
                config = tomllib.loads((trial / "task.toml").read_text())
                self.assertEqual(config["agent"]["timeout_sec"] - 210, 21600 if train else 2400)
                self.assertIn("network_mode: none", (trial / "environment/docker-compose.yaml").read_text())
                for p in (trial / "environment").rglob("*"):
                    if p.is_file():
                        self.assertNotIn(b"PRIVATE-REF", p.read_bytes())

    def test_only_train_feedback(self):
        for train in (True, False):
            folder = self.base / str(train)
            folder.mkdir()
            tickets = {"one": "verifier-token"}
            with judge_service(folder, self.tasks, {}, tickets, train, folder / "log"):
                def submit(**msg):
                    with socket.socket(socket.AF_UNIX) as s:
                        s.connect(str(folder / "judge.sock"))
                        s.sendall(json.dumps(msg).encode() + b"\n")
                        with s.makefile("r") as stream:
                            return json.load(stream)
                self.assertIn("error", submit(task_id="unknown", answer="B"))
                self.assertIn("error", submit(task_id="one", answer="B", ticket="bad"))
                reply = submit(task_id="one", answer="A")
                if train:
                    self.assertEqual(reply, {"score": 0, "correct": False})
                else:
                    self.assertIn("error", reply)
                self.assertEqual(submit(task_id="one", answer="B", ticket=tickets["one"]),
                                 {"score": 1, "correct": True})

    def test_training_plugin_is_byte_identical(self):
        dest = self.base / "train.tgz"
        train_tar(dest)
        with tarfile.open(PLUGIN) as src, tarfile.open(dest) as dst:
            found = 0
            for p in src:
                if p.isfile() and p.name.startswith("package/skills/rsiagent/"):
                    found += 1
                    self.assertEqual(src.extractfile(p).read(),
                                     dst.extractfile(p.name.removeprefix("package/")).read())
            self.assertGreater(found, 0)
            self.assertEqual(dst.extractfile("system_config.yaml").read(),
                             (STOCK / "system_config.yaml").read_bytes())

    def test_freeze_keeps_unrestricted_support_files(self):
        skill = self.base / "skill"
        skill.mkdir()
        (skill / "SKILL.md").write_text("Reusable checks")
        extra = skill / "table.csv"
        extra.write_bytes(b"a," * 300000)
        (self.base / "answers").write_text("private")
        state = self.base / "frozen.tgz"
        freeze(skill, state)
        with tarfile.open(state) as tar:
            self.assertEqual(tar.extractfile("skills/hle/table.csv").read(), extra.read_bytes())
            self.assertNotIn("skills/rsiagent/SKILL.md", tar.getnames())
            self.assertNotIn("answers", tar.getnames())
            self.assertIn("without editing", tar.extractfile("AGENTS.md").read().decode())

    def test_nonportable_links_rejected(self):
        skill = self.base / "skill"
        skill.mkdir()
        (skill / "SKILL.md").symlink_to(__file__)
        with self.assertRaises(ValueError):
            freeze(skill, self.base / "bad.tgz")


if __name__ == "__main__":
    unittest.main()
