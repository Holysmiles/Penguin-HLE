import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from hle_diamond.optimizer.engine import BOOT, HEADLESS_CLI, PENGUIN_ADAPTER, _copy_redacted, _workspace_mounts


class PenguinLauncherTest(unittest.TestCase):
    def test_headless_cli_titles_runs_and_denies_repeated_questions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cli = root / "native"
            cli.write_text(
                "#!/bin/bash\nprintf '%s\\n' \"$@\"\n"
                "read -r first\nread -r second\necho \"$first $second\"\nexit 7\n"
            )
            cli.chmod(0o755)
            wrapper = root / "penguin"
            wrapper.write_text(HEADLESS_CLI)
            env = {**os.environ, "HLE_NATIVE_PENGUIN": str(cli)}
            result = subprocess.run(["bash", wrapper, "run", "--thinking", "low"], env=env, stdin=subprocess.DEVNULL,
                                    capture_output=True, text=True, timeout=5)
            self.assertEqual(result.stdout.splitlines(), [
                "run", "--thinking", "low", "--title", "HLE-Diamond optimizer", "n n",
            ])
            self.assertEqual(result.returncode, 7)
            ordinary = subprocess.run(["bash", wrapper, "status"], env=env, input="one\ntwo\n",
                                      capture_output=True, text=True, timeout=5)
            self.assertEqual((ordinary.stdout, ordinary.returncode), ("status\none two\n", 7))

    def test_training_inputs_read_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("initial-state", "baseline", "candidate", "records"):
                (root / name).mkdir()
            for name in ("train-ids.json", "training-request.json", "benchmark-training.md"):
                (root / name).touch()
            modes = {target: mode for _, target, mode in _workspace_mounts(root)}
            self.assertEqual(modes, {
                "/work": "rw", "/work/initial-state": "ro", "/work/baseline": "ro",
                "/work/train-ids.json": "ro", "/work/training-request.json": "ro",
                "/work/benchmark-training.md": "ro",
            })

    def test_native_approval_prompts_before_json(self):
        prompt = "? Approve this tool call? [Y/n] "
        record = {"sessionId": "session-fixture", "status": "completed",
                  "text": 'a tool returned {"status":"aborted"}'}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "penguin-run.json"
            args = ["node", PENGUIN_ADAPTER / "helper.mjs", "run-status", path]
            for prefix in ("", prompt, prompt * 2):
                with self.subTest(prefix=prefix):
                    path.write_text(prefix + json.dumps(record) + "\n")
                    status = subprocess.check_output(args, text=True).strip()
                    self.assertEqual(status, f"completed {record['sessionId']}")
                    self.assertEqual(json.loads(path.read_text()), record)
            path.write_text("invalid output " + json.dumps(record))
            self.assertEqual(subprocess.check_output(args, text=True).strip(), "error -")

    def test_secret_spanning_log_blocks(self):
        key = b"private-test-value"
        data = b"." * (1024 * 1024 - 1) + key + b"/" + key
        dest = io.BytesIO()
        _copy_redacted(io.BytesIO(data), dest, key)
        self.assertEqual(dest.getvalue(), data.replace(key, b"[REDACTED]"))

    def test_boot_copies_optimizer_skill_as_real_directory(self):
        # PenguinHarness 0.2.20 ignores symlinked directories in listInstalledSkills().
        self.assertNotIn('ln -s /toolkit "$skills/$HLE_OPTIMIZER_SKILL"', BOOT)
        self.assertIn('mkdir -p "$skills/$HLE_OPTIMIZER_SKILL"', BOOT)
        self.assertIn('cp -R /toolkit/. "$skills/$HLE_OPTIMIZER_SKILL/"', BOOT)
