"""Exercise the optimizer/Target boundary without a live model or Docker daemon."""
import base64
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from agents.agent_state import state_digest
from hle_diamond.optimizer import stage_toolkit, train
from hle_diamond.optimizer.bridge import Bridge, SocketBridge
from hle_diamond.optimizer.client import pack_state, request


class TrainingBridgeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="hle-test-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.initial = self.root / "init"
        self.initial.mkdir()
        (self.initial / "AGENTS.md").write_text("Initial state\n")
        self.ids = ["train-123"]
        self.calls = []

    def run_target(self, state, ids, output):
        self.calls.append((state, ids))
        usage = {"input": 2101, "output": 334, "cacheRead": 6272, "cacheWrite": 0, "totalTokens": 8707}
        trace = [{"type": "message_end", "message": {"role": "assistant", "usage": usage}}]
        return [{"id": i, "answer": "B", "trajectory": trace, "score": 1,
                 "harness": "pi", "model": "test", "usage": usage,
                 "state_sha256": state_digest(state), "private_verifier": "private"}
                for i in ids]

    def bridge(self, method):
        run = self.root / method
        run.mkdir()
        slot = "rrsi-harness" if method == "rrsi" else "hle-solver"
        bridge = Bridge(run, self.initial, slot, method, self.ids, "pi", "test", {}, 1, self.run_target)
        files = pack_state(self.initial)
        files[f"skills/{slot}/SKILL.md"] = {"executable": False, "data": base64.b64encode(b"learned").decode()}
        return bridge, files

    def test_rollout_freeze_all_methods(self):
        for method in ("skillopt", "skilladam", "rrsi"):
            with self.subTest(method=method):
                bridge, files = self.bridge(method)
                sock = self.root / (method + ".sock")
                refs = []
                with SocketBridge(sock, bridge):
                    for run in range(3 if method == "rrsi" else 1):
                        result = request({"action": "rollout", "state": files, "ids": self.ids},
                                         self.root / f"{method}.{run}.json", str(sock))
                        self.assertNotIn("private_verifier", result["rows"][0])
                        refs.append(result["receipt"])
                    report = {"method": method, "decisions": [{"iteration": 1, "reason": "retain", "receipts": refs}]}
                    if method == "rrsi":
                        matrices = [request({"action": "metrics", "receipts": [ref]},
                                            self.root / f"{ref}.json", str(sock)) for ref in refs]
                        m = matrices[0]
                        self.assertEqual((1, 8707), (m["S"], m["C"]))
                        report["calibration"] = [m["receipt"]]
                        with self.assertRaisesRegex(ValueError, "calibration"):
                            bridge.dispatch({"action": "freeze", "state": files, "report": report})
                        report["calibration"] = [entry["receipt"] for entry in matrices]
                        incumbent = {"matrix": m["receipt"], "S": 1, "C": 2435}
                        report["decisions"][0].update(incumbent=incumbent, candidates=[], selected=m["receipt"])
                        with self.assertRaisesRegex(ValueError, "host metrics"):
                            bridge.dispatch({"action": "freeze", "state": files, "report": report})
                        incumbent["C"] = 8707
                    request({"action": "freeze", "state": files, "report": report},
                            self.root / f"{method}.freeze.json", str(sock))
                self.assertEqual(bridge.selected, state_digest(bridge.states / bridge.selected))

    def test_rejects_heldout_unknown_state_and_out_of_scope_edits(self):
        bridge, files = self.bridge("skillopt")
        with self.assertRaisesRegex(ValueError, "authorized"):
            bridge.dispatch({"action": "rollout", "state": files, "ids": ["test-456"]})
        with self.assertRaisesRegex(ValueError, "Run the retained State"):
            bridge.dispatch({"action": "freeze", "state": files, "report": {}})
        files["AGENTS.md"]["data"] = "WA=="
        with self.assertRaisesRegex(ValueError, "editable State scope"):
            bridge.dispatch({"action": "rollout", "state": files, "ids": self.ids})
        self.assertEqual([], self.calls)

    def test_zero_grades_and_unsafe_state(self):
        bridge, files = self.bridge("skilladam")
        def failed(*args):
            return [{**row, "score": None} for row in self.run_target(*args)]
        bridge.rollout = failed
        bridge.dispatch({"action": "rollout", "state": files, "ids": self.ids})
        with self.assertRaisesRegex(ValueError, "valid Target scores"):
            bridge.dispatch({"action": "freeze", "state": files, "report": {}})
        files["skills/hle-solver/../../outside"] = {"data": "", "executable": False}
        with self.assertRaisesRegex(ValueError, "Invalid portable"):
            bridge.dispatch({"action": "rollout", "state": files, "ids": self.ids})

    def test_receipt_is_recoverable_without_an_extra_model_call(self):
        bridge, files = self.bridge("skillopt")
        payload = {"action": "rollout", "request_id": "run1", "state": files, "ids": self.ids}
        self.assertEqual(bridge.dispatch(payload), bridge.dispatch(payload))
        self.assertEqual(1, len(self.calls))
        with self.assertRaisesRegex(ValueError, "new output path"):
            bridge.dispatch({**payload, "ids": ["other"]})

    def test_buffered_receipt_survives_client_disconnect(self):
        bridge, files = self.bridge("skillopt")
        address = str(self.root / "rollout.sock")
        server = SocketBridge(Path(address), bridge)
        payload = {"action": "rollout", "request_id": "run1", "state": files, "ids": self.ids}
        # Queue the first request and close its client before the server writes any response.
        with socket.socket(socket.AF_UNIX) as disconnected:
            disconnected.connect(address)
            disconnected.sendall(json.dumps(payload).encode() + b"\n")
        with patch.object(server.server, "handle_error") as error, server:
            recovered = request(payload, self.root / "recovered.json", address)
        error.assert_not_called()
        self.assertEqual(recovered["receipt"], "r00001")
        self.assertEqual(len(self.calls), 1)

    def test_host_provenance_is_separate_from_optimizer_report(self):
        bridge, files = self.bridge("skilladam")
        def native(*args):
            return [dict(row, cli_version="1.7.0", executable="/usr/bin/pi", protocol="openai-responses",
                         thinking="low", image_count=0) for row in self.run_target(*args)]
        bridge.rollout = native
        bridge.model_profile = {"protocol": "openai-responses", "thinking": "low"}
        result = bridge.dispatch({"action": "rollout", "state": files, "ids": self.ids})
        row = result["rows"][0]
        self.assertEqual(["1.7.0", "/usr/bin/pi", "low", "openai-responses", 0],
                         [row[k] for k in ("cli_version", "executable", "thinking", "protocol", "image_count")])
        report = {"method": "skilladam", "component_versions": {"target_cli": "penguin"},
                  "decisions": [{"iteration": 1, "reason": "retain", "receipts": [result["receipt"]]}]}
        payload = {"action": "freeze", "state": files, "report": report}
        with self.assertRaisesRegex(ValueError, "measured Target is pi"):
            bridge.dispatch(payload)
        del report["component_versions"]
        attested = bridge.dispatch(payload)["host_provenance"]
        self.assertEqual("penguin", attested["optimizer"]["harness"])
        self.assertEqual(("pi", "test", ["/usr/bin/pi"], ["1.7.0"]),
                         tuple(attested["target"][k] for k in ("harness", "model", "observed_executables",
                                                               "observed_cli_versions")))

    def test_method_is_loaded_from_the_pinned_revision(self):
        repo = self.root / "source"
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
        git = ["git", "-C", str(repo)]
        source = repo / "plugins/skillopt-rsi-toolkit/skills/skillopt-rsi-toolkit"
        (source / "references").mkdir(parents=True)
        (source / "SKILL.md").write_text("original method")
        (source / "references/training.md").write_text("original training")
        subprocess.run([*git, "add", "."], check=True)
        subprocess.run([*git, "-c", "user.name=Test", "-c", "user.email=test@example.org",
                        "commit", "-qm", "fixture"], check=True)
        revision = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
        (source / "references/training.md").write_text("modified instructions")
        dest = self.root / "method"
        hashes = stage_toolkit(repo, "skillopt", revision, dest)
        self.assertEqual(hashlib.sha256(b"original training").hexdigest(), hashes["references/training.md"])
        self.assertEqual("original training", (dest / "references/training.md").read_text())

    def test_training_preserves_distinct_target_and_optimizer_routes(self):
        optimizer = {"model": "test", "thinking": "medium", "protocol": "google-generative-ai",
                     "base_url": "https://optimizer.invalid"}
        target = {**optimizer, "model": "target-model", "protocol": "anthropic-messages",
                  "base_url": "https://target.invalid"}
        private_key = "optimizer-credential"
        def rollout(state, ids, output):
            return [{**row, **target} for row in self.run_target(state, ids, output)]
        options = dict(method="skillopt", model={**optimizer, "api_key": private_key}, target_model=target,
                       target="pi", baseline=rollout(self.initial, self.ids, self.root), initial_state=self.initial,
                       toolkit_checkout=self.root, output=self.root / "out", rollout=rollout,
                       settings={"iterations": 1})
        for differing_field in ({"model": "other"}, {"thinking": "low"}):
            with self.subTest(differing_field=differing_field), self.assertRaisesRegex(ValueError, "same model ID"):
                train(**{**options, "target_model": {**optimizer, **differing_field}})

        def stage(checkout, method, revision, destination):
            destination.mkdir(parents=True)
            return {}
        def engine(*, workspace, socket_directory, model, **kwargs):
            self.assertEqual(model, options["model"])
            spec = json.loads((workspace / "training-request.json").read_text())
            self.assertEqual((spec["model"], spec["target_model"]), (optimizer, target))
            self.assertNotIn(private_key, json.dumps(spec))
            state = workspace / "candidate"
            skill = state / "skills/hle-solver/SKILL.md"
            skill.parent.mkdir(parents=True)
            skill.write_text("Retain")
            snapshot = pack_state(state)
            sock = str(socket_directory / "rollout.sock")
            receipt = request({"action": "rollout", "state": snapshot, "ids": self.ids}, workspace / "measure", sock)
            report = {"method": "skillopt", "decisions": [{"iteration": 1, "reason": "retain",
                                                           "receipts": [receipt["receipt"]]}]}
            request({"action": "freeze", "state": snapshot, "report": report}, workspace / "freeze", sock)
        with patch("hle_diamond.optimizer.stage_toolkit", side_effect=stage), \
             patch("hle_diamond.optimizer.engine.run_penguin", side_effect=engine):
            frozen = train(**options, allow_mixed_models=True)
        run = options["output"] / "penguin-optimizer"
        result = json.loads((run / "result.json").read_text())
        self.assertEqual(result["state_sha256"], state_digest(frozen))
        attested = result["host_provenance"]
        self.assertEqual({"harness": "penguin", **optimizer}, attested["optimizer"])
        self.assertEqual({"harness": "pi", **target, "observed_cli_versions": [], "observed_executables": []},
                         attested["target"])
        self.assertNotIn(private_key, json.dumps(result))


if __name__ == "__main__":
    unittest.main()
