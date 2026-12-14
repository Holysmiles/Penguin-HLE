"""Host-owned measurements and frozen State. The Penguin session sees only train feedback."""
import base64
import binascii
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import socketserver
import tempfile
import threading

from agents.agent_state import state_digest

from .client import pack_state
from .rrsi import matrix, verify_report
from .tokens import policy_tokens


def write_json(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def public_route(profile):
    return {k: profile[k] for k in ("model", "protocol", "base_url", "thinking") if k in profile}


def feedback(rows, ids, digest, harness, model, profile=None):
    if len(rows) != len(ids) or {r["id"] for r in rows} != set(ids):
        raise ValueError("Target measurements do not match the requested train IDs")
    clean = []
    for row in rows:
        if row.get("state_sha256") != digest or row.get("harness") != harness or row.get("model") != model:
            raise ValueError("Target measurement has incompatible State, Harness or model")
        if row.get("split", "train") != "train":
            raise ValueError("Optimizer may only receive train observations")
        for field in ("protocol", "thinking", "base_url"):
            if (profile and field in row and (field in profile or field == "thinking")
                    and row[field] != profile.get(field)):
                raise ValueError(f"Target measurement has incompatible {field}")
        if row.get("score") not in (0, 1, None):
            raise ValueError("Expected a binary score or a missing measurement")
        public = {key: row[key] for key in
                  ("id", "answer", "score", "trajectory", "usage", "harness", "model", "state_sha256")}
        public["policy_tokens"] = (policy_tokens(harness, row["usage"], row["trajectory"])
                                   if row["score"] is not None else None)
        public["status"] = row.get("status", "graded" if row["score"] is not None else "missing")
        for key in ("question", "has_image", "cli_version", "executable", "protocol", "thinking", "image_count"):
            if key in row:
                public[key] = row[key]
        clean.append(public)
    return clean


def valid_file(name):
    path = PurePosixPath(name)
    return (not path.is_absolute() and path.as_posix() == name and name not in ("", ".")
            and ".." not in path.parts and "\\" not in name and "\x00" not in name)


def check_edit_scope(files, original, slot, rrsi):
    for name in set(files) | set(original):
        if not valid_file(name):
            raise ValueError("Invalid portable State path")
        if name.startswith(f"skills/{slot}/") or (rrsi and name == "AGENTS.md"):
            continue
        if original.get(name) != files.get(name):
            raise ValueError(f"Outside editable State scope: {name}")


class Bridge:
    def __init__(self, output, initial_state, slot, method, ids, target, model, settings, iterations, rollout,
                 credential=None, model_profile=None, optimizer_profile=None):
        self.output = output
        self.states = output / "states"
        self.states.mkdir()
        self.measurements = output / "measurements"
        self.measurements.mkdir()
        self.original = pack_state(initial_state)
        self.slot = slot
        self.method = method
        self.ids = set(ids)
        self.target = target
        self.model = model
        self.model_profile = public_route(model_profile or {})
        self.optimizer_profile = public_route(optimizer_profile or self.model_profile)
        self.executables = set()
        self.cli_versions = set()
        self.settings = settings
        self.iterations = iterations
        self.rollout = rollout
        self.receipts = {}
        self.matrices = {}
        self.matrix_dir = output / "matrices"
        if method == "rrsi":
            self.matrix_dir.mkdir()
        self.requests = {}
        self.selected = None
        self.error = None
        self.credential = credential.encode() if credential else None

    def provenance(self):
        return {"optimizer": {"harness": "penguin", "model": self.model, **self.optimizer_profile},
                "target": {"harness": self.target, "model": self.model, **self.model_profile,
                           "observed_executables": sorted(self.executables),
                           "observed_cli_versions": sorted(self.cli_versions)}}

    def snapshot(self, files):
        if not isinstance(files, dict):
            raise ValueError("Expected a portable State file map")
        check_edit_scope(files, self.original, self.slot, self.method == "rrsi")
        with tempfile.TemporaryDirectory(dir=self.states) as tmp:
            root = Path(tmp)
            for name, entry in files.items():
                if not isinstance(entry, dict) or set(entry) != {"data", "executable"}:
                    raise ValueError("Malformed State entry")
                if type(entry["executable"]) is not bool:
                    raise ValueError("Invalid executable flag")
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                content = base64.b64decode(entry["data"], validate=True)
                if self.credential and (self.credential in content or self.credential in name.encode()):
                    raise ValueError("Remove the provider credential from the portable State")
                path.write_bytes(content)
                path.chmod(0o755 if entry["executable"] else 0o644)
            digest = state_digest(root)
            path = self.states / digest
            if not path.exists():
                shutil.copytree(root, path)
        return digest, path

    def dispatch(self, message):
        request_id = message.get("request_id")
        if request_id is not None:
            if not isinstance(request_id, str) or not request_id:
                raise ValueError("Invalid request ID")
            fingerprint = hashlib.sha256(json.dumps(message, sort_keys=True).encode()).hexdigest()
            if request_id in self.requests:
                prior, record = self.requests[request_id]
                if prior != fingerprint:
                    raise ValueError("Use a new output path for a different evaluation")
                return json.loads(record.read_text())
        result = self.execute(message)
        if request_id is not None:
            ref = result["receipt"]
            if ref == "freeze":
                path = self.output / "decision.json"
            elif ref.startswith("m"):
                path = self.matrix_dir / (ref + ".json")
            else:
                path = self.measurements / ref / "measurement.json"
            self.requests[request_id] = (fingerprint, path)
        return result

    def execute(self, message):
        if self.selected is not None:
            raise ValueError("This State has already been frozen")
        if message.get("action") == "metrics" and self.method == "rrsi":
            return self.metrics(message["receipts"])
        if message.get("action") not in ("rollout", "freeze"):
            raise ValueError("Unknown bridge action")
        digest, state = self.snapshot(message["state"])
        if message["action"] == "freeze":
            return self.freeze(digest, state, message["report"])
        ids = message["ids"]
        if (not isinstance(ids, list) or not ids or not all(isinstance(i, str) and i in self.ids for i in ids)
                or len(ids) != len(set(ids))):
            raise ValueError("Use distinct IDs from the authorized training set")
        receipt = f"r{len(self.receipts) + 1:05d}"
        runs = self.measurements / receipt
        runs.mkdir()
        try:
            raw = self.rollout(state, ids, runs / "target")
            rows = feedback(raw, ids, digest, self.target, self.model, self.model_profile)
        except Exception as err:
            # The exception can contain private verifier paths or provider diagnostics.
            self.error = err
            raise RuntimeError("Host Target dispatch failed; inspect the experiment runner") from None
        if state_digest(state) != digest:
            self.error = RuntimeError("Target modified a frozen candidate State")
            raise self.error
        record = {"receipt": receipt, "state_sha256": digest, "rows": rows}
        write_json(runs / "measurement.json", record)
        for row in rows:
            if row.get("executable"):
                self.executables.add(row["executable"])
            if row.get("cli_version"):
                self.cli_versions.add(row["cli_version"])
        self.receipts[receipt] = {"digest": digest, "ids": ids,
                                  "graded": [r["id"] for r in rows if r["score"] is not None],
                                  "trials": [(r["id"], r["score"], r["policy_tokens"]) for r in rows]}
        return record

    def metrics(self, refs):
        result = matrix(self.receipts, refs, self.ids, self.settings.get("k", 1),
                        self.settings.get("invalid_missing_frac", 0.15))
        for previous in self.matrices.values():
            if previous["receipts"] == refs:
                return previous
        ref = f"m{len(self.matrices) + 1:05d}"
        result["receipt"] = ref
        write_json(self.matrix_dir / (ref + ".json"), result)
        self.matrices[ref] = result
        return result

    def freeze(self, digest, state, report):
        if not (state / "skills" / self.slot / "SKILL.md").is_file():
            raise ValueError("Frozen State must contain the learned Skill")
        if self.method == "rrsi" and not (state / "AGENTS.md").is_file():
            raise ValueError("RRSI State needs its AGENTS.md reader")
        measured, graded = set(), set()
        for value in self.receipts.values():
            if value["digest"] == digest:
                measured.update(value["ids"])
                graded.update(value["graded"])
        if measured != self.ids:
            raise ValueError("Run the retained State on all requested train IDs before export")
        if self.method != "rrsi" and graded != self.ids:
            raise ValueError("The retained State lacks valid Target scores for selection")
        if not isinstance(report, dict) or report.get("method") != self.method:
            raise ValueError("Missing method-specific selection report")
        if self.credential and self.credential in json.dumps(report, ensure_ascii=False).encode():
            raise ValueError("Remove the provider credential from the selection report")
        versions = report.get("component_versions")
        if isinstance(versions, dict) and isinstance(versions.get("target_cli"), str):
            claim = versions["target_cli"].strip().lower()
            # A version alone does not identify a CLI. Reject a positively identified
            # foreign harness; host evidence below is authoritative for every export.
            if claim.startswith("/"):
                claim = PurePosixPath(claim.split()[0]).name
            known = re.match(r"^(penguin(?:harness)?|pi|dsh|codex|claude)(?:[ @/\-]|$)", claim)
            if known and known[1].removesuffix("harness") != self.target:
                raise ValueError(f"The measured Target is {self.target}; correct or omit component_versions.target_cli")
        decisions = report.get("decisions")
        if not isinstance(decisions, list) or len(decisions) != self.iterations:
            raise ValueError("Supply one decision record per configured epoch/iteration/round")
        for idx, decision in enumerate(decisions, 1):
            if not isinstance(decision, dict) or decision.get("iteration") != idx or not decision.get("reason"):
                raise ValueError("Record each numbered selection decision and rationale")
            refs = decision.get("receipts")
            if not isinstance(refs, list) or any(not isinstance(ref, str) or ref not in self.receipts for ref in refs):
                raise ValueError("Selection evidence must refer to actual training receipts")
        if self.method == "rrsi":
            h0 = verify_report(report, self.matrices, self.receipts, digest)
            if not (self.states / h0 / "skills/rrsi-harness/SKILL.md").is_file():
                raise ValueError("RRSI calibration must measure the initialized H_0")
        self.selected = digest
        result = {"receipt": "freeze", "state_sha256": digest, "host_provenance": self.provenance(),
                  "report_source": "optimizer", "report": report}
        write_json(self.output / "decision.json", result)
        return result


class SocketBridge:
    def __init__(self, address, bridge, *, concurrent=False):
        class Handler(socketserver.StreamRequestHandler):
            wbufsize = 65536

            def handle(inner):
                try:
                    limit = 128 * 1024 * 1024
                    raw = inner.rfile.readline(limit + 1)
                    if len(raw) > limit:
                        raise ValueError("State request exceeds 128 MiB")
                    result = bridge.dispatch(json.loads(raw))
                except (ValueError, KeyError, TypeError, RuntimeError, OSError, binascii.Error) as err:
                    result = {"error": str(err)}
                try:
                    # Closing the buffered response can be its first actual socket write.
                    with inner.wfile as response:
                        for chunk in json.JSONEncoder(ensure_ascii=False, allow_nan=False).iterencode(result):
                            response.write(chunk.encode())
                except (BrokenPipeError, ConnectionResetError):
                    pass
        server = socketserver.ThreadingUnixStreamServer if concurrent else socketserver.UnixStreamServer
        self.server = server(str(address), Handler)
        address.chmod(0o666)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
