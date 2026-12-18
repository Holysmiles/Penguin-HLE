"""Run the benchmark's headless Penguin launcher in one private training container."""

import json
from contextlib import ExitStack
import mmap
import os
from pathlib import Path
import shutil
import stat
import subprocess
import tempfile
import uuid


HERE = Path(__file__).resolve().parent
PENGUIN_ADAPTER = HERE.parents[1] / "agents" / "penguin_agent"
DEFAULT_IMAGE = "penguin-hle-optimizer:0.2.20"
TRAINING_INPUTS = ("initial-state", "baseline", "training-request.json", "train-ids.json", "benchmark-training.md",
                   "questions", "hle.py", "train_tasks")

# The non-interactive runner has no terminal. Penguin can still ask a human
# about command-policy hits, including calls forwarded from a nested subagent.
# readline may receive EOF on the first question and wait forever on the next.
# Give only the native task runner an explicit negative answer at every prompt.
# A manual session title also suppresses Penguin's auxiliary model call.
HEADLESS_CLI = """#!/bin/bash
if [ "$1" = run ]; then
  yes n | "$HLE_NATIVE_PENGUIN" "$@" --title "HLE-Diamond optimizer"
  exit "${PIPESTATUS[1]}"
fi
exec "$HLE_NATIVE_PENGUIN" "$@"
"""

# All per-session Penguin files are on the container's own filesystem. The stock
# launcher wants a Node/Penguin prefix and reads its prompt from a file in it.
BOOT = """\
set -eu
umask 077
python3 -B /opt/hle/model_forward.py &
if [ -f /bridge/feedback.py ]; then
  python3 -B /bridge/feedback.py &
fi
python3 - <<'PY'
import os
import socket
import time
ports = [int(os.environ["HLE_MODEL_RELAY_PORT"])]
if os.path.isfile("/bridge/feedback.py"):
    ports.append(9014)
for port in ports:
    for attempt in range(100):
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                break
        except OSError:
            time.sleep(0.05)
    else:
        raise SystemExit(f"Local service on port {port} did not start")
PY
mkdir -p "$HOME" "$PB_PREFIX/bin" "$PB_PREFIX/node/bin" "$PENGUIN_HOME/projects/$PB_PROJECT"
ln -s "$(command -v node)" "$PB_PREFIX/node/bin/node"
export HLE_NATIVE_PENGUIN="$(command -v penguin)"
ln -s /opt/hle-penguin "$PB_PREFIX/bin/penguin"
ln -s /opt/hle-helper.mjs "$PB_PREFIX/helper.mjs"
ln -s /opt/hle-instruction.md "$PB_PREFIX/instruction.md"
ln -s "projects/$PB_PROJECT" "$PENGUIN_HOME/$PB_PROJECT"
project="$PENGUIN_HOME/projects/$PB_PROJECT"
cp /opt/hle-model.toml "$project/.project_config.toml"
skills="$project/agents/$PB_AGENT/agent_state/skills"
mkdir -p "$skills/$HLE_OPTIMIZER_SKILL"
cp -R /toolkit/. "$skills/$HLE_OPTIMIZER_SKILL/"
penguin --version > "$PB_LOGS/penguin-version.txt"
node --version > "$PB_LOGS/node-version.txt"
exec bash /opt/hle-run.sh
"""


def _image_id(image: str) -> str:
    args = ["docker", "image", "inspect", "--format", "{{.Id}}", image]
    found = subprocess.run(args, capture_output=True, text=True)
    if found.returncode:
        if image != DEFAULT_IMAGE:
            raise RuntimeError(f"Optimizer image {image!r} is unavailable locally")
        subprocess.run(
            ["docker", "build", "-t", DEFAULT_IMAGE, "-"],
            input=(HERE / "penguin.Dockerfile").read_bytes(), check=True,
        )
        return subprocess.check_output(args, text=True).strip()
    return found.stdout.strip()


def _workspace_mounts(workspace: Path) -> list[tuple[Path, str, str]]:
    """Protect the organizer's inputs while leaving candidates and records writable."""
    mounts = [(workspace, "/work", "rw")]
    for name in TRAINING_INPUTS:
        path = workspace / name
        if path.is_symlink():
            raise ValueError(f"Invalid symlink in optimizer input: {name}")
        if path.exists():
            mounts.append((path, f"/work/{name}", "ro"))
    return mounts


def _copy_redacted(source, destination, secret: bytes) -> None:
    if not secret:
        shutil.copyfileobj(source, destination)
        return
    carry = b""
    while block := source.read(1024 * 1024):
        # Keep the boundary bytes so a credential spanning two blocks is scrubbed.
        pieces = (carry + block).split(secret)
        for piece in pieces[:-1]:
            destination.write(piece)
            destination.write(b"[REDACTED]")
        tail = pieces[-1]
        cut = max(0, len(tail) - len(secret) + 1)
        destination.write(tail[:cut])
        carry = tail[cut:]
    destination.write(carry)


def _scrub_workspace(workspace: Path, secret: bytes) -> None:
    if not secret:
        return
    for path in workspace.rglob("*"):
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_size < len(secret):
            continue
        with path.open("rb") as source, mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as data:
            if data.find(secret) < 0:
                continue
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as replacement:
                _copy_redacted(source, replacement, secret)
        os.chmod(replacement.name, stat.S_IMODE(info.st_mode))
        os.replace(replacement.name, path)


def _save_logs(logs: Path, destination: Path, secret: bytes) -> None:
    # Keep the runner's native JSON, traces and text diagnostics. Ignore symlinks
    # produced inside the container and redact even if it was killed before cleanup.
    for path in logs.rglob("*"):
        if not stat.S_ISREG(path.lstat().st_mode):
            continue
        target = destination / path.relative_to(logs)
        target.parent.mkdir(parents=True, exist_ok=True)
        with path.open("rb") as source, target.open("wb") as dest:
            _copy_redacted(source, dest, secret)


def run_penguin(*, workspace: Path, toolkit: Path, socket_directory: Path, model: dict,
                settings: dict, prompt: str, output: Path) -> None:
    """Start one Penguin Session and return only after a completed optimizer task.

    The container receives its training workspace, read-only method instructions,
    a rollout client/socket, and a throwaway model row. Test tasks, the verifier,
    and the Docker socket are outside these mounts.
    """
    from agents.target_harnesses.penguin import write_project_config
    from hle_diamond.config import Profile
    from hle_diamond.egress import LOCAL_PORT, ModelRelay, forwarder_path

    key_env = model.get("api_key_env")
    key = model.get("api_key") or (os.environ.get(key_env, "") if key_env else "")
    if key_env and not key:
        raise ValueError(f"Missing optimizer model credential in {key_env}")
    timeout = settings.get("timeout", 3600)
    if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout <= 0:
        raise ValueError("Optimizer timeout must be a positive integer in seconds")
    image = settings.get("docker_image", DEFAULT_IMAGE)
    if not isinstance(image, str) or not image or image.startswith("-"):
        raise ValueError("Invalid optimizer Docker image")
    image_id = _image_id(image)
    workspace, toolkit, socket_directory = (
        path.resolve(strict=True) for path in (workspace, toolkit, socket_directory)
    )
    if not (toolkit / "SKILL.md").is_file():
        raise ValueError("Missing optimizer toolkit SKILL.md")
    output.mkdir(parents=True, exist_ok=True)
    diagnostics = output / "penguin-logs"
    diagnostics.mkdir(mode=0o700)
    container = f"hle-optimizer-{uuid.uuid4().hex}"
    with tempfile.TemporaryDirectory(prefix="hle-optimizer-") as temp, ExitStack() as services:
        private = Path(temp)
        relay_dir = private / "model-relay"
        relay_dir.mkdir()
        public_model = {k: v for k, v in model.items() if k not in ("api_key", "api_key_env")}
        relay = services.enter_context(ModelRelay(relay_dir, Profile(public_model, key), timeout))
        config = write_project_config(private / "model", relay.profile.public, relay.profile.key)
        instruction = private / "instruction.md"
        candidate_note = "Keep existing artifacts and use a fresh candidate directory for each proposal. "
        if settings.get("variant") == "hle-native-v3":
            candidate_note = ""
        instruction.write_text(
            prompt + "\n\nTraining is unattended. A tool request that requires human approval is denied. "
            + candidate_note + "If an essential operation requires human approval, record the limitation and stop.",
            encoding="utf-8",
        )
        headless_cli = private / "penguin"
        headless_cli.write_text(HEADLESS_CLI)
        headless_cli.chmod(0o755)
        # A shell reads its script incrementally. Isolate each active training
        # run from subsequent edits to the benchmark checkout on the host.
        for asset in (HERE / "client.py", PENGUIN_ADAPTER / "run.sh", PENGUIN_ADAPTER / "helper.mjs"):
            shutil.copyfile(asset, private / asset.name)
        logs = private / "logs"
        logs.mkdir()
        mounts = [
            *_workspace_mounts(workspace),
            (toolkit, "/toolkit", "ro"),
            (socket_directory, "/bridge", "ro"),
            (private / "client.py", "/opt/target-rollout.py", "ro"),
            (private / "run.sh", "/opt/hle-run.sh", "ro"),
            (private / "helper.mjs", "/opt/hle-helper.mjs", "ro"),
            (headless_cli, "/opt/hle-penguin", "ro"),
            (instruction, "/opt/hle-instruction.md", "ro"),
            (config, "/opt/hle-model.toml", "ro"),
            (relay_dir, "/run/hle-model", "ro"),
            (forwarder_path(), "/opt/hle/model_forward.py", "ro"),
            (logs, "/logs", "rw"),
        ]
        args = [
            "docker", "run", "--rm", "--init", "--name", container,
            "--user", f"{os.getuid()}:{os.getgid()}", "--workdir", "/work",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--network=none",
            "--entrypoint", "/bin/bash",
        ]
        for path, target, mode in mounts:
            if not path.exists() or ":" in str(path):
                raise ValueError(f"Invalid optimizer mount {path}")
            args.extend(["--volume", f"{path}:{target}:{mode}"])
        env = {
            "HOME": "/tmp/hle-user", "PENGUIN_HOME": "/tmp/hle-user/penguin",
            "PENGUIN_LANG": "en", "PENGUIN_UPDATE_CHECK": "off",
            "PB_PREFIX": "/tmp/hle-runtime", "PB_LOGS": "/logs",
            "PB_PROJECT": "default_project", "PB_AGENT": "default_agent",
            "PB_PROVIDER": model.get("provider") or "hle", "PB_MODEL": model["model"],
            "PB_THINKING": model.get("thinking") or "", "PB_TIMEOUT": f"{timeout}s",
            "PB_ABORT_WAIT": "15", "HLE_OPTIMIZER_SKILL": toolkit.name,
            "HLE_MODEL_RELAY_PORT": str(LOCAL_PORT),
        }
        if settings.get("variant") in ("hle-continuous-v2", "hle-native-v3"):
            env["PB_MAX_TURNS"] = "-1"
        for name, value in env.items():
            args.extend(["--env", f"{name}={value}"])
        args.extend([image_id, "-c", BOOT])
        try:
            with (logs / "launcher.log").open("wb") as console:
                run = subprocess.run(args, stdout=console, stderr=subprocess.STDOUT,
                                     timeout=timeout + 150)
        finally:
            # Also terminate the server and its subagents after a host-side interrupt.
            subprocess.run(["docker", "rm", "-f", container], capture_output=True, timeout=30)
            _save_logs(logs, diagnostics, relay.profile.key.encode())
            _scrub_workspace(workspace, relay.profile.key.encode())
            (diagnostics / "model-requests.json").write_text(json.dumps(relay.receipts, indent=2) + "\n")

    outcome_path = diagnostics / "penguin-outcome.json"
    outcome = json.loads(outcome_path.read_text()) if outcome_path.exists() else {}
    metadata = {
        "image": image, "image_id": image_id, "model": model["model"],
        "provider": env["PB_PROVIDER"], "protocol": model["protocol"],
        "thinking": model.get("thinking"),
        "network": "none", "egress_policy": "model-only",
        "exit_code": run.returncode, "outcome": outcome,
    }
    (diagnostics / "runtime.json").write_text(json.dumps(metadata, indent=2) + "\n")
    if run.returncode or outcome.get("status") != "completed" or outcome.get("timed_out"):
        raise RuntimeError(f"Penguin optimizer did not complete; see {diagnostics}")
    if not any(r.get("status") == 200 for r in relay.receipts):
        raise RuntimeError(f"No successful inference request from Penguin optimizer; see {diagnostics}")
