"""Run a fixed Penguin RSI Toolkit in a continuing Penguin training session."""
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from agents.agent_state import state_digest

from . import rsiagent
from .bridge import Bridge, SocketBridge, feedback, public_route, write_json

TOOLKIT_REVISION = "ff14cff615e3cb1ff9e6c833161cf7872f78607c"
METHODS = ("skillopt", "skilladam", "rrsi", "rsiagent")


def check_mode(method, mode, target):
    if mode not in ("source", "state"):
        raise ValueError("Invalid RRSI mode")
    if mode == "source" and (method != "rrsi" or target != "penguin"):
        raise ValueError("RRSI Source requires --method rrsi --target penguin")


def stage_toolkit(checkout, method, revision, destination):
    """Export tracked blobs at a full revision, bypassing checkout-local edits."""
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Use a full Git commit for toolkit_revision")
    name = f"{method}-rsi-toolkit"
    prefix = f"plugins/{name}/skills/{name}/"
    required = {"SKILL.md", "references/training.md"}
    if method == "rsiagent":
        prefix = "skills/rsiagent/"
        required = {"SKILL.md", "scripts/rsi.py", "scripts/practice_journal.py"}
    git = ["git", "-C", str(checkout)]
    listing = subprocess.run([*git, "ls-tree", "-r", "-z", revision, "--", prefix],
                             check=True, capture_output=True).stdout
    hashes = {}
    for line in listing.split(b"\0"):
        if not line:
            continue
        info, path = line.decode().split("\t", 1)
        mode, kind, oid = info.split()
        name = path.removeprefix(prefix)
        if mode not in ("100644", "100755") or kind != "blob" or name == path:
            raise ValueError("Unsupported file in pinned Toolkit")
        content = subprocess.check_output([*git, "cat-file", "blob", oid])
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        hashes[name] = hashlib.sha256(content).hexdigest()
    if not required.issubset(hashes):
        raise ValueError(f"Missing {method} instructions at {revision} in {checkout}")
    return hashes


def make_brief(method, slot, iterations, mode="state", workers=1):
    guide = "/toolkit/SKILL.md" if method == "rsiagent" else "/toolkit/references/training.md"
    source = " --source /work/source" if mode == "source" else ""
    validate = ("Always remeasure the complete train set after deep practice." if method == "rsiagent"
                else "Measure all missing train IDs for the selected version. Reuse valid observations.")
    scope = "The fixed Target adapter loads the working Skill. Preserve AGENTS.md."
    if method == "rrsi":
        scope = """Follow references/initialization.md to create the rrsi-harness slot
and AGENTS.md reader. Measure and calibrate the initialized H_0 separately
from the plain baseline. The CLI source is fixed in State mode."""
        if mode == "source":
            scope += """
This run uses Source mode. /work/initial-source holds the release TypeScript
files, /work/source is your writable copy. Edit or add .ts files only in the
supplied runtime directories. No deletions, generated files or build edits.
Record the component mapping, Critic verdicts and liveness checks. Use
--source on the bridge (never pass it to penguin itself). Supply the exact
matching tree on every rollout and freeze. Start H_0 unchanged. Keep each
variant separate and copy both State and source from its incumbent. The host
builds screened edits offline, launches the recorded CLI in an isolated
Target image, and binds receipts to State plus build. A failed build has no
measurement. Never substitute the installed Optimizer CLI. See source_build
in training-request.json for the pinned revision, entry and starting image."""
    budget = {"rrsi": "rounds", "skillopt": "epochs", "skilladam": "proposal iterations",
              "rsiagent": "broad and deep exploration cycles"}[method]
    brief = f"""# HLE-Diamond training contract

You are the persistent Penguin Optimizer for {method}. In this stage follow the
original {guide} and its method-specific references.
The host has performed the Organizer and benchmark setup. Train for exactly
{iterations} {budget}. Read /work/training-request.json for the fixed model, train
IDs, parameters and paths. Current and candidate solving belongs to the
configured Target CLI. To make a new measurement dispatch this command with
Penguin's shell tool and wait for completion:

    python3 /opt/target-rollout.py rollout --state /work/candidate{source} --ids /work/train-ids.json --out /work/run-001.json

Group independent IDs for the SAME version and trial in one rollout. Use
--ids with a JSON array or repeat --id for a subset. The host runs up to
{workers} Target cases concurrently and returns rows in the requested order
after the entire batch finishes. Keep adaptive steps, versions and repeated
trials separate. Wait for the receipt before updating memory or selecting.
A shell yield is normal during long measurements. Continue waiting on the
same process_id with input_command. Do not dispatch duplicate measurements.
Each returned JSON has a host-issued receipt ID, candidate digest, and
rows with public train answers, solver trajectories, per-case 0/1 reward and
known token usage. Submit each repeat of a multi-trial evaluation as a new
batch command with a distinct --out path. The Target runner creates a fresh solving session and
workspace. Reuse this Penguin training Session and its training environment
for all optimizer iterations. Use any Penguin analysis/proposal tools required
by the Toolkit. Use the bridge for all solver roles. Never send optimizer
history or baseline answers to a solver. Use only the listed train IDs.
Read the initial baseline rows individually under /work/baseline/ as needed.
A null score records a missing observation. Preserve missingness in the raw
records and apply the method's own missing-data rule during aggregation.

The Organizer provides the immutable /work/initial-state and a writable
copy at /work/candidate. Start subsequent candidates as complete copies of
their parent portable State. Write the learned Skill under
skills/{slot}/, keep private notes/answers/proposals/receipts outside the
State, and retain native training artifacts under /work/records. {scope}
Use all authorized train IDs for selection, equal case weights, mean binary
reward. The test phase is run by the host after freeze.

Export the Toolkit's selected complete State (SkillOpt best accepted,
SkillAdam last retained, RSIAgent frozen memory, or RRSI incumbent) and its real measurements.
{validate} Write the
method's analysis, proposals, iteration evidence, selected/rejected versions
and selection decisions under /work/records. After finishing, write a summary
JSON file containing "method": "{method}" and "decisions": one object per
numbered epoch/iteration/round, with "iteration" (one-based), "reason", and
"receipts" (list of actual relevant receipt IDs, e.g. ["r00001"]). For
RRSI follow the matrix scoring instructions below. Submit the
summary and the retained State before exiting:

    python3 /opt/target-rollout.py freeze --state /work/retained{source} --report /work/report.json --out /work/frozen.json

The host verifies that the State was dispatched through the selected Target
and that the evidence exists. Each rollout includes the actual Target harness,
model, and native CLI evidence when available. Penguin runs the optimizer.
Use the solver identity from the rollout for Target metadata; omit any optional
CLI or version claim that you cannot verify. Only report success after freeze.
"""
    if method == "rrsi":
        brief += """
## Measured inputs to RRSI selection

Every rollout row has a host-normalized policy_tokens field covering all
cached and uncached input and output exactly once. Raw usage keys differ by
CLI and provider. Use the host to score each complete matrix before computing
selection or writing the frontier. Example for a matrix of two batches:

    python3 /opt/target-rollout.py metrics --receipt r00001 --receipt r00002 --out /work/matrix-1.json

Pass exactly the trials from that measurement, with k trials per train ID.
An infrastructure retry can append replacements for missing attempts. The
metrics response identifies the State, matrix receipt (mNNNNN), S, C and
missingness; it uses zero reward for missing trials and averages known
positive policy-token totals. A null C is unknown, and relative cost change
is zero when either C is unknown. Liveness checks are separate from candidate
measurements. Use three distinct H_0 matrices for calibration; the FIRST is
the initial incumbent for both S and C. Other calibrations only estimate noise.
Use these host S and C values for the native Toolkit's gate, records, frontier
and final report. For each round include the following in its decision object
alongside iteration, reason, and the raw rNNNNN evidence receipts:

    "incumbent": {"matrix":"m00001", "S":..., "C":...},
    "candidates": [{"matrix":"m00004", "S":..., "C":..., "delta_C":...}],
    "selected": "m00004"

List each measured candidate, including invalid measurements; candidates is
empty only when none were measured. Values must be full precision JSON numbers
or null as supplied by the host. Use the previous round's selected matrix
as the next incumbent. For the top-level "calibration" list use the three
chronological matrix IDs (mNNNNN). Freeze the State of the last selected matrix.
"""
    if method == "rsiagent":
        brief += rsiagent.instructions(slot)
    return brief


def train(*, method, toolkit_checkout, model, target, baseline, initial_state, output, rollout, settings,
          target_model=None, source_checkout=None, target_image=None, allow_mixed_models=False):
    """Train with Penguin's model route and collect rollouts on the Target's route."""
    from .engine import run_penguin

    if method not in METHODS:
        raise ValueError(f"Unknown Penguin RSI Toolkit {method}")
    mode = settings.get("rrsi_mode", "state")
    check_mode(method, mode, target)
    optimizer_route = public_route(model)
    target_route = public_route(target_model) if target_model is not None else optimizer_route
    if not allow_mixed_models and any(
        target_route.get(field) != optimizer_route.get(field) for field in ("model", "thinking")
    ):
        raise ValueError("Optimizer and Target must use the same model ID and thinking level")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    # Failing to create this directory prevents two attempts from occupying the same run.
    run = output / "penguin-optimizer"
    run.mkdir()
    workspace = run / "workspace"
    workspace.mkdir()
    toolkit = run / "toolkits" / ("rsiagent" if method == "rsiagent" else f"{method}-rsi-toolkit")
    default_revision = rsiagent.REVISION if method == "rsiagent" else TOOLKIT_REVISION
    revision = settings.get("toolkit_revision", default_revision)
    hashes = stage_toolkit(Path(toolkit_checkout), method, revision, toolkit)
    iterations = settings.get("iterations")
    if type(iterations) is not int or iterations < (1 if method != "skilladam" else 0):
        raise ValueError("Set optimizer.iterations to a finite method budget")
    slot = "rrsi-harness" if method == "rrsi" else settings.get("skill_name", "hle-solver")
    if not isinstance(slot, str) or not re.fullmatch(r"[a-z][a-z0-9-]{0,62}", slot):
        raise ValueError("Invalid working Skill name")
    parameters = settings.get("parameters", {})
    if not isinstance(parameters, dict):
        raise ValueError("optimizer.parameters must be a JSON object")
    if method == "rrsi" and (type(parameters.get("k", 1)) is not int or parameters.get("k", 1) <= 0):
        raise ValueError("RRSI k must be a positive integer")
    if method == "rrsi" and not (type(parameters.get("invalid_missing_frac", 0.15)) in (int, float)
                                 and 0 <= parameters.get("invalid_missing_frac", 0.15) <= 1):
        raise ValueError("RRSI invalid_missing_frac must be between zero and one")
    ids = [r["id"] for r in baseline]
    if (not ids or len(ids) != len(set(ids))
            or any(not isinstance(i, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", i) for i in ids)):
        raise ValueError("Supply one baseline measurement for each authorized train ID")
    initial = workspace / "initial-state"
    if initial_state is None:
        initial.mkdir()
    else:
        state_digest(initial_state)  # Reject links and special files before copying.
        shutil.copytree(initial_state, initial)
    if method == "rrsi" and (initial / "skills" / slot).exists():
        raise ValueError("Use a fresh initial State for RRSI; rrsi-harness already exists")
    digest = state_digest(initial)
    shutil.copytree(initial, workspace / "candidate")
    observations = feedback(baseline, ids, digest, target, target_route["model"], target_route)
    (workspace / "baseline").mkdir()
    (workspace / "records").mkdir()
    for row in observations:
        write_json(workspace / "baseline" / (row["id"] + ".json"), row)
    write_json(workspace / "train-ids.json", ids)
    spec = {
        "method": method, "optimizer_harness": "penguin", "target_harness": target,
        "harness_mode": mode, "model": optimizer_route, "target_model": target_route,
        "iterations": iterations, "parameters": parameters, "train_ids": ids,
        "workers": settings.get("workers", 1),
        "initial_state_sha256": digest, "editable_skill": f"skills/{slot}",
        "initial_state": "/work/initial-state",
        "STATE": "/work/candidate", "OUT": "/work/records", "SKILL_DIR": "/toolkit",
        "baseline": "/work/baseline", "selection_source": "train_all",
        "toolkit_revision": revision, "toolkit_sha256": hashes,
    }
    credential = model.get("api_key") or os.environ.get(model.get("api_key_env", ""))
    sources = None
    if mode == "source":
        from .source import SourceBuilds
        if not source_checkout or not target_image:
            raise ValueError("Source mode requires a Penguin checkout and fixed Target image")
        sources = SourceBuilds(source_checkout, run, target_image, credential)
        spec.update(SOURCE="/work/source", initial_source="/work/initial-source", source_build=sources.initial)
    write_json(workspace / "training-request.json", spec)
    write_json(run / "request.json", spec)
    brief = make_brief(method, slot, iterations, mode, spec["workers"])
    (workspace / "benchmark-training.md").write_text(brief)
    (toolkit / "benchmark-training.md").write_text(brief)
    bridge = Bridge(run, initial, slot, method, ids, target, target_route["model"], parameters, iterations, rollout,
                    credential=credential, sources=sources,
                    model_profile=target_route, optimizer_profile=optimizer_route)
    guide = "/toolkit/SKILL.md" if method == "rsiagent" else "/toolkit/references/training.md"
    prompt = ("Run the training stage now in this continuing Penguin Session. Read "
              f"/work/training-request.json, {guide}, and "
              "/work/benchmark-training.md. Use the benchmark dispatch and freeze commands. "
              "Keep a complete learning record. The Organizer will handle held-out evaluation.")
    with tempfile.TemporaryDirectory(prefix="hle-bridge-") as sockdir:
        with SocketBridge(Path(sockdir) / "rollout.sock", bridge):
            run_penguin(workspace=workspace, toolkit=toolkit, socket_directory=Path(sockdir),
                        model=model, settings=settings, prompt=prompt, output=run / "engine")
    if bridge.error:
        raise RuntimeError("Training Target dispatch failed") from bridge.error
    if bridge.selected is None:
        raise RuntimeError(f"Penguin ended without a verified freeze receipt; inspect {run}")
    frozen = run / "states" / bridge.selected
    if state_digest(frozen) != bridge.selected:
        raise RuntimeError("Frozen State changed after selection")
    write_json(run / "result.json", {"state_sha256": bridge.selected, "method": method,
                                     "target": target, "model": model["model"],
                                     "host_provenance": bridge.provenance(),
                                     "toolkit_revision": revision, "harness_mode": mode,
                                     **({"source": bridge.selected_source} if sources else {})})
    return frozen
