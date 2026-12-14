"""One native PenguinAgent invocation per Harbor trial. No HLE optimizer or role controller."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import tempfile

from agents.target_harnesses.penguin import write_project_config
from hle_diamond.config import Experiment
from hle_diamond.egress import ModelRelay
from hle_diamond.runtime import write_json
from .state import ADAPTER, BASE, BUNDLE, PLUGIN, PLUGIN_SHA, REVISION, ROOT, UPSTREAM, freeze, sha, train_tar
from .tasks import judge_service, load_split, prepare


def harbor_executable():
    if os.environ.get("HARBOR_023"):
        return [os.environ["HARBOR_023"]]
    for folder in sorted((Path.home() / ".cache/uv/archive-v0").glob("*/lib/python*/site-packages/harbor-0.23.0.dist-info")):
        cmd = folder.parents[3] / "bin/harbor"
        if cmd.is_file():
            return [str(cmd)]
    return ["uvx", "--from", "harbor==0.23.0", "harbor"]


def preflight():
    def git(*args):
        return subprocess.check_output(["git", "-C", str(UPSTREAM), *args], text=True).strip()
    if git("rev-parse", "HEAD") != REVISION or git("status", "--porcelain", "--", "agents"):
        raise ValueError("Use the clean PR 53 adapter checkout")
    if not BUNDLE.is_file() or sha(PLUGIN) != PLUGIN_SHA:
        raise ValueError("Missing CLI bundle or wrong RSIAgent plugin")
    cmd = harbor_executable()
    if subprocess.check_output(cmd + ["--version"], text=True).strip() != "0.23.0":
        raise ValueError("Harbor 0.23.0 required")
    print("Adapter", REVISION, "Harbor 0.23.0 / Penguin 0.2.20 / RSIAgent 0.2.0", flush=True)


def command(out, phase, tasks, model, thinking, home, sockdir, state):
    argv = harbor_executable() + ["run", "-a", "penguin_agent:PenguinAgent", "-m", model,
        "--ak", "penguin_version=0.2.20", "--ak", "thinking=" + thinking,
        "--ak", "max_turns=-1", "--ak", "run_timeout=task", "-n", "1", "-k", "1", "-y",
        "-p", str(tasks), "--ak", "install_bundle=" + str(BUNDLE),
        "--ak", "host_penguin_home=" + str(home), "--ak", "host_project_id=default_project",
        "--mounts", json.dumps([{"type": "bind", "source": str(sockdir), "target": "/run/hle-model",
                                "read_only": True}]),
        "--jobs-dir", str(out / "jobs"), "--job-name", phase]
    if state:
        argv.extend(["--ak", "agent_state_tar=" + str(state)])
    return argv


def execute(out, cfg, phase, tasks, test_timeout, state=None):
    train = phase == "train"
    target = out / "packages" / phase
    tickets = prepare(target, tasks, train, test_timeout)
    task_path = target / "train_tasks" if train else target
    judge = {**cfg.judge.public, "api_key": cfg.judge.key}
    with tempfile.TemporaryDirectory(prefix="rsia-") as temp, ExitStack() as stack:
        home, sockdir = Path(temp) / "home", Path(temp) / "sockets"
        sockdir.mkdir()
        relay = stack.enter_context(ModelRelay(sockdir, cfg.model, 21600 if train else test_timeout))
        relay.socket_path.chmod(0o666)
        stack.enter_context(judge_service(sockdir, tasks, judge, tickets, train, out / "receipts" / phase))
        write_project_config(home, relay.profile.public, relay.profile.key)
        model = "hle/" + cfg.model.public["model"]
        argv = command(out, phase, task_path, model, cfg.model.public["thinking"], home, sockdir, state)
        env = dict(os.environ, PYTHONPATH=str(ADAPTER), PENGUIN_HOME=str(home),
                   PENGUIN_PROJECT_ID="default_project", PYTHONDONTWRITEBYTECODE="1")
        print(f"[{phase}] {len(tasks)} HLE tasks, {model}, state={state.name if state else 'stock'}", flush=True)
        subprocess.run(argv, cwd=out, env=env, check=True)
    job = out / "jobs" / phase
    trials = sorted(p.parent for p in job.glob("*/result.json"))
    if len(trials) != (1 if train else len(tasks)):
        raise ValueError(f"Incomplete Harbor job, see {job}")
    scores = {}
    for trial in trials:
        result = json.loads((trial / "result.json").read_text())
        if result.get("exception_info"):
            raise ValueError(f"Trial failed, see {trial}")
        marks = json.loads((trial / "verifier/scores.json").read_text())
        if set(marks) & scores.keys():
            raise ValueError("Duplicate trial")
        scores.update(marks)
    if set(scores) != set(tasks):
        raise ValueError("Mismatched final scores")
    write_json(out / (phase + ".json"), scores)
    if train:
        return trials[0] / "artifacts/submission/skill"


def run(out, cfg, train, test, test_timeout):
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    training, frozen = out / "TRAIN.tar.gz", out / "FROZEN.tar.gz"
    train_tar(training)
    write_json(out / "condition.json", dict(variant="rsiagent-native", adapter=REVISION,
        plugin_sha256=PLUGIN_SHA, harbor="0.23.0", penguin="0.2.20",
        model=cfg.model.public["model"], thinking=cfg.model.public["thinking"], judge=cfg.judge.public["model"],
        train_timeout=21600, test_timeout=test_timeout, repeat=1, train_ids=list(train), test_ids=list(test)))
    skill = execute(out, cfg, "train", train, test_timeout, training)
    freeze(skill, frozen)
    locked = sha(frozen)
    write_json(out / "selection.json", {"state_sha256": locked})
    execute(out, cfg, "baseline", test, test_timeout)
    if sha(frozen) != locked:
        raise ValueError("Frozen state changed")
    execute(out, cfg, "frozen", test, test_timeout, frozen)
    if sha(frozen) != locked:
        raise ValueError("Frozen state changed")
    a, b = (json.loads((out / f"{name}.json").read_text()) for name in ("baseline", "frozen"))
    summary = {"ids": len(test), "initial": sum(a.values()), "frozen": sum(b.values()),
               "gain_pp": (sum(b.values()) - sum(a.values())) * 100 / len(test),
               "pairs": [{"id": i, "initial": a[i], "frozen": b[i]} for i in test]}
    write_json(out / "compare.json", summary)
    print(f"Paired {len(test)} cases: {summary['initial']} -> {summary['frozen']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("gemini-hydrogen", "gpt-6.2-sol"))
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--test-seconds", type=int, choices=(2400, 14400), default=2400)
    args = parser.parse_args()
    cfg = Experiment.load(BASE / "Penguin-HLE/hle_diamond/config.local.json", "penguin", args.model)
    train, test = (load_split(cfg.dataset, split) for split in ("train", "test"))
    if len(train) != 32 or len(test) != 128 or set(train) & set(test):
        raise ValueError("Wrong HLE split")
    preflight()
    print("HLE 32/128", cfg.model.public["model"], cfg.model.public["thinking"], cfg.judge.public["model"],
          "train 21600 s, test", args.test_seconds, "s, repeat 1", flush=True)
    if args.run:
        run(args.output or ROOT / "jobs/rsia-native" / args.model, cfg, train, test, args.test_seconds)
    else:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            train_tar(root / "TRAIN.tar.gz")
            prepare(root / "train", train, True, args.test_seconds)
            prepare(root / "test", test, False, args.test_seconds)
            print("Checked TRAIN_TAR, one grouped task and 128 test packages. No inference.")


if __name__ == "__main__":
    main()
