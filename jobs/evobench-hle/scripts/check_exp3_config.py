"""Read-only Experiment 3 preflight. Verify resolved roles before starting any stage."""
import sys
from collections import Counter
from pathlib import Path

from hle_diamond.config import Experiment
from hle_diamond.experiment import metadata, read

EXPECTED = {
    "gemini-hydrogen": ("gemini-4-hydrogen", "medium", "google-generative-ai"),
    "gpt-6.2-sol": ("gpt-6.2-sol", "max", "openai-responses"),
}
JUDGE = ("deepseek-v4.1-flash-1017", "max", "openai-completions")


def route(profile):
    return tuple(profile.public.get(k) for k in ("model", "thinking", "protocol"))


def check(path, name, run):
    if name not in EXPECTED:
        raise SystemExit("Expected gemini-hydrogen or gpt-6.2-sol")
    cfg = Experiment.load(path.resolve(), "penguin", name)
    opt = cfg.optimizer_model()
    if (cfg.allow_mixed_models or cfg.model.public != opt.public or route(cfg.model) != EXPECTED[name]
            or not cfg.model.public.get("pin_thinking") or route(cfg.judge) != JUDGE):
        raise SystemExit("Incompatible solver, optimizer, thinking policy or judge")
    manifest = read(cfg.dataset / "manifest.json")
    counts = Counter(task["split"] for task in manifest["tasks"])
    if counts != {"train": 32, "test": 128} or cfg.runtime["timeout"] != 2400 or cfg.optimizer["timeout"] != 28800:
        raise SystemExit("Unexpected Evo-Bench HLE split or timeout")
    fixed = metadata(cfg, manifest)
    for stage in ("baseline", "test-initial", "skillopt", "skilladam", "rsiagent",
                  "test-skillopt", "test-skilladam", "test-rsiagent"):
        folder = run / stage
        if (folder / "run.json").exists() or (folder / "summary.json").exists():
            if not (folder / "run.json").is_file() or read(folder / "run.json").get("fixed") != fixed:
                raise SystemExit(f"Incompatible run metadata in {folder}")
    print(f"Target = Optimizer = {route(opt)[0]} ({route(opt)[1]}, fixed) | Judge = {JUDGE[0]} ({JUDGE[1]})")
    print(f"Evo-Bench HLE 32/128 | shared results: {run}")


if __name__ == "__main__":
    check(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
