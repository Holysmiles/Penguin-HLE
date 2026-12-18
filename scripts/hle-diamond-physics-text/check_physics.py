"""Validate HLE-Diamond text-only Physics inputs before paid work. No model calls."""
import csv
import hashlib
import sys
import tempfile
from collections import Counter
from pathlib import Path

from hle_diamond.config import Experiment
from hle_diamond.data.prepare import prepare
from hle_diamond.data.verify import task_verifier_timeout
from hle_diamond.experiment import metadata, read, select
from hle_diamond.optimizer import stage_toolkit
from hle_diamond.optimizer.rsiagent import configure
from hle_diamond.optimizer.rsiagent_v3 import inputs, settings_for
from hle_diamond.runtime import task_directory


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check(job, model, method):
    cfg = Experiment.load(job / "config.physics-text.json", "penguin", model)
    expected = {"gemini-hydrogen": ("gemini-4-hydrogen", "medium"),
                "gpt-6.2-sol": ("gpt-6.2-sol", "max")}[model]
    solver, judge = cfg.model.public, cfg.judge.public
    require(cfg.dataset == job / "tasks" and cfg.target == "penguin", "Wrong dataset or target")
    require((solver["model"], solver["thinking"]) == expected and solver.get("pin_thinking")
            and cfg.optimizer_model().public == solver and not cfg.allow_mixed_models, "Wrong model route")
    require((judge["model"], judge["thinking"], judge["protocol"]) ==
            ("deepseek-v4.1-flash-1017", "max", "openai-completions"), "Wrong judge")
    require(cfg.runtime["timeout"] == 2400 and cfg.optimizer["timeout"] == 28800
            and cfg.optimizer["iterations"] == 1, "Experiment budget changed")
    manifest_file = cfg.dataset / "manifest.json"
    require(digest(manifest_file) == "9156e55e50b3544da57ac54bd6bf9ca2f144852c911a98fb350f0889782ef03c",
            "Manifest differs from the documented Physics subset")
    manifest = read(manifest_file)
    split = job / "source/hle-diamond-physics-text-split.csv"
    require(digest(split) == manifest["split_sha256"] and
            digest(job / "source/hle-diamond-physics-text.parquet") == manifest["source_sha256"],
            "Split or parquet mismatch")
    with split.open(encoding="utf-8-sig") as f:
        table = list(csv.DictReader(f))
    source = {r["id"]: r for r in table}
    train, held = (select(manifest, subset, None, None) for subset in ("train", "test"))
    require(len(table) == len(source) == len(manifest["tasks"]) == 40 and len(train) == 21
            and len(held) == 19, "Expected 21 train and 19 test tasks")
    require(not {t["id"] for t in train}.intersection(t["id"] for t in held), "Train and test overlap")
    with tempfile.TemporaryDirectory() as tmp:
        rebuilt = Path(tmp) / "tasks"
        prepare(job / "source/hle-diamond-physics-text.parquet", split, rebuilt, manifest["target_image"])
        for path in rebuilt.rglob("*"):
            if path.is_file():
                original = cfg.dataset / path.relative_to(rebuilt)
                require(original.is_file() and digest(original) == digest(path),
                        f"Task differs from the source data: {original}")
    for t in train + held:
        key = t["id"]
        row = source[key]
        require((row["split"], row["answer_type"], row["category"], row["has_image"]) ==
                (t["split"], t["answer_type"], "Physics", "false") and not t["has_image"]
                and not t.get("image_path"), f"Invalid split or image for {key}")
        root = task_directory(cfg.dataset, t)
        require(task_verifier_timeout(root) == 1200, f"Invalid verifier timeout for {key}")
    fixed = metadata(cfg, manifest)
    out = job / "runs/1017" / model
    for run_file in out.glob("*/run.json"):
        header = read(run_file)
        part = held if header["stage"] == "test" else train
        require(header["fixed"] == fixed and header["ids"] == [t["id"] for t in part]
                and header.get("repeat", 1) == 1, f"Incompatible run in {run_file.parent}")
    methods = ["skillopt", "skilladam", "rrsi", "rsiagent", "rsiagent-v3"] if method == "all" else [method]
    for name in methods:
        if name == "rsiagent-v3":
            settings = settings_for(cfg)
            if model == "gemini-hydrogen":
                require(settings["gemini_policy"]["all_sessions"] == "MEDIUM", "Gemini V3 effort not pinned")
            questions, private = inputs(cfg, manifest)
            require(set(questions) == set(private) == {t["id"] for t in train}, "Unexpected V3 training IDs")
        elif name == "rsiagent":
            configure(dict(cfg.optimizer, parameters=cfg.optimizer.get("parameters", {}).get(name, {})),
                      cfg.config_dir, len(train))
        elif name != "baseline":
            with tempfile.TemporaryDirectory() as tmp:
                stage_toolkit((cfg.config_dir / cfg.optimizer["toolkit_checkout"]).resolve(), name,
                              cfg.optimizer["toolkit_revision"], Path(tmp) / name)
    print(f"OK | Solver = Optimizer = {solver['model']} {solver['thinking']} | Judge = {judge['model']} max")
    for part in (train, held):
        kinds = Counter(t['answer_type'] for t in part)
        print(f"{part[0]['split']}: {len(part)} text tasks ({kinds['exactMatch']} exactMatch, "
              f"{kinds['multipleChoice']} multipleChoice)")
    print(f"Methods checked: {', '.join(methods)} | repeat=1 | output: {out}")


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    job = here if (here / "config.physics-text.json").is_file() else here.parents[1] / "jobs/hle-diamond-physics-text"
    check(job, sys.argv[1], sys.argv[2])
