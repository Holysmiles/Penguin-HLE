#!/usr/bin/env bash
# Run ONLY the continuous Experiment 3 RSIAgent condition. Never regenerate old baselines.
set -euo pipefail
if [[ $# -lt 1 || $# -gt 3 ]]; then
    echo 'Usage: run_exp3_rsiagent_v3.sh gemini-hydrogen|gpt-6.2-sol [--check-config|--check|--status|--watch|--audit|--run|--resume] [workers=6]' >&2
    exit 2
fi
model="$1"
mode="${2:---check}"
workers="${3:-6}"
case "$mode" in --check-config|--check|--run|--resume|--status|--watch|--audit) ;; *) exit 2 ;; esac
[[ "$workers" =~ ^[1-9][0-9]*$ ]] || exit 2
case "$model" in
  gemini-hydrogen) prices=(--price-in 5.25 --price-cache 0.2625 --price-out 26.25) ;;
  gpt-6.2-sol) prices=(--price-in 0.34 --price-cache 0.017 --price-out 1.70) ;;
  *) echo 'Unsupported Experiment 3 model' >&2; exit 2 ;;
esac
cd "$(dirname "$(realpath "$0")")/../../.."
export PYTHONDONTWRITEBYTECODE=1
base="$(realpath .)"
if [[ ! -f "$base/hle_diamond/config.local.json" && -d ../Penguin-HLE ]]; then base="$(realpath ../Penguin-HLE)"; fi
py="$base/.venv/bin/python"
cfg="$base/hle_diamond/config.local.json"
shared="$base/jobs/evobench-hle/runs/exp3-judge-1017/$model"
run="jobs/evobench-hle/runs/exp3-rsiagent-v3-judge-1017/$model"
if [[ "$mode" == --status || "$mode" == --watch ]]; then
    "$py" -m hle_diamond.optimizer.v3_operations "$run" "${mode#--}"
    exit 0
fi
source "$HOME/.config/hle/env.sh"
settings=(--config "$cfg" --target penguin --model "$model")
PYTHONPATH="$PWD" "$py" jobs/evobench-hle/scripts/check_exp3_config.py "$cfg" "$model" "$shared"
echo "V3 output: $run"
if [[ "$mode" == --check-config ]]; then exit 0; fi
if [[ ! -f "$shared/baseline/run.json" || ! -f "$shared/test-initial/run.json" ]]; then
    echo "Missing 1017 baselines. First run run_exp3_model.sh $model with the new judge." >&2
    exit 2
fi
"$py" - "$model" "$shared" "$cfg" <<'PY'
from pathlib import Path
import sys
from hle_diamond.config import Experiment
from hle_diamond.experiment import comparison, metadata, select, read
from agents.agent_state import state_digest
from hle_diamond.optimizer.rsiagent import check_baseline, require, verify_rows
from hle_diamond.optimizer.rsiagent_v3 import settings_for, inputs

name, root = sys.argv[1], Path(sys.argv[2])
cfg = Experiment.load(Path(sys.argv[3]).resolve(), "penguin", name)
manifest = read(cfg.dataset / "manifest.json")
fixed = metadata(cfg, manifest)
expected = ("gemini-4-hydrogen", "medium") if name == "gemini-hydrogen" else (name, "max")
require(cfg.optimizer_model().public == cfg.model.public and
        (fixed["model"]["model"], fixed["model"]["thinking"]) == expected and
        (fixed["judge"]["model"], fixed["judge"]["thinking"]) == ("deepseek-v4.1-flash-1017", "max")
        and fixed["timeout"] == 2400, "Incompatible Experiment 3 model, timeout or judge")
settings = settings_for(cfg)
if name == "gemini-hydrogen":
    require(settings["gemini_policy"]["all_sessions"] == "MEDIUM", "Missing Gemini effort lock")
    print("Gemini all sessions MEDIUM | separate deepseek-v4.1-flash-1017 judge max")
require(settings["timeout"] == 28800, "Formal training budget is eight hours")
inputs(cfg, manifest)
split_ids = {}
for stage, split, n in (("baseline", "train", 32), ("test-initial", "test", 128)):
    d = root / stage
    header = read(d / "run.json")
    ids = split_ids[split] = [r["id"] for r in select(manifest, split, None, None)]
    require(header["fixed"] == fixed and header["ids"] == ids and len(ids) == n and
            header["stage"] == ("baseline" if split == "train" else "test") and header["split"] == split
            and header["state_role"] == "initial" and header["repeat"] == 1
            and header["state_sha256"] == state_digest(d / "state") == state_digest(None),
            f"Cannot reuse {stage}: settings, task order or state changed")
    cases = d / "cases/1"
    rows = [read(cases / i / "result.json") for i in ids]
    if split == "train":
        check_baseline(d, header, rows)
        missing = [r["id"] for r in rows if r["score"] is None]
        print("Baseline errors (comparison only, no replay):", missing)
    else:
        verify_rows(cases, rows, ids, state_digest(None))
    print(f"{stage} matches: {len(ids)} IDs, repeat=1")
train_ids, test_ids = split_ids["train"], split_ids["test"]
for method in ("skillopt", "skilladam"):
    learned, tested = root / method, root / ("test-" + method)
    train, frozen, held = (read(learned / "run.json"), read(learned / "frozen.json"),
                           read(tested / "run.json"))
    require(train["stage"] == "train" and train["ids"] == train_ids
            and all(train["settings"][k] == settings[k] for k in ("timeout", "docker_image", "iterations"))
            and all(h["fixed"] == fixed and h["method"] == method and h["optimizer_model"] == cfg.model.public
                    and h["initial_sha256"] == state_digest(None) for h in (train, frozen, held)),
            f"{method} training or evaluation conditions changed")
    require(held["stage"] == held["split"] == "test" and held["state_role"] == "frozen"
            and held["repeat"] == 1 and held["ids"] == test_ids
            and held["state_sha256"] == frozen["state_sha256"] == state_digest(tested / "state")
            == state_digest(learned / "state"), f"{method} split or state changed")
    cases = tested / "cases/1"
    verify_rows(cases, [read(cases / i / "result.json") for i in test_ids], test_ids, held["state_sha256"])
    pair = comparison(root / "test-initial", tested)
    require(pair == read(root / ("compare-" + method + ".json"))
            and pair["initial"] == read(root / "test-initial/summary.json")
            and pair["frozen"] == read(tested / "summary.json"), f"{method} stored scores disagree")
    print(f"{method} matches: {len(train_ids)} train, {len(test_ids)} test, repeat=1, "
          f"paired receipts verified ({pair['initial']['correct']} -> {pair['frozen']['correct']})")
print("RSIAgent preflight OK:", name, "one continuous session, up to 28800s, 32 final submissions, held-out 128")
PY
[[ "$mode" != --check ]] || exit 0
source jobs/evobench-hle/scripts/v3_pipeline.bash
