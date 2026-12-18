#!/usr/bin/env bash
# Run ONLY the frozen-budget Experiment 3 RSIAgent condition. Never regenerate old baselines.
set -euo pipefail
if [[ $# -lt 1 || $# -gt 3 ]]; then
    echo 'Usage: run_exp3_rsiagent.sh gemini-hydrogen|gpt-6.2-sol [--check-config|--check|--run] [workers=6]' >&2
    exit 2
fi
model="$1"
mode="${2:---check}"
workers="${3:-6}"
[[ "$mode" == --check-config || "$mode" == --check || "$mode" == --run ]] || exit 2
[[ "$workers" =~ ^[1-9][0-9]*$ ]] || exit 2
case "$model" in
  gemini-hydrogen) prices=(--price-in 5.25 --price-cache 0.2625 --price-out 26.25) ;;
  gpt-6.2-sol) prices=(--price-in 0.34 --price-cache 0.017 --price-out 1.70) ;;
  *) echo 'Unsupported Experiment 3 model' >&2; exit 2 ;;
esac
cd "$(dirname "$(realpath "$0")")/../../../../Penguin-HLE"
source "$HOME/.config/hle/env.sh"
export PYTHONDONTWRITEBYTECODE=1
py=.venv/bin/python
run="jobs/evobench-hle/runs/exp3-judge-1017/$model"
settings=(--config hle_diamond/config.local.json --target penguin --model "$model")
PYTHONPATH="$PWD" "$py" jobs/evobench-hle/scripts/check_exp3_config.py hle_diamond/config.local.json "$model" "$run"
if [[ "$mode" == --check-config ]]; then exit 0; fi
if [[ ! -f "$run/baseline/run.json" || ! -f "$run/test-initial/run.json" ]]; then
    echo "Missing 1017 baselines. First run run_exp3_model.sh $model with the new judge." >&2
    exit 2
fi
"$py" - "$model" "$run" <<'PY'
from pathlib import Path
import json, sys
from hle_diamond.config import Experiment
from hle_diamond.experiment import metadata, select, read
from hle_diamond.optimizer.rsiagent import check_baseline, configure, require, verify_rows, state_digest
from hle_diamond.runtime import image_id

name, root = sys.argv[1], Path(sys.argv[2])
cfg = Experiment.load(Path("hle_diamond/config.local.json").resolve(), "penguin", name)
manifest = read(cfg.dataset / "manifest.json")
fixed = metadata(cfg, manifest)
expected = ("gemini-4-hydrogen", "medium") if name == "gemini-hydrogen" else (name, "max")
require(cfg.optimizer_model().public == cfg.model.public and
        (fixed["model"]["model"], fixed["model"]["thinking"]) == expected and
        (fixed["judge"]["model"], fixed["judge"]["thinking"]) == ("deepseek-v4.1-flash-1017", "max")
        and fixed["timeout"] == 2400, "Incompatible Experiment 3 model, timeout or judge")
settings = dict(cfg.optimizer, parameters=cfg.optimizer.get("parameters", {}).get("rsiagent", {}))
configure(settings, cfg.config_dir, 32)
image_id(cfg.optimizer.get("docker_image", cfg.runtime["docker_image"]))
for stage, split, n in (("baseline", "train", 32), ("test-initial", "test", 128)):
    d = root / stage
    header = read(d / "run.json")
    ids = [r["id"] for r in select(manifest, split, None, None)]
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
        require(len(missing) <= 1, "Unexpected baseline failures")
        print("Isolated training baseline repair IDs:", missing)
    else:
        verify_rows(cases, rows, ids, state_digest(None))
    print(f"{stage} matches: {len(ids)} IDs, repeat=1")
print("RSIAgent preflight OK:", name, "deep budget 32, locked train 32, held-out 128")
PY
[[ "$mode" == --run ]] || exit 0
"$py" -m hle_diamond train "${settings[@]}" --workers "$workers" --iterations 1 \
    --method rsiagent --baseline "$run/baseline" --output "$run/rsiagent"
"$py" -m hle_diamond test "${settings[@]}" --workers "$workers" --repeat 1 \
    --trained "$run/rsiagent" --output "$run/test-rsiagent"
"$py" -m hle_diamond compare --initial "$run/test-initial" --frozen "$run/test-rsiagent" \
    --output "$run/compare-rsiagent.json"
"$py" jobs/evobench-hle/scripts/summarize_evobench_runs.py --baseline-dir "$run/baseline" \
    --train-dir "$run/rsiagent" --test-dir "$run/test-rsiagent" "${prices[@]}"
