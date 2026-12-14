#!/usr/bin/env bash
# Run ONLY the continuous Experiment 3 RSIAgent condition. Never regenerate old baselines.
set -euo pipefail
if [[ $# -lt 1 || $# -gt 3 ]]; then
    echo 'Usage: run_exp3_rsiagent_v2.sh gemini-hydrogen|gpt-6.2-sol [--check|--audit|--run] [workers=6]' >&2
    exit 2
fi
model="$1"
mode="${2:---check}"
workers="${3:-6}"
[[ "$mode" == --check || "$mode" == --audit || "$mode" == --run ]] || exit 2
[[ "$workers" =~ ^[1-9][0-9]*$ ]] || exit 2
case "$model" in
  gemini-hydrogen) prices=(--price-in 5.25 --price-cache 0.2625 --price-out 26.25) ;;
  gpt-6.2-sol) prices=(--price-in 0.34 --price-cache 0.017 --price-out 1.70) ;;
  *) echo 'Unsupported Experiment 3 model' >&2; exit 2 ;;
esac
cd "$(dirname "$(realpath "$0")")/../../.."
source "$HOME/.config/hle/env.sh"
export PYTHONDONTWRITEBYTECODE=1
base="$(realpath ../Penguin-HLE)"
py="$base/.venv/bin/python"
cfg="$base/hle_diamond/config.local.json"
shared="$base/jobs/evobench-hle/runs/exp3/$model"
run="jobs/evobench-hle/runs/exp3-rsiagent-v2/$model"
settings=(--config "$cfg" --target penguin --model "$model")
"$py" - "$model" "$shared" "$cfg" <<'PY'
from pathlib import Path
import sys
from hle_diamond.config import Experiment
from hle_diamond.experiment import metadata, select, read
from hle_diamond.optimizer.rsiagent import check_baseline, require, verify_rows, state_digest
from hle_diamond.optimizer.rsiagent_v2 import settings_for, train_inputs

name, root = sys.argv[1], Path(sys.argv[2])
cfg = Experiment.load(Path(sys.argv[3]).resolve(), "penguin", name)
manifest = read(cfg.dataset / "manifest.json")
fixed = metadata(cfg, manifest)
expected = ("gemini-4-hydrogen", "medium") if name == "gemini-hydrogen" else (name, "max")
require(cfg.optimizer_model().public == cfg.model.public and
        (fixed["model"]["model"], fixed["model"]["thinking"]) == expected and
        (fixed["judge"]["model"], fixed["judge"]["thinking"]) == ("deepseek-flash", "max")
        and fixed["timeout"] == 2400, "Incompatible Experiment 3 model, timeout or judge")
require(settings_for(cfg)["timeout"] == 21600, "Formal training budget is six hours")
train_inputs(cfg, manifest)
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
        print("Baseline errors (comparison only, no replay):", missing)
    else:
        verify_rows(cases, rows, ids, state_digest(None))
    print(f"{stage} matches: {len(ids)} IDs, repeat=1")
print("RSIAgent preflight OK:", name, "one continuous session, up to 21600s, locked train 32, held-out 128")
PY
audit_run() {
    "$py" -m hle_diamond.optimizer.audit_rsiagent_v2 "$run" "$shared/test-initial"
}
if [[ "$mode" == --audit ]]; then
    audit_run
    exit 0
fi
[[ "$mode" == --run ]] || exit 0
"$py" -m hle_diamond train "${settings[@]}" --workers "$workers" --iterations 1 \
    --method rsiagent-v2 --baseline "$shared/baseline" --output "$run/rsiagent-v2"
"$py" -m hle_diamond test "${settings[@]}" --workers "$workers" --repeat 1 \
    --trained "$run/rsiagent-v2" --output "$run/test-rsiagent-v2"
"$py" -m hle_diamond compare --initial "$shared/test-initial" --frozen "$run/test-rsiagent-v2" \
    --output "$run/compare-rsiagent-v2.json"
audit_run
"$py" jobs/evobench-hle/scripts/summarize_evobench_runs.py --baseline-dir "$shared/baseline" \
    --train-dir "$run/rsiagent-v2" --test-dir "$run/test-rsiagent-v2" "${prices[@]}"
