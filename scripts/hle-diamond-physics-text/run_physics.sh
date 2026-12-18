#!/usr/bin/env bash
# Run from Penguin-HLE/jobs/hle-diamond-physics-text inside WSL.
set -euo pipefail
usage() {
    echo 'Usage: run_physics.sh gemini-hydrogen|gpt-6.2-sol [--check|--baseline|--run METHOD|--status|--watch|--resume|--audit]' >&2
    echo 'METHOD = skillopt | skilladam | rrsi | rsiagent | rsiagent-v3. Status, watch, resume and audit are for V3.' >&2
    exit 2
}
[[ $# -ge 1 && $# -le 3 ]] || usage
model="$1"
mode="${2:---check}"
workers=6
case "$model" in
    gemini-hydrogen) prices=(--price-in 5.25 --price-cache 0.2625 --price-out 26.25) ;;
    gpt-6.2-sol) prices=(--price-in 0.34 --price-cache 0.017 --price-out 1.70) ;;
    *) usage ;;
esac
[[ $# -lt 3 || "$mode" == --run ]] || usage
case "$mode" in
    --check) method=all ;;
    --baseline) method=baseline ;;
    --status|--watch|--resume|--audit) method=rsiagent-v3 ;;
    --run)
        method="${3:-}"
        case "$method" in skillopt|skilladam|rrsi|rsiagent|rsiagent-v3) ;; *) usage ;; esac ;;
    *) usage ;;
esac

script_dir="$(dirname "$(realpath "$0")")"
if [[ -f "$script_dir/config.physics-text.json" ]]; then
    job="$script_dir"
    repo="$(realpath "$job/../..")"
else
    repo="$(realpath "$script_dir/../..")"
    job="$repo/jobs/hle-diamond-physics-text"
fi
base="$repo"
py="$base/.venv/bin/python"
cfg="$job/config.physics-text.json"
shared="$job/runs/1017/$model"
run="$shared"
cd "$repo"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$repo"
if [[ "$mode" == --status || "$mode" == --watch ]]; then
    "$py" -m hle_diamond.optimizer.v3_operations "$run" "${mode#--}"
    exit 0
fi
source "$HOME/.config/hle/env.sh"
"$py" "$repo/scripts/hle-diamond-physics-text/check_physics.py" "$model" "$method"
if [[ "$mode" == --check ]]; then exit 0; fi

if [[ "$mode" == --resume || "$mode" == --audit ]]; then
    [[ -f "$run/rsiagent-v3/run.json" ]] || { echo 'No V3 run found.' >&2; exit 2; }
fi
mkdir -p -m 700 "$run"
exec 8>>"$run/physics.lock"
flock -n 8 || { echo "Another Physics run is active for $model." >&2; exit 1; }
settings=(--config "$cfg" --target penguin --model "$model")
if [[ "$mode" == --baseline || "$mode" == --run ]]; then
    # The CLI validates the run metadata and reuses completed graded cases.
    "$py" -m hle_diamond baseline "${settings[@]}" --workers "$workers" --repeat 1 --output "$shared/baseline"
    "$py" -m hle_diamond test "${settings[@]}" --workers "$workers" --repeat 1 --output "$shared/test-initial"
fi
summarize=scripts/common/summarize_evobench_runs.py
if [[ "$mode" == --baseline ]]; then
    "$py" "$summarize" --baseline-dir "$shared/baseline" --test-dir "$shared/test-initial" "${prices[@]}"
elif [[ "$method" == rsiagent-v3 ]]; then
    source scripts/common/v3_pipeline.bash
else
    "$py" -m hle_diamond train "${settings[@]}" --baseline "$shared/baseline" --method "$method" \
        --workers "$workers" --iterations 1 --output "$run/$method"
    "$py" -m hle_diamond test "${settings[@]}" --trained "$run/$method" --workers "$workers" \
        --repeat 1 --output "$run/test-$method"
    "$py" -m hle_diamond compare --initial "$shared/test-initial" --frozen "$run/test-$method" \
        --output "$run/compare-$method.json"
    "$py" "$summarize" --baseline-dir "$shared/baseline" --train-dir "$run/$method" \
        --test-dir "$run/test-$method" "${prices[@]}"
fi
