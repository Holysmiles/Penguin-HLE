#!/usr/bin/env bash
# Run Experiment 3 (fixed PenguinHarness, Evo-Bench HLE 160 tasks, test --repeat 1 by default)
# for one logical model: gemini-hydrogen | gpt-6.2-sol
#
# Usage:
#   bash jobs/evobench-hle/scripts/run_exp3_model.sh <model> [workers] [methods...]
# Examples:
#   bash jobs/evobench-hle/scripts/run_exp3_model.sh gemini-hydrogen --check
#   bash jobs/evobench-hle/scripts/run_exp3_model.sh gpt-6.2-sol 4 skillopt skilladam rrsi
#   bash jobs/evobench-hle/scripts/run_exp3_model.sh gemini-hydrogen 4

set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "Usage: $0 <gemini-hydrogen|gpt-6.2-sol> [workers=6] [methods...]" >&2
  exit 1
fi

MODEL="$1"
WORKERS="${2:-6}"
REPEAT="${TEST_REPEAT:-1}"
shift || true
shift || true
if [ "$#" -gt 0 ]; then
  METHODS=("$@")
else
  # Route 1: SkillOpt & SkillAdam run here (and directly reuse into Exp 7);
  # RSIAgent is explicit opt-in. RRSI Source uses a different launcher.
  METHODS=(skillopt skilladam)
fi

for method in "${METHODS[@]}"; do
  if [[ "$method" == rsiagent-v3 ]]; then
    if [[ "${#METHODS[@]}" -ne 1 || "$REPEAT" != 1 ]]; then
      echo "Run rsiagent-v3 separately with TEST_REPEAT=1 to preserve the matched baselines." >&2
      exit 2
    fi
    exec bash "$(dirname "$0")/run_exp3_rsiagent_v3.sh" "$MODEL" --run "$WORKERS"
  fi
  if [[ "$method" == rsiagent ]]; then
    if [[ "${#METHODS[@]}" -ne 1 || "$REPEAT" != 1 ]]; then
      echo "Run rsiagent separately with TEST_REPEAT=1 to preserve the matched baselines." >&2
      exit 2
    fi
    exec bash "$(dirname "$0")/run_exp3_rsiagent.sh" "$MODEL" --run "$WORKERS"
  fi
done

case "$MODEL" in
  gpt-6.2-sol)         PRICE_ARGS=(--price-in 0.34 --price-cache 0.017 --price-out 1.70) ;;
  gemini-hydrogen)     PRICE_ARGS=(--price-in 5.25 --price-cache 0.2625 --price-out 26.25) ;;
  *)
    echo "Unsupported model: $MODEL" >&2
    exit 1
    ;;
esac

REPO="$HOME/penguinharness-env/Penguin-HLE"
cd "$REPO"
# shellcheck disable=SC1091
source "$REPO/.venv/bin/activate"
# shellcheck disable=SC1091
source "$HOME/.config/hle/env.sh"

CONFIG="hle_diamond/config.local.json"
RUN_DIR="jobs/evobench-hle/runs/exp3-judge-1017/$MODEL"
COND=(--config "$CONFIG" --target penguin --model "$MODEL")
SUMMARIZE="$REPO/jobs/evobench-hle/scripts/summarize_evobench_runs.py"

PYTHONPATH="$REPO" python jobs/evobench-hle/scripts/check_exp3_config.py "$CONFIG" "$MODEL" "$RUN_DIR"
if [[ "$WORKERS" == --check ]]; then exit 0; fi
[[ "$WORKERS" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid worker count" >&2; exit 2; }
mkdir -p "$RUN_DIR"

# hle_diamond returns exit code 2 when a stage finishes every case and writes its
# summary/compare JSON, but >=1 case ended in execution_error/grading_error.
# Allow rc=2 ONLY when THIS invocation actually created or refreshed expected_file,
# so require_match / config errors (which also exit rc=2) are never masked by a stale file.
run_allow_partial() {
  local expected_file="$1"
  shift
  local before_mtime=""
  if [ -f "$expected_file" ]; then
    before_mtime="$(stat -c %Y.%y "$expected_file" 2>/dev/null || echo exists)"
  fi
  local rc=0
  "$@" || rc=$?
  if [ "$rc" -eq 0 ]; then
    return 0
  elif [ "$rc" -eq 2 ] && [ -f "$expected_file" ]; then
    local after_mtime=""
    after_mtime="$(stat -c %Y.%y "$expected_file" 2>/dev/null || echo exists)"
    if [ "$after_mtime" != "$before_mtime" ]; then
      echo "[WARN] Stage exited with rc=2 (partial error cases); $expected_file updated — continuing." >&2
      return 0
    fi
    echo "[ERROR] Command exited with rc=2 without updating $expected_file (likely config/require_match mismatch)." >&2
    return "$rc"
  else
    return "$rc"
  fi
}

# Verify an existing stage directory matches the requested repeat count before skipping.
stage_matches_repeat() {
  local stage_dir="$1"
  local want_repeat="$2"
  python - "$stage_dir/run.json" "$want_repeat" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
want = int(sys.argv[2])
if not p.is_file():
    sys.exit(2)
got = int(json.loads(p.read_text(encoding="utf-8")).get("repeat", 1))
if got != want:
    print(f"[ERROR] Existing {p} has repeat={got}, requested TEST_REPEAT={want}. Use a fresh run dir or clean it.", file=sys.stderr)
    sys.exit(1)
PY
}

echo "============================================================"
echo "Experiment 3 | Target: penguin | Model: $MODEL | Workers: $WORKERS | Test Repeat: $REPEAT"
echo "Methods: ${METHODS[*]}"
echo "Output:  $RUN_DIR"
echo "============================================================"

if [ -f "$RUN_DIR/baseline/summary.json" ] && [ "${RETRY_BASELINE_ERRORS:-0}" != "1" ]; then
  echo "[1/3] Baseline summary already exists ($RUN_DIR/baseline/summary.json); skipping (set RETRY_BASELINE_ERRORS=1 to retry errors)."
else
  echo "[1/3] Running train baseline (32 tasks, shared across RSI methods)..."
  run_allow_partial "$RUN_DIR/baseline/summary.json" \
    python -m hle_diamond baseline "${COND[@]}" --workers "$WORKERS" \
      --output "$RUN_DIR/baseline"
fi

if [ -f "$RUN_DIR/test-initial/summary.json" ] && [ "${RETRY_TEST_ERRORS:-0}" != "1" ]; then
  stage_matches_repeat "$RUN_DIR/test-initial" "$REPEAT"
  echo "[2/3] Test-initial summary already exists ($RUN_DIR/test-initial/summary.json, repeat=$REPEAT); skipping (set RETRY_TEST_ERRORS=1 to retry errors)."
else
  echo "[2/3] Running held-out Baseline test (128 tasks x $REPEAT repeat(s))..."
  run_allow_partial "$RUN_DIR/test-initial/summary.json" \
    python -m hle_diamond test "${COND[@]}" --workers "$WORKERS" --repeat "$REPEAT" \
      --output "$RUN_DIR/test-initial"
fi
python "$SUMMARIZE" --test-dir "$RUN_DIR/test-initial" "${PRICE_ARGS[@]}"

echo "[3/3] Running RSI methods: ${METHODS[*]}..."
for method in "${METHODS[@]}"; do
  echo "------------------------------------------------------------"
  echo "Method: $method (train -> frozen test x$REPEAT -> compare)"
  echo "------------------------------------------------------------"
  python -m hle_diamond train "${COND[@]}" \
    --baseline "$RUN_DIR/baseline" \
    --method "$method" \
    --workers "$WORKERS" \
    --output "$RUN_DIR/$method"

  if [ -f "$RUN_DIR/test-$method/summary.json" ] && [ "${RETRY_TEST_ERRORS:-0}" != "1" ]; then
    stage_matches_repeat "$RUN_DIR/test-$method" "$REPEAT"
    echo "Test-$method summary already exists (repeat=$REPEAT); skipping (set RETRY_TEST_ERRORS=1 to retry errors)."
  else
    run_allow_partial "$RUN_DIR/test-$method/summary.json" \
      python -m hle_diamond test "${COND[@]}" --workers "$WORKERS" --repeat "$REPEAT" \
        --trained "$RUN_DIR/$method" \
        --output "$RUN_DIR/test-$method"
  fi

  run_allow_partial "$RUN_DIR/compare-$method.json" \
    python -m hle_diamond compare \
      --initial "$RUN_DIR/test-initial" \
      --frozen "$RUN_DIR/test-$method" \
      --output "$RUN_DIR/compare-$method.json"

  python "$SUMMARIZE" \
    --baseline-dir "$RUN_DIR/baseline" \
    --train-dir "$RUN_DIR/$method" \
    --test-dir "$RUN_DIR/test-$method" \
    "${PRICE_ARGS[@]}"
done

echo "Done: $RUN_DIR"
