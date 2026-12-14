# Sourced by the launcher after preflight and by the loopback-only integration test.
# All paths, settings and the execution mode come from the caller.
[[ "${BASH_SOURCE[0]}" != "$0" ]] || exit 2
[[ "$mode" == --run || "$mode" == --resume || "$mode" == --audit ]] || exit 2
ops() {
    "$py" -m hle_diamond.optimizer.v3_operations "$run" "$@"
}
audit_run() {
    ops audit --initial "$shared/test-initial"
}
mkdir -p -m 700 "$run/ops"
if [[ "$mode" == --audit ]]; then
    audit_run
    exit 0
fi

# One launcher owns all stages. No duplicate train/test pair or automatic paid retries.
exec 9>>"$run/ops/pipeline.lock"
flock -n 9 || { echo "Another V3 pipeline is active for $model." >&2; exit 1; }
if [[ "$mode" == --resume ]]; then
    ops resume
fi

stage() {
    ops mark --stage "$1" --parent "$$" || echo "[V3 warning] Unable to record $1" >&2
}
finish_pipeline() {
    local rc=$? phase=complete
    trap - EXIT
    set +e
    kill "$observer" 2>/dev/null
    wait "$observer" 2>/dev/null
    if [[ "$rc" -ne 0 ]]; then phase=failed; fi
    ops mark --stage "$phase" --code "$rc" || echo "[V3 warning] Final telemetry unavailable" >&2
    exit "$rc"
}
stage train
"$py" -m hle_diamond.optimizer.v3_operations "$run" monitor --parent "$$" 9>&- &
observer=$!
trap finish_pipeline EXIT
"$py" -m hle_diamond train "${settings[@]}" --workers "$workers" --iterations 1 \
    --method rsiagent-v3 --baseline "$shared/baseline" --output "$run/rsiagent-v3"
ops review || echo "[V3 warning] Extra training review unavailable" >&2
stage test
"$py" -m hle_diamond test "${settings[@]}" --workers "$workers" --repeat 1 \
    --trained "$run/rsiagent-v3" --output "$run/test-rsiagent-v3"
stage compare
"$py" -m hle_diamond compare --initial "$shared/test-initial" --frozen "$run/test-rsiagent-v3" \
    --output "$run/compare-rsiagent-v3.json"
stage audit
audit_run
stage summarize
"$py" jobs/evobench-hle/scripts/summarize_evobench_runs.py --baseline-dir "$shared/baseline" \
    --train-dir "$run/rsiagent-v3" --test-dir "$run/test-rsiagent-v3" "${prices[@]}"
