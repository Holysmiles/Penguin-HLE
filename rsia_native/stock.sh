#!/usr/bin/env bash
# Seed a clean stock default_agent with the same 0.2.20 binary. No personal Agent State.
set -euo pipefail
cd "$(dirname "$0")/.."
base="$PWD/jobs/rsia-setup"
mkdir -p "$base"
if [[ -s "$base/stock/system_config.yaml" && -f "$base/stock/AGENTS.md" ]]; then exit 0; fi
work=$(mktemp -d "$base/bootstrap.XXXXXXXX")
helper="$PWD/../penguin-harness-benchmark/agents/penguin_agent/helper.mjs"
docker run --rm --network=none --user "$(id -u):$(id -g)" --entrypoint /bin/bash \
  -v "$work:/bootstrap" -v "$helper:/opt/seed-helper.mjs:ro" \
  -e HOME=/bootstrap -e PENGUIN_HOME=/bootstrap/data -e PENGUIN_LANG=en -e PENGUIN_UPDATE_CHECK=off \
  -w /bootstrap penguin-hle-diamond:local -c '
    set -eu
    test "$(penguin --version)" = "v0.2.20"
    PORT=0 HOST=127.0.0.1 penguin server > /bootstrap/server.log 2>&1 &
    pid=$!
    trap "kill $pid 2>/dev/null || true" EXIT
    for t in {1..90}; do
      test -f "$PENGUIN_HOME/server.lock" && break
      kill -0 "$pid"
      sleep 1
    done
    node /opt/seed-helper.mjs wait-project "$PENGUIN_HOME" default_project 90
  '
source_state="$work/data/projects/default_project/agents/default_agent/agent_state"
test -s "$source_state/system_config.yaml"
test -f "$source_state/AGENTS.md"
test ! -e "$base/stock"
cp -a "$source_state" "$base/stock"
echo "Initialized clean Penguin 0.2.20 stock state."
