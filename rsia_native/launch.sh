#!/usr/bin/env bash
# No training without --run. The native entry point never touches any previous experiment.
set -euo pipefail
umask 077
cd "$(dirname "$(realpath "$0")")/.."
py=../Penguin-HLE/.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1
export PATH="$HOME/.local/bin:$PATH"
if [[ "$#" == 0 || "$1" == --help ]]; then
  "$py" -m rsia_native.run --help
  exit 0
fi
bash rsia_native/stock.sh
if [[ "$1" == --smoke ]]; then
  root=$(mktemp -d /tmp/rsia-harbor.XXXXXX)
  echo "Synthetic trials: $root/smoke"
  NO_COLOR=1 "$py" -m rsia_native.smoke "$root/smoke"
else
  source "$HOME/.config/hle/env.sh"
  "$py" -m rsia_native.run "$@"
fi
