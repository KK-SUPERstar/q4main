#!/usr/bin/env bash
# C07 entry point: performance collection framework.
#
#   ./run_perf.sh --dry-run
#   ./run_perf.sh --server-url http://127.0.0.1:8001   # real card window
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../../" && pwd)"

Q4ENV="$REPO/tools/activate_q4env.sh"
if [ ! -f "$Q4ENV" ]; then
  echo "[perf] missing $Q4ENV" >&2
  exit 2
fi

set +eu
# shellcheck disable=SC1090
source "$Q4ENV" >/dev/null 2>&1
set +eu

export Q4MAIN="${Q4MAIN:-$REPO}"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"

PY="${Q4PY:-python3}"
exec "$PY" -m acceptance.tools.g_gate.perf_collector --repo "$REPO" "$@"
