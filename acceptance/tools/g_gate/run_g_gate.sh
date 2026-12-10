#!/usr/bin/env bash
# C05 entry point: G0 -> G9 one-shot admission gate.
#
# Activates the pinned interpreter / DTK, then hands over to the gate
# orchestrator. All arguments pass straight through:
#   ./run_g_gate.sh --dry-run
#   ./run_g_gate.sh --dry-run --scenario oom
#   ./run_g_gate.sh --stage G0,G1
#   ./run_g_gate.sh                      # real card window only
#
# set -u stays on; the activate script is not sourced under -e.
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../../" && pwd)"

Q4ENV="$REPO/tools/activate_q4env.sh"
if [ ! -f "$Q4ENV" ]; then
  echo "[g_gate] missing $Q4ENV" >&2
  exit 2
fi

set +eu
# shellcheck disable=SC1090
source "$Q4ENV" >/dev/null 2>&1
set +eu

export Q4MAIN="${Q4MAIN:-$REPO}"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"

PY="${Q4PY:-python3}"
if [ ! -x "$PY" ]; then
  echo "[g_gate] interpreter not executable: $PY" >&2
  exit 2
fi

echo "[g_gate] repo=$REPO py=$PY dtk=${Q4DTK:-unset}"
exec "$PY" -m acceptance.tools.g_gate.g_gate --repo "$REPO" "$@"
