#!/usr/bin/env bash
# Single entry point for the gfx936 dual-card acceptance suite.
#
# Activates the pinned interpreter and DTK, then hands over to the runner. Any
# argument is passed straight through, so:
#   ./run_acceptance.sh --list
#   ./run_acceptance.sh --stage G0,G1
#   ./run_acceptance.sh --from G5 --resume
#
# set -u stays on for our own code; set -e is deliberately left off around the
# activate script because it is not written to be sourced under -e.
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"

Q4ENV="$REPO/tools/activate_q4env.sh"
if [ ! -f "$Q4ENV" ]; then
  echo "[run_acceptance] missing $Q4ENV" >&2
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
  echo "[run_acceptance] interpreter not executable: $PY" >&2
  exit 2
fi

echo "[run_acceptance] repo=$REPO"
echo "[run_acceptance] py=$PY"
echo "[run_acceptance] dtk=${Q4DTK:-unset}"

exec "$PY" -m acceptance.g0g9.runner --repo "$REPO" "$@"
