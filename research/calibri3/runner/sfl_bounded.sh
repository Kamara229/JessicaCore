#!/usr/bin/env bash
# Retry infrastructure interruptions only; assertions and scientific errors fail closed.
set -euo pipefail
for attempt in 1 2 3; do
  remaining=$(( SFL_DEADLINE - $(date +%s) ))
  if (( remaining < 30 )); then echo "RESEARCH_BUDGET_EXHAUSTED"; exit 75; fi
  limit=$(( remaining < 480 ? remaining : 480 ))
  rc=0
  timeout --signal=TERM --kill-after=10s "$limit" python -u "$RUNNER_TEMP/calibri/sfl_attest.py" "$@" || rc=$?
  if [[ "$rc" == 0 ]]; then exit 0; fi
  if [[ "$rc" != 75 && "$rc" != 124 && "$rc" != 137 ]]; then
    echo "NON_RETRYABLE_FAILURE $rc"; exit "$rc"
  fi
  echo "RETRYABLE_INTERRUPTION $rc attempt $attempt; resume atomic batches"
  sleep 3
done
exit 75
