#!/usr/bin/env bash
set -euo pipefail
for attempt in 1 2 3; do
  remaining=$(( FCO_DEADLINE - $(date +%s) ))
  if (( remaining < 30 )); then echo "FCO_SOFT_DEADLINE"; exit 75; fi
  limit=$(( remaining < 900 ? remaining : 900 ))
  rc=0
  timeout --signal=TERM --kill-after=10s "$limit" python -u "$RUNNER_TEMP/calibri/fco_worker.py" "$@" || rc=$?
  if [[ "$rc" == 0 ]]; then exit 0; fi
  if [[ "$rc" != 75 && "$rc" != 124 && "$rc" != 137 ]]; then exit "$rc"; fi
  echo "FCO_RETRY $rc $attempt"; sleep 3
done
exit 75
