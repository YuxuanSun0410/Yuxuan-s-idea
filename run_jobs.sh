#!/bin/bash
# Run several training jobs in parallel and report any that fail.
# Usage: ./run_jobs.sh "A B" "0 1 2"        (groups, seeds)
#        MAX_JOBS=4 ./run_jobs.sh "B" "0 1 2 3"
# Results go to new_results/ so the released results/ are never overwritten.

GRPS=${1:-"A B"}
SEEDS=${2:-"0"}
MAX_JOBS=${MAX_JOBS:-3}
OUT=${OUT:-new_results}
mkdir -p logs "$OUT"

declare -A PIDS
for g in $GRPS; do
  for s in $SEEDS; do
    if [ -e "$OUT/${g}_seed${s}" ]; then
      echo "skip ${g}_seed${s}: $OUT/${g}_seed${s} already exists"
      continue
    fi
    while [ "$(jobs -rp | wc -l)" -ge "$MAX_JOBS" ]; do sleep 30; done
    python train.py --group "$g" --seed "$s" --out "$OUT" > "logs/${g}_seed${s}.log" 2>&1 &
    PIDS["${g}_seed${s}"]=$!
    echo "started ${g}_seed${s}"
  done
done

FAILED=0
for run in "${!PIDS[@]}"; do
  if wait "${PIDS[$run]}"; then
    echo "done   $run"
  else
    echo "FAILED $run (see logs/$run.log)"
    FAILED=1
  fi
done
[ "$FAILED" -eq 0 ] && echo "all jobs finished successfully" || echo "some jobs failed"
exit $FAILED
