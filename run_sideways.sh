#!/bin/bash
# v0.2 sideways fine-tuning: B and A for seeds 0-15 (primary), then S for seeds 0-9 (reference).
# Runs at most MAX_JOBS at a time (default 8) and reports any failed job at the end.
# Usage: MAX_JOBS=8 bash run_sideways.sh
mkdir -p logs_sideways
JOBS=""
for s in $(seq 0 15); do JOBS="$JOBS A:$s B:$s"; done
for s in $(seq 0 9); do JOBS="$JOBS S:$s"; done

declare -A PIDS
for job in $JOBS; do
  g=${job%%:*}; s=${job##*:}
  if [ -f "results_sideways/${g}_seed${s}/finetune/evaluations.npz" ]; then
    echo "skip $g seed $s (already done)"; continue
  fi
  while [ "$(jobs -rp | wc -l)" -ge "${MAX_JOBS:-8}" ]; do sleep 30; done
  python finetune_sideways.py --group "$g" --seed "$s" > "logs_sideways/${g}_seed${s}.log" 2>&1 &
  PIDS[$job]=$!
  echo "start $g seed $s ($(date +%H:%M))"
done

FAILED=""
for job in "${!PIDS[@]}"; do
  wait "${PIDS[$job]}" || FAILED="$FAILED $job"
done
if [ -z "$FAILED" ]; then echo "all done ($(date +%H:%M))"; else echo "FAILED:$FAILED"; fi
