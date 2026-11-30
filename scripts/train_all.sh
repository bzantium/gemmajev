#!/bin/bash
# Train the released movement model with one command.
#
# Prepares every dataset, checks the inputs, then runs the five training configs
# in order. Each run starts from the previous one; together they produce the
# checkpoint behind the recordings and the published weights. A finished run
# (one with result.json) is skipped, so the script can be rerun after an
# interruption. Run it from a single-GPU Linux environment after setup.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh

PY=.venv/bin/python
RUNS=(baseline maze-warmup maze-expanded navigation navigation-rehearsal)
# The navigation config writes runs/navigation-v1, the parent named by the rehearsal config.
output_for() { [[ "$1" == navigation ]] && echo runs/navigation-v1 || echo "runs/$1"; }

$PY scripts/prepare_data.py
$PY scripts/prepare_maze_data.py
$PY examples/prepare_mazes.py
$PY scripts/prepare_navigation.py
for run in "${RUNS[@]}"; do
  $PY scripts/check_inputs.py --config "configs/$run.json"
done

for run in "${RUNS[@]}"; do
  out="$(output_for "$run")"
  if [[ -f "$out/result.json" ]]; then
    echo "Skipping $run: $out is complete"
    continue
  fi
  if [[ -e "$out" ]]; then
    echo "$out exists but has no result.json; remove it and rerun." >&2
    exit 1
  fi
  echo "Training $run -> $out"
  $PY scripts/train.py --config "configs/$run.json" --output "$out"
done
echo "Done: runs/navigation-rehearsal is the released movement model."
