#!/bin/bash
# Usage:  ./submit_wsal.sh <config_name>
#   e.g.  ./submit_wsal.sh headline
set -euo pipefail

if [ $# -lt 1 ]; then
  echo "usage: $0 <config_name>"
  exit 1
fi

CONFIG_NAME="$1"
PROJECT="$HOME/WSAL"   # <-- adjust if your WSAL repo lives elsewhere
RUNDIR="$PROJECT/runs/wsal_${CONFIG_NAME}"
mkdir -p "$RUNDIR"/{models,outputs,eval_results}

echo "Submitting config '$CONFIG_NAME' -> $RUNDIR/"
JOBID=$(sbatch --parsable \
  --job-name="wsal_${CONFIG_NAME}" \
  --export=ALL,CONFIG_NAME="${CONFIG_NAME}",RUNDIR="${RUNDIR}" \
  --output="${RUNDIR}/wsal_%A_%a.out" \
  --error="${RUNDIR}/wsal_%A_%a.err" \
  run_wsal.sh)

echo "Submitted array job $JOBID (15 tasks: train + eval per seed)"
echo "Check with: squeue -j $JOBID"
echo "Once finished, aggregate with:"
echo "  ./submit_aggregate_wsal.sh ${CONFIG_NAME} \"<gpu_name>\" --after $JOBID"