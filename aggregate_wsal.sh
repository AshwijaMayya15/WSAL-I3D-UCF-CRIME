#!/bin/bash
#SBATCH --job-name=wsal_aggregate
#SBATCH --partition=h100
#SBATCH --qos=mtech
#SBATCH --gres=gpu:ugpg_3g47gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00

# Launch via:  ./submit_aggregate_wsal.sh <config_name> [gpu_name]
# aggregate_results.py / video_metrics.py / full_report.py must be the
# SAME already-fixed copies used by URDMU/BNWVAD/MGFN -- copy them into
# $HOME/WSAL, do NOT rewrite. Diff-check before trusting the aggregate:
#   diff $HOME/URDMU/aggregate_results.py $HOME/WSAL/aggregate_results.py
#   diff $HOME/URDMU/video_metrics.py $HOME/WSAL/video_metrics.py

echo "config=$CONFIG_NAME  rundir=$RUNDIR  gpu_name=$GPU_NAME  job=$SLURM_JOB_ID  node=$(hostname)  $(date)"

source /home/shared/miniconda/etc/profile.d/conda.sh
conda activate stride
cd "$HOME/WSAL"   # <-- adjust if your WSAL repo lives elsewhere

N_SEEDS=$(ls "$RUNDIR"/eval_results/seed_*.json 2>/dev/null | wc -l)
echo "found $N_SEEDS seed result files in $RUNDIR/eval_results/"
if [ "$N_SEEDS" -lt 15 ]; then
  echo "WARNING: expected 15 seed_*.json files, found $N_SEEDS."
fi

python aggregate_results.py \
  --in_dir "$RUNDIR/eval_results/" --config_name "$CONFIG_NAME" \
  --out_md "$RUNDIR/eval_results/summary.md" \
  --out_csv "$RUNDIR/eval_results/summary.csv"

CKPT="$RUNDIR/models/ucf_trans_0.pkl"
if [ -f "$CKPT" ]; then
  python efficiency_bench_wsal.py \
    --model_path "$RUNDIR/models/" --model_file "ucf_trans_0.pkl" \
    --gpu_name "${GPU_NAME:-h100}" \
    --out "$RUNDIR/eval_results/efficiency.json"
else
  echo "WARNING: $CKPT not found -- skipping efficiency_bench_wsal.py"
fi

python full_report.py \
  --eval_dir "$RUNDIR/eval_results/" --config_name "$CONFIG_NAME" \
  --efficiency_json "$RUNDIR/eval_results/efficiency.json" \
  --out_md "$RUNDIR/eval_results/full_report.md"

echo "aggregate job finished: $(date)"