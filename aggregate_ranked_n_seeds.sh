#!/bin/bash
# aggregate_ranked_n_seeds.sh
#
# Ranks all seeds by video ROC-AUC, selects the worst (default) or best N,
# then runs the SAME aggregate_results.py / full_report.py already in this
# repo against just that selection. Reuses efficiency.json from the full
# 15-seed run unchanged (efficiency doesn't depend on which seeds you pick).
#
# Usage:
#   ./aggregate_ranked_n_seeds.sh <eval_results_dir> <config_name> <n> <mode: worst|best> [gpu_name]
#
# Example:
#   ./aggregate_ranked_n_seeds.sh runs/ucf_headline/eval_results headline 5 worst

source /home/shared/miniconda/etc/profile.d/conda.sh
conda activate stride
cd "$HOME/WSAL" 

set -euo pipefail

if [ $# -lt 4 ]; then
  echo "usage: $0 <eval_results_dir> <config_name> <n> <mode: worst|best|all> [gpu_name]"
  echo "  (n is ignored when mode=all -- pass any placeholder, e.g. 0)"
  exit 1
fi

EVAL_DIR="$1"
CONFIG_NAME="$2"
N="$3"
MODE="$4"
GPU_NAME="${5:-h100}"

python select_seeds_by_auc.py --eval_dir "$EVAL_DIR" --n "$N" --mode "$MODE"

if [ "$MODE" == "all" ]; then
  OUT_DIR="${EVAL_DIR}/all_seeds"
  FULL_CONFIG="${CONFIG_NAME}_all"
else
  OUT_DIR="${EVAL_DIR}/${MODE}_${N}_seeds"
  FULL_CONFIG="${CONFIG_NAME}_${MODE}${N}"
fi

python aggregate_results.py \
  --in_dir "$OUT_DIR" --config_name "$FULL_CONFIG" \
  --out_md "$OUT_DIR/summary.md" \
  --out_csv "$OUT_DIR/summary.csv"

EFF_SRC="${EVAL_DIR}/efficiency.json"
if [ -f "$EFF_SRC" ]; then
  cp "$EFF_SRC" "$OUT_DIR/efficiency.json"
fi

python full_report.py \
  --eval_dir "$OUT_DIR" --config_name "$FULL_CONFIG" \
  --efficiency_json "$OUT_DIR/efficiency.json" \
  --out_md "$OUT_DIR/full_report.md"

echo ""
echo "=== Listing misclassified video names for each of the selected $N seeds ==="
for f in "$OUT_DIR"/seed_*.json; do
  seed=$(basename "$f" .json | sed 's/seed_//')
  echo ""
  echo "--- seed $seed ---"
  python list_misclassified_videos.py \
    --eval_dir "$EVAL_DIR" \
    --seed "$seed" \
    --out "$OUT_DIR/misclassified_seed_${seed}.txt"
done

echo ""
echo "Done. Results in: $OUT_DIR"
echo "  summary.md / full_report.md"
echo "  misclassified_seed_<N>.txt  for each of the $N selected seeds"