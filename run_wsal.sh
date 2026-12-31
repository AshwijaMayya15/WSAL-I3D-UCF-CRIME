#!/bin/bash
#SBATCH --job-name=wsal_seed
#SBATCH --partition=h100
#SBATCH --qos=mtech
#SBATCH --gres=gpu:ugpg_3g47gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --array=0-14

# Launch via:  ./submit_wsal.sh <config_name>
# Mirrors run_bnwvad.sh / run_mgfn.sh's structure. WSAL has no mid-training
# checkpoint selection natively (unlike UR-DMU/BN-WVAD/MGFN) -- main_wsal.py
# just saves the final epoch's weights, matching the original Train.py's
# own design (no best-AUC tracking during training).
#
# --max_epoch 38 x ~26 steps/epoch (batch_size=30, min(810,800)//30) ~= 1000
# steps, matched to the other three baselines' step budget.

SEEDS=(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14)
SEED="${SEEDS[$SLURM_ARRAY_TASK_ID]}"

echo "config=$CONFIG_NAME  rundir=$RUNDIR  seed=$SEED  job=$SLURM_JOB_ID  task=$SLURM_ARRAY_TASK_ID  node=$(hostname)  $(date)"
nvidia-smi

source /home/shared/miniconda/etc/profile.d/conda.sh
conda activate stride
cd "$HOME/WSAL"   # <-- adjust if your WSAL repo lives elsewhere

python main_wsal.py \
  --train_list list/UCF_Train.list \
  --model_path "$RUNDIR/models/" \
  --output_path "$RUNDIR/outputs/" \
  --seed "$SEED" \
  --max_epoch 38 \
  --batch_size 30

echo "training for seed=$SEED finished: $(date) -- starting eval"

CKPT="$RUNDIR/models/ucf_trans_${SEED}.pkl"
if [ ! -f "$CKPT" ]; then
  echo "ERROR: $CKPT does not exist -- training never completed for this seed."
  exit 1
fi

python ucf_video_eval_wsal.py \
  --model_path "$RUNDIR/models/" \
  --model_file "ucf_trans_${SEED}.pkl" \
  --test_list list/UCF_Test.list \
  --frame_gt frame_label/gt-ucf.npy \
  --seed "$SEED" \
  --out_dir "$RUNDIR/eval_results/"

echo "task $SLURM_ARRAY_TASK_ID (seed=$SEED) fully finished (train+eval): $(date)"