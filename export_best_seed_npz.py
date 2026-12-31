"""
export_best_seed_npz.py

Finds the best seed (highest video-level ROC-AUC) in an eval_results
dir and copies its .npz into a shared "roc_export" collection, renamed
to <model_name>.npz -- run this once per model, in that model's own
repo/machine. The small exported files can then be gathered together
(scp/copy/zip) even across different machines (server + Windows), since
they're tiny -- just video_labels/video_scores/names, not features.

Usage:
    python export_best_seed_npz.py \
        --eval_dir runs/ucf_headline/eval_results \
        --model_name UR-DMU \
        --out_dir roc_export
"""
import argparse
import glob
import json
import os
import shutil


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--eval_dir", required=True)
    p.add_argument("--model_name", required=True, help="label used in the combined ROC plot's legend")
    p.add_argument("--out_dir", default="roc_export")
    return p.parse_args()


def main():
    args = parse_args()
    files = sorted(glob.glob(os.path.join(args.eval_dir, "seed_*.json")))
    assert files, f"no seed_*.json found in {args.eval_dir}"

    rows = []
    for f in files:
        with open(f) as fh:
            r = json.load(fh)
        rows.append((r["seed"], r["video_level"]["roc_auc"]))
    rows.sort(key=lambda x: -x[1])  # descending -- best first
    best_seed, best_auc = rows[0]

    src_npz = os.path.join(args.eval_dir, f"seed_{best_seed}.npz")
    os.makedirs(args.out_dir, exist_ok=True)
    dst_npz = os.path.join(args.out_dir, f"{args.model_name}.npz")
    shutil.copy(src_npz, dst_npz)

    print(f"Best seed: {best_seed}  (video ROC-AUC {best_auc*100:.2f})")
    print(f"Exported: {src_npz} -> {dst_npz}")


if __name__ == "__main__":
    main()