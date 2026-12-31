"""
list_misclassified_videos.py

Names the actual videos behind the FN counts, grouped by category -- the
per_category_fn() in video_metrics.py only gives totals, this reads the
raw per-video arrays saved in each seed's .npz and lists which specific
videos were missed. FN only (not FP).

Reports FN at BOTH threshold 0.5 AND this seed's own Youden threshold,
side by side -- 0.5 sometimes isn't a meaningful cutoff for models with
unbounded/uncalibrated scores (e.g. BN-WVAD's mahalanobis x sigmoid), so
seeing both together avoids drawing conclusions from whichever one
happens not to make sense for a given model.

Misclassification is inherently per-seed (different seeds get different
videos wrong), so this operates on ONE seed at a time. If --seed isn't
given, it auto-picks the MEDIAN-ROC seed among all available -- the same
convention used elsewhere in this project for reporting a single
representative operating point.

Usage:
    python list_misclassified_videos.py --eval_dir runs/ucf_headline/eval_results
    python list_misclassified_videos.py --eval_dir runs/ucf_headline/eval_results --seed 7
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--eval_dir", required=True)
    p.add_argument("--seed", type=int, default=None,
                    help="which seed to inspect; default = median-ROC seed among all found")
    p.add_argument("--out", type=str, default=None,
                    help="optional path to also save the listing as text")
    return p.parse_args()


def pick_median_seed(eval_dir):
    files = sorted(glob.glob(os.path.join(eval_dir, "seed_*.json")))
    assert files, f"no seed_*.json found in {eval_dir}"
    rows = []
    for f in files:
        with open(f) as fh:
            r = json.load(fh)
        rows.append((r["seed"], r["video_level"]["roc_auc"]))
    rows.sort(key=lambda x: x[1])
    return rows[len(rows) // 2][0]


def fn_section(title, names, categories, labels, scores, threshold):
    pred = (scores > threshold).astype(int)
    fn_mask = (labels == 1) & (pred == 0)

    lines = [f"=== {title} -- FALSE NEGATIVES (anomalous videos missed) ===",
             f"FN count: {fn_mask.sum()}"]

    fn_by_cat = defaultdict(list)
    for n, c, s in zip(names[fn_mask], categories[fn_mask], scores[fn_mask]):
        fn_by_cat[c].append((n, s))

    if not fn_by_cat:
        lines.append("  (none)")
        return lines

    for cat in sorted(fn_by_cat):
        vids = sorted(fn_by_cat[cat], key=lambda x: x[1])  # lowest score first
        lines.append(f"\n{cat} ({len(vids)} missed):")
        for name, score in vids:
            lines.append(f"    {name}   (score={score:.4f})")
    return lines


def main():
    args = parse_args()
    seed = args.seed if args.seed is not None else pick_median_seed(args.eval_dir)

    json_path = os.path.join(args.eval_dir, f"seed_{seed}.json")
    npz_path = os.path.join(args.eval_dir, f"seed_{seed}.npz")
    assert os.path.exists(json_path) and os.path.exists(npz_path), \
        f"missing seed_{seed}.json/.npz in {args.eval_dir}"

    with open(json_path) as f:
        result = json.load(f)
    data = np.load(npz_path, allow_pickle=True)

    names = data["names"]
    categories = data["categories"]
    labels = data["video_labels"]
    scores = data["video_scores"]
    youden_thr = result["youden"]["threshold"]

    lines = []
    lines.append(f"Seed {seed} (video ROC-AUC {result['video_level']['roc_auc']*100:.2f})")
    lines.append("")
    lines += fn_section("THRESHOLD 0.5", names, categories, labels, scores, 0.5)
    lines.append("")
    lines += fn_section(f"YOUDEN THRESHOLD ({youden_thr:.4f})", names, categories, labels, scores, youden_thr)

    output = "\n".join(lines)
    print(output)

    if args.out:
        with open(args.out, "w") as f:
            f.write(output)
        print(f"\nSaved to: {args.out}")


if __name__ == "__main__":
    main()



if __name__ == "__main__":
    main()