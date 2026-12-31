"""
aggregate_results.py

Combine the per-seed JSON files produced by ucf_video_eval.py (one file per
seed, e.g. eval_results/seed_0.json ... seed_14.json for a 15-seed run) into
the mean +- std / best summary tables you need for the paper/report.

Usage:
    python aggregate_results.py --in_dir eval_results/ --config_name "STRIDE-headline" \
        --out_md eval_results/summary.md --out_csv eval_results/summary.csv

Run it once per config (e.g. once for your headline config, once per
baseline) — pass a different --in_dir / --config_name each time, then
concatenate the resulting markdown/CSV yourself, or just re-run with
--append to build one running file across configs.
"""
import argparse
import glob
import json
import os
import csv

from video_metrics import mean_std


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--in_dir", type=str, required=True,
                    help="directory containing seed_*.json from ucf_video_eval.py")
    p.add_argument("--config_name", type=str, required=True,
                    help="label for this config/model, e.g. 'STRIDE (headline)'")
    p.add_argument("--out_md", type=str, default="summary.md")
    p.add_argument("--out_csv", type=str, default="summary.csv")
    p.add_argument("--append", action="store_true",
                    help="append to existing out_md/out_csv instead of overwriting")
    return p.parse_args()


def load_seed_results(in_dir):
    files = sorted(glob.glob(os.path.join(in_dir, "seed_*.json")))
    if not files:
        raise FileNotFoundError(f"No seed_*.json files found in {in_dir}")
    results = []
    for f in files:
        with open(f) as fh:
            results.append(json.load(fh))
    return results


def aggregate(results):
    roc = [r["video_level"]["roc_auc"] for r in results]
    pr = [r["video_level"]["pr_auc"] for r in results]
    acc5 = [r["video_level"]["threshold_0.5"]["accuracy"] for r in results]
    prec5 = [r["video_level"]["threshold_0.5"]["precision"] for r in results]
    rec5 = [r["video_level"]["threshold_0.5"]["recall"] for r in results]
    f1_5 = [r["video_level"]["threshold_0.5"]["f1"] for r in results]

    # Sum raw confusion counts across seeds at threshold 0.5 (useful for a
    # pooled confusion matrix in addition to the per-seed mean+-std).
    tp = sum(r["video_level"]["threshold_0.5"]["TP"] for r in results)
    tn = sum(r["video_level"]["threshold_0.5"]["TN"] for r in results)
    fp = sum(r["video_level"]["threshold_0.5"]["FP"] for r in results)
    fn = sum(r["video_level"]["threshold_0.5"]["FN"] for r in results)

    return {
        "roc_auc": mean_std(roc),
        "pr_auc": mean_std(pr),
        "accuracy": mean_std(acc5),
        "precision": mean_std(prec5),
        "recall": mean_std(rec5),
        "f1": mean_std(f1_5),
        "pooled_confusion_@0.5": {"TP": tp, "TN": tn, "FP": fp, "FN": fn},
        "n_seeds": len(results),
    }


def fmt(ms):
    return f"{ms['mean']*100:.2f} ± {ms['std']*100:.2f} (best {ms['best']*100:.2f})"


def write_outputs(config_name, agg, out_md, out_csv, append):
    md_mode = "a" if append and os.path.exists(out_md) else "w"
    with open(out_md, md_mode) as f:
        if md_mode == "w":
            f.write("| Config | ROC-AUC | PR-AUC | Accuracy | Precision | Recall | F1 | N seeds |\n")
            f.write("|---|---|---|---|---|---|---|---|\n")
        f.write(
            f"| {config_name} | {fmt(agg['roc_auc'])} | {fmt(agg['pr_auc'])} | "
            f"{fmt(agg['accuracy'])} | {fmt(agg['precision'])} | {fmt(agg['recall'])} | "
            f"{fmt(agg['f1'])} | {agg['n_seeds']} |\n"
        )

    csv_mode = "a" if append and os.path.exists(out_csv) else "w"
    write_header = not (append and os.path.exists(out_csv))
    with open(out_csv, csv_mode, newline="") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(["config", "metric", "mean", "std", "best", "n_seeds"])
        for key in ["roc_auc", "pr_auc", "accuracy", "precision", "recall", "f1"]:
            m = agg[key]
            w.writerow([config_name, key, m["mean"], m["std"], m["best"], m["n"]])
        c = agg["pooled_confusion_@0.5"]
        w.writerow([config_name, "pooled_TP", c["TP"], "", "", agg["n_seeds"]])
        w.writerow([config_name, "pooled_TN", c["TN"], "", "", agg["n_seeds"]])
        w.writerow([config_name, "pooled_FP", c["FP"], "", "", agg["n_seeds"]])
        w.writerow([config_name, "pooled_FN", c["FN"], "", "", agg["n_seeds"]])


def main():
    args = parse_args()
    results = load_seed_results(args.in_dir)
    agg = aggregate(results)
    write_outputs(args.config_name, agg, args.out_md, args.out_csv, args.append)
    print(json.dumps({args.config_name: agg}, indent=2))
    print(f"\nWrote {args.out_md} and {args.out_csv}")


if __name__ == "__main__":
    main()

