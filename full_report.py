"""
full_report.py

Pulls together everything ucf_video_eval.py (per seed) and efficiency_bench.py
already computed into ONE markdown report for a single config, covering the
full checklist: accuracy/ROC-AUC/PR-AUC (mean+-std+best), confusion matrix,
precision/recall/F1, Youden's J operating point + its own confusion matrix,
per-category FN breakdown (pooled across seeds), and the efficiency block.

This does NOT compute a baseline-vs-headline FN reduction -- that's
fn_reduction_report.py, which needs two configs. This is the single-config
"here is everything about this model" report.

Usage:
    python full_report.py \
        --eval_dir runs/ucf_headline/eval_results/ \
        --config_name "STRIDE-headline" \
        --efficiency_json runs/ucf_headline/eval_results/efficiency.json \
        --out_md runs/ucf_headline/eval_results/full_report.md
"""
import argparse
import glob
import json
import os

from video_metrics import mean_std


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--eval_dir", type=str, required=True)
    p.add_argument("--config_name", type=str, required=True)
    p.add_argument("--efficiency_json", type=str, default=None)
    p.add_argument("--out_md", type=str, default="full_report.md")
    return p.parse_args()


def load_seeds(eval_dir):
    files = sorted(glob.glob(os.path.join(eval_dir, "seed_*.json")))
    if not files:
        raise FileNotFoundError(f"No seed_*.json in {eval_dir}")
    return [json.load(open(f)) for f in files]


def confusion_stats(results, key):
    out = {}
    for field in ["TP", "TN", "FP", "FN"]:
        out[field] = mean_std([r["video_level"][key][field] for r in results])
    # pooled (sum) totals, useful alongside the per-seed mean+-std
    out["pooled"] = {f: sum(r["video_level"][key][f] for r in results) for f in ["TP", "TN", "FP", "FN"]}
    return out


def classification_stats(results, key):
    out = {}
    for field in ["accuracy", "precision", "recall", "f1"]:
        out[field] = mean_std([r["video_level"][key][field] for r in results])
    return out


def pooled_per_category_fn(results, key):
    from collections import defaultdict
    pooled = defaultdict(lambda: {"FN": 0, "total": 0})
    for r in results:
        for cat, stats in r["per_category_fn"][key].items():
            pooled[cat]["FN"] += stats["FN"]
            pooled[cat]["total"] += stats["total_anomalous_videos"]
    out = {}
    for cat, s in pooled.items():
        out[cat] = {"FN": s["FN"], "total": s["total"],
                     "FN_rate": s["FN"] / s["total"] if s["total"] else float("nan")}
    return out


def fmt(ms, pct=True):
    scale = 100 if pct else 1
    return f"{ms['mean']*scale:.2f} ± {ms['std']*scale:.2f} (best {ms['best']*scale:.2f})"


def main():
    args = parse_args()
    results = load_seeds(args.eval_dir)
    n = len(results)

    roc = mean_std([r["frame_level"]["roc_auc"] for r in results])
    pr = mean_std([r["frame_level"]["pr_auc"] for r in results])
    youden_thr = mean_std([r["youden"]["threshold"] for r in results])
    youden_j = mean_std([r["youden"]["J"] for r in results])

    conf_05 = confusion_stats(results, "threshold_0.5")
    cls_05 = classification_stats(results, "threshold_0.5")
    conf_y = confusion_stats(results, "threshold_youden")
    cls_y = classification_stats(results, "threshold_youden")

    fn_05 = pooled_per_category_fn(results, "threshold_0.5")
    fn_y = pooled_per_category_fn(results, "threshold_youden")

    lines = []
    lines.append(f"# {args.config_name} -- full evaluation report ({n} seeds)\n")

    lines.append("## Frame-level (items 2-3)\n")
    lines.append(f"- ROC-AUC: {fmt(roc)}\n- PR-AUC: {fmt(pr)}\n")

    lines.append("## Video-level @ threshold 0.5 (items 1, 4-6)\n")
    lines.append(f"- Accuracy: {fmt(cls_05['accuracy'])}")
    lines.append(f"- Precision: {fmt(cls_05['precision'])}")
    lines.append(f"- Recall: {fmt(cls_05['recall'])}")
    lines.append(f"- F1: {fmt(cls_05['f1'])}\n")
    lines.append("**Confusion matrix** (per-seed mean±std; pooled = summed across all seeds)\n")
    lines.append("| | mean±std | pooled |\n|---|---|---|")
    for field in ["TP", "TN", "FP", "FN"]:
        lines.append(f"| {field} | {conf_05[field]['mean']:.1f} ± {conf_05[field]['std']:.1f} | {conf_05['pooled'][field]} |")
    lines.append("")

    lines.append("## Youden's J operating point (item 7)\n")
    lines.append(f"- Threshold: {youden_thr['mean']:.4f} ± {youden_thr['std']:.4f}")
    lines.append(f"- J statistic: {youden_j['mean']:.4f} ± {youden_j['std']:.4f}\n")
    lines.append(f"- Accuracy @ Youden: {fmt(cls_y['accuracy'])}")
    lines.append(f"- Precision @ Youden: {fmt(cls_y['precision'])}")
    lines.append(f"- Recall @ Youden: {fmt(cls_y['recall'])}")
    lines.append(f"- F1 @ Youden: {fmt(cls_y['f1'])}\n")
    lines.append("**Confusion matrix @ Youden**\n")
    lines.append("| | mean±std | pooled |\n|---|---|---|")
    for field in ["TP", "TN", "FP", "FN"]:
        lines.append(f"| {field} | {conf_y[field]['mean']:.1f} ± {conf_y[field]['std']:.1f} | {conf_y['pooled'][field]} |")
    lines.append("")

    lines.append("## Per-category FN breakdown, threshold 0.5 (item 7, pooled across seeds)\n")
    lines.append("| Category | FN / total anomalous videos | FN rate |\n|---|---|---|")
    for cat in sorted(fn_05, key=lambda c: -fn_05[c]["FN_rate"]):
        s = fn_05[cat]
        lines.append(f"| {cat} | {s['FN']}/{s['total']} | {s['FN_rate']*100:.1f}% |")
    lines.append("")

    lines.append("## Per-category FN breakdown, Youden threshold (pooled across seeds)\n")
    lines.append("| Category | FN / total anomalous videos | FN rate |\n|---|---|---|")
    for cat in sorted(fn_y, key=lambda c: -fn_y[c]["FN_rate"]):
        s = fn_y[cat]
        lines.append(f"| {cat} | {s['FN']}/{s['total']} | {s['FN_rate']*100:.1f}% |")
    lines.append("")

    if args.efficiency_json and os.path.isfile(args.efficiency_json):
        eff = json.load(open(args.efficiency_json))
        lines.append("## Efficiency (items 8-14)\n")
        lines.append(f"- GPU: {eff.get('gpu')}")
        lines.append(f"- Params: {eff.get('params_M'):.2f} M")
        gflops = eff.get('gflops_mult_adds')
        lines.append(f"- GFLOPs (mult-adds): {gflops:.4f}" if gflops is not None else "- GFLOPs: unavailable")
        lines.append(f"- Model size: {eff.get('model_size_MB'):.2f} MB")
        lat = eff.get("latency_ms_batch1", {})
        lines.append(f"- Latency (batch=1): {lat.get('mean_ms'):.3f} ± {lat.get('std_ms'):.3f} ms "
                      f"(median {lat.get('median_ms'):.3f} ms, n={lat.get('n_iters')})")
        lines.append(f"- Throughput: {eff.get('throughput_videos_per_sec'):.1f} videos/sec")
        lines.append(f"- Peak GPU memory: {eff.get('peak_gpu_memory_MB'):.2f} MB")
        lines.append("")
    else:
        lines.append("## Efficiency (items 8-14)\n\n*No --efficiency_json provided or file not found.*\n")

    report = "\n".join(lines)
    with open(args.out_md, "w") as f:
        f.write(report)
    print(report)
    print(f"\nWrote {args.out_md}")


if __name__ == "__main__":
    main()