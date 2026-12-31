"""
select_seeds_by_auc.py

Reads every seed_*.json in an eval_results dir, ranks by video-level
ROC-AUC, and symlinks the selected N (worst by default -- lowest AUC
first, i.e. "one is the least, next is slightly greater than the least")
into a subdirectory for aggregation with the existing aggregate_results.py.

Prints the full ranked table so you can see exactly which seeds were
picked and where they sit relative to each other, plus the min/max/mean
within the selected group -- "best AUC among the selected 5" is just the
max of that printed table.

Usage:
    python select_seeds_by_auc.py --eval_dir runs/ucf_headline/eval_results --n 5 --mode worst
    python select_seeds_by_auc.py --eval_dir runs/ucf_headline/eval_results --n 5 --mode best
"""
import argparse
import json
import os
import glob


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--eval_dir", required=True)
    p.add_argument("--n", type=int, default=5)
    p.add_argument("--mode", choices=["worst", "best", "all"], default="worst")
    return p.parse_args()


def main():
    args = parse_args()
    files = sorted(glob.glob(os.path.join(args.eval_dir, "seed_*.json")))
    assert files, f"no seed_*.json found in {args.eval_dir}"

    rows = []
    for f in files:
        with open(f) as fh:
            r = json.load(fh)
        seed = r["seed"]
        roc = r["video_level"]["roc_auc"]
        pr = r["video_level"]["pr_auc"]
        rows.append((seed, roc, pr, f))

    rows.sort(key=lambda x: x[1])  # ascending by ROC-AUC -- worst first

    print(f"All {len(rows)} seeds, ranked by video ROC-AUC (ascending):")
    print(f"{'rank':<6}{'seed':<8}{'roc_auc':>10}{'pr_auc':>10}")
    for i, (seed, roc, pr, _) in enumerate(rows):
        print(f"{i:<6}{seed:<8}{roc*100:>10.2f}{pr*100:>10.2f}")

    if args.mode == "all":
        selected = rows
    else:
        selected = rows[:args.n] if args.mode == "worst" else rows[-args.n:]
    selected_sorted = sorted(selected, key=lambda x: x[1])

    label = "all" if args.mode == "all" else f"{args.mode} {args.n}"
    print(f"\nSelected {label} seeds:")
    print(f"{'seed':<8}{'roc_auc':>10}{'pr_auc':>10}")
    for seed, roc, pr, _ in selected_sorted:
        print(f"{seed:<8}{roc*100:>10.2f}{pr*100:>10.2f}")

    rocs = [r[1] for r in selected]
    print(f"\nWithin selected {'(all)' if args.mode == 'all' else args.n}:")
    print(f"  min roc_auc: {min(rocs)*100:.2f}  (worst of the selected)")
    print(f"  max roc_auc: {max(rocs)*100:.2f}  (best of the selected)")
    print(f"  mean: {sum(rocs)/len(rocs)*100:.2f}")

    out_dir = os.path.join(args.eval_dir, "all_seeds" if args.mode == "all" else f"{args.mode}_{args.n}_seeds")
    os.makedirs(out_dir, exist_ok=True)
    for seed, roc, pr, src in selected:
        link = os.path.join(out_dir, f"seed_{seed}.json")
        if os.path.lexists(link):
            os.remove(link)
        os.symlink(os.path.abspath(src), link)

    print(f"\nSymlinked {len(selected)} seed files into: {out_dir}")
    config_suffix = "all" if args.mode == "all" else f"{args.mode}{args.n}"
    print(f"Next: python aggregate_results.py --in_dir {out_dir} --config_name <name>_{config_suffix} "
          f"--out_md {out_dir}/summary.md --out_csv {out_dir}/summary.csv")


if __name__ == "__main__":
    main()