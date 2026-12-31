"""
option.py

Single source of CLI arguments for the whole WSAL port. main_wsal.py,
ucf_video_eval_wsal.py, and efficiency_bench_wsal.py all import
parse_args() from here instead of defining their own ArgumentParser --
no script should build its own parser.

Everything is optional at the parser level (no required=True) since
different entry points need different subsets of these flags -- each
script validates the specific args IT needs right after parsing, with a
clear error naming what's missing, rather than argparse rejecting the
whole command line for a flag an unrelated script doesn't use.

Same flag names as before the consolidation, so existing shell scripts
(run_wsal.sh / aggregate_wsal.sh / etc.) don't need to change.
"""
import argparse


def parse_args():
    p = argparse.ArgumentParser(description="WSAL (shared-list, UCF)")

    # -- paths, shared across scripts --
    p.add_argument("--train_list", type=str, default=None,
                    help="[main_wsal.py] path to UCF_Train.list")
    p.add_argument("--test_list", type=str, default="list/UCF_Test.list",
                    help="[ucf_video_eval_wsal.py] path to UCF_Test.list")
    p.add_argument("--frame_gt", type=str, default="frame_label/gt-ucf.npy",
                    help="[ucf_video_eval_wsal.py] path to gt-ucf.npy")
    p.add_argument("--model_path", type=str, default="models/",
                    help="[main_wsal.py: save dir] [eval/efficiency: load dir]")
    p.add_argument("--output_path", type=str, default=None,
                    help="[main_wsal.py] training outputs dir")
    p.add_argument("--out_dir", type=str, default="eval_results/",
                    help="[ucf_video_eval_wsal.py] eval results output dir")
    p.add_argument("--model_file", type=str, default=None,
                    help="[eval/efficiency] checkpoint filename inside --model_path")
    p.add_argument("--out", type=str, default="efficiency_report.json",
                    help="[efficiency_bench_wsal.py] report output path")

    # -- run identity / reproducibility --
    p.add_argument("--seed", type=int, default=2022)
    p.add_argument("--gpu_id", type=int, default=0,
                    help="[main_wsal.py / ucf_video_eval_wsal.py] CUDA device index, -1 for CPU")
    p.add_argument("--gpu_name", type=str, default=None,
                    help="[efficiency_bench_wsal.py] free-text GPU label for the report")

    # -- training hyperparameters (main_wsal.py) --
    p.add_argument("--batch_size", type=int, default=30, help="WSAL's own default")
    p.add_argument("--max_epoch", type=int, default=38,
                    help="~1000 steps @ ~26 steps/epoch, matched to the other baselines")
    p.add_argument("--lr", type=float, default=0.001, help="WSAL's own default")

    # -- model / feature shape (shared: main_wsal.py, ucf_video_eval_wsal.py, efficiency_bench_wsal.py) --
    p.add_argument("--feat_dim", type=int, default=1024)
    p.add_argument("--seg_length", type=int, default=32)

    # -- eval-only --
    p.add_argument("--default_threshold", type=float, default=0.5)

    # -- efficiency-only --
    p.add_argument("--n_warmup", type=int, default=20)
    p.add_argument("--n_iters", type=int, default=200)

    return p.parse_args()