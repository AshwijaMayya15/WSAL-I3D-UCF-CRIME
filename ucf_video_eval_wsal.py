"""
ucf_video_eval_wsal.py

WSAL equivalent of ucf_video_eval.py / _bnwvad.py / _mgfn.py. Same JSON
schema -- reuses the already-fixed aggregate_results.py/video_metrics.py
unmodified.

Key differences from the original Test.py:
  - Ground truth comes from frame_label/gt-ucf.npy (shared, already
    validated), NOT from counting extracted JPG frames on disk (the
    original's get_gts() glob's a JPG folder we don't have).
  - Per-video score = max over the model's per-segment (dynamic+semantic)/2
    score, matching the "max snippet score -> video score" convention
    used across UR-DMU/BN-WVAD/MGFN, replacing the original's frame-level
    ratio-interpolation evaluate_result_ucf().
  - model.val()/Self_att/Score_pred are dead code in the original (never
    called from HOE_model.forward()) -- not used here either.

Usage:
    python ucf_video_eval_wsal.py \
        --model_path runs/wsal_headline/models/ --model_file ucf_trans_2022.pkl \
        --test_list list/UCF_Test.list --frame_gt frame_label/gt-ucf.npy \
        --seed 2022 --out_dir runs/wsal_headline/eval_results/
"""
import json
import os

import numpy as np
import torch

from models import HOE_model
from dataset_wsal import WSAL_Test
from option import parse_args
from video_metrics import (
    frame_level_auc, youden_threshold, classification_metrics,
    per_category_fn, video_category,
)


@torch.no_grad()
def run_inference(net, test_loader, frame_gt_path, device):
    frame_gt = np.load(frame_gt_path)
    frame_predict = None
    names, labels, scores = [], [], []

    net.eval()
    for feat, label, name, true_len in test_loader:
        name = name[0]
        true_len = int(true_len.item())
        feat = feat.to(device)                    # (1, 32, 1024)
        se_score, fea = net(feat)                  # se_score: (1,32,1), fea: (1,32,128)

        se = se_score.squeeze()                     # (32,)
        ano_cos = torch.cosine_similarity(fea[0, :-1], fea[0, 1:], dim=1)
        dy = torch.zeros_like(se)
        dy[:-1] += 1 - ano_cos
        dy[1:] += 1 - ano_cos
        dy[1:-1] /= 2

        per_segment = ((se + dy) / 2).cpu().numpy()  # (32,) combined score

        names.append(name)
        labels.append(float(label.item()))
        scores.append(float(per_segment.max()))

        # WSAL always pools to 32 segments regardless of video length -- unlike
        # the fixed-16-frame-stride pipelines (UR-DMU/BN-WVAD/MGFN), segment
        # count here carries no information about the video's real length.
        # Reconstruct frame-level scores via the SAME ratio-based interpolation
        # as the original Test.py's evaluate_result_ucf(), stretching 32
        # values to this video's true_len (matches generate_gt.py's per-video
        # frame count exactly) instead of a fixed x16 repeat.
        cur_ans = np.zeros(true_len, dtype=np.float32)
        ratio = true_len / len(per_segment)
        for i in range(len(per_segment)):
            b = int(i * ratio + 0.5)
            e = int((i + 1) * ratio + 0.5)
            cur_ans[b:e] = per_segment[i]

        frame_predict = cur_ans if frame_predict is None else np.concatenate([frame_predict, cur_ans])

    assert len(frame_gt) == len(frame_predict), (
        f"frame_gt len={len(frame_gt)} vs frame_predict len={len(frame_predict)} "
        f"-- mismatch means gt/feature pipeline disagree, investigate before trusting results"
    )

    return frame_gt, frame_predict, names, np.array(labels), np.array(scores)


def main():
    args = parse_args()
    if not args.model_file:
        raise ValueError("ucf_video_eval_wsal.py requires --model_file")
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(f'cuda:{args.gpu_id}' if args.gpu_id != -1 and torch.cuda.is_available() else 'cpu')

    net = HOE_model(nfeat=args.feat_dim, nclass=1).to(device)
    ckpt_path = os.path.join(args.model_path, args.model_file)
    net.load_state_dict(torch.load(ckpt_path, map_location=device))

    test_loader = torch.utils.data.DataLoader(
        WSAL_Test(args.test_list), batch_size=1, shuffle=False, num_workers=0)

    frame_gt, frame_predict, names, video_labels, video_scores = run_inference(
        net, test_loader, args.frame_gt, device)

    fl = frame_level_auc(frame_gt, frame_predict)
    vl = frame_level_auc(video_labels, video_scores)
    thr_youden, j_stat = youden_threshold(fl["fpr"], fl["tpr"], fl["roc_thresholds"])

    categories = np.array([video_category(n) for n in names])
    pred_default = (video_scores > args.default_threshold).astype(int)
    pred_youden = (video_scores > thr_youden).astype(int)

    metrics_default = classification_metrics(video_labels, pred_default)
    metrics_youden = classification_metrics(video_labels, pred_youden)

    fn_default = per_category_fn(names, categories, video_labels, pred_default)
    fn_youden = per_category_fn(names, categories, video_labels, pred_youden)

    result = {
        "seed": args.seed,
        "model_file": args.model_file,
        "frame_level": {"roc_auc": fl["roc_auc"], "pr_auc": fl["pr_auc"]},
        "youden": {"threshold": thr_youden, "J": j_stat},
        "video_level": {
            "roc_auc": vl["roc_auc"],
            "pr_auc": vl["pr_auc"],
            "threshold_0.5": metrics_default,
            "threshold_youden": metrics_youden,
        },
        "per_category_fn": {
            "threshold_0.5": fn_default,
            "threshold_youden": fn_youden,
        },
        "n_videos": int(len(names)),
    }

    out_json = os.path.join(args.out_dir, f"seed_{args.seed}.json")
    with open(out_json, "w") as f:
        json.dump(result, f, indent=2)

    out_npz = os.path.join(args.out_dir, f"seed_{args.seed}.npz")
    np.savez(out_npz, frame_gt=frame_gt, frame_predict=frame_predict,
             names=np.array(names), categories=categories,
             video_labels=video_labels, video_scores=video_scores)

    print(json.dumps(result, indent=2))
    print(f"\nSaved: {out_json}\nSaved: {out_npz}")


if __name__ == "__main__":
    main()