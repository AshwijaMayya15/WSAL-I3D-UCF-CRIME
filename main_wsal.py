"""
main_wsal.py

Adapted from Train.py:
  - Adds --seed / --model_path / --output_path (none existed before).
  - Hardcoded absolute paths (/test/UCF-Crime/...) and the accidental
    resume-from-checkpoint block (resume = './weights/WSAL_1.1/rgb_300.pth')
    removed -- the original would have silently loaded a stale checkpoint
    on every fresh run if that path happened to exist.
  - Uses dataset_wsal.WSAL_Train (shared list, 10-crop averaged) instead
    of dataset_h5 (HDF5).
  - Checkpoint saved as ucf_trans_<seed>.pkl, matching the established
    naming convention so ucf_video_eval_wsal.py / aggregate_results.py
    work unmodified.
  - Loss/model logic (HOE_model, MarginRankingLoss terms) is UNCHANGED
    from the original -- only data plumbing and CLI surface differ.

Usage:
    python main_wsal.py \
        --train_list list/UCF_Train.list \
        --model_path runs/wsal_headline/models/ \
        --output_path runs/wsal_headline/outputs/ \
        --seed 2022 --max_epoch 38 --batch_size 30
"""
import os
import random

import numpy as np
import torch
from torch import optim
from torch.autograd import Variable
from tqdm import tqdm

from models import HOE_model
from dataset_wsal import WSAL_Train
from option import parse_args


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)


def main():
    args = parse_args()
    if not args.train_list or not args.output_path:
        raise ValueError("main_wsal.py requires --train_list, --model_path, --output_path")
    os.makedirs(args.model_path, exist_ok=True)
    os.makedirs(args.output_path, exist_ok=True)

    if args.seed >= 0:
        set_seed(args.seed)

    torch.cuda.empty_cache()

    train_loader = torch.utils.data.DataLoader(
        WSAL_Train(args.train_list),
        batch_size=args.batch_size, shuffle=True, num_workers=0,
        pin_memory=True, drop_last=True)

    model = HOE_model(nfeat=1024, nclass=1)
    criterion = torch.nn.CrossEntropyLoss(reduction='none')
    Rcriterion = torch.nn.MarginRankingLoss(margin=1.0, reduction='mean')

    if args.gpu_id != -1:
        model = model.cuda(args.gpu_id)
        criterion = criterion.cuda(args.gpu_id)
        Rcriterion = Rcriterion.cuda(args.gpu_id)

    optimizer = optim.Adagrad(model.parameters(), lr=args.lr)
    opt_scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[
        int(args.max_epoch * 0.6), int(args.max_epoch * 0.8)], gamma=0.5)

    iter_count = 0
    model.train()

    for epoch in range(args.max_epoch):
        pbar = tqdm(total=len(train_loader), desc=f"epoch {epoch}")
        for step, data in enumerate(train_loader):
            an_feats, no_feats, preds = data
            an_feat, no_feat, pred = Variable(an_feats), Variable(no_feats), Variable(preds)

            if args.gpu_id != -1:
                an_feat = an_feat.cuda(args.gpu_id)
                no_feat = no_feat.cuda(args.gpu_id)
                pred = pred.cuda(args.gpu_id).float()

            optimizer.zero_grad()

            ano_ss, ano_fea = model(an_feat)
            nor_ss, nor_fea = model(no_feat)

            ano_cos = torch.cosine_similarity(ano_fea[:, 1:], ano_fea[:, :-1], dim=2)
            dynamic_score_ano = 1 - ano_cos
            nor_cos = torch.cosine_similarity(nor_fea[:, 1:], nor_fea[:, :-1], dim=2)
            dynamic_score_nor = 1 - nor_cos

            ano_max = torch.max(dynamic_score_ano, 1)[0]
            nor_max = torch.max(dynamic_score_nor, 1)[0]

            loss_dy = Rcriterion(ano_max, nor_max, pred[:, 0])

            semantic_margin_ano = (torch.max(ano_ss, 1)[0] - torch.min(ano_ss, 1)[0]).squeeze(-1)
            semantic_margin_nor = (torch.max(nor_ss, 1)[0] - torch.min(nor_ss, 1)[0]).squeeze(-1)
            loss_se = Rcriterion(semantic_margin_ano, semantic_margin_nor, pred[:, 0])

            loss_3 = (torch.mean(torch.sum(dynamic_score_ano, 1))
                      + torch.mean(torch.sum(dynamic_score_nor, 1))
                      + torch.mean(torch.sum(ano_ss, 1))
                      + torch.mean(torch.sum(nor_ss, 1)))
            loss_5 = (torch.mean(torch.sum((dynamic_score_ano[:, :-1] - dynamic_score_ano[:, 1:]) ** 2, 1))
                      + torch.mean(torch.sum((ano_ss[:, :-1] - ano_ss[:, 1:]) ** 2, 1)))

            loss_train = loss_se + loss_dy + loss_3 * 0.00008 + loss_5 * 0.00008

            loss_train.backward()
            optimizer.step()
            iter_count += 1

            pbar.set_postfix({"loss": f"{loss_train.item():.4f}"})
            pbar.update(1)
        pbar.close()
        opt_scheduler.step()

    torch.save(model.state_dict(), os.path.join(args.model_path, f"ucf_trans_{args.seed}.pkl"))
    print(f"Training finished after {args.max_epoch} epochs ({iter_count} steps).")


if __name__ == "__main__":
    main()