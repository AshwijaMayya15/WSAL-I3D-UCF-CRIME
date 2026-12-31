"""
dataset_wsal.py

Replaces dataset_h5/dataset_h5_test (HDF5-keyed, single-stream-per-video,
no crop concept) with a loader over the shared 10-line-per-video list
convention (symlinked from URDMU: UCF_Train.list / UCF_Test.list).

WSAL has no crop handling natively -- the 10 I3D crops are averaged into
one (T, 1024) stream per video before WSAL's own 32-segment mean-pool
(exact same pad-last-row-then-reshape logic as the original dataset_h5,
preserved faithfully rather than swapped for another repo's linspace
method, since it's a real part of WSAL's own design).

Train split: classifies by "Normal" in filename (matches dataset_h5's own
classification method) rather than position-slicing -- more robust, same
result on the shared list since it's already validated abnormal-first/
normal-last (fix_train_split.py, 810/800).

Train __getitem__ mirrors dataset_h5's original pairing behavior: index
selects a normal video, a random abnormal video is drawn each call
(matches the original's `(index + randint(0, N-1)) % N` -- effectively
uniform random regardless of index).
"""
import os
import random
import numpy as np
import torch
import torch.utils.data as data

CROPS_PER_VIDEO = 10
SEGMENTS = 32


def _load_video_blocks(list_file):
    with open(list_file) as f:
        lines = [l.strip() for l in f if l.strip()]
    assert len(lines) % CROPS_PER_VIDEO == 0, (
        f"{len(lines)} lines not divisible by {CROPS_PER_VIDEO}"
    )
    return [lines[i:i + CROPS_PER_VIDEO] for i in range(0, len(lines), CROPS_PER_VIDEO)]


def _load_avg_crops(paths):
    """Average the 10 crop .npy files into one (T, F) stream."""
    crops = [np.load(p, allow_pickle=True).astype(np.float32) for p in paths]
    return np.mean(np.stack(crops, axis=0), axis=0)  # (T, F)


def _segment_pool(feat, segments=SEGMENTS):
    """WSAL's own segmenting: pad to next multiple of `segments` by
    repeating the last row, reshape, mean over each chunk. Preserved
    exactly from dataset_h5/dataset_h5_test."""
    if feat.shape[0] % segments == 0:
        fea_new = np.reshape(feat, (segments, -1, feat.shape[1]))
    else:
        add = (feat.shape[0] // segments + 1) * segments - feat.shape[0]
        add_fea = np.tile(feat[-1], (add, 1))
        fea_new = np.concatenate((feat, add_fea), axis=0)
        fea_new = np.reshape(fea_new, (segments, -1, feat.shape[1]))
    return fea_new.mean(axis=1)  # (segments, F)


def _name_of(paths):
    stem = os.path.splitext(os.path.basename(paths[0]))[0]
    return stem.split("_x264")[0]


class WSAL_Train(data.Dataset):
    def __init__(self, train_list):
        blocks = _load_video_blocks(train_list)
        self.normal = [b for b in blocks if "Normal" in os.path.basename(b[0])]
        self.abnormal = [b for b in blocks if "Normal" not in os.path.basename(b[0])]

    def __len__(self):
        return min(len(self.normal), len(self.abnormal))

    def __getitem__(self, index):
        nvid_paths = self.normal[index]
        avid_paths = self.abnormal[random.randint(0, len(self.abnormal) - 1)]

        ano_fea = _segment_pool(_load_avg_crops(avid_paths))
        nor_fea = _segment_pool(_load_avg_crops(nvid_paths))

        preds = torch.tensor([1.0, 0.0])
        return torch.from_numpy(ano_fea), torch.from_numpy(nor_fea), preds


class WSAL_Test(data.Dataset):
    def __init__(self, test_list):
        self.blocks = _load_video_blocks(test_list)

    def __len__(self):
        return len(self.blocks)

    def __getitem__(self, index):
        paths = self.blocks[index]
        name = _name_of(paths)
        avg = _load_avg_crops(paths)          # (T, F) -- T = n_clips, pre-pool
        true_len = avg.shape[0] * 16           # matches generate_gt.py's frame count
        fea = _segment_pool(avg)
        label = 0 if "Normal" in name else 1
        return fea, label, name, true_len