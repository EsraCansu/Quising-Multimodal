"""Memmap tabanlı QR görüntü veri kümesi (implementation.md §15.3)."""
import numpy as np
import torch
from torch.utils.data import Dataset

IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
IMNET_STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]


class QRMemmapDataset(Dataset):
    def __init__(self, npy_path, rows, labels, imagenet=False, gray_mean=0.5, gray_std=0.5):
        self.path, self.rows = str(npy_path), np.asarray(rows)
        self.y = torch.as_tensor(np.asarray(labels), dtype=torch.float32)
        self.imagenet, self.m, self.s = imagenet, gray_mean, gray_std
        self.mm = None  # her işçide tembel açılır (Windows spawn uyumlu)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        if self.mm is None:
            self.mm = np.load(self.path, mmap_mode="r")
        x = torch.from_numpy(np.array(self.mm[self.rows[i]], dtype=np.float32) / 255.0)[None]
        return normalize(x, self.imagenet, self.m, self.s), self.y[i]


def normalize(x, imagenet, m=0.5, s=0.5):
    """x: (...,1,H,W) [0,1]. ImageNet modelleri için 1->3 kanal kopya + ImageNet mean/std."""
    if imagenet:
        reps = [1] * (x.dim() - 3) + [3, 1, 1]
        return (x.repeat(*reps) - IMNET_MEAN) / IMNET_STD
    return (x - m) / s


def gray_stats(npy_path, rows, n=20000, seed=42):
    """CNN için train kümesi ortalama/std (örneklemden)."""
    mm = np.load(npy_path, mmap_mode="r")
    rng = np.random.default_rng(seed)
    pick = np.sort(rng.choice(rows, size=min(n, len(rows)), replace=False))
    a = np.asarray(mm[pick], dtype=np.float32) / 255.0
    return float(a.mean()), float(a.std() + 1e-8)
