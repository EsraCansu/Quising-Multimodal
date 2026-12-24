"""Memmap tabanlı QR görüntü veri kümesi (implementation.md §15.3)."""
import numpy as np
import torch
from torch.utils.data import Dataset

IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
IMNET_STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]


def _u(lo, hi):
    """torch RNG'den U(lo, hi): DataLoader her işçiyi (base_seed + worker_id) ile tohumladığı için
    set_seed(seed) ile tekrarlanabilir; numpy global RNG'si işçiler arasında kopyalanıp aynı sayıları üretirdi."""
    return float(lo + (hi - lo) * torch.rand(()).item())


def augment_qr(x, ac):
    """x: (H,W) float32 [0,1]. QR içeriğini koruyan hafif artırma (yalnızca train).
    Ayna/döndürme yok; ölçek <= 1 ve küçük kaydırma sessiz bölge (quiet zone) içinde kalır, modüller kesilmez."""
    import cv2
    h, w = x.shape
    if torch.rand(()).item() < ac["p"]:                                   # ölçek + kaydırma
        sc = _u(*ac["scale"]); t = ac["translate"]
        tx, ty = _u(-t, t) * w, _u(-t, t) * h
        M = np.float32([[sc, 0, (1 - sc) * w / 2 + tx], [0, sc, (1 - sc) * h / 2 + ty]])
        x = cv2.warpAffine(x, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=1.0)
    if torch.rand(()).item() < ac["blur_p"]:
        x = cv2.GaussianBlur(x, (0, 0), _u(*ac["blur_sigma"]))
    if torch.rand(()).item() < ac["p"]:                                   # kontrast / parlaklık
        x = (x - 0.5) * (1 + _u(-ac["contrast"], ac["contrast"])) + 0.5 + _u(-ac["brightness"], ac["brightness"])
    if torch.rand(()).item() < ac["noise_p"]:
        x = x + torch.randn(x.shape).numpy().astype(np.float32) * _u(0, ac["noise_sigma"])
    return np.clip(x, 0.0, 1.0).astype(np.float32)


class QRMemmapDataset(Dataset):
    def __init__(self, npy_path, rows, labels, imagenet=False, gray_mean=0.5, gray_std=0.5, augment=None):
        self.path, self.rows = str(npy_path), np.asarray(rows)
        self.y = torch.tensor(np.array(labels, dtype=np.float32))   # kopya: salt-okunur arrow dizisi uyarısını önler
        self.imagenet, self.m, self.s = imagenet, gray_mean, gray_std
        self.augment = augment if (augment and augment.get("enabled")) else None   # yalnızca train loader'ında verilir
        self.mm = None  # her işçide tembel açılır (Windows spawn uyumlu)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        if self.mm is None:
            self.mm = np.load(self.path, mmap_mode="r")
        x = np.array(self.mm[self.rows[i]], dtype=np.float32) / 255.0
        if self.augment is not None:
            x = augment_qr(x, self.augment)
        return normalize(torch.from_numpy(x)[None], self.imagenet, self.m, self.s), self.y[i]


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
