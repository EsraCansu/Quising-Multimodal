"""Ortak konfigürasyon, yol ve seed yardımcıları. Tüm betikler buradan okur."""
import os
import sys
import random
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CFG = ROOT / "configs" / "default.yaml"


class Paths:
    def __init__(self, cfg):
        p = cfg["paths"]
        self.raw_qr = Path(p["raw_qr"])
        self.raw_url_csv = Path(p["raw_url_csv"])
        self.work = Path(os.environ.get("QUISHING_WORK", p["work"]))
        self.interim = self.work / "interim"
        self.processed = self.work / "processed"
        self.cache = self.work / "cache"
        self.splits = self.work / "splits"
        self.outputs = self.work / "outputs"
        self.preds = self.outputs / "preds"
        self.metrics = self.outputs / "metrics"
        self.figures = self.outputs / "figures"
        self.ckpt = self.outputs / "ckpt"
        self.tb = self.outputs / "tb"
        self.images_npy = self.cache / f"images_{cfg['image']['size']}_gray.npy"

    def make(self):
        for d in (self.interim, self.processed, self.cache, self.splits, self.preds,
                  self.metrics, self.figures, self.ckpt, self.tb):
            d.mkdir(parents=True, exist_ok=True)
        return self


def load_cfg(path=None):
    for st in (sys.stdout, sys.stderr):      # Windows cp1254 konsolunda Türkçe/Δ/≈ karakterleri için
        try:
            st.reconfigure(encoding="utf-8")
        except Exception:
            pass
    path = Path(path) if path else DEFAULT_CFG
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_paths"] = Paths(cfg).make()
    cfg["_path"] = str(path)
    return cfg


def set_seed(s, deterministic=True):
    random.seed(s)
    np.random.seed(s)
    try:
        import torch
        torch.manual_seed(s)
        torch.cuda.manual_seed_all(s)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def split_name(cfg, kind="group"):
    return f"{kind}_seed{cfg['seed']}"
