"""Görüntü modeli eğitimi: G0 cnn3, G1 mnv3s, G2 effb0, G3 densenet121 (E1).
python -m src.train.image --model cnn3 --seed 42
"""
import argparse
import copy
import math
import shutil
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..config import load_cfg, set_seed
from ..data.datasets import QRMemmapDataset, gray_stats, normalize
from ..eval.metrics import report, tune_thresholds
from ..models.image import build_image_model
from .common import SPLITS, Timer, class_pos_weight, load_data, save_preds, write_json


def make_loader(P, df, imagenet, m, s, batch, shuffle, workers, augment=None):
    """augment yalnızca train loader'ına verilir (val/test her zaman temiz)."""
    ds = QRMemmapDataset(P.images_npy, df.img_row.values, df.label.values, imagenet, m, s, augment=augment)
    return DataLoader(ds, batch_size=batch, shuffle=shuffle, num_workers=workers,
                      persistent_workers=workers > 0, pin_memory=torch.cuda.is_available())


def smooth(y, eps):
    """İkili label smoothing: 1 -> 1-eps/2, 0 -> eps/2 (karar sınırı 0.5'te kalır)."""
    return y * (1 - eps) + 0.5 * eps if eps else y


@torch.no_grad()
def predict_loader(model, loader, device, amp):
    model.eval()
    out = []
    for x, _ in loader:
        with torch.autocast(device, dtype=torch.float16, enabled=amp):
            out.append(model(x.to(device, non_blocking=True)).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def bce(logits, y):
    """Doğrulama kaybı (smoothing'siz, gerçek etiketle) -> train/val açığını izlemek için."""
    z = torch.tensor(np.array(logits, dtype=np.float64)); t = torch.tensor(np.array(y, dtype=np.float64))
    return float(nn.functional.binary_cross_entropy_with_logits(z, t))


@torch.no_grad()
def predict_array(model, arr_u8, imagenet, m, s, device, batch=256, amp=False):
    """E5 için: (N,224,224) uint8 dizisinden logit."""
    model.eval()
    out = []
    for i in range(0, len(arr_u8), batch):
        x = torch.from_numpy(arr_u8[i:i + batch].astype(np.float32) / 255.0)[:, None]
        x = normalize(x, imagenet, m, s).to(device)
        with torch.autocast(device, dtype=torch.float16, enabled=amp):
            out.append(model(x).float().cpu().numpy())
    return np.concatenate(out)


def load_image_model(cfg, name, seed, device="cpu"):
    P = cfg["_paths"]
    ck = torch.load(P.ckpt / f"{name}_s{seed}" / "best.pt", map_location=device, weights_only=False)
    model = build_image_model(ck["model"], cfg, pretrained=False)
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval(), ck["imagenet"], ck["mean"], ck["std"]


def main(a):
    cfg = load_cfg(a.config)
    P = cfg["_paths"]
    mc = cfg["models"][a.model]
    set_seed(a.seed, cfg["train"]["deterministic"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = cfg["train"]["amp"] and device == "cuda"
    workers = cfg["train"]["num_workers"] if a.workers is None else a.workers
    max_epochs = a.max_epochs or mc["max_epochs"]

    aug = dict(cfg["image"].get("augment") or {"enabled": False})
    if a.augment:
        aug["enabled"] = True
    if aug.get("enabled") and not a.name.endswith("_aug"):
        a.name += "_aug"                              # varyant ana modelin çıktılarının üzerine yazmasın
    ls = float(mc.get("label_smoothing", 0.0))
    min_delta = float(mc.get("min_delta", 0.0))

    df = load_data(cfg, a.split, a.train_fraction)
    df = df[df.img_row >= 0]
    imagenet = mc["imagenet"]
    tr, va = df[df.split == "train"], df[df.split == "val_A"]
    m, s = (0.5, 0.5) if imagenet else gray_stats(P.images_npy, tr.img_row.values)
    if a.max_train:
        tr = tr.sample(min(a.max_train, len(tr)), random_state=a.seed)
    print(f"[{a.name}] train={len(tr)} val_A={len(va)} device={device} amp={amp} mean/std={m:.3f}/{s:.3f} "
          f"lr={mc['lr']} wd={mc['wd']} dropout={mc.get('dropout', 'varsayılan')} label_smoothing={ls} "
          f"augment={'açık' if aug.get('enabled') else 'kapalı'}")

    model = build_image_model(a.model, cfg).to(device)
    pw = class_pos_weight(cfg, tr.label.values)
    crit = nn.BCEWithLogitsLoss(pos_weight=None if pw is None else torch.tensor(pw, device=device))
    opt_cls = torch.optim.Adam if mc["optimizer"] == "adam" else torch.optim.AdamW
    opt = opt_cls(model.parameters(), lr=mc["lr"], weight_decay=mc["wd"])
    tl = make_loader(P, tr, imagenet, m, s, mc["batch"], True, workers, augment=aug)
    vl = make_loader(P, va, imagenet, m, s, mc["batch"] * 2, False, workers)

    steps_per_epoch = max(len(tl), 1)
    total = max_epochs * steps_per_epoch
    warm = mc.get("warmup_epochs", 0) * steps_per_epoch
    # Tüm modellerde cosine decay (+ warmup_epochs). v1'de cnn3 sabit lr ile val F1'i epoch'tan epoch'a 0.65-0.84 arası zıplıyordu.
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: (t + 1) / max(warm, 1) if t < warm else
                                              0.5 * (1 + math.cos(math.pi * (t - warm) / max(total - warm, 1))))
    scaler = torch.amp.GradScaler(device, enabled=amp)

    ck_dir = P.ckpt / f"{a.name}_s{a.seed}"
    ck_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(cfg["_path"], ck_dir / "config.yaml")
    best, best_loss, best_state, best_ep, bad, rows = -1.0, float("inf"), None, 0, 0, []
    with Timer() as T:
        for ep in range(max_epochs):
            model.train(); t0 = time.time(); run = 0.0
            for x, y in tqdm(tl, desc=f"ep{ep + 1}", leave=False):
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device, dtype=torch.float16, enabled=amp):
                    loss = crit(model(x).float(), smooth(y, ls))
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
                sched.step()
                run += loss.item()
            lv = predict_loader(model, vl, device, amp)
            ap = float(average_precision_score(va.label.values, lv))
            rows.append({"epoch": ep + 1, "lr": opt.param_groups[0]["lr"], "train_loss": run / steps_per_epoch,
                         "val_A_loss": bce(lv, va.label.values), "val_A_pr_auc": ap,
                         "val_A_f1": report(va.label.values, 1 / (1 + np.exp(-lv)), 0.5)["tau_0.5"]["f1"],
                         "sec": time.time() - t0})
            print(rows[-1])
            vloss = rows[-1]["val_A_loss"]
            if ap > best + min_delta:                          # gerçek iyileşme: sabır sayacı sıfırlanır
                best, best_loss, bad, best_state = ap, vloss, 0, copy.deepcopy(model.state_dict())
                best_ep = ep + 1
            else:
                if ap >= best - min_delta and vloss < best_loss:   # PR-AUC eşit (±min_delta) ama val kaybı daha iyi
                    best, best_loss, best_state, best_ep = max(ap, best), vloss, copy.deepcopy(model.state_dict()), ep + 1
                bad += 1
                if bad >= mc["patience"]:
                    print("early stopping"); break
    pd.DataFrame(rows).to_csv(ck_dir / "metrics.csv", index=False)
    model.load_state_dict(best_state)
    torch.save({"state_dict": best_state, "imagenet": imagenet, "mean": m, "std": s, "model": a.model},
               ck_dir / "best.pt")

    out = {"model": a.name, "seed": a.seed, "train_sec": T.s, "n_train": len(tr), "best_val_A_pr_auc": best,
           "epochs_run": len(rows), "best_epoch": best_ep, "best_val_A_loss": best_loss,
           "augment": bool(aug.get("enabled")), "label_smoothing": ls}
    thr = thr_f = None
    for sp in SPLITS:
        d = df[df.split == sp]
        with Timer() as TI:
            lg = predict_loader(model, make_loader(P, d, imagenet, m, s, mc["batch"] * 2, False, workers), device, amp)
        save_preds(cfg, a.name, a.seed, sp, d, lg)
        p = 1 / (1 + np.exp(-lg))
        if sp == "val_A":
            thr, thr_f = tune_thresholds(d.label.values, p, cfg["eval"]["fpr_target"])
            out["tau_star"], out["tau_fpr"] = thr, thr_f
        out[sp] = report(d.label.values, p, thr, cfg["eval"]["fpr_target"], thr_f); out[sp]["infer_sec"] = TI.s
    write_json(P.metrics / f"{a.name}_s{a.seed}.json", out)
    print("test:", {k: round(v, 4) for k, v in out["test"]["tau_0.5"].items() if k in ("f1", "pr_auc", "fpr", "macro_f1")})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["cnn3", "mnv3s", "effb0", "densenet121"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", default="group", choices=["group", "random"])
    ap.add_argument("--train-fraction", type=float, default=None)
    ap.add_argument("--max-train", type=int, default=None, help="duman testi için")
    ap.add_argument("--max-epochs", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--augment", action="store_true", help="config'te kapalı olsa da train artırmasını aç (ad: <model>_aug)")
    a = ap.parse_args()
    a.name = a.model + ("" if a.split == "group" else "_rand")   # E4 ayrı ad
    main(a)
