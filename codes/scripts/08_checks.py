"""Eğitim öncesi kontroller (§15.6). python -m scripts.08_checks [--model cnn3]
 2) görüntü ızgarası  3) tensör istatistikleri  4) 1-batch overfit  5) etiket karıştırma  7) token uzunluğu p99
(1: 06_split içinde check_split, 6: tahmin dosyası satır sayıları -> --check-preds)"""
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score

from src.config import load_cfg, set_seed
from src.data.datasets import gray_stats, normalize
from src.models.image import build_image_model
from src.train.common import load_data, load_preds


def balanced_sample(d, n, seed):
    """Sınıf-dengeli rastgele örnek. v1'de head(n) kullanılıyordu; veri sample_id'ye (önce ben_, sonra mal_) göre
    sıralı olduğu için örneklerin TAMAMI benign geliyordu -> overfit/etiket-karıştırma kontrolleri anlamsızdı."""
    k = n // 2
    parts = [g.sample(min(k, len(g)), random_state=seed) for _, g in d.groupby("label")]
    return pd.concat(parts).sort_values("img_row")


def train_steps(model, X, y, steps, lr, bs=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr); crit = nn.BCEWithLogitsLoss(); model.train()
    for t in range(steps):
        b = torch.randint(0, len(X), (min(bs, len(X)),), generator=g)
        opt.zero_grad(); loss = crit(model(X[b]), y[b]); loss.backward(); opt.step()
    return float(loss.detach())


def main(a):
    cfg = load_cfg(a.config); P = cfg["_paths"]; set_seed(cfg["seed"])
    df = load_data(cfg); df = df[df.img_row >= 0]
    mm = np.load(P.images_npy, mmap_mode="r")
    res = {}
    # 2) görsel ızgara
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(4, 8, figsize=(16, 8))
    for r, lab in enumerate([0, 0, 1, 1]):
        s = df[df.label == lab].sample(8, random_state=r) if (df.label == lab).sum() >= 8 else df[df.label == lab]
        for c, (_, row) in enumerate(s.iterrows()):
            ax[r, c].imshow(mm[row.img_row], cmap="gray"); ax[r, c].set_title("mal" if lab else "ben", fontsize=8); ax[r, c].axis("off")
    fig.savefig(P.figures / "qr_grid.png", dpi=80); plt.close(fig)
    # 3) tensör istatistikleri
    rows = df.img_row.values[:2000]; arr = np.asarray(mm[np.sort(rows)], dtype=np.float32) / 255
    res["tensor"] = {"min": float(arr.min()), "max": float(arr.max()), "mean": float(arr.mean()),
                     "nan": bool(np.isnan(arr).any()), "blank_images": int((arr.std(axis=(1, 2)) < 1e-3).sum())}
    # 4) 1 batch overfit
    tr = balanced_sample(df[df.split == "train"], 256, seed=0)          # img_row'a göre sıralı
    m, s = gray_stats(P.images_npy, tr.img_row.values)
    X = normalize(torch.from_numpy(np.asarray(mm[tr.img_row.values], dtype=np.float32) / 255)[:, None], False, m, s)
    y = torch.tensor(tr.label.values, dtype=torch.float32)
    res["overfit_pos_rate"] = float(y.mean())
    assert 0 < res["overfit_pos_rate"] < 1, "overfit örneği tek sınıflı"
    mod = build_image_model("cnn3", cfg, pretrained=False)
    res["overfit_final_loss"] = train_steps(mod, X, y, a.overfit_steps, cfg["models"]["cnn3"]["lr"])
    # 5) etiket karıştırma
    trn = balanced_sample(df[df.split == "train"], a.shuffle_n, seed=1)
    te = df[df.split == "test"].sample(min(a.shuffle_n, (df.split == "test").sum()), random_state=2)   # doğal sınıf oranı
    def toX(d):
        o = np.argsort(d.img_row.values); d = d.iloc[o]
        return normalize(torch.from_numpy(np.asarray(mm[d.img_row.values], dtype=np.float32) / 255)[:, None], False, m, s), \
            torch.tensor(d.label.values, dtype=torch.float32)
    Xt, yt = toX(trn); Xe, ye = toX(te)
    yperm = yt[torch.randperm(len(yt))]
    mod = build_image_model("cnn3", cfg, pretrained=False)
    train_steps(mod, Xt, yperm, a.shuffle_steps, 1e-3); mod.eval()
    with torch.no_grad():
        pe = torch.sigmoid(mod(Xe)).numpy()
    res["label_shuffle"] = {"test_pr_auc": float(average_precision_score(ye.numpy(), pe)), "pos_rate": float(ye.mean())}
    # 7) token p99
    try:
        from src.train.common import load_tokenizer
        tok = load_tokenizer(cfg["models"]["bert_tiny"]["ckpt"])
        lens = [len(x) for x in tok(df[df.split == "train"][cfg["data"]["url_column"]].tolist()[:50000])["input_ids"]]
        res["token_p99"] = int(np.percentile(lens, 99))
    except Exception as e:
        res["token_p99"] = f"hata: {e}"
    # 6) tahmin dosyaları (varsa)
    if a.check_preds:
        for nm in a.check_preds:
            for sp in ["val_A", "val_B", "test"]:
                p = load_preds(cfg, nm, cfg["seed"], sp)
                assert p.sample_id.is_unique and len(p) == (df.split == sp).sum(), f"{nm}/{sp} satır sayısı hatalı"
        res["preds_ok"] = a.check_preds
    for k, v in res.items():
        print(k, v)
    ok = res["tensor"]["nan"] is False and res["overfit_final_loss"] < 0.1
    res["shuffle_ok"] = bool(abs(res["label_shuffle"]["test_pr_auc"] - res["label_shuffle"]["pos_rate"]) < 0.1)
    print("overfit:", "GEÇTİ" if res["overfit_final_loss"] < 0.1 else "KALDI",
          f"(pos_rate={res['overfit_pos_rate']:.2f})",
          "| shuffle PR-AUC ~ pos_rate?", res["shuffle_ok"])
    from src.train.common import write_json
    write_json(P.metrics / "pretrain_checks.json", res)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default=None)
    ap.add_argument("--overfit-steps", type=int, default=200); ap.add_argument("--shuffle-steps", type=int, default=100)
    ap.add_argument("--shuffle-n", type=int, default=4000); ap.add_argument("--check-preds", nargs="*")
    main(ap.parse_args())
