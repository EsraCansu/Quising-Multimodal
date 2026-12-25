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


DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")   # v2'de CPU'da ~13 dk sürüyordu


def train_steps(model, X, y, steps, lr, bs=64, seed=0):
    """bs=None -> tam batch. Dönen değer: SON adımdan sonra eval modunda (dropout/BN-train kapalı) TÜM X üzerindeki kayıp."""
    g = torch.Generator().manual_seed(seed)
    model.to(DEV); X, y = X.to(DEV), y.to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=lr); crit = nn.BCEWithLogitsLoss()
    for t in range(steps):
        model.train()
        b = torch.arange(len(X)) if bs is None else torch.randint(0, len(X), (min(bs, len(X)),), generator=g)
        b = b.to(DEV)
        opt.zero_grad(); loss = crit(model(X[b]), y[b]); loss.backward(); opt.step()
        if (t + 1) % 100 == 0:
            print(f"  adim {t + 1}/{steps}  train_loss={float(loss.detach()):.4f}", flush=True)
    model.eval()
    with torch.no_grad():
        o = model(X)
        return float(crit(o, y)), float(((o > 0).float() == y).float().mean())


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
    # 4) 1 batch overfit: KÜÇÜK (32) dengeli örnek, tam batch, dropout KAPALI, eval-modu kaybı.
    # v2'de 256 örnek + rastgele mini-batch + dropout 0.5 ile 200 adımda kayıp 0.685'te kalıyordu (kontrol zayıftı, hat değil):
    # global-pooling'li CNN3 bu ayarda ezberleyemiyor. Gerçek QR örnekleriyle CPU denemesi: 32 örnek/300 adımda kayıp 0.006, doğruluk 1.0.
    tr = balanced_sample(df[df.split == "train"], a.overfit_n, seed=0)          # img_row'a göre sıralı
    m, s = gray_stats(P.images_npy, tr.img_row.values)
    X = normalize(torch.from_numpy(np.asarray(mm[tr.img_row.values], dtype=np.float32) / 255)[:, None], False, m, s)
    y = torch.tensor(tr.label.values, dtype=torch.float32)
    res["overfit_pos_rate"] = float(y.mean())
    assert 0 < res["overfit_pos_rate"] < 1, "overfit örneği tek sınıflı"
    mod = build_image_model("cnn3", cfg, pretrained=False)
    for mm_ in mod.modules():
        if isinstance(mm_, nn.Dropout): mm_.p = 0.0                      # ezber testi: düzenlileştirme kapalı
    print(f"[overfit] n={len(y)} adim={a.overfit_steps} cihaz={DEV}", flush=True)
    res["overfit_final_loss"], res["overfit_train_acc"] = train_steps(mod, X, y, a.overfit_steps, cfg["models"]["cnn3"]["lr"], bs=None)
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
    print(f"[label-shuffle] n={len(yt)} adim={a.shuffle_steps} cihaz={DEV}", flush=True)
    train_steps(mod, Xt, yperm, a.shuffle_steps, 1e-3); mod.eval()
    with torch.no_grad():
        pe = torch.cat([torch.sigmoid(mod(Xe[i:i + 512].to(DEV))).cpu() for i in range(0, len(Xe), 512)]).numpy()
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
    res["overfit_ok"] = bool(res["overfit_final_loss"] < 0.1 and res["overfit_train_acc"] >= 0.99)
    res["shuffle_ok"] = bool(abs(res["label_shuffle"]["test_pr_auc"] - res["label_shuffle"]["pos_rate"]) < 0.1)
    print("overfit:", "GEÇTİ" if res["overfit_ok"] else "KALDI",
          f"(loss={res['overfit_final_loss']:.4f} acc={res['overfit_train_acc']:.3f} pos_rate={res['overfit_pos_rate']:.2f})",
          "| shuffle PR-AUC ~ pos_rate?", res["shuffle_ok"])
    from src.train.common import write_json
    write_json(P.metrics / "pretrain_checks.json", res)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default=None)
    ap.add_argument("--overfit-steps", type=int, default=300); ap.add_argument("--overfit-n", type=int, default=32); ap.add_argument("--shuffle-steps", type=int, default=100)
    ap.add_argument("--shuffle-n", type=int, default=4000); ap.add_argument("--check-preds", nargs="*")
    main(ap.parse_args())
