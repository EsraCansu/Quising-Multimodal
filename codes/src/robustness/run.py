"""E5: bozulma (temiz eğitim -> bozulmuş test). Bozulma ORİJİNAL çözünürlükte uygulanır; (a) decode, (b) 224'e indirgenip
görüntü modeli, (c) decode başarılıysa füzyon, değilse yalnız-görüntü (§5.4, §6.1). Sabit seed (42), örnek başına deterministik rng.
python -m src.robustness.run --img cnn3 --url bert_tiny --subset 20000"""
import argparse
import multiprocessing as mp
import zipfile

import cv2
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from ..config import load_cfg
from ..data.qr_io import QRDecoder, read_gray
from ..eval.metrics import compute, sigmoid
from ..train.common import load_data, load_preds, write_json
from ..train.image import load_image_model, predict_array

_Z, _DEC = {}, None


def _init(zip_paths):
    global _Z, _DEC
    _Z = {k: zipfile.ZipFile(v) for k, v in zip_paths.items()}
    _DEC = QRDecoder()


def corrupt(img, kind, level, rng):
    if kind == "blur":
        return cv2.GaussianBlur(img, (0, 0), level)
    if kind == "downscale":
        h, w = img.shape
        small = cv2.resize(img, (max(int(w * level), 8), max(int(h * level), 8)), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if kind == "noise":
        return (np.clip(img / 255.0 + rng.normal(0, level, img.shape), 0, 1) * 255).astype(np.uint8)
    if kind == "jpeg":
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(level)])
        return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    return img


def _work(args):
    zname, member, kind, level, seed, size = args
    img = read_gray(_Z[zname], member)
    if kind != "clean":
        img = corrupt(img, kind, level, np.random.default_rng(seed))
    txt, _ = _DEC.decode(img)
    return txt, cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def main(a):
    cfg = load_cfg(a.config); P, rc = cfg["_paths"], cfg["robustness"]
    seed = a.seed
    df = load_data(cfg)
    te = df[df.split == "test"].set_index("sample_id")
    pi = load_preds(cfg, a.img, seed, "test").set_index("sample_id")
    pu = load_preds(cfg, a.url, seed, "test").set_index("sample_id")
    import json
    fus = json.loads((P.metrics / f"fusion_{a.img}_{a.url}_s{seed}.json").read_text(encoding="utf-8"))
    Ti, Tu, w = fus["T_img"], fus["T_url"], fus["sv_params"]["w_star"]

    n = a.subset or rc["subset_size"]
    ids = te.index
    if len(ids) > n:     # sınıf-tabakalı alt küme
        ids = pd.Index(te.groupby("label", group_keys=False).apply(
            lambda g: g.sample(int(round(n * len(g) / len(te))), random_state=cfg["seed"])).index)
    sub = te.loc[ids]
    y = sub.label.values
    p_url = sigmoid(pu.loc[ids].logit.values / Tu)
    model, imagenet, m, s = load_image_model(cfg, a.img, seed, "cuda" if torch.cuda.is_available() else "cpu")
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    grid = [("clean", 0)] + [("blur", v) for v in rc["blur_sigma"]] + [("downscale", v) for v in rc["downscale"]] + \
           [("noise", v) for v in rc["noise_sigma"]] + ([("jpeg", v) for v in rc["jpeg_quality"]] if a.jpeg else [])
    zips = {z: str(P.raw_qr / z) for z in sub.zip.unique()}
    workers = a.workers or max(1, mp.cpu_count() - 1)
    rows = []
    with mp.Pool(workers, initializer=_init, initargs=(zips,)) as pool:
        for kind, level in grid:
            tasks = [(z, mem, kind, level, seed * 1_000_003 + i, cfg["image"]["size"])
                     for i, (z, mem) in enumerate(zip(sub.zip.values, sub.zip_member.values))]
            res = list(tqdm(pool.imap(_work, tasks, chunksize=64), total=len(tasks), desc=f"{kind}{level}"))
            ok = np.array([bool(t) for t, _ in res])
            arr = np.stack([x for _, x in res])
            p_img = sigmoid(predict_array(model, arr, imagenet, m, s, dev) / Ti)
            sysp = np.where(ok, w * p_img + (1 - w) * p_url, p_img)     # decode başarısızsa yalnız-görüntü
            r = {"kind": kind, "level": level, "decode_rate": float(ok.mean()),
                 "img_only_f1": compute(y, p_img)["f1"], "img_only_pr_auc": compute(y, p_img)["pr_auc"],
                 "system_f1": compute(y, sysp)["f1"], "system_pr_auc": compute(y, sysp)["pr_auc"]}
            print(r); rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(P.metrics / f"e5_{a.img}_{a.url}_s{seed}.csv", index=False)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        kinds = [k for k in out.kind.unique() if k != "clean"]
        fig, ax = plt.subplots(1, len(kinds), figsize=(4.5 * len(kinds), 3.6))
        ax = np.atleast_1d(ax)
        c = out[out.kind == "clean"].iloc[0]
        for a_, k in zip(ax, kinds):
            d = pd.concat([out[out.kind == "clean"], out[out.kind == k]])
            for col, lab in [("decode_rate", "decode oranı"), ("img_only_f1", "yalnız-görüntü F1"), ("system_f1", "sistem F1")]:
                a_.plot(d.level, d[col], marker="o", label=lab)
            a_.set_title(k); a_.set_ylim(0, 1.02)
        ax[0].legend(fontsize=7); fig.tight_layout(); fig.savefig(P.figures / f"e5_curves_{a.img}_s{seed}.png", dpi=120)
    except Exception as e:
        print("grafik atlandı:", e)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--img", required=True); ap.add_argument("--url", required=True)
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--subset", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None); ap.add_argument("--jpeg", action="store_true")
    ap.add_argument("--config", default=None)
    main(ap.parse_args())
