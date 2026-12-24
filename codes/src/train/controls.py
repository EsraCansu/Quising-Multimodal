"""Kısayol kontrol modelleri (§4.4): K1 (QR versiyonu), K2 (URL uzunluğu), K4 (versiyona göre tabakalı görüntü sonucu).
K3 (şemasız URL) için:  python -m src.train.url --model bert_tiny --column url_noscheme
python -m src.train.controls [--k4-models cnn3 mnv3s]
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from ..config import load_cfg, set_seed
from ..eval.metrics import compute, report, tune_thresholds
from .common import SPLITS, load_data, load_preds, save_preds, write_json


def _fit_eval(cfg, name, seed, df, fit_fn):
    out = {"model": name, "seed": seed}
    thr = thr_f = None
    tr = df[df.split == "train"]
    clf, feat = fit_fn(tr)
    for sp in SPLITS:
        d = df[df.split == sp]
        if hasattr(clf, "decision_function"):
            lg = clf.decision_function(feat(d))
        else:
            q = np.clip(clf.predict_proba(feat(d))[:, 1], 1e-6, 1 - 1e-6)
            lg = np.log(q / (1 - q))
        save_preds(cfg, name, seed, sp, d, lg)
        p = 1 / (1 + np.exp(-lg))
        if sp == "val_A":
            thr, thr_f = tune_thresholds(d.label.values, p, cfg["eval"]["fpr_target"])
            out["tau_star"], out["tau_fpr"] = thr, thr_f
        out[sp] = report(d.label.values, p, thr, cfg["eval"]["fpr_target"], thr_f)
    write_json(cfg["_paths"].metrics / f"{name}_s{seed}.json", out)
    return out


def main(a):
    cfg = load_cfg(a.config)
    set_seed(a.seed)
    df = load_data(cfg)
    df = df[df.img_row >= 0].copy()
    df["url_len"] = df.url_text.str.len()
    res = {}

    # K1: yalnızca qr_version (one-hot) -> LR
    vers = sorted(df.qr_version.unique())
    def k1_fit(tr):
        feat = lambda d: (d.qr_version.values[:, None] == np.array(vers)[None]).astype(np.float32)
        return LogisticRegression(max_iter=1000).fit(feat(tr), tr.label.values), feat
    res["K1_qr_version"] = _fit_eval(cfg, "k1_qrversion", a.seed, df, k1_fit)

    # K2: log(len(url)) -> küçük GBM
    def k2_fit(tr):
        feat = lambda d: np.log1p(d.url_len.values)[:, None]
        return HistGradientBoostingClassifier(max_depth=3, max_iter=100, random_state=a.seed).fit(feat(tr), tr.label.values), feat
    res["K2_url_length"] = _fit_eval(cfg, "k2_urllen", a.seed, df, k2_fit)

    # K4: görüntü modeli, QR versiyonuna göre tabakalı test raporu
    te = df[df.split == "test"].set_index("sample_id")
    for m in a.k4_models:
        try:
            pr = load_preds(cfg, m, a.seed, "test").set_index("sample_id")
        except FileNotFoundError:
            continue
        pr["qr_version"] = te.qr_version.reindex(pr.index).values
        pr["bin"] = pd.cut(pr.qr_version, [-1, 0, 5, 10, 20, 30, 40], labels=["?", "1-5", "6-10", "11-20", "21-30", "31-40"])
        rows = {}
        for b, g in pr.groupby("bin", observed=True):
            if g.label.nunique() == 2 and len(g) >= 20:
                c = compute(g.label.values, g.p.values, 0.5, cfg["eval"]["fpr_target"])
                rows[str(b)] = {"n": c["n"], "pos_rate": float(g.label.mean()), "f1": c["f1"], "pr_auc": c["pr_auc"]}
        res[f"K4_{m}"] = rows
    write_json(cfg["_paths"].metrics / f"controls_s{a.seed}.json", res)
    for k, v in res.items():
        if k.startswith("K") and "test" in v:
            t = v["test"]["tau_0.5"]; print(k, f"F1={t['f1']:.4f} PR-AUC={t['pr_auc']:.4f}")
        elif k.startswith("K4"):
            print(k, {b: round(r["f1"], 3) for b, r in v.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--config", default=None)
    ap.add_argument("--k4-models", nargs="*", default=["cnn3", "mnv3s", "effb0"])
    main(ap.parse_args())
