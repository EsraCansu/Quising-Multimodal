"""Kısayol kontrol modelleri (§4.4): K1 (QR versiyonu), K2 (URL uzunluğu), K4 (versiyona göre tabakalı görüntü sonucu),
K3-img (şemaya göre tabakalı sonuç: QR görüntüsü URL'nin "http(s)://" önekini de kodladığından görüntü modelleri
şema artefaktını piksellerden okuyabilir; v2 tam koşuda CNN3 skoru had_scheme'i ROC 0.945 ile, etiketi 0.897 ile ayırıyordu).
K3 (şemasız URL) için:  python -m src.train.url --model bert_tiny --column url_noscheme
python -m src.train.controls [--k4-models cnn3 mnv3s]
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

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
    # K3-img: şemaya göre tabakalı test sonucu (görüntü modelleri + karşılaştırma için URL modelleri)
    te["had_scheme"] = te.had_scheme.astype(bool)
    for m in list(dict.fromkeys(a.k4_models + a.scheme_models)):
        try:
            pr = load_preds(cfg, m, a.seed, "test").set_index("sample_id")
        except FileNotFoundError:
            continue
        hs = te.had_scheme.reindex(pr.index)
        pr = pr[hs.notna()]; hs = hs[hs.notna()].astype(bool)
        row = {"roc_label": float(roc_auc_score(pr.label, pr.p)),
               "roc_score_to_scheme": float(roc_auc_score(hs, pr.p)),      # skor şemayı etiketten iyi ayırıyorsa -> kısayol
               "roc_scheme_only_to_label": float(roc_auc_score(pr.label, hs.astype(float)))}
        for v, g in pr.groupby(hs.values):
            if g.label.nunique() == 2:
                c = compute(g.label.values, g.p.values, 0.5, cfg["eval"]["fpr_target"])
                row["scheme" if v else "no_scheme"] = {"n": c["n"], "pos_rate": float(g.label.mean()), "roc_auc": c["roc_auc"],
                                                       "pr_auc": c["pr_auc"], "f1": c["f1"], "fpr": c["fpr"]}
        res[f"K3img_{m}"] = row
    write_json(cfg["_paths"].metrics / f"controls_s{a.seed}.json", res)
    for k, v in res.items():
        if k.startswith("K") and "test" in v:
            t = v["test"]["tau_0.5"]; print(k, f"F1={t['f1']:.4f} PR-AUC={t['pr_auc']:.4f}")
        elif k.startswith("K4"):
            print(k, {b: round(r["f1"], 3) for b, r in v.items()})
        elif k.startswith("K3img"):
            print(k, f"ROC(label)={v['roc_label']:.3f} ROC(skor->sema)={v['roc_score_to_scheme']:.3f}",
                  " ".join(f"{g}:ROC={v[g]['roc_auc']:.3f}" for g in ("no_scheme", "scheme") if g in v))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--config", default=None)
    ap.add_argument("--k4-models", nargs="*", default=["cnn3", "mnv3s", "effb0"])
    ap.add_argument("--scheme-models", nargs="*", default=["tfidf_lr", "bert_tiny"],
                    help="K3-img tablosuna karşılaştırma için eklenecek URL modelleri (görüntü modelleri --k4-models'den gelir)")
    main(ap.parse_args())
