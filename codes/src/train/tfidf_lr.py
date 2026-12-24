"""U0: char n-gram TF-IDF + Logistic Regression (klasik taban). Vectorizer yalnızca train'e fit edilir.
python -m src.train.tfidf_lr [--solver sgd]   (saga yavaş kalırsa, §15.5-9; değişiklik raporlanır)
"""
import argparse
import pickle
import time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import average_precision_score

from ..config import load_cfg, set_seed
from ..eval.metrics import report, tune_thresholds
from .common import SPLITS, Timer, load_data, save_preds, write_json


def main(a):
    cfg = load_cfg(a.config)
    P, mc = cfg["_paths"], cfg["models"]["tfidf_lr"]
    col = a.column or cfg["data"]["url_column"]
    suffix = "" if col == cfg["data"]["url_column"] else ("_k3" if col == "url_noscheme" else f"_{col}")
    name = "tfidf_lr" + suffix + ("" if a.split == "group" else "_rand")
    set_seed(a.seed)
    df = load_data(cfg, a.split, a.train_fraction)
    tr, va = df[df.split == "train"], df[df.split == "val_A"]
    solver = a.solver or mc["solver"]
    with Timer() as T:
        vec = TfidfVectorizer(analyzer=mc["analyzer"], ngram_range=tuple(mc["ngram"]), min_df=mc["min_df"],
                              max_features=mc["max_features"], sublinear_tf=mc["sublinear_tf"],
                              lowercase=mc["lowercase"], dtype=np.float32)
        Xtr = vec.fit_transform(tr[col])
        Xva = vec.transform(va[col])
        cw = "balanced" if cfg["loss"]["class_weight"] == "balanced" else None
        best, best_clf, best_C, grid = -1, None, None, []
        for C in mc["C_grid"]:
            if solver == "sgd":   # C ≈ 1/(alpha·n)
                clf = SGDClassifier(loss="log_loss", alpha=1.0 / (C * Xtr.shape[0]), random_state=a.seed, class_weight=cw)
            else:
                clf = LogisticRegression(solver="saga", C=C, max_iter=mc["max_iter"], class_weight=cw, random_state=a.seed)
            t0 = time.time(); clf.fit(Xtr, tr.label.values)
            ap = average_precision_score(va.label.values, clf.decision_function(Xva))
            print(f"C={C}: val_A PR-AUC={ap:.4f} ({time.time() - t0:.0f}s)")
            grid.append({"C": C, "val_A_pr_auc": float(ap)})
            if ap > best:
                best, best_clf, best_C = ap, clf, C
    out = {"model": name, "seed": a.seed, "train_sec": T.s, "n_train": len(tr), "solver": solver,
           "C": best_C, "C_grid_result": grid, "C_at_grid_edge": best_C in (min(mc["C_grid"]), max(mc["C_grid"])),
           "best_val_A_pr_auc": best, "n_features": int(Xtr.shape[1]), "column": col}
    thr = thr_f = None
    for sp in SPLITS:
        d = df[df.split == sp]
        with Timer() as TI:
            lg = best_clf.decision_function(vec.transform(d[col]))
        save_preds(cfg, name, a.seed, sp, d, lg)
        p = 1 / (1 + np.exp(-lg))
        if sp == "val_A":
            thr, thr_f = tune_thresholds(d.label.values, p, cfg["eval"]["fpr_target"])
            out["tau_star"], out["tau_fpr"] = thr, thr_f
        out[sp] = report(d.label.values, p, thr, cfg["eval"]["fpr_target"], thr_f); out[sp]["infer_sec"] = TI.s
    (P.ckpt / f"{name}_s{a.seed}").mkdir(parents=True, exist_ok=True)
    with open(P.ckpt / f"{name}_s{a.seed}" / "model.pkl", "wb") as f:
        pickle.dump({"vec": vec, "clf": best_clf}, f)
    write_json(P.metrics / f"{name}_s{a.seed}.json", out)
    print("test:", {k: round(v, 4) for k, v in out["test"]["tau_0.5"].items() if k in ("f1", "pr_auc", "fpr", "macro_f1")})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", default="group", choices=["group", "random"])
    ap.add_argument("--column", default=None, choices=["url_model", "url_noscheme", "url_text"])
    ap.add_argument("--solver", default=None, choices=["saga", "sgd"])
    ap.add_argument("--train-fraction", type=float, default=None)
    main(ap.parse_args())
