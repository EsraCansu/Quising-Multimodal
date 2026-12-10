"""Alan adı (eTLD+1) düzeyinde cluster bootstrap (§7.2). Δ = füzyon − en iyi tekil, %95 persentil GA.
python -m src.eval.bootstrap --img cnn3 --url bert_tiny --fusion soft_voting
Yalnızca outputs/preds/*.parquet okur.
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score

from ..config import load_cfg
from ..train.common import load_data, load_preds, write_json


def main(a):
    cfg = load_cfg(a.config)
    P, bc = cfg["_paths"], cfg["eval"]["bootstrap"]
    B = a.B or bc["B"]
    seed = a.seed
    fus = f"fusion_{a.img}_{a.url}_{a.fusion}"
    names = {"img": a.img, "url": a.url, "fusion": fus}
    pr = {k: load_preds(cfg, n, seed, "test") for k, n in names.items()}
    ids = pr["img"].sample_id.values
    assert all((pr[k].sample_id.values == ids).all() for k in pr)
    df = load_data(cfg).set_index("sample_id")
    grp = pd.factorize(df.etld1.reindex(ids).values)[0]
    y = pr["img"].label.values
    G = grp.max() + 1
    rng = np.random.default_rng(cfg["seed"])

    def stats(w):
        r = {}
        for k in pr:
            p = pr[k].p.values
            r[k] = (f1_score(y, p >= 0.5, sample_weight=w, zero_division=0),
                    average_precision_score(y, p, sample_weight=w))
        return r

    pt = stats(np.ones(len(y)))
    rows = []
    for _ in range(B):
        w = np.bincount(rng.integers(0, G, G), minlength=G)[grp].astype(float)
        if w.sum() == 0 or len(np.unique(y[w > 0])) < 2:
            continue
        s = stats(w)
        best_single_f1 = max(s["img"][0], s["url"][0])
        best_single_ap = max(s["img"][1], s["url"][1])
        rows.append({"dF1": s["fusion"][0] - best_single_f1, "dPR": s["fusion"][1] - best_single_ap,
                     **{f"{k}_f1": v[0] for k, v in s.items()}, **{f"{k}_pr": v[1] for k, v in s.items()}})
    R = pd.DataFrame(rows)
    lo, hi = (1 - bc["ci"]) / 2 * 100, (1 + bc["ci"]) / 2 * 100
    out = {"B_used": len(R), "models": names, "point": {k: {"f1": v[0], "pr_auc": v[1]} for k, v in pt.items()}}
    for c in R.columns:
        out[c] = {"mean": float(R[c].mean()), "lo": float(np.percentile(R[c], lo)), "hi": float(np.percentile(R[c], hi))}
    for c, lab in [("dF1", "ΔF1"), ("dPR", "ΔPR-AUC")]:
        o = out[c]
        verdict = "0'ı içeriyor -> görüntü dalı anlamlı katkı sağlamadı" if o["lo"] <= 0 <= o["hi"] else \
            ("anlamlı iyileşme" if o["lo"] > 0 else "füzyon tekilden kötü")
        print(f"{lab}: {o['mean']:+.5f}  %95 GA [{o['lo']:+.5f}, {o['hi']:+.5f}]  {verdict}")
    write_json(P.metrics / f"bootstrap_{a.img}_{a.url}_{a.fusion}_s{seed}.json", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--img", required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--fusion", default="soft_voting", choices=["soft_voting", "mlp", "lr_stacker"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--B", type=int, default=None)
    ap.add_argument("--config", default=None)
    main(ap.parse_args())
