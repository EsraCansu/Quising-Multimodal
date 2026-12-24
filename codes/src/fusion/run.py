"""Çok modlu füzyon (§5): kalibrasyon, weighted soft voting, MLP late fusion, LR stacker.
python -m src.fusion.run --img cnn3 --url bert_tiny --seed 42
Test kümesi seçimde HİÇBİR aşamada kullanılmaz; val_A: T, w, tau*; val_B: yalnızca stacker eğitimi.
"""
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from ..config import load_cfg, set_seed
from ..eval.metrics import logit, report, sigmoid, tune_thresholds
from ..train.common import load_preds, save_preds, write_json


def fit_temperature(z, y):
    """Tek parametreli temperature scaling: NLL minimizasyonu (val_A)."""
    def nll(logT):
        p = np.clip(sigmoid(z / np.exp(logT)), 1e-7, 1 - 1e-7)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    return float(np.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x))


def ece(y, p, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    return float(sum((idx == b).mean() * abs(y[idx == b].mean() - p[idx == b].mean())
                     for b in range(bins) if (idx == b).any()))


class MLP(nn.Module):
    def __init__(self, hidden, drop):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, hidden), nn.ReLU(), nn.Dropout(drop), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(1)


def train_mlp(Z, y, mc, seed):
    set_seed(seed)
    n = len(y); rng = np.random.default_rng(seed)
    idx = rng.permutation(n); k = int(n * mc["inner_val"])
    vi, ti = idx[:k], idx[k:]
    Zt, yt = torch.tensor(Z, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
    m = MLP(mc["hidden"], mc["dropout"])
    opt = torch.optim.Adam(m.parameters(), lr=mc["lr"], weight_decay=mc["wd"])
    crit = nn.BCEWithLogitsLoss()
    best, best_state, bad = 1e9, None, 0
    for ep in range(mc["epochs"]):
        m.train(); perm = torch.tensor(rng.permutation(ti))
        for i in range(0, len(perm), mc["batch"]):
            b = perm[i:i + mc["batch"]]
            opt.zero_grad(); crit(m(Zt[b]), yt[b]).backward(); opt.step()
        m.eval()
        with torch.no_grad():
            l = crit(m(Zt[vi]), yt[vi]).item()
        if l < best - 1e-6:
            best, bad = l, 0; best_state = {k_: v.clone() for k_, v in m.state_dict().items()}
        else:
            bad += 1
            if bad >= 8:
                break
    m.load_state_dict(best_state); m.eval()
    return m


def main(a):
    cfg = load_cfg(a.config)
    P, fc = cfg["_paths"], cfg["fusion"]
    seed = a.seed
    name = f"fusion_{a.img}_{a.url}"
    L = {}
    for sp in ["val_A", "val_B", "test"]:
        di, du = load_preds(cfg, a.img, seed, sp), load_preds(cfg, a.url, seed, sp)
        assert (di.sample_id.values == du.sample_id.values).all(), "tahmin dosyalarında sample_id sırası/kümesi farklı"
        L[sp] = (di.sample_id.values, di.label.values, di.logit.values, du.logit.values)

    # --- 1) Kalibrasyon: T yalnızca val_A'da ---
    yA = L["val_A"][1]
    Ti, Tu = fit_temperature(L["val_A"][2], yA), fit_temperature(L["val_A"][3], yA)
    cal = {sp: (L[sp][2] / Ti, L[sp][3] / Tu) for sp in L}
    out = {"img": a.img, "url": a.url, "seed": seed, "T_img": Ti, "T_url": Tu,
           "ece_val_A": {"img_raw": ece(yA, sigmoid(L["val_A"][2]), fc["ece_bins"]),
                         "img_cal": ece(yA, sigmoid(cal["val_A"][0]), fc["ece_bins"]),
                         "url_raw": ece(yA, sigmoid(L["val_A"][3]), fc["ece_bins"]),
                         "url_cal": ece(yA, sigmoid(cal["val_A"][1]), fc["ece_bins"])}}
    pc = {sp: (sigmoid(cal[sp][0]), sigmoid(cal[sp][1])) for sp in cal}

    # --- 2) Weighted soft voting: w val_A PR-AUC ile ---
    step = fc["soft_voting"]["w_grid_step"]
    ws = np.round(np.arange(0, 1 + 1e-9, step), 4)
    curve = [(float(w), float(average_precision_score(yA, w * pc["val_A"][0] + (1 - w) * pc["val_A"][1]))) for w in ws]
    best_ap = max(c[1] for c in curve)
    w_star = next(w for w, ap in curve if ap >= best_ap - 1e-12)          # eşitlikte küçük w
    pd.DataFrame(curve, columns=["w", "val_A_pr_auc"]).to_csv(P.metrics / f"{name}_w_curve_s{seed}.csv", index=False)
    out["sv_params"] = {"w_star": w_star, "val_A_pr_auc": best_ap}

    def fused_sv(sp):
        return w_star * pc[sp][0] + (1 - w_star) * pc[sp][1]

    # --- 3) Stacker'lar: yalnızca val_B ---
    Zb = np.c_[cal["val_B"][0], cal["val_B"][1]]
    yB = L["val_B"][1]
    mlp = train_mlp(Zb, yB, fc["mlp"], seed)
    lr = LogisticRegression(max_iter=1000).fit(Zb, yB)

    def fused_mlp(sp):
        with torch.no_grad():
            return sigmoid(mlp(torch.tensor(np.c_[cal[sp][0], cal[sp][1]], dtype=torch.float32)).numpy())

    def fused_lr(sp):
        return lr.predict_proba(np.c_[cal[sp][0], cal[sp][1]])[:, 1]

    out["lr_stacker_coef"] = lr.coef_.ravel().tolist()
    methods = {"soft_voting": fused_sv, "mlp": fused_mlp, "lr_stacker": fused_lr}
    for mname, fn in methods.items():
        tag = f"{name}_{mname}"
        thr, thr_f = tune_thresholds(yA, fn("val_A"), cfg["eval"]["fpr_target"])   # tau*, tau_fpr val_A'da (ortak politika)
        out[mname] = {"tau_star": thr, "tau_fpr": thr_f}
        for sp in ["val_A", "val_B", "test"]:
            p = fn(sp)
            save_preds(cfg, tag, seed, sp, pd.DataFrame({"sample_id": L[sp][0], "label": L[sp][1]}), logit(p))
            out[mname][sp] = report(L[sp][1], p, thr, cfg["eval"]["fpr_target"], thr_f)
    write_json(P.metrics / f"{name}_s{seed}.json", out)

    print(f"T_img={Ti:.2f} T_url={Tu:.2f}  w*={w_star}  (w*≈0 -> görüntü katkısı yok)")
    for mname in methods:
        t = out[mname]["test"]["tau_0.5"]
        print(f"{mname:12s} test F1={t['f1']:.4f} PR-AUC={t['pr_auc']:.4f} FPR={t['fpr']:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--img", required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--config", default=None)
    main(ap.parse_args())
