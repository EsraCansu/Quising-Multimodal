"""Metrikler (implementation.md §7.1). Pozitif sınıf = malicious (1)."""
import numpy as np
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_fscore_support,
                             roc_auc_score, roc_curve)


def best_f1_threshold(y, p):
    ts = np.unique(np.quantile(p, np.linspace(0.001, 0.999, 999)))
    f = [f1_score(y, p >= t, zero_division=0) for t in ts]
    return float(ts[int(np.argmax(f))])


def threshold_at_fpr(y, p, target=0.01):
    """val_A'da FPR <= target koşulunu sağlayan EN KÜÇÜK eşik (= o FPR'da en yüksek recall).
    F1-maks eşik zayıf modellerde dejenere olabiliyor (ör. K1/K2'de her şeyi pozitif diyip FPR=1.0);
    güvenlik senaryosu için asıl işletme eşiği budur."""
    y, p = np.asarray(y).astype(int), np.asarray(p, dtype=float)
    neg = np.sort(p[y == 0])[::-1]
    if len(neg) == 0:
        return 0.5
    k = int(np.floor(target * len(neg)))               # en fazla k negatif eşiğin üstünde kalabilir
    t = neg[k] if k < len(neg) else neg[-1]
    return float(np.nextafter(t, np.inf))               # p >= t: t'ye eşit negatifler dışarıda kalsın


def tune_thresholds(y, p, fpr_target=0.01):
    """(tau_tuned: val_A max-F1, tau_fpr: val_A'da FPR<=fpr_target)."""
    return best_f1_threshold(y, p), threshold_at_fpr(y, p, fpr_target)


def recall_at_fpr(y, p, target=0.01):
    fpr, tpr, _ = roc_curve(y, p)
    ok = fpr <= target
    return float(tpr[ok].max()) if ok.any() else 0.0


def compute(y, p, thr=0.5, fpr_target=0.01):
    y, p = np.asarray(y).astype(int), np.asarray(p, dtype=float)
    pred = (p >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    mp, mr, mf, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    two = len(np.unique(y)) == 2
    return {
        "thr": float(thr), "n": int(len(y)),
        "accuracy": (tp + tn) / max(len(y), 1), "precision": float(pr), "recall": float(rc), "f1": float(f1),
        "pr_auc": float(average_precision_score(y, p)) if two else float("nan"),
        "roc_auc": float(roc_auc_score(y, p)) if two else float("nan"),
        "fpr": fp / max(fp + tn, 1),
        "recall_at_fpr": recall_at_fpr(y, p, fpr_target) if two else float("nan"),
        "macro_precision": float(mp), "macro_recall": float(mr), "macro_f1": float(mf),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        # eşik tek sınıf tahmin ettiriyorsa (ör. K1/K2'de max-F1 eşiği her şeye "malicious" der: FPR=1, F1=2π/(1+π))
        # eşiğe bağlı metrikler anlamsızdır -> özet tabloda N/A yazılır; yalnızca PR-AUC/ROC-AUC raporlanmalı
        "degenerate": bool(tp + fp == 0 or tn + fn == 0),
    }


def report(y, p, thr_tuned, fpr_target=0.01, thr_fpr=None):
    """Eşikler: tau=0.5, val_A'da seçilen tau* (max-F1) ve (verilirse) val_A'da FPR<=hedef eşiği tau_fpr."""
    r = {"tau_0.5": compute(y, p, 0.5, fpr_target), "tau_tuned": compute(y, p, thr_tuned, fpr_target)}
    if thr_fpr is not None:
        r["tau_fpr"] = compute(y, p, thr_fpr, fpr_target)
    return r


def eval_splits(y_by_split, p_by_split, fpr_target=0.01, tune_on="val_A"):
    """Tüm kümeleri raporlar; eşikler yalnızca tune_on kümesinde seçilir (test HİÇ kullanılmaz).
    Döner: (rapor sözlüğü, tau_tuned, tau_fpr)."""
    t1, t2 = tune_thresholds(y_by_split[tune_on], p_by_split[tune_on], fpr_target)
    out = {sp: report(y_by_split[sp], p_by_split[sp], t1, fpr_target, t2) for sp in y_by_split}
    return out, t1, t2


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))
