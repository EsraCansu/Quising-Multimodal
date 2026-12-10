"""Metrikler (implementation.md §7.1). Pozitif sınıf = malicious (1)."""
import numpy as np
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_fscore_support,
                             roc_auc_score, roc_curve)


def best_f1_threshold(y, p):
    ts = np.unique(np.quantile(p, np.linspace(0.001, 0.999, 999)))
    f = [f1_score(y, p >= t, zero_division=0) for t in ts]
    return float(ts[int(np.argmax(f))])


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
    }


def report(y, p, thr_tuned, fpr_target=0.01):
    """İki eşik: tau=0.5 ve val_A'da seçilen tau*."""
    return {"tau_0.5": compute(y, p, 0.5, fpr_target), "tau_tuned": compute(y, p, thr_tuned, fpr_target)}


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))
