"""Bölme ve sızıntı testi (implementation.md §3.5, §13.6)."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit

PARTS = ["train", "val_A", "val_B", "test"]


def _names(cfg):
    s = cfg["data"]["split"]
    m = {}
    for k in s["test"]:
        m[k] = "test"
    for k in s["val_A"]:
        m[k] = "val_A"
    for k in s["val_B"]:
        m[k] = "val_B"
    return m


def group_split(df, cfg):
    s = cfg["data"]["split"]
    sgkf = StratifiedGroupKFold(n_splits=s["n_folds"], shuffle=True, random_state=cfg["seed"])
    fold = np.empty(len(df), dtype=np.int8)
    for k, (_, te) in enumerate(sgkf.split(np.zeros(len(df)), df.label, groups=df[s["group"]])):
        fold[te] = k
    names = _names(cfg)
    return pd.Series([names.get(f, "train") for f in fold], index=df.index, name="split")


def random_split(df, cfg):
    """E4: aynı oranlar (%70/%20/%10), grup yok."""
    seed = cfg["seed"]
    y, idx = df.label.values, np.arange(len(df))
    s = np.array(["train"] * len(df), dtype=object)
    rest, test = next(StratifiedShuffleSplit(1, test_size=0.10, random_state=seed).split(idx, y))
    s[test] = "test"
    _, val = next(StratifiedShuffleSplit(1, test_size=0.20 / 0.90, random_state=seed).split(rest, y[rest]))
    va, vb = next(StratifiedShuffleSplit(1, test_size=0.5, random_state=seed).split(rest[val], y[rest[val]]))
    s[rest[val][va]], s[rest[val][vb]] = "val_A", "val_B"
    return pd.Series(s, index=df.index, name="split")


def check_split(df, split, strict_group=True):
    parts = {k: df[split == k] for k in PARTS}
    for a in PARTS:
        for b in PARTS:
            if a < b:
                assert not set(parts[a].url_norm) & set(parts[b].url_norm), f"URL sızıntısı {a}-{b}"
                if strict_group:
                    assert not set(parts[a].etld1) & set(parts[b].etld1), f"alan adı sızıntısı {a}-{b}"
    test_dom = set(parts["test"].etld1)
    leak = len(test_dom & set(parts["train"].etld1)) / max(len(test_dom), 1)
    stats = df.groupby(split)["label"].agg(["size", "mean"])
    print(stats, f"\ntest alan adı train'de de var: %{100 * leak:.1f}")
    rates = stats["mean"]
    assert rates.max() - rates.min() <= 0.01 or len(df) < 5000, "sınıf oranı kümeler arasında ±1 puanı aşıyor"
    return leak


def subsample_train(df, frac, seed):
    """B planı: train'i sınıf ve alan adı yapısı korunarak küçültür (val/test dokunulmaz)."""
    if frac >= 1.0:
        return df
    sgkf = StratifiedGroupKFold(n_splits=max(2, round(1 / frac)), shuffle=True, random_state=seed)
    _, keep = next(sgkf.split(np.zeros(len(df)), df.label, groups=df.etld1))
    return df.iloc[keep]
