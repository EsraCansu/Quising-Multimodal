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


def large_groups(df, cfg):
    """cfg.data.large_group.policy == 'train' ise >= min_size örnekli grupların kümesi (yalnızca train'e gider)."""
    lg = cfg["data"].get("large_group") or {}
    if lg.get("policy", "none") != "train":
        return set()
    vc = df[cfg["data"]["split"]["group"]].value_counts()
    return set(vc[vc >= int(lg["min_size"])].index)


def group_split(df, cfg):
    s = cfg["data"]["split"]
    big = large_groups(df, cfg)
    forced = df[s["group"]].isin(big).values             # dev gruplar: yalnızca train (hiç veri atılmaz)
    rest = np.flatnonzero(~forced)
    sgkf = StratifiedGroupKFold(n_splits=s["n_folds"], shuffle=True, random_state=cfg["seed"])
    fold = np.full(len(df), -1, dtype=np.int16)
    sub = df.iloc[rest]
    for k, (_, te) in enumerate(sgkf.split(np.zeros(len(sub)), sub.label, groups=sub[s["group"]])):
        fold[rest[te]] = k
    if big:
        print(f"dev gruplar (>= {cfg['data']['large_group']['min_size']} örnek) yalnızca train'e: {len(big)} grup, "
              f"{int(forced.sum())} satır, pozitif oranı {df.label.values[forced].mean():.3f}")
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
    top = {k: (parts[k].etld1.value_counts(normalize=True).head(1).round(4).to_dict()) for k in PARTS if len(parts[k])}
    print(stats, f"\ntest alan adı train'de de var: %{100 * leak:.1f}", "\nen büyük grup payı:", top)
    # val_A / val_B / test birbirleriyle kıyaslanabilir olmalı (±1 puan). Dev gruplar train'e zorlandığında train'in
    # sınıf oranı bilinçli olarak farklı olabilir; bu yüzden train bu kontrole girmez, yalnızca raporlanır.
    rates = stats["mean"].drop("train", errors="ignore")
    assert rates.max() - rates.min() <= 0.01 or len(df) < 5000, "sınıf oranı val/test kümeleri arasında ±1 puanı aşıyor"
    return leak


def subsample_train(df, frac, seed):
    """B planı: train'i sınıf ve alan adı yapısı korunarak küçültür (val/test dokunulmaz)."""
    if frac >= 1.0:
        return df
    sgkf = StratifiedGroupKFold(n_splits=max(2, round(1 / frac)), shuffle=True, random_state=seed)
    _, keep = next(sgkf.split(np.zeros(len(df)), df.label, groups=df.etld1))
    return df.iloc[keep]
