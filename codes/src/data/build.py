"""Sütunları üretme, eşleşme durumu, dedup (implementation.md §13.5)."""
import numpy as np
import pandas as pd

from .clean import (clean_ws, ensure_scheme, etld1, fix_mojibake, looks_mojibake, scheme_of,
                    strip_scheme, url_norm)


def match_status(url_csv: str, decoded) -> str:
    if decoded is None or decoded == "" or (isinstance(decoded, float) and np.isnan(decoded)):
        return "fail"
    a, d = clean_ws(url_csv), clean_ws(decoded)
    if a == d:
        return "match"
    if fix_mojibake(a) == d:
        return "match_after_fix"
    return "mismatch"


def build_url_columns(df: pd.DataFrame) -> pd.DataFrame:
    """df: sample_id, label, url_csv, url_decoded, decode_method"""
    df = df.copy()
    df["match_status"] = [match_status(a, d) for a, d in zip(df.url_csv, df.url_decoded)]
    ok = df.match_status.isin(["match", "match_after_fix"])
    raw = df.url_csv.map(clean_ws)
    df["mojibake_fixed"] = ~ok & raw.map(looks_mojibake)
    df["url_text"] = np.where(ok, df.url_decoded.fillna("").map(clean_ws), raw.map(fix_mojibake))
    df["had_scheme"] = df.url_text.map(lambda u: scheme_of(u) != "")
    df["url_model"] = df.url_text.map(ensure_scheme)
    df["url_noscheme"] = df.url_model.map(strip_scheme)
    df["url_norm"] = df.url_text.map(url_norm)
    df["etld1"] = df.url_model.map(etld1)
    df["pair_set"] = np.where(ok, "decode_verified",
                              np.where(df.match_status == "fail", "mapping_verified", "excluded"))
    return df


def dedup(df: pd.DataFrame):
    n0 = len(df)
    n_lab = df.groupby("url_norm")["label"].nunique()
    conflicts = n_lab[n_lab > 1].index
    df = df[~df.url_norm.isin(conflicts) & (df.pair_set != "excluded")]
    rank = df.pair_set.map({"decode_verified": 0, "mapping_verified": 1})
    df = (df.assign(_r=rank).sort_values(["url_norm", "_r", "sample_id"])
            .drop_duplicates("url_norm", keep="first").drop(columns="_r"))
    log = {"before": n0, "label_conflict_keys": int(len(conflicts)), "after": int(len(df)),
           "by_pair_set": {k: int(v) for k, v in df.pair_set.value_counts().items()},
           "by_label": {str(k): int(v) for k, v in df.label.value_counts().items()}}
    return df.sort_values("sample_id").reset_index(drop=True), log
