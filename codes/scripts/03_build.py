"""index + decode -> url sütunları, dedup -> processed/pairs.parquet, outputs/dedup_log.json
python -m scripts.03_build"""
import argparse

import pandas as pd

from src.config import load_cfg
from src.data.build import build_url_columns, dedup
from src.train.common import write_json


def main(a):
    cfg = load_cfg(a.config); P = cfg["_paths"]
    idx = pd.read_parquet(P.interim / "index.parquet")
    dec = pd.read_parquet(P.interim / "decode.parquet")
    df = idx.merge(dec, on="sample_id", how="left")
    df["decode_method"] = df.decode_method.fillna("fail")
    df = build_url_columns(df)
    print("match_status:", df.match_status.value_counts().to_dict())
    pairs, log = dedup(df)
    log["match_status"] = {k: int(v) for k, v in df.match_status.value_counts().items()}
    log["decode_fail_by_label"] = {str(k): int(v) for k, v in df[df.match_status == "fail"].label.value_counts().items()}
    log["qr_version_by_label"] = {str(k): {kk: float(vv) for kk, vv in v.items()}
                                  for k, v in pairs.groupby("label").qr_version.describe().to_dict("index").items()}
    log["img_size_by_label"] = {str(k): int(v) for k, v in pairs.groupby("label").img_w.nunique().items()}
    write_json(P.outputs / "dedup_log.json", log)
    top = pairs.etld1.value_counts(normalize=True).head(20)
    print("en büyük eTLD+1 payları:\n", top.round(4).to_string())
    if top.iloc[0] > 0.05:
        print(f"UYARI: tek alan adı kümenin >%5'i ({top.index[0]}) -> sınırlılık olarak raporlayın")
    pairs.to_parquet(P.processed / "pairs.parquet")
    print({k: log[k] for k in ("before", "label_conflict_keys", "after", "by_pair_set", "by_label")})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default=None); main(ap.parse_args())
