"""QR CSV'lerini oku -> interim/index.parquet (sample_id = f"{ben|mal}_{sıra:06d}").
python -m scripts.01_index [--limit N]   (N: sınıf başına rastgele örnek; duman testi için)"""
import argparse

import pandas as pd

from src.config import load_cfg
from src.data.clean import clean_ws
from src.data.qr_io import csv_key, member_index, read_qr_csv


def main(a):
    cfg = load_cfg(a.config); P = cfg["_paths"]
    parts = []
    for prefix, zname in cfg["zips"].items():
        df, pngs = read_qr_csv(P.raw_qr / zname)
        mem = member_index(pngs)
        df = df.reset_index(drop=True)
        out = pd.DataFrame({"sample_id": [f"{prefix}_{i:06d}" for i in range(len(df))],
                            "label": int(prefix == "mal"), "zip": zname, "url_csv": df["url"],
                            "qr_path": df["qr_path"]})
        out["zip_member"] = df["qr_path"].map(lambda p: mem.get(csv_key(p)))
        print(prefix, len(out), "eksik üye:", int(out.zip_member.isna().sum()))
        out = out[out.zip_member.notna()]
        if a.limit:
            out = out.sample(min(a.limit, len(out)), random_state=cfg["seed"])
        parts.append(out)
    idx = pd.concat(parts).sort_values("sample_id").reset_index(drop=True)
    main_df = pd.read_csv(P.raw_url_csv, usecols=["url", "target"], dtype={"url": str}, keep_default_na=False)
    main_set = set(main_df["url"].map(clean_ws))
    idx["in_main_csv"] = idx.url_csv.map(clean_ws).isin(main_set)
    idx.to_parquet(P.interim / "index.parquet")
    print(idx.groupby("label").size().to_dict(), "->", P.interim / "index.parquet")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default=None)
    ap.add_argument("--limit", type=int, default=None); main(ap.parse_args())
