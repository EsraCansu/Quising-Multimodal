"""Ham veri denetimi (§13.2): ham dosyaları DEĞİŞTİRMEZ; outputs/audit.json yazar.
python -m scripts.00_audit"""
import argparse, json
from collections import Counter
from pathlib import PureWindowsPath

import pandas as pd

from src.config import load_cfg
from src.data.clean import clean_ws, is_ip_host, looks_mojibake, scheme_of
from src.data.qr_io import csv_key, member_index, read_qr_csv


def url_stats(urls: pd.Series) -> dict:
    u = urls.map(clean_ws)
    sch = u.map(scheme_of)
    lens = u.str.len()
    return {"n": int(len(u)),
            "scheme_counts": {k or "<yok>": int(v) for k, v in Counter(sch).items()},
            "ip_host": int(u.map(is_ip_host).sum()),
            "non_ascii": int(u.map(lambda s: not s.isascii()).sum()),
            "mojibake_suspect": int(u.map(looks_mojibake).sum()),
            "had_trailing_ws": int((urls != u).sum()),
            "len_mean": float(lens.mean()), "len_p50": float(lens.median()),
            "len_p99": float(lens.quantile(.99)), "len_max": int(lens.max()),
            "exact_duplicates": int(u.duplicated().sum())}


def main(a):
    cfg = load_cfg(a.config); P = cfg["_paths"]
    report, qr = {}, {}
    for prefix, zname in cfg["zips"].items():
        df, pngs = read_qr_csv(P.raw_qr / zname)
        base = Counter(PureWindowsPath(p).name for p in pngs)
        mem = member_index(pngs)
        csv_missing = int((~df["qr_path"].map(csv_key).isin(mem)).sum())
        folders = Counter(p.split("/")[-3] if p.count("/") >= 2 else "?" for p in pngs)
        report[f"zip_{prefix}"] = {"csv_rows": len(df), "png_files": len(pngs),
                                   "dup_png_basenames_in_zip": sum(c > 1 for c in base.values()),
                                   "csv_paths_missing_in_zip": csv_missing,
                                   "png_by_folder": dict(folders),
                                   "url": url_stats(df["url"])}
        qr[prefix] = df.assign(label=int(prefix == "mal"))
    b = set(qr["ben"]["qr_path"].map(lambda p: PureWindowsPath(p).name))
    m = set(qr["mal"]["qr_path"].map(lambda p: PureWindowsPath(p).name))
    report["basename_collisions_between_classes"] = len(b & m)
    allq = pd.concat(qr.values())
    allq["u"] = allq["url"].map(clean_ws)
    report["cross_label_conflicts_raw"] = int((allq.groupby("u")["label"].nunique() > 1).sum())
    main_df = pd.read_csv(P.raw_url_csv, usecols=["url", "target"], dtype={"url": str}, keep_default_na=False)
    main_df["u"] = main_df["url"].map(clean_ws)
    merged = allq.merge(main_df[["u", "target"]].drop_duplicates("u"), on="u", how="left")
    report["main_csv"] = {"url": url_stats(main_df["url"]),
                          "qr_rows_not_in_main": int(merged["target"].isna().sum()),
                          "label_disagree_with_main": int((merged["target"].notna() & (
                              pd.to_numeric(merged["target"], errors="coerce") != merged["label"])).sum())}
    (P.outputs).mkdir(parents=True, exist_ok=True)
    (P.outputs / "audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default=None); main(ap.parse_args())
