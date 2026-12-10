"""Dondurulmuş bölmeler: splits/group_seed42.parquet (+ random_seed42.parquet). python -m scripts.06_split --seed 42"""
import argparse, json

import pandas as pd

from src.config import load_cfg, split_name
from src.data.split import check_split, group_split, random_split


def main(a):
    cfg = load_cfg(a.config); P = cfg["_paths"]
    if a.seed is not None:
        cfg["seed"] = a.seed
    pairs = pd.read_parquet(P.processed / "pairs.parquet")
    sel = ["decode_verified"] if cfg["data"]["pair_set"] == "decode_verified" else ["decode_verified", "mapping_verified"]
    df = pairs[pairs.pair_set.isin(sel)].reset_index(drop=True)
    print(f"pair_set={cfg['data']['pair_set']}  n={len(df)}")
    g = group_split(df, cfg)
    print("== grup bölme =="); check_split(df, g, strict_group=True)
    r = random_split(df, cfg)
    print("== rastgele bölme (E4) =="); leak = check_split(df, r, strict_group=False)
    pd.DataFrame({"sample_id": df.sample_id, "split": g}).to_parquet(P.splits / f"{split_name(cfg, 'group')}.parquet")
    pd.DataFrame({"sample_id": df.sample_id, "split": r}).to_parquet(P.splits / f"{split_name(cfg, 'random')}.parquet")
    (P.outputs / "random_split_domain_leak.json").write_text(json.dumps({"test_domain_in_train": leak}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default=None)
    ap.add_argument("--seed", type=int, default=None); main(ap.parse_args())
