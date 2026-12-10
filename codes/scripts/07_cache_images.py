"""224x224 gri uint8 memmap önbelleği (INTER_AREA). pairs.parquet'e img_row yazar (-1: önbellekte yok).
Yalnızca cfg.data.pair_set kümesindeki satırlar önbelleğe alınır. python -m scripts.07_cache_images --size 224"""
import argparse, functools, multiprocessing as mp, os

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.config import load_cfg
from src.data.qr_io import init_worker, load_resized


def main(a):
    cfg = load_cfg(a.config); P = cfg["_paths"]
    size = a.size or cfg["image"]["size"]
    pairs = pd.read_parquet(P.processed / "pairs.parquet")
    sel = ["decode_verified"] if cfg["data"]["pair_set"] == "decode_verified" else ["decode_verified", "mapping_verified"]
    keep = pairs.pair_set.isin(sel).values
    pairs["img_row"] = -1
    pairs.loc[keep, "img_row"] = np.arange(keep.sum())
    n = int(keep.sum())
    print(f"{n} görüntü x {size}x{size} = {n * size * size / 1e9:.1f} GB -> {P.images_npy}")
    mm = np.lib.format.open_memmap(P.images_npy, mode="w+", dtype=np.uint8, shape=(n, size, size))
    workers = a.workers or max(1, (os.cpu_count() or 2) - 1)
    fn = functools.partial(load_resized, size=size)
    sub = pairs[keep]
    for zname, g in sub.groupby("zip"):
        tasks = list(zip(g.img_row.values, g.zip_member.values))
        with mp.Pool(workers, initializer=init_worker, initargs=(str(P.raw_qr / zname),)) as pool:
            for i, arr in tqdm(pool.imap_unordered(fn, tasks, chunksize=256), total=len(tasks), desc=zname):
                mm[i] = arr
    mm.flush()
    pairs.to_parquet(P.processed / "pairs.parquet")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default=None)
    ap.add_argument("--size", type=int, default=None); ap.add_argument("--workers", type=int, default=None)
    main(ap.parse_args())
