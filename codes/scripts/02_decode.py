"""QR çözme (OpenCV -> WeChat -> zxing-cpp), devam ettirilebilir. -> interim/decode/part_*.parquet, interim/decode.parquet
python -m scripts.02_decode --workers 15"""
import argparse, multiprocessing as mp, os, time

import pandas as pd
from tqdm import tqdm

from src.config import load_cfg
from src.data.qr_io import decode_one, init_worker


def _flush(buf, ddir, part):
    """Tamamlanan bir parçayı ATOMİK yaz: önce .tmp'ye yaz, sonra yeniden adlandır.
    Böylece yazma sırasında çökersek yarım/bozuk bir part_*.parquet kalmaz ve resume taraması bozulmaz."""
    tmp = ddir / f"part_{part:05d}.parquet.tmp"
    pd.DataFrame(buf, columns=COLS).to_parquet(tmp)
    os.replace(tmp, ddir / f"part_{part:05d}.parquet")
    return part + 1


def main(a):
    cfg = load_cfg(a.config); P = cfg["_paths"]
    idx = pd.read_parquet(P.interim / "index.parquet")
    ddir = P.interim / "decode"; ddir.mkdir(exist_ok=True)
    for t in ddir.glob("part_*.parquet.tmp"):      # önceki çökmeden kalmış yarım yazımları temizle
        t.unlink()
    done = set()
    for f in ddir.glob("part_*.parquet"):
        done |= set(pd.read_parquet(f, columns=["sample_id"]).sample_id)
    todo = idx[~idx.sample_id.isin(done)]
    print(f"toplam={len(idx)} tamamlanmış={len(done)} kalan={len(todo)}")
    workers = a.workers or cfg["data"]["decode_workers"]
    workers = max(1, min(workers, (os.cpu_count() or 2) - 1))
    chunk = a.chunk or cfg["data"]["decode_chunk"]            # sayı eşiği (varsayılan: config'teki decode_chunk)
    flush_sec = a.flush_sec                                   # zaman eşiği: bu kadar saniyede bir de checkpoint yazılır
    part = len(list(ddir.glob("part_*.parquet")))
    for zname, g in todo.groupby("zip"):
        tasks = list(zip(g.sample_id, g.zip_member))
        with mp.Pool(workers, initializer=init_worker, initargs=(str(P.raw_qr / zname),)) as pool:
            buf = []; last = time.time()
            for r in tqdm(pool.imap_unordered(decode_one, tasks, chunksize=256), total=len(tasks), desc=zname):
                buf.append(r)
                # Checkpoint: ya `chunk` kadar birikti ya da son yazımdan `flush_sec` saniye geçti ->
                # diske yaz. Bir çökmede en fazla bu kadarlık iş kaybolur, en baştan başlanmaz.
                if len(buf) >= chunk or (flush_sec > 0 and time.time() - last >= flush_sec):
                    part = _flush(buf, ddir, part); buf = []; last = time.time()
            if buf:
                part = _flush(buf, ddir, part)
    dec = pd.concat([pd.read_parquet(f) for f in sorted(ddir.glob("part_*.parquet"))]).drop_duplicates("sample_id")
    dec.to_parquet(P.interim / "decode.parquet")
    print(dec.decode_method.value_counts().to_dict())


COLS = ["sample_id", "url_decoded", "decode_method", "qr_version", "img_h", "img_w"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--chunk", type=int, default=None, help="checkpoint sayı eşiği (varsayılan: config decode_chunk)")
    ap.add_argument("--flush-sec", type=float, default=30.0, help="checkpoint zaman eşiği (sn); 0 = kapalı")
    main(ap.parse_args())
