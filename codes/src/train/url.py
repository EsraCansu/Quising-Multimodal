"""URL Transformer ince ayarı: U1 bert_tiny, U2 deberta_s, U3 modernbert (E2). lr/batch/epoch yazar değerleri.
python -m src.train.url --model bert_tiny --seed 42 [--column url_noscheme]   (K3)
"""
import argparse
import shutil

import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.metrics import average_precision_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                          Trainer, TrainingArguments)

from ..config import load_cfg, set_seed
from ..eval.metrics import best_f1_threshold, report
from .common import SPLITS, Timer, load_data, save_preds, write_json


class UrlDS(Dataset):
    """Tokenize edilmiş URL'ler (HF datasets bağımlılığı gerekmez)."""

    def __init__(self, tok, df, col, max_len):
        enc = tok(df[col].tolist(), truncation=True, max_length=max_len)
        self.ids, self.y = enc["input_ids"], df.label.astype(int).tolist()
        self.extra = {k: enc[k] for k in enc.keys() if k not in ("input_ids",)}

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        d = {"input_ids": self.ids[i], "labels": self.y[i]}
        d.update({k: v[i] for k, v in self.extra.items()})
        return d


def to_ds(tok, df, col, max_len):
    return UrlDS(tok, df, col, max_len)


def softmax_p1(lg):
    e = np.exp(lg - lg.max(1, keepdims=True))
    return (e / e.sum(1, keepdims=True))[:, 1]


def metrics_fn(ev):
    lg, y = ev
    return {"pr_auc": float(average_precision_score(y, softmax_p1(lg)))}


def main(a):
    cfg = load_cfg(a.config)
    P = cfg["_paths"]
    mc, tc = cfg["models"][a.model], cfg["transformer"]
    col = a.column or cfg["data"]["url_column"]
    name = a.model + ("" if col == cfg["data"]["url_column"] and a.split == "group" else
                      ("_k3" if col == "url_noscheme" else "") + ("" if a.split == "group" else "_rand"))
    set_seed(a.seed, cfg["train"]["deterministic"])
    cuda = torch.cuda.is_available()

    df = load_data(cfg, a.split, a.train_fraction)
    tr = df[df.split == "train"]
    if a.max_train:
        tr = tr.sample(min(a.max_train, len(tr)), random_state=a.seed)
    va = df[df.split == "val_A"]
    tok = AutoTokenizer.from_pretrained(mc["ckpt"])
    lens = [len(x) for x in tok(tr[col].tolist()[:50000], truncation=False)["input_ids"]]
    p99 = int(np.percentile(lens, 99))
    print(f"[{name}] train={len(tr)} token uzunluğu p99={p99} (max_len={mc['max_len']})"
          + ("  !! p99 > max_len: config'te max_len'i 256 yapmayı düşünün (§4.2)" if p99 > mc["max_len"] else ""))
    model = AutoModelForSequenceClassification.from_pretrained(mc["ckpt"], num_labels=2)

    ck_dir = P.ckpt / f"{name}_s{a.seed}"
    ck_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(cfg["_path"], ck_dir / "config.yaml")
    args = TrainingArguments(
        output_dir=str(ck_dir / "trainer"), learning_rate=mc["lr"],
        per_device_train_batch_size=mc["batch"], per_device_eval_batch_size=tc["eval_batch"],
        num_train_epochs=a.epochs or mc["epochs"], weight_decay=tc["weight_decay"],
        warmup_ratio=tc["warmup_ratio"], lr_scheduler_type=tc["lr_scheduler"],
        eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True,
        metric_for_best_model="pr_auc", greater_is_better=True, save_total_limit=2, seed=a.seed,
        logging_steps=tc["logging_steps"], report_to=["tensorboard"], logging_dir=str(P.tb / f"{name}_s{a.seed}"),
        fp16=cuda and not mc["bf16"], bf16=cuda and mc["bf16"],
        dataloader_num_workers=0 if a.workers is None else a.workers, use_cpu=not cuda,
    )
    trainer = Trainer(model=model, args=args, train_dataset=to_ds(tok, tr, col, mc["max_len"]),
                      eval_dataset=to_ds(tok, va, col, mc["max_len"]), compute_metrics=metrics_fn,
                      data_collator=DataCollatorWithPadding(tok))
    with Timer() as T:
        trainer.train()
    trainer.save_model(str(ck_dir / "best"))
    tok.save_pretrained(str(ck_dir / "best"))

    out = {"model": name, "seed": a.seed, "train_sec": T.s, "n_train": len(tr), "token_p99": p99, "column": col}
    thr = None
    for sp in SPLITS:
        d = df[df.split == sp]
        with Timer() as TI:
            lg = trainer.predict(to_ds(tok, d, col, mc["max_len"])).predictions
        lg = lg[:, 1] - lg[:, 0]                       # logit(p_mal)
        save_preds(cfg, name, a.seed, sp, d, lg)
        p = 1 / (1 + np.exp(-lg))
        if sp == "val_A":
            thr = best_f1_threshold(d.label.values, p); out["tau_star"] = thr
        out[sp] = report(d.label.values, p, thr, cfg["eval"]["fpr_target"]); out[sp]["infer_sec"] = TI.s
    write_json(P.metrics / f"{name}_s{a.seed}.json", out)
    print("test:", {k: round(v, 4) for k, v in out["test"]["tau_0.5"].items() if k in ("f1", "pr_auc", "fpr", "macro_f1")})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["bert_tiny", "deberta_s", "modernbert"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", default="group", choices=["group", "random"])
    ap.add_argument("--column", default=None, choices=["url_model", "url_noscheme", "url_text"])
    ap.add_argument("--train-fraction", type=float, default=None)
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None, help="yalnızca duman testi; varsayılan config (5)")
    ap.add_argument("--workers", type=int, default=None)
    main(ap.parse_args())
