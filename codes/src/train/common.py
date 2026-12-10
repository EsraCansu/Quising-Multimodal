"""Eğitim betiklerinin ortak parçaları (implementation.md §15.5)."""
import json
import time

import numpy as np
import pandas as pd

from ..config import split_name
from ..data.split import subsample_train

SPLITS = ["val_A", "val_B", "test"]


def load_data(cfg, kind="group", train_fraction=None):
    """pairs.parquet + dondurulmuş bölme dosyası. Her betik yalnızca buradan okur; kendi içinde bölme yapmaz."""
    P = cfg["_paths"]
    pairs = pd.read_parquet(P.processed / "pairs.parquet")
    sp = pd.read_parquet(P.splits / f"{split_name(cfg, kind)}.parquet")
    df = pairs.merge(sp, on="sample_id", how="inner").sort_values("sample_id").reset_index(drop=True)
    frac = cfg["train"]["train_fraction"] if train_fraction is None else train_fraction
    if frac < 1.0:
        tr = subsample_train(df[df.split == "train"], frac, cfg["seed"])
        df = pd.concat([tr, df[df.split != "train"]]).sort_values("sample_id").reset_index(drop=True)
    return df


def class_pos_weight(cfg, y_train):
    """loss.class_weight=balanced ise w_c = N/(2 N_c) (§4.3); BCE için pos_weight = w_mal / w_ben."""
    if cfg["loss"]["class_weight"] != "balanced":
        return None
    n1 = float(np.sum(y_train)); n0 = len(y_train) - n1
    return n0 / max(n1, 1.0)


def save_preds(cfg, name, seed, split, df, logit):
    from ..eval.metrics import sigmoid
    out = cfg["_paths"].preds / f"{name}_s{seed}_{split}.parquet"
    pd.DataFrame({"sample_id": df.sample_id.values, "label": df.label.values.astype(int),
                  "logit": np.asarray(logit, dtype=np.float64),
                  "p": sigmoid(np.asarray(logit, dtype=np.float64))}).to_parquet(out)
    return out


def load_preds(cfg, name, seed, split):
    return pd.read_parquet(cfg["_paths"].preds / f"{name}_s{seed}_{split}.parquet")


def load_tokenizer(ckpt):
    """URL Transformer tokenizer'ını transformers sürümünden bağımsız yükler.

    transformers 5.x, yalnızca ``vocab.txt`` içeren eski BERT modellerinde
    (ör. ``prajjwal1/bert-tiny``) slow->fast dönüşümünü yapamayıp
    "Couldn't instantiate the backend tokenizer ..." hatası veriyor. Bu durumda
    somut ``BertTokenizerFast`` WordPiece modelini doğrudan ``vocab.txt``'ten kurar.
    DeBERTa-v3 / ModernBERT kendi ``tokenizer.json``'ını getirdiği için
    ``AutoTokenizer`` ilk denemede çalışır; yalnızca gerçek bir BERT modelinde
    yedeğe düşülür, aksi hâlde özgün hata yeniden fırlatılır."""
    from transformers import AutoTokenizer
    try:
        return AutoTokenizer.from_pretrained(ckpt)
    except Exception as primary:
        # Yedek yalnızca WordPiece/vocab.txt tabanlı BERT modellerinde başarılı olur;
        # başka bir model (DeBERTa/ModernBERT zaten ilk denemede geçer) burada da
        # patlarsa özgün hata yeniden fırlatılır, yanlış tokenizer sessizce dönmez.
        try:
            from transformers import BertTokenizerFast
            return BertTokenizerFast.from_pretrained(ckpt)
        except Exception:
            raise primary


def load_seq_classifier(ckpt, num_labels=2):
    """Dizi-sınıflandırma modelini transformers sürümünden bağımsız yükler.

    transformers 5.x, yalnızca eski/eksik ``config.json`` içeren modellerde
    (ör. ``prajjwal1/bert-tiny``) ``AutoConfig``/``AutoModel`` dağıtımını yapamayıp
    "Unrecognized model ... model_type key" hatası veriyor. Bu durumda somut
    ``BertConfig``/``BertForSequenceClassification`` doğrudan ``config.json``'dan
    kurulur. DeBERTa-v3 / ModernBERT kendi düzgün config'ini getirdiği için ilk
    denemede geçer; yalnızca BERT ailesinde yedeğe düşülür, aksi hâlde özgün hata
    yeniden fırlatılır (yanlış model sessizce dönmez). [[load_tokenizer]] ile aynı desen."""
    from transformers import AutoModelForSequenceClassification
    try:
        return AutoModelForSequenceClassification.from_pretrained(ckpt, num_labels=num_labels)
    except Exception as primary:
        try:
            from transformers import BertConfig, BertForSequenceClassification
            cfg = BertConfig.from_pretrained(ckpt, num_labels=num_labels)
            return BertForSequenceClassification.from_pretrained(ckpt, config=cfg)
        except Exception:
            raise primary


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=float), encoding="utf-8")


class Timer:
    def __enter__(self):
        self.t = time.time(); return self

    def __exit__(self, *a):
        self.s = time.time() - self.t
