# coding:utf8

# 解决 OpenMP 库冲突
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import json
import time
import random
import argparse

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification

"""
LCQMC 句对匹配：词面基线 / BiEncoder / CrossEncoder
    数据：data/train.jsonl（3000）、data/validation.jsonl（1000）
    基模：hfl/rbt3（3 层，38M），CPU 可跑
用法：
    python compare.py
    python compare.py --smoke
"""

HERE = os.path.dirname(os.path.abspath(__file__))


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def score(y_true, prob, threshold=0.5):
    pred = (np.asarray(prob) >= threshold).astype(int)
    y_true = np.asarray(y_true)
    return {
        "acc": accuracy_score(y_true, pred),
        "f1": f1_score(y_true, pred, average="weighted"),
        "f1_pos": f1_score(y_true, pred, pos_label=1),
        "auc": roc_auc_score(y_true, prob),
        "threshold": threshold,
    }


def best_threshold(y_true, prob):
    best = (0.5, -1.0, None)
    for thr in np.arange(0.05, 0.96, 0.01):
        m = score(y_true, prob, thr)
        if m["f1"] > best[1]:
            best = (round(float(thr), 2), m["f1"], m)
    return best


# 方法一：TF-IDF + LogisticRegression（词面基线）
def run_tfidf(train_rows, val_rows):
    vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 2),
                          min_df=2, max_features=20000, sublinear_tf=True)
    train_text = [r["sentence1"] + " " + r["sentence2"] for r in train_rows]
    val_text = [r["sentence1"] + " " + r["sentence2"] for r in val_rows]
    x_train = vec.fit_transform(train_text)
    x_val = vec.transform(val_text)
    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    clf.fit(x_train, [r["label"] for r in train_rows])
    prob = clf.predict_proba(x_val)[:, 1]
    return prob


# 方法二：BiEncoder（共享编码器 + mean pooling + 余弦）
class PairDS(Dataset):
    def __init__(self, rows, tok, max_len):
        self.enc1 = tok([r["sentence1"] for r in rows], padding="max_length",
                        truncation=True, max_length=max_len, return_tensors="pt")
        self.enc2 = tok([r["sentence2"] for r in rows], padding="max_length",
                        truncation=True, max_length=max_len, return_tensors="pt")
        self.y = torch.tensor([r["label"] for r in rows], dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return {
            "input_ids1": self.enc1["input_ids"][i],
            "mask1": self.enc1["attention_mask"][i],
            "input_ids2": self.enc2["input_ids"][i],
            "mask2": self.enc2["attention_mask"][i],
            "labels": self.y[i],
        }


def collate(batch):
    out = {}
    for k in ("input_ids1", "mask1", "input_ids2", "mask2", "labels"):
        out[k] = torch.stack([b[k] for b in batch])
    return out


def truncate_layers(model, n):
    """保留预训练权重，只截取前 n 层 encoder。"""
    base = getattr(model, "bert", None) or getattr(model, "roberta", None) or model
    layers = list(base.encoder.layer)
    if n and len(layers) > n:
        base.encoder.layer = nn.ModuleList(layers[:n])
        base.config.num_hidden_layers = n
    return model


class BiEncoder(nn.Module):
    def __init__(self, model_name, layers=4):
        super().__init__()
        self.bert = truncate_layers(AutoModel.from_pretrained(model_name), layers)

    def encode(self, ids, mask):
        h = self.bert(input_ids=ids, attention_mask=mask).last_hidden_state
        m = mask.unsqueeze(-1).float()
        v = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
        return nn.functional.normalize(v, dim=-1)

    def forward(self, ids1, mask1, ids2, mask2):
        return self.encode(ids1, mask1), self.encode(ids2, mask2)


def run_biencoder(train_rows, val_rows, model_name, max_len=64,
                  epochs=3, batch_size=32, lr=2e-5, layers=4):
    tok = AutoTokenizer.from_pretrained(model_name)
    train_dl = DataLoader(PairDS(train_rows, tok, max_len), batch_size=batch_size,
                          shuffle=True, collate_fn=collate, drop_last=True)
    val_dl = DataLoader(PairDS(val_rows, tok, max_len), batch_size=batch_size,
                        shuffle=False, collate_fn=collate)
    model = BiEncoder(model_name, layers)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    loss_fn = nn.CosineEmbeddingLoss(margin=0.2)

    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for b in train_dl:
            u, v = model(b["input_ids1"], b["mask1"], b["input_ids2"], b["mask2"])
            target = b["labels"].float() * 2 - 1
            loss = loss_fn(u, v, target)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); total += loss.item()
        print(f"  biencoder epoch {epoch}: loss={total / len(train_dl):.4f}")

    model.eval()
    probs = []
    with torch.no_grad():
        for b in val_dl:
            u, v = model(b["input_ids1"], b["mask1"], b["input_ids2"], b["mask2"])
            cos = (u * v).sum(-1)
            probs.extend(((cos + 1) / 2).tolist())
    return np.array(probs)


# 方法三：CrossEncoder（句对拼接 + 分类头）
class CrossDS(Dataset):
    def __init__(self, rows, tok, max_len):
        enc = tok([r["sentence1"] for r in rows], [r["sentence2"] for r in rows],
                  padding="max_length", truncation=True, max_length=max_len,
                  return_tensors="pt")
        self.ids = enc["input_ids"]
        self.mask = enc["attention_mask"]
        self.y = torch.tensor([r["label"] for r in rows], dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return {"input_ids": self.ids[i], "attention_mask": self.mask[i],
                "labels": self.y[i]}


def run_crossencoder(train_rows, val_rows, model_name, max_len=128,
                     epochs=3, batch_size=16, lr=2e-5, layers=4):
    tok = AutoTokenizer.from_pretrained(model_name)
    train_dl = DataLoader(CrossDS(train_rows, tok, max_len), batch_size=batch_size,
                          shuffle=True, drop_last=True)
    val_dl = DataLoader(CrossDS(val_rows, tok, max_len), batch_size=batch_size * 2,
                        shuffle=False)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    truncate_layers(model, layers)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for b in train_dl:
            out = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"],
                        labels=b["labels"])
            opt.zero_grad(); out.loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); total += out.loss.item()
        print(f"  crossencoder epoch {epoch}: loss={total / len(train_dl):.4f}")

    model.eval()
    probs = []
    with torch.no_grad():
        for b in val_dl:
            logits = model(input_ids=b["input_ids"],
                           attention_mask=b["attention_mask"]).logits
            probs.extend(torch.softmax(logits, -1)[:, 1].tolist())
    return np.array(probs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=os.path.join(HERE, "data", "train.jsonl"))
    ap.add_argument("--val", default=os.path.join(HERE, "data", "validation.jsonl"))
    ap.add_argument("--model", default="hfl/rbt3")
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--out", default=os.path.join(HERE, "results.csv"))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    torch.set_num_threads(8)

    train_rows = load_jsonl(args.train)
    val_rows = load_jsonl(args.val)
    if args.smoke:
        train_rows, val_rows = train_rows[:100], val_rows[:50]
        args.epochs = 1

    print(f"train={len(train_rows)} val={len(val_rows)} model={args.model} "
          f"layers={args.layers}")
    y_val = [r["label"] for r in val_rows]
    results = []

    t0 = time.time()
    prob = run_tfidf(train_rows, val_rows)
    m = score(y_val, prob)
    m.update(method="tfidf", sec=time.time() - t0)
    results.append(m)
    print(f"[tfidf] acc={m['acc']:.4f} f1={m['f1']:.4f} auc={m['auc']:.4f}")

    t0 = time.time()
    prob = run_biencoder(train_rows, val_rows, args.model,
                         epochs=args.epochs, layers=args.layers)
    thr, _, m = best_threshold(y_val, prob)
    m.update(method="biencoder", sec=time.time() - t0, threshold=thr)
    results.append(m)
    print(f"[biencoder] acc={m['acc']:.4f} f1={m['f1']:.4f} "
          f"auc={m['auc']:.4f} thr={thr}")

    t0 = time.time()
    prob = run_crossencoder(train_rows, val_rows, args.model,
                            epochs=args.epochs, layers=args.layers)
    m = score(y_val, prob, 0.5)
    m.update(method="crossencoder", sec=time.time() - t0)
    results.append(m)
    print(f"[crossencoder] acc={m['acc']:.4f} f1={m['f1']:.4f} auc={m['auc']:.4f}")

    print("\n" + "=" * 72)
    print(f"{'method':<14} {'acc':>8} {'f1':>8} {'f1_pos':>8} {'auc':>8} {'sec':>8}")
    print("-" * 72)
    for m in results:
        print(f"{m['method']:<14} {m['acc']:>8.4f} {m['f1']:>8.4f} "
              f"{m['f1_pos']:>8.4f} {m['auc']:>8.4f} {m['sec']:>8.1f}")

    with open(args.out, "w", encoding="utf-8") as f:
        f.write("method,acc,f1,f1_pos,auc,threshold,sec\n")
        for m in results:
            f.write(f"{m['method']},{m['acc']:.4f},{m['f1']:.4f},"
                    f"{m['f1_pos']:.4f},{m['auc']:.4f},{m['threshold']:.2f},"
                    f"{m['sec']:.1f}\n")


if __name__ == "__main__":
    main()
