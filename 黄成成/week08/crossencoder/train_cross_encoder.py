# -*- coding: utf-8 -*-
"""
CrossEncoder（交叉编码器）训练：week8 AFQMC 句对相似度二分类

架构：把两句话**拼接**成一条序列 [CLS] s1 [SEP] s2 [SEP] 喂给 BERT，
    两个句子直接互相 attend，取 [CLS] 接线性分类头输出 2 类 logits。
    这是对"句对是否语义一致"精度最高的一种用法，但推理时每对都要算一遍，不能索引复用。

与 BiEncoder 的区别：
  - CrossEncoder 编码时两句话共享注意力，能建模细粒度的词级交互，指标通常更高；
  - BiEncoder 编码互不影响、可提前缓存单句向量做检索，适合召回阶段；
  - 两者都用分类头，训练完无需重标阈值。

评测指标按 data/README.md：Acc / F1(weighted) / F1(正例=相似)。
"""
import os
import json
from pathlib import Path

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # Windows: torch/numpy 的 OpenMP 冲突

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel, AutoTokenizer

BERT_DIR = Path(__file__).resolve().parent   # week08/bert
WEEK8_DIR = BERT_DIR.parent                  # week08

device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)

# ===================== 参数 =====================
model_id = "google-bert/bert-base-chinese"   # 本机已有缓存（week07 用过）
MAX_LEN = 128         # 两句话拼在一起，比双塔稍长些
BATCH_SIZE = 16
EPOCHS = 3
LR = 2e-5
DATASET_PATH = WEEK8_DIR / "data" / "train.jsonl"
VAL_PATH = WEEK8_DIR / "data" / "validation.jsonl"


class PairDataset(Dataset):
    """{"sentence1","sentence2","label"} -> 拼接编码的一条序列。"""

    def __init__(self, path, tokenizer, max_len):
        self.samples = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.samples.append(json.loads(line))
        self.tok = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        # 传两个 text 参数 -> 自动拼成 [CLS] s1 [SEP] s2 [SEP]，token_type_ids 区分句 1 / 句 2
        # 直接返回 tensor：torch 2.12 的默认 collate 不会再自动把 list 拼成 tensor
        enc = self.tok(s["sentence1"], s["sentence2"],
                       max_length=self.max_len, truncation=True,
                       padding="max_length", return_tensors="pt")
        return {
            "input_ids": enc["input_ids"][0],
            "attention_mask": enc["attention_mask"][0],
            "token_type_ids": enc["token_type_ids"][0],
            "label": torch.tensor(int(s["label"])),
        }


class CrossEncoder(nn.Module):
    """拼接双句过 BERT，[CLS] 接线性头二分类。"""

    def __init__(self, model_id):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_id)
        self.dropout = nn.Dropout(0.1)
        self.fc = nn.Linear(self.bert.config.hidden_size, 2)

    def forward(self, ids, mask, segment_ids):
        # transformers 5.x：必须显式 return_dict=True
        out = self.bert(input_ids=ids, attention_mask=mask,
                        token_type_ids=segment_ids, return_dict=True)
        h = out.last_hidden_state[:, 0]   # [CLS] 汇聚位
        return self.fc(self.dropout(h))


def binary_metrics(y, p):
    """Acc / F1(weighted) / F1(正例)。y, p 为 0/1 的 numpy 数组。"""
    n = float(len(y))
    acc = float((y == p).mean())
    f1 = {}
    for c in (0, 1):
        tp = int(((y == c) & (p == c)).sum())
        fp = int(((y != c) & (p == c)).sum())
        fn = int(((y == c) & (p != c)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1[c] = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    sup0, sup1 = int((y == 0).sum()), int((y == 1).sum())
    weighted_f1 = (f1[0] * sup0 + f1[1] * sup1) / n
    return acc, weighted_f1, f1[1]


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    ys, ps = [], []
    for b in loader:
        logits = model(b["input_ids"].to(device), b["attention_mask"].to(device),
                       b["token_type_ids"].to(device))
        ys.append(b["label"].numpy())
        ps.append(logits.argmax(-1).cpu().numpy())
    y = np.concatenate(ys)
    p = np.concatenate(ps)
    acc, wf1, f1p = binary_metrics(y, p)
    print("\n" + "=" * 50)
    print(f"[validation]  Acc = {acc:.4f} | F1(weighted) = {wf1:.4f} | F1(正例) = {f1p:.4f}")
    print("=" * 50 + "\n")
    return wf1, f1p


def main():
    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    train_ds = PairDataset(DATASET_PATH, tokenizer, MAX_LEN)
    val_ds = PairDataset(VAL_PATH, tokenizer, MAX_LEN)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    print(f"train: {len(train_ds)} | val: {len(val_ds)}")

    # 正例约 31%，类别不平衡 -> 给 CrossEntropy 加 class weight（少数类权重更大）
    labels = np.array([s["label"] for s in train_ds.samples])
    counts = np.bincount(labels, minlength=2).astype(float)
    w = counts.sum() / (counts * 2)
    print("label counts:", counts, "-> class weight:", w)

    model = CrossEncoder(model_id).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    weight = torch.tensor(w, dtype=torch.float32, device=device)  # w 是 float64，必须转成 fp32

    best_f1p = 0.0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss, n_batch = 0.0, 0
        for i, b in enumerate(train_loader, 1):
            logits = model(b["input_ids"].to(device), b["attention_mask"].to(device),
                           b["token_type_ids"].to(device))
            loss = F.cross_entropy(logits, b["label"].to(device), weight=weight)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_batch += 1
            if i % 100 == 0:
                print(f"[epoch {epoch}] batch {i}/{len(train_loader)}  loss={loss.item():.4f}")
        print(f"[epoch {epoch}] avg train loss = {total_loss / max(n_batch, 1):.4f}")

        wf1, f1p = evaluate(model, val_loader)
        if f1p > best_f1p:
            best_f1p = f1p
            torch.save(model.state_dict(), str(BERT_DIR / "cross_encoder.pt"))
            print(f"best F1(正例) 更新为 {best_f1p:.4f}，已保存 -> bert/cross_encoder.pt")


if __name__ == "__main__":
    main()