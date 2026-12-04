# -*- coding: utf-8 -*-
"""
BiEncoder（双塔编码器）训练：week8 AFQMC 句对相似度二分类

架构：sentence1 / sentence2 各自独立过**同一个** BERT（权重共享），
    取 [CLS] 作为句向量 u、v，用**余弦相似度**衡量两句话是否相似。
    双塔编码互不干扰，之后任何一句都可单独编码用于检索/召回。

训练目标：cosine embedding loss（PyTorch 的余弦损失），
    loss = mean( (1-cos(u,v)) if target=+1  else  max(0, cos(u,v)-margin) )
    label 0/1 映射为 target -1/+1，margin=0。

阈值：与分类头不同，余弦分数没有天然判决点，评测时**在验证集上搜索最优阈值**
    再算 Acc / F1(weighted) / F1(正例)，这与 data/README.md「换 embedding 后阈值必须重标」吻合。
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

BERT_DIR = Path(__file__).resolve().parent   # week08/biencoder
WEEK8_DIR = BERT_DIR.parent                  # week08

device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)

# ===================== 参数 =====================
model_id = "google-bert/bert-base-chinese"   # 本机已有缓存（week07 用过）
MAX_LEN = 64          # AFQMC 短句为主，64 足够；调大注意显存
BATCH_SIZE = 16       # 8G 显存(桌面程序占用约1.9G)，双塔=每 batch 实际 2x 序列数，64 会 OOM
EPOCHS = 3
LR = 2e-5
DATASET_PATH = WEEK8_DIR / "data" / "train.jsonl"
VAL_PATH = WEEK8_DIR / "data" / "validation.jsonl"


class PairDataset(Dataset):
    """{"sentence1","sentence2","label"} -> 两段**独立**编码的 token（双塔的输入形态）。"""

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
        # 直接返回 tensor：torch 2.12 的默认 collate 不会再自动把 list 拼成 tensor
        a = self.tok(s["sentence1"], max_length=self.max_len, truncation=True,
                     padding="max_length", return_tensors="pt")
        b = self.tok(s["sentence2"], max_length=self.max_len, truncation=True,
                     padding="max_length", return_tensors="pt")
        return {
            "input_ids_a": a["input_ids"][0],
            "attention_mask_a": a["attention_mask"][0],
            "input_ids_b": b["input_ids"][0],
            "attention_mask_b": b["attention_mask"][0],
            "label": torch.tensor(int(s["label"])),
        }


class BiEncoder(nn.Module):
    """双塔：s1 / s2 共享同一个 BERT -> CLS 句向量。forward 返回 (u, v)，由损失函数算余弦。"""

    def __init__(self, model_id):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_id)

    def encode(self, ids, mask):
        # transformers 5.x：必须显式 return_dict=True
        out = self.bert(input_ids=ids, attention_mask=mask, return_dict=True)
        return out.last_hidden_state[:, 0]   # [CLS] 当作句向量

    def forward(self, ids_a, mask_a, ids_b, mask_b):
        u = self.encode(ids_a, mask_a)
        v = self.encode(ids_b, mask_b)
        return u, v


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
def evaluate(model, loader, threshold=None):
    """逐样本算余弦相似度；阈值可给定，否则在**当前数据集**上网格搜索最优阈值。

    ⚠ 搜索最优阈值会带来一点"评测集上挑阈值"的选择偏差，但在只有一个验证集
    的课程场景下是常见做法；生产上应在独立的阈值调优集上定阈值。
    """
    model.eval()
    ys, sims = [], []
    for b in loader:
        u, v = model(b["input_ids_a"].to(device), b["attention_mask_a"].to(device),
                     b["input_ids_b"].to(device), b["attention_mask_b"].to(device))
        sim = F.cosine_similarity(u, v).cpu().numpy()   # [-1, 1]
        ys.append(b["label"].numpy())
        sims.append(sim)
    y = np.concatenate(ys)
    s = np.concatenate(sims)

    if len(y) == 0:
        # loader 一个 batch 都没有：跳过全部计算，返回全 0 兜底（binary_metrics 会除零）
        print("\n" + "=" * 50)
        print("[validation]  !!! loader 为空，本次跳过评测（返回全 0)")
        print("=" * 50 + "\n")
        return 0.5, 0.0

    if threshold is None:
        # 网格搜索最优阈值：pylance 下 best 可能是 None（循环没跑），拆包前用 if 兜底
        best = None  # (thr, acc, wf1, f1p)
        for thr in np.arange(-1.0, 1.0001, 0.01):
            p = (s >= thr).astype(int)
            acc, wf1, f1p = binary_metrics(y, p)
            if best is None or f1p > best[3]:
                best = (float(thr), acc, wf1, f1p)
        if best is None:
            thr, acc, wf1, f1p = 0.5, 0.0, 0.0, 0.0
        else:
            thr, acc, wf1, f1p = best
    else:
        thr = float(threshold)
        acc, wf1, f1p = binary_metrics(y, (s >= thr).astype(int))

    print("\n" + "=" * 50)
    print(f"[validation]  cos threshold = {thr:.3f}")
    print(f"[validation]  Acc = {acc:.4f} | F1(weighted) = {wf1:.4f} | F1(正例) = {f1p:.4f}")
    print("=" * 50 + "\n")
    return thr, f1p


def main():
    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    train_ds = PairDataset(DATASET_PATH, tokenizer, MAX_LEN)
    val_ds = PairDataset(VAL_PATH, tokenizer, MAX_LEN)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    print(f"train: {len(train_ds)} | val: {len(val_ds)}")

    # 正例约 31%，类别不平衡 -> 给 cosine loss 乘 per-sample 权重（少数类权重更大）
    labels = np.array([s["label"] for s in train_ds.samples])
    counts = np.bincount(labels, minlength=2).astype(float)
    w = counts.sum() / (counts * 2)
    print("label counts:", counts, "-> class weight:", w)

    model = BiEncoder(model_id).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    best_f1p, best_thr = 0.0, 0.5
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss, n_batch = 0.0, 0
        for i, b in enumerate(train_loader, 1):
            u, v = model(b["input_ids_a"].to(device), b["attention_mask_a"].to(device),
                         b["input_ids_b"].to(device), b["attention_mask_b"].to(device))
            # cosine embedding loss 只认 -1/+1 目标：相似=+1，不相似=-1
            target = b["label"].to(device).float() * 2 - 1
            per_sample = F.cosine_embedding_loss(u, v, target, margin=0.0, reduction="none")
            sample_weight = torch.tensor(w, dtype=torch.float32, device=device)[b["label"].to(device)]
            loss = (per_sample * sample_weight).mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_batch += 1
            if i % 100 == 0:
                print(f"[epoch {epoch}] batch {i}/{len(train_loader)}  loss={loss.item():.4f}")
        print(f"[epoch {epoch}] avg train loss = {total_loss / max(n_batch, 1):.4f}")

        thr, f1p = evaluate(model, val_loader)
        if f1p > best_f1p:
            best_f1p, best_thr = f1p, thr
            torch.save(model.state_dict(), str(BERT_DIR / "biencoder.pt"))
            print(f"best F1(正例) 更新为 {best_f1p:.4f}（阈值 {best_thr:.3f}），已保存 -> bert/biencoder.pt")


if __name__ == "__main__":
    main()