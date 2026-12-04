# 使用bert进行全参微调
import sys
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]   # 项目根目录（方法目录的上一级）
sys.path.insert(0, str(ROOT))

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import torch.nn as nn
import torch
from transformers import AutoModel, AutoTokenizer
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
import pandas as pd
from datasets import load_dataset
import numpy as np

import json
from data.extract_dataset import ExtractDataset


#===================== 参数 ===================
device = "cuda" if torch.cuda.is_available() else "cpu"
print("device", device)
BERT_DIR  = Path(__file__).resolve().parent
WEEK7_DIR = BERT_DIR.parent
model_id = "google-bert/bert-base-chinese"
max_epochs = 3

class ExtractionModel(nn.Module):
    def __init__(self, model_id, n_dim, n_label):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_id)
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(n_dim, n_label)

    def forward(self, x, attention_mask, y= None):
        output = self.bert(x, attention_mask)
        h = output.last_hidden_state
        output = self.dropout(h)
        return self.classifier(output)

def spans_from_ids(ids, id2label):
    """从 BIO id 序列还原 span：[(role, start, end), ...]，end 为闭区间。"""
    spans, cur = [], None
    for i, lid in enumerate(ids):
        lid = int(lid)
        if lid == -100:
            if cur:
                spans.append(tuple(cur))
                cur = None
            continue
        tag = id2label.get(lid, "O")
        if tag == "O":
            if cur:
                spans.append(tuple(cur))
                cur = None
        elif tag.startswith("B-"):
            if cur:
                spans.append(tuple(cur))
            cur = [tag[2:], i, i]
        elif tag.startswith("I-"):
            role = tag[2:]
            if cur is not None and cur[0] == role:
                cur[2] = i
            else:
                if cur:
                    spans.append(tuple(cur))
                cur = [role, i, i]
    if cur:
        spans.append(tuple(cur))
    return spans


def token_metrics(pred, gold, num_labels, ignore_index=-100):
    """token 级准确率与 P/R/F1。pred/gold 为 numpy 数组，形状 (N, L)。"""
    mask = (gold != ignore_index) & (gold >= 0)
    p = pred[mask].astype(np.int64)
    g = gold[mask].astype(np.int64)

    acc = float((p == g).mean()) if len(g) else 0.0
    non_o = g != 0
    acc_non_o = float((p[non_o] == g[non_o]).mean()) if non_o.any() else 0.0

    cm = np.bincount(g * num_labels + p, minlength=num_labels * num_labels)
    cm = cm.reshape(num_labels, num_labels)
    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0).astype(float) - tp
    fn = cm.sum(axis=1).astype(float) - tp
    support = cm.sum(axis=1).astype(float)

    prec = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 0.0)
    rec = np.where(tp + fn > 0, tp / np.maximum(tp + fn, 1), 0.0)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)

    active = support > 0
    denom = 2 * tp.sum() + fp.sum() + fn.sum()
    micro_f1 = float(2 * tp.sum() / denom) if denom else 0.0

    return {
        "acc": acc,
        "acc_non_o": acc_non_o,
        "micro_f1": micro_f1,
        "macro_p": float(prec[active].mean()) if active.any() else 0.0,
        "macro_r": float(rec[active].mean()) if active.any() else 0.0,
        "macro_f1": float(f1[active].mean()) if active.any() else 0.0,
        "weighted_f1": float((f1 * support).sum() / support.sum()) if support.sum() else 0.0,
        "prec": prec, "rec": rec, "f1": f1, "support": support,
    }


def entity_metrics(pred_seqs, gold_seqs, id2label):
    """实体级严格匹配：role 与 start/end 必须完全一致。"""
    tp = fp = fn = 0
    for p_seq, g_seq in zip(pred_seqs, gold_seqs):
        P = set(spans_from_ids(p_seq, id2label))
        G = set(spans_from_ids(g_seq, id2label))
        tp += len(P & G)
        fp += len(P - G)
        fn += len(G - P)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"p": prec, "r": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


@torch.no_grad()
def evaluate(model, loader, device, num_labels, id2label, ignore_index=-100, topk=15):
    model.eval()
    total_loss, n_batch = 0.0, 0
    all_pred, all_gold = [], []

    for item in loader:
        input_ids = item["input_ids"].to(device)
        attention_mask = item["attention_mask"].to(device)
        labels = item["labels"].to(device)

        logits = model(input_ids, attention_mask=attention_mask)
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            labels.view(-1),
            ignore_index=ignore_index,
        )
        total_loss += loss.item()
        n_batch += 1

        all_pred.append(logits.argmax(dim=-1).cpu().numpy())
        all_gold.append(labels.cpu().numpy())

    pred = np.concatenate(all_pred, axis=0)
    gold = np.concatenate(all_gold, axis=0)

    m = token_metrics(pred, gold, num_labels, ignore_index)
    e = entity_metrics(pred, gold, id2label)

    print("\n" + "=" * 56)
    print(f"validation loss      : {total_loss / max(n_batch, 1):.4f}")
    print(f"token accuracy       : {m['acc']:.4f}   ← 含 O，会被稀释")
    print(f"token accuracy (非O) : {m['acc_non_o']:.4f}   ← 只看实体位")
    print(f"macro    P / R / F1  : {m['macro_p']:.4f} / {m['macro_r']:.4f} / {m['macro_f1']:.4f}")
    print(f"weighted F1          : {m['weighted_f1']:.4f}")
    print(f"entity   P / R / F1  : {e['p']:.4f} / {e['r']:.4f} / {e['f1']:.4f}   ← 主指标")
    print(f"entity   TP/FP/FN    : {e['tp']} / {e['fp']} / {e['fn']}")
    print("-" * 56)
    print(f"{'label':<24}{'P':>7}{'R':>7}{'F1':>7}{'sup':>7}")
    rows = sorted(range(num_labels), key=lambda i: -m["support"][i])[:topk]
    for i in rows:
        if m["support"][i] == 0:
            continue
        print(f"{id2label[i]:<24}{m['prec'][i]:>7.3f}{m['rec'][i]:>7.3f}"
              f"{m['f1'][i]:>7.3f}{int(m['support'][i]):>7}")
    print("=" * 56 + "\n")
    return m, e

def main():
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    train_dataset = ExtractDataset(f"{WEEK7_DIR}/data/train_extract.jsonl", tokenizer,
                               schema_path=f"{WEEK7_DIR}/data/event_schema.json", max_length=512)
    dev_dataset = ExtractDataset(f"{WEEK7_DIR}/data/dev_extract.jsonl", tokenizer,
                             schema_path=f"{WEEK7_DIR}/data/event_schema.json", max_length=512,
                             return_index=True)
    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, drop_last=True)
    dev_loader = DataLoader(dev_dataset, batch_size=4, shuffle=True, drop_last=True)
    print(f"n lable : {len(train_dataset.label2id)}")
    num_labels = len(train_dataset.label2id)
    id2label = {i: l for l, i in train_dataset.label2id.items()}
    model = ExtractionModel(model_id=model_id, n_dim=768, n_label= num_labels).to(device)
    optimizer = torch.optim.AdamW(params=model.parameters(), lr = 2e-5)
   
    for epoch in range(1, max_epochs+1):
        # train
        model.train()
        batch =0
        for item in train_loader:
            x = item["input_ids"].to(device)
            y = item["labels"].to(device)
            attention_mask= item["attention_mask"].to(device)
            y_pred = model(x, attention_mask=attention_mask)
            loss = F.cross_entropy(y_pred.view(-1, y_pred.size(-1)), y.view(-1), ignore_index=-100)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            batch +=1
            print(f"epoch: {epoch}, batch : {batch}, loss: {loss.item()}")

        # validation
        evaluate(model, dev_loader, device, num_labels, id2label)

    torch.save(model.state_dict(), str(BERT_DIR / "extraction_model.pt"))
    print(f"模型已保存 -> {BERT_DIR / 'extraction_model.pt'}")


if __name__ == "__main__":
    main()