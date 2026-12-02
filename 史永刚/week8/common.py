import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def load_split(name):
    return load_jsonl(DATA / f"{name}.jsonl")


class PairDataset(Dataset):
    def __init__(self, rows, tok, max_len=128):
        self.enc = tok([r["sentence1"] for r in rows], [r["sentence2"] for r in rows],
                       truncation=True, max_length=max_len, padding="max_length",
                       return_tensors="pt")
        self.y = torch.tensor([int(r["label"]) for r in rows])

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return {"input_ids": self.enc["input_ids"][i],
                "attention_mask": self.enc["attention_mask"][i],
                "token_type_ids": self.enc["token_type_ids"][i],
                "labels": self.y[i]}


def metrics(y_true, prob, thr=0.5):
    pred = (np.asarray(prob) >= thr).astype(int)
    y_true = np.asarray(y_true)
    return {
        "acc": round(float(accuracy_score(y_true, pred)), 4),
        "f1_weighted": round(float(f1_score(y_true, pred, average="weighted")), 4),
        "f1_pos": round(float(f1_score(y_true, pred, pos_label=1)), 4),
        "precision_pos": round(float(precision_score(y_true, pred, pos_label=1, zero_division=0)), 4),
        "recall_pos": round(float(recall_score(y_true, pred, pos_label=1)), 4),
    }


def best_threshold(y_true, prob):
    best = (0.5, -1.0, None)
    for thr in np.arange(0.05, 0.96, 0.01):
        m = metrics(y_true, prob, thr)
        if m["f1_pos"] > best[1]:
            best = (round(float(thr), 2), m["f1_pos"], m)
    return best


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
