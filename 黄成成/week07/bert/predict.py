# -*- coding: utf-8 -*-
"""
预测/验证脚本：加载训练好的事件论元抽取权重，完成单句抽取或 jsonl 批量评测。

用法：
    python predict.py --ckpt extraction_model.pt                             # 默认批量评测 dev 集
    python predict.py --ckpt extraction_model.pt --text "某公司解除质押股份"   # 单句抽取
    python predict.py --ckpt extraction_model.pt --input train_extract.jsonl # 换数据集
    python predict.py --ckpt xxx.pt --save out.jsonl                         # 批量结果落盘
    python predict.py --ckpt xxx.pt --max-length 256 --batch-size 8          # 调整预测参数

输出：
    - 单句模式：终端打印 [{role, start, end, text}, ...]
    - 批量模式：token 级 与 实体级 的 P / R / F1（实体级为主指标）
"""
import os
import sys
import json
import time
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]      # 项目根（week07 上级需要导入 data 包）
sys.path.insert(0, str(ROOT))

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from data.extract_dataset import ExtractDataset, roles_from_schema, TRIGGER

BERT_DIR = Path(__file__).resolve().parent      # week07/bert
WEEK7_DIR = BERT_DIR.parent                     # week07

sys.path.insert(0, str(BERT_DIR))
import train as T                               # 复用 token_metrics / entity_metrics

DEV_PATH = WEEK7_DIR / "data" / "dev_extract.jsonl"
SCHEMA_PATH = WEEK7_DIR / "data" / "event_schema.json"
MODEL_ID = "google-bert/bert-base-chinese"


class LabelSpace:
    """只持有 id2label 的轻量对象，供 ExtractDataset.decode 复用以还原实体。"""

    def __init__(self, id2label):
        self.id2label = id2label


def build_label_space(schema_path, include_trigger=True):
    """按 schema 构建与 ExtractDataset(_build_label_names) 完全一致的标签空间。"""
    names = roles_from_schema(schema_path)
    if include_trigger and TRIGGER not in names:
        names.append(TRIGGER)
    label_list = ["O"]
    for name in names:
        label_list.append(f"B-{name}")
        label_list.append(f"I-{name}")
    label2id = {lab: i for i, lab in enumerate(label_list)}
    id2label = {i: lab for lab, i in label2id.items()}
    return label_list, label2id, id2label


class ExtractionPredictor:
    """加载已训练的事件抽取模型，支持单句抽取与 jsonl 批量评测。"""

    def __init__(self, ckpt_path, tokenizer, label2id, id2label,
                 max_length=512, device="cuda"):
        self.device = device
        self.tok = tokenizer
        self.label2id = label2id
        self.id2label = id2label
        self.num_labels = len(label2id)
        self.max_length = max_length
        self.model = T.ExtractionModel(MODEL_ID, n_dim=768, n_label=self.num_labels)
        self.model.load_state_dict(torch.load(str(ckpt_path), map_location="cpu"))
        self.model.to(device).eval()

    @torch.no_grad()
    def predict_text(self, text):
        """对单条文本做论元抽取，返回 [{role, start, end, text}, ...]。"""
        enc = self.tok(text, max_length=self.max_length, truncation=True,
                       return_offsets_mapping=True)
        ids = torch.tensor([enc["input_ids"]]).to(self.device)
        mask = torch.tensor([enc["attention_mask"]]).to(self.device)
        logits = self.model(ids, mask)
        labels = logits.argmax(-1)[0].cpu().tolist()
        spans = ExtractDataset.decode(LabelSpace(self.id2label),
                                      labels, enc["offset_mapping"], text)
        return spans

    @torch.no_grad()
    def predict_dataset(self, path, schema_path, batch_size=4):
        """跑一遍 jsonl 数据集，返回 dataset、pred/gold 的 token 数组、逐条结果与耗时统计。"""
        ds = ExtractDataset(path, self.tok, schema_path=schema_path,
                            max_length=self.max_length, return_index=True)
        if ds.num_labels != self.num_labels:
            print(f"[!] 数据集标签数 {ds.num_labels} 与模型输出 {self.num_labels} 不一致，"
                  f"预测结果不可靠，请检查 schema/权重是否匹配")
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False)

        timing = {"total": 0.0, "forward": 0.0, "decode": 0.0}
        t_all = time.perf_counter()
        all_pred, all_gold, results = [], [], []
        for item in loader:
            ids = item["input_ids"].to(self.device)
            mask = item["attention_mask"].to(self.device)
            t0 = time.perf_counter()
            logits = self.model(ids, mask)
            labels = logits.argmax(-1).cpu().numpy()
            gold = item["labels"].numpy()
            timing["forward"] += time.perf_counter() - t0
            all_pred.append(labels)
            all_gold.append(gold)

            for i in range(len(item["input_ids"])):
                row = ds.rows[item["index"][i].item()]
                t1 = time.perf_counter()
                spans = ExtractDataset.decode(
                    LabelSpace(self.id2label),
                    labels[i].tolist(),
                    item["offset_mapping"][i].tolist(),
                    row["text"],
                )
                timing["decode"] += time.perf_counter() - t1
                ev = row.get("event") or {}
                results.append({
                    "id": row.get("id"),
                    "text": row["text"],
                    "event": ev,
                    "predict": spans,
                })

        timing["total"] = time.perf_counter() - t_all
        return ds, np.concatenate(all_pred), np.concatenate(all_gold), results, timing


def main():
    ap = argparse.ArgumentParser(description="事件论元抽取：加载权重做单句预测或 jsonl 评测")
    ap.add_argument("--ckpt", default=str(BERT_DIR / "extraction_model.pt"),
                    help="模型权重路径（默认 bert/extraction_model.pt）")
    ap.add_argument("--text", default=None, help="单条文本直接抽取")
    ap.add_argument("--input", default=str(DEV_PATH), help="批量 jsonl 输入（默认 dev_extract.jsonl）")
    ap.add_argument("--save", default=None, help="批量预测结果落盘 jsonl")
    ap.add_argument("--max-length", type=int, default=512, help="与训练一致")
    ap.add_argument("--batch-size", type=int, default=4, help="与训练一致")
    args = ap.parse_args()

    ckpt = Path(args.ckpt)
    if not ckpt.exists():
        print(f"[!] 找不到模型权重: {ckpt}")
        print("    如果还没保存权重，请先在 train.py 训练完成后 torch.save(model.state_dict, ...)")
        sys.exit(1)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    label_list, label2id, id2label = build_label_space(SCHEMA_PATH)
    print(f"labels: {len(label_list)} 个（含 TRIGGER），device: {device}")

    predictor = ExtractionPredictor(ckpt, tokenizer, label2id, id2label,
                                    max_length=args.max_length, device=device)

    if args.text:
        spans = predictor.predict_text(args.text)
        print(json.dumps({"text": args.text, "predict": spans}, ensure_ascii=False, indent=2))
        return

    ds, pred, gold, results, timing = predictor.predict_dataset(args.input, SCHEMA_PATH,
                                                                batch_size=args.batch_size)
    n = max(len(ds), 1)
    print(f"evaluated: {len(ds)} 条, {len(results)} 条预测结果")
    print(f"[timing] 总耗时 {timing['total']:.2f}s | 模型前向 {timing['forward']:.2f}s "
          f"| decode {timing['decode']:.2f}s")
    print(f"[timing] 平均每条 {timing['total'] / n * 1000:.1f}ms "
          f"(其中前向 {timing['forward'] / n * 1000:.1f}ms, decode {timing['decode'] / n * 1000:.1f}ms)")

    if args.save:
        with open(args.save, "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"预测结果已写入: {args.save}")

    # 只有带 labels 的数据才能算指标（train 产生的数据）；纯文本没有 gold 时只看抽取结果
    gold_token = (gold != -100).sum()
    if gold_token == 0:
        print("[!] 输入数据无 gold 标签，仅输出抽取结果")
        return

    m = T.token_metrics(pred, gold, predictor.num_labels)
    e = T.entity_metrics(pred, gold, id2label)
    print("\n" + "=" * 56)
    print(f"token accuracy       : {m['acc']:.4f}   ← 含 O，会被稀释")
    print(f"token accuracy (非O) : {m['acc_non_o']:.4f}   ← 只看实体位")
    print(f"macro    P / R / F1  : {m['macro_p']:.4f} / {m['macro_r']:.4f} / {m['macro_f1']:.4f}")
    print(f"weighted F1          : {m['weighted_f1']:.4f}")
    print(f"entity   P / R / F1  : {e['p']:.4f} / {e['r']:.4f} / {e['f1']:.4f}   ← 主指标")
    print(f"entity   TP/FP/FN    : {e['tp']} / {e['fp']} / {e['fn']}")
    print("=" * 56)


if __name__ == "__main__":
    main()