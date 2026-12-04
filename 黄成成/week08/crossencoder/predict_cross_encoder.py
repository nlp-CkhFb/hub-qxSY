# -*- coding: utf-8 -*-
"""
CrossEncoder 验证：加载已训练权重 cross_encoder.pt，在 data/validation.jsonl 上评测句对相似度。

用法：
    python predict_cross_encoder.py                       # 默认权重 cross_encoder.pt
    python predict_cross_encoder.py --ckpt other.pt       # 指定权重文件
    python predict_cross_encoder.py --save pred_ce.jsonl  # 同时把逐条预测落盘

输出：
    - 终端：Acc / F1(weighted) / F1(正例)
    - 文件（可选）：每行 {sentence1,sentence2,label,logits,pred}
"""
import os
import sys
import json
import argparse
from pathlib import Path

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
from torch.utils.data import DataLoader

CE_DIR = Path(__file__).resolve().parent   # week08/crossencoder
WEEK8_DIR = CE_DIR.parent                  # week08
DEFAULT_CKPT = CE_DIR / "cross_encoder.pt"

sys.path.insert(0, str(CE_DIR))
import train_cross_encoder as T            # 复用模型/数据/指标定义


def _pr_similar(y, p):
    """正例(相似)的 Precision / Recall，y.p 为 0/1 numpy 数组。"""
    tp = int(((y == 1) & (p == 1)).sum())
    fp = int(((y != 1) & (p == 1)).sum())
    fn = int(((y == 1) & (p != 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return prec, rec


class CrossEncoderPredictor:
    """加载训练好的交叉编码器权重，对句对批量分类并完成二分类评测。"""

    def __init__(self, ckpt_path):
        self.model = T.CrossEncoder(T.model_id)
        self.model.load_state_dict(torch.load(str(ckpt_path), map_location="cpu"))
        self.model.to(T.device).eval()
        self.tokenizer = T.AutoTokenizer.from_pretrained(T.model_id)

    @torch.no_grad()
    def predict_logits(self, loader):
        """逐个 batch 拼接句对送进模型，返回二分类 logits。"""
        logits = []
        for b in loader:
            b = {k: v.to(T.device) for k, v in b.items()}
            out = self.model(b["input_ids"], b["attention_mask"], b["token_type_ids"])
            logits.append(out.cpu().numpy())
        return np.concatenate(logits)

    def evaluate(self, loader, save_path=None, dataset=None):
        """跑一遍验证集，按 argmax 得预测类别并计算指标。"""
        labels = np.concatenate([b["label"].numpy() for b in loader])
        logits = self.predict_logits(loader)
        pred = logits.argmax(-1)
        acc, wf1, f1p = T.binary_metrics(labels, pred)
        prec, rec = _pr_similar(labels, pred)
        print("=" * 66)
        print(f"[validation] Acc = {acc:.4f} | F1(weighted) = {wf1:.4f}")
        print(f"[validation] P(正例) = {prec:.4f} | R(正例) = {rec:.4f} | F1(正例) = {f1p:.4f}")
        print("=" * 66 + "\n")

        if save_path and dataset is not None:
            with open(save_path, "w", encoding="utf-8") as f:
                for i, smp in enumerate(dataset.samples):
                    f.write(json.dumps({
                        "sentence1": smp["sentence1"],
                        "sentence2": smp["sentence2"],
                        "label": int(labels[i]),
                        "logits": [float(logits[i][0]), float(logits[i][1])],
                        "pred": int(pred[i]),
                    }, ensure_ascii=False) + "\n")
            print(f"逐条预测已写入: {save_path}\n")

        return acc, wf1, f1p


def main():
    ap = argparse.ArgumentParser(description="AFQMC CrossEncoder 验证")
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT), help="模型权重路径")
    ap.add_argument("--save", default=None, help="逐条预测落盘文件（可选）")
    args = ap.parse_args()

    ckpt = Path(args.ckpt)
    if not ckpt.exists():
        print(f"[!] 找不到模型权重: {ckpt}")
        print("    请先运行训练: python train_cross_encoder.py")
        sys.exit(1)

    predictor = CrossEncoderPredictor(ckpt)
    val_ds = T.PairDataset(T.VAL_PATH, predictor.tokenizer, T.MAX_LEN)
    loader = DataLoader(val_ds, batch_size=T.BATCH_SIZE, shuffle=False)
    print(f"validation: {len(val_ds)} 对，模型权重: {ckpt}")
    predictor.evaluate(loader, args.save, dataset=val_ds)


if __name__ == "__main__":
    main()