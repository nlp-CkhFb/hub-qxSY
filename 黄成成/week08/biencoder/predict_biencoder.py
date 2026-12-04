# -*- coding: utf-8 -*-
"""
BiEncoder 验证：加载已训练权重 biencoder.pt，在 data/validation.jsonl 上评测句对相似度。

用法：
    python predict_biencoder.py                            # 自动在验证集上搜最优余弦阈值
    python predict_biencoder.py --threshold 0.70           # 用指定余弦阈值直接评测
    python predict_biencoder.py --ckpt other.pt            # 指定权重文件
    python predict_biencoder.py --save pred_bi.jsonl       # 同时把逐条预测落盘

输出：
    - 终端：Acc / F1(weighted) / F1(正例)
    - 文件（可选）：每行 {sentence1,sentence2,label,cos,pred}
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
import torch.nn.functional as F
from torch.utils.data import DataLoader

BI_DIR = Path(__file__).resolve().parent     # week08/biencoder
WEEK8_DIR = BI_DIR.parent                    # week08
DEFAULT_CKPT = BI_DIR / "biencoder.pt"

sys.path.insert(0, str(BI_DIR))
import train_biencoder as T                  # 复用模型/数据/指标定义


def _pr_similar(y, p):
    """正例(相似)的 Precision / Recall，y.p 为 0/1 numpy 数组。"""
    tp = int(((y == 1) & (p == 1)).sum())
    fp = int(((y != 1) & (p == 1)).sum())
    fn = int(((y == 1) & (p != 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return prec, rec


class BiEncoderPredictor:
    """加载训练好的双塔权重，对句对批量算余弦相似度并完成二分类评测。"""

    def __init__(self, ckpt_path):
        self.model = T.BiEncoder(T.model_id)
        self.model.load_state_dict(torch.load(str(ckpt_path), map_location="cpu"))
        self.model.to(T.device).eval()
        self.tokenizer = T.AutoTokenizer.from_pretrained(T.model_id)

    @torch.no_grad()
    def predict_scores(self, loader):
        """逐个 batch 编码句子对，返回全体余弦相似度数组 [-1, 1]。"""
        sims = []
        for b in loader:
            u, v = self.model(b["input_ids_a"].to(T.device), b["attention_mask_a"].to(T.device),
                              b["input_ids_b"].to(T.device), b["attention_mask_b"].to(T.device))
            sims.append(F.cosine_similarity(u, v).cpu().numpy())
        return np.concatenate(sims)

    def evaluate(self, loader, threshold=None, save_path=None, dataset=None):
        """跑一遍验证集；阈值缺省则在验证集上网格搜索最优 F1(正例)。"""
        labels = np.concatenate([b["label"].numpy() for b in loader])
        scores = self.predict_scores(loader)

        if threshold is None:
            best = (0.5, -1.0)
            for t in np.arange(-1.0, 1.0001, 0.01):
                _, _, f1p = T.binary_metrics(labels, (scores >= t).astype(int))
                if f1p > best[1]:
                    best = (float(t), f1p)
            thr = best[0]
            print(f"\n[validation] 验证集搜出的最优余弦阈值 = {thr:.3f} (F1(正例) {best[1]:.4f})")
        else:
            thr = float(threshold)

        pred = (scores >= thr).astype(int)
        acc, wf1, f1p = T.binary_metrics(labels, pred)
        prec, rec = _pr_similar(labels, pred)
        print("=" * 66)
        print(f"[validation] cos threshold = {thr:.3f}")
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
                        "cos": float(scores[i]),
                        "pred": int(pred[i]),
                    }, ensure_ascii=False) + "\n")
            print(f"逐条预测已写入: {save_path}\n")

        return acc, wf1, f1p


def main():
    ap = argparse.ArgumentParser(description="AFQMC BiEncoder 验证")
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT), help="模型权重路径")
    ap.add_argument("--threshold", type=float, default=None, help="余弦阈值；缺省在验证集上搜最优")
    ap.add_argument("--save", default=None, help="逐条预测落盘文件（可选）")
    args = ap.parse_args()

    ckpt = Path(args.ckpt)
    if not ckpt.exists():
        print(f"[!] 找不到模型权重: {ckpt}")
        print("    请先运行训练: python train_biencoder.py")
        sys.exit(1)

    predictor = BiEncoderPredictor(ckpt)
    val_ds = T.PairDataset(T.VAL_PATH, predictor.tokenizer, T.MAX_LEN)
    loader = DataLoader(val_ds, batch_size=T.BATCH_SIZE, shuffle=False)
    print(f"validation: {len(val_ds)} 对，模型权重: {ckpt}")
    predictor.evaluate(loader, args.threshold, args.save, dataset=val_ds)


if __name__ == "__main__":
    main()