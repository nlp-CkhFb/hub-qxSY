# -*- coding: utf-8 -*-
"""
BiEncoder召回 + CrossEncoder精排检索评估。

检索口径：
  1. 每个唯一 sentence1 是一个查询；
  2. 全部唯一 sentence2 构成固定候选文档池；
  3. label=1 的 sentence2 是该查询的相关文档；
  4. BiEncoder 对候选池召回 Top-K；
  5. CrossEncoder 对 Top-K 候选精排；
  6. 分别计算召回和精排后的 Recall@K、Precision@K、MRR@K、NDCG@K。

使用方式：
  python rerank/evaluate.py
  python rerank/evaluate.py --top_k 5 10 20 50
  python rerank/evaluate.py --split validation --batch_size 32
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import torch.nn.functional as F
from transformers import BertTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from common.model import build_biencoder, build_crossencoder
from common.model_paths import BERT_MODEL_DIR, resolve_model_path

ROOT = PROJECT_ROOT
DEFAULT_DATA_DIR = ROOT / "data" / "afqmc"
CKPT_DIR = ROOT / "outputs" / "checkpoints"
LOG_DIR = ROOT / "outputs" / "logs"


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_biencoder(path, bert_path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    saved = ckpt.get("args", {})
    model = build_biencoder(
        bert_path=str(bert_path),
        pool=saved.get("pool", "mean"),
        num_hidden_layers=saved.get("num_hidden_layers"),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt, saved


def load_crossencoder(path, bert_path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    saved = ckpt.get("args", {})
    model = build_crossencoder(
        bert_path=str(bert_path),
        num_hidden_layers=saved.get("num_hidden_layers"),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt, saved


def encode_texts(model, tokenizer, texts, device, max_length, batch_size):
    embeddings = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            enc = tokenizer(
                texts[start:start + batch_size],
                max_length=max_length,
                truncation=True,
                padding=True,
                return_tensors="pt",
            )
            enc = {key: value.to(device) for key, value in enc.items()
                   if key in ("input_ids", "attention_mask", "token_type_ids")}
            embeddings.append(model.encode(**enc).cpu())
    return torch.cat(embeddings, dim=0)


def retrieval_metrics(ranking, relevant, k):
    """ranking为候选文档索引列表，relevant为相关文档索引集合。"""
    ranking_k = ranking[:k]
    hits = sum(index in relevant for index in ranking_k)

    recall = hits / len(relevant) if relevant else 0.0
    precision = hits / k if k > 0 else 0.0

    reciprocal_rank = 0.0
    for rank, index in enumerate(ranking_k, start=1):
        if index in relevant:
            reciprocal_rank = 1.0 / rank
            break

    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, index in enumerate(ranking_k, start=1)
        if index in relevant
    )
    ideal_hits = min(len(relevant), k)
    idcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_hits + 1)
    )
    ndcg = dcg / idcg if idcg else 0.0

    return {
        "recall": float(recall),
        "precision": float(precision),
        "mrr": float(reciprocal_rank),
        "ndcg": float(ndcg),
    }


def rerank_candidates(query, candidate_indices, candidate_texts,
                      crossencoder, tokenizer, device, max_length, batch_size):
    scores = []
    with torch.no_grad():
        for start in range(0, len(candidate_indices), batch_size):
            batch_indices = candidate_indices[start:start + batch_size]
            enc = tokenizer(
                [query] * len(batch_indices),
                [candidate_texts[index] for index in batch_indices],
                max_length=max_length,
                truncation=True,
                padding=True,
                return_tensors="pt",
            )
            enc = {key: value.to(device) for key, value in enc.items()
                   if key in ("input_ids", "attention_mask", "token_type_ids")}
            logits = crossencoder(**enc)
            probabilities = F.softmax(logits, dim=-1)[:, 1].cpu().numpy()
            scores.extend(probabilities.tolist())

    ranked_positions = np.argsort(-np.asarray(scores), kind="stable")
    return [candidate_indices[position] for position in ranked_positions]


def evaluate_retrieval(rows, biencoder, crossencoder, tokenizer,
                       device, bi_max_length, ce_max_length, batch_size,
                       top_k_values):
    queries = list(dict.fromkeys(row["sentence1"] for row in rows
                                 if int(row["label"]) in (0, 1)))
    candidate_texts = list(dict.fromkeys(row["sentence2"] for row in rows))

    relevant_by_query = {query: set() for query in queries}
    candidate_index = {text: index for index, text in enumerate(candidate_texts)}
    for row in rows:
        if int(row["label"]) == 1:
            query = row["sentence1"]
            candidate = row["sentence2"]
            if candidate in candidate_index:
                relevant_by_query[query].add(candidate_index[candidate])

    query_embeddings = encode_texts(
        biencoder, tokenizer, queries, device, bi_max_length, batch_size,
    )
    candidate_embeddings = encode_texts(
        biencoder, tokenizer, candidate_texts, device, bi_max_length, batch_size,
    )

    similarity_matrix = query_embeddings @ candidate_embeddings.T
    max_k = min(max(top_k_values), len(candidate_texts))

    results = {}
    rerank_elapsed = 0.0

    for k in top_k_values:
        k = min(k, len(candidate_texts))
        bi_metrics = {name: [] for name in ("recall", "precision", "mrr", "ndcg")}
        rerank_metrics = {name: [] for name in ("recall", "precision", "mrr", "ndcg")}

        for qi, query in enumerate(queries):
            relevant = relevant_by_query[query]
            if not relevant:
                continue

            scores = similarity_matrix[qi].numpy()
            bi_ranking = np.argsort(-scores, kind="stable")[:k].tolist()

            metrics = retrieval_metrics(bi_ranking, relevant, k)
            for name, value in metrics.items():
                bi_metrics[name].append(value)

            rerank_count = min(k, len(candidate_texts))
            recall_ranking = np.argsort(-scores, kind="stable")[:rerank_count].tolist()

            started = time.time()
            reranked_ranking = rerank_candidates(
                query, recall_ranking, candidate_texts, crossencoder,
                tokenizer, device, ce_max_length, batch_size,
            )
            rerank_elapsed += time.time() - started

            metrics = retrieval_metrics(reranked_ranking, relevant, k)
            for name, value in metrics.items():
                rerank_metrics[name].append(value)

        def mean(values):
            return float(np.mean(values)) if values else 0.0

        results[k] = {
            "biencoder": {name: mean(values) for name, values in bi_metrics.items()},
            "rerank": {name: mean(values) for name, values in rerank_metrics.items()},
        }

    return {
        "n_queries": len(queries),
        "n_candidates": len(candidate_texts),
        "n_queries_with_positive": sum(bool(items) for items in relevant_by_query.values()),
        "rerank_elapsed_s": round(rerank_elapsed, 3),
        "top_k_results": results,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="BiEncoder召回与CrossEncoder精排检索评估")
    parser.add_argument("--data_dir", default=str(DEFAULT_DATA_DIR), type=str)
    parser.add_argument("--split", default="validation", choices=["validation", "test"])
    parser.add_argument("--biencoder_ckpt", default=str(CKPT_DIR / "biencoder_cosine_best.pt"), type=str)
    parser.add_argument("--crossencoder_ckpt", default=str(CKPT_DIR / "crossencoder_best.pt"), type=str)
    parser.add_argument("--bert_path", default=str(resolve_model_path(BERT_MODEL_DIR)), type=str)
    parser.add_argument("--top_k", nargs="+", default=[5, 10, 20, 50], type=int)
    parser.add_argument("--batch_size", default=32, type=int)
    parser.add_argument("--tag", default="", type=str)
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    biencoder, bi_ckpt, bi_saved = load_biencoder(
        args.biencoder_ckpt, args.bert_path, device,
    )
    crossencoder, ce_ckpt, ce_saved = load_crossencoder(
        args.crossencoder_ckpt, args.bert_path, device,
    )

    tokenizer = BertTokenizer.from_pretrained(args.bert_path)
    data_path = Path(args.data_dir) / f"{args.split}.jsonl"
    rows = load_jsonl(data_path)

    bi_max_length = int(bi_saved.get("max_length", 64))
    ce_max_length = int(ce_saved.get("max_length", 128))

    top_k_values = sorted(set(k for k in args.top_k if k > 0))
    if not top_k_values:
        raise ValueError("top_k 至少包含一个大于0的整数")

    print(f"设备: {device}")
    print(f"评估集: {data_path}（{len(rows):,} 条句对）")
    print(f"BiEncoder checkpoint: {args.biencoder_ckpt}")
    print(f"CrossEncoder checkpoint: {args.crossencoder_ckpt}")

    result = evaluate_retrieval(
        rows, biencoder, crossencoder, tokenizer,
        device, bi_max_length, ce_max_length, args.batch_size, top_k_values,
    )

    print("\n" + "=" * 86)
    print("BiEncoder召回与CrossEncoder精排检索评估")
    print(f"查询数（含正例）: {result['n_queries_with_positive']:,} / {result['n_queries']:,}")
    print(f"候选文档池: {result['n_candidates']:,}")
    print("\n" + f"{'Top-K':>6} {'Recall@K':>10} {'MRR(Bi)':>10} "
          f"{'MRR(Pipeline)':>16} {'MRR提升':>10}")

    for k, metrics in result["top_k_results"].items():
        bi = metrics["biencoder"]
        pipeline = metrics["rerank"]
        delta = pipeline["mrr"] - bi["mrr"]
        print(f"{k:>6} {bi['recall']:>10.4f} {bi['mrr']:>10.4f} "
              f"{pipeline['mrr']:>16.4f} {delta:>+10.4f}")

    print(f"\n精排耗时: {result['rerank_elapsed_s']:.3f}s")

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""
    log_path = LOG_DIR / f"rerank_eval{suffix}.json"
    output = {
        "split": args.split,
        "data_path": str(data_path.resolve()),
        "data_dir": str(Path(args.data_dir).resolve()),
        "biencoder_ckpt": str(Path(args.biencoder_ckpt).resolve()),
        "crossencoder_ckpt": str(Path(args.crossencoder_ckpt).resolve()),
        **result,
    }

    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"结果已保存 → {log_path}")


if __name__ == "__main__":
    main()
