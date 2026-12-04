from __future__ import annotations
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import sys
import torch
import torch.nn.functional as F
from pathlib import Path
from transformers import BertTokenizer
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from common.model import build_biencoder, build_crossencoder
from common.data import load_jsonl

def two_stage_pipeline():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. 路径配置（注意替换为你本地的 bert 绝对路径）
    bert_path = r"D:\VScode\MyCode\bert-base-chinese" # 你的本地模型路径
    tokenizer = BertTokenizer.from_pretrained(bert_path)
    
    # 选取我们觉得最好的双塔（Cosine）和最好的精排（平衡 Cross）
    bi_ckpt_path = r"D:\VScode\MyCode\week8\code\outputs\checkpoints\biencoder_cosine_best.pt"
    cross_ckpt_path = r"D:\VScode\MyCode\week8\code\outputs\checkpoints\crossencoder_balance_best.pt"
    
    print("加载模型中...")
    bi_ckpt = torch.load(bi_ckpt_path, map_location=device)
    cross_ckpt = torch.load(cross_ckpt_path, map_location=device)
    
    bi_model = build_biencoder(bert_path=bert_path, pool="mean", num_hidden_layers=4).to(device)
    bi_model.load_state_dict(bi_ckpt["state_dict"])
    bi_model.eval()



    cross_model = build_crossencoder(bert_path=bert_path, num_hidden_layers=4).to(device)
    cross_model.load_state_dict(cross_ckpt["state_dict"])
    cross_model.eval()
    
    # 2. 准备模拟知识库
    query = "移动手机可以改成电信手机吗" # 你可以换一个更有意思的 Query
       # 修改后：
    val_rows = load_jsonl(r"D:\VScode\MyCode\week8\code\data\lcqmc\validation.jsonl")[:1000] 
    docs = [r["sentence2"] for r in val_rows]
    
    # === 阶段一：Bi-Encoder 召回 Top-10 ===
    print(f"\n[阶段一] Bi-Encoder 正在处理 Query: 『{query}』...")
    
    def encode_text(model, text):
        enc = tokenizer(text, max_length=64, truncation=True, padding="max_length", return_tensors="pt")
        with torch.no_grad():
            return model.encode(
                input_ids=enc["input_ids"].to(device),
                attention_mask=enc["attention_mask"].to(device),
                token_type_ids=enc["token_type_ids"].to(device)
            )

    query_emb = encode_text(bi_model, query)
    doc_embs = torch.cat([encode_text(bi_model, doc) for doc in tqdm(docs, desc="编码候选库")], dim=0)
    
    cos_sims = F.cosine_similarity(query_emb, doc_embs)
    topk_vals, topk_indices = torch.topk(cos_sims, k=10)
    
    print(f"召回完成。粗排 Top-3 示例：")
    for i in range(3):
        print(f"  Bi分 {topk_vals[i]:.4f} | {docs[topk_indices[i]]}")

    # === 阶段二：Cross-Encoder 精排 ===
    print(f"\n[阶段二] Cross-Encoder 精排 Top-10...")
    candidates = [docs[idx] for idx in topk_indices]
    
    final_results = []
    for doc in candidates:
        enc = tokenizer(query, doc, max_length=128, truncation=True, padding="max_length", return_tensors="pt")
        with torch.no_grad():
            logits = cross_model(enc["input_ids"].to(device), enc["attention_mask"].to(device), enc["token_type_ids"].to(device))
            prob = F.softmax(logits, dim=-1)[0, 1].item()
        final_results.append({"text": doc, "cross_score": prob})
    
    final_results.sort(key=lambda x: x["cross_score"], reverse=True)
    
    # === 阶段三：阈值截断输出 ===
    print("\n=== 最终输出结果 (阈值 > 0.5) ===")
    count = 0
    for res in final_results:
        if res["cross_score"] > 0.5:
            print(f"✅ 匹配 | Cross分: {res['cross_score']:.4f} | 文本: {res['text']}")
            count += 1
        if count >= 3: break # 只展示前 3 个
        
    if count == 0:
         print("❌ 知识库中未找到匹配项（触发拒答）。")

if __name__ == "__main__":
    two_stage_pipeline()