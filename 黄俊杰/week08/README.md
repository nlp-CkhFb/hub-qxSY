# week08 作业：LCQMC 句对匹配（rbt3 / roberta4）

- 任务：句对二分类，label 1 表示相似，0 表示不相似
- 数据：LCQMC；1,000 训练 / 500 验证；seed=42；正例比例 58.4% / 50.0%
- 基模：
  - `hfl/rbt3`：3 层，38M
  - `hfl/chinese-roberta-wwm-ext`：保留前 4 层
- 方法：
  1. TF-IDF（char 1-2 gram）+ LogisticRegression
  2. BiEncoder：共享编码器 + mean pooling + L2 归一化 + CosineEmbeddingLoss；阈值在验证集 0.05–0.95 搜索
  3. CrossEncoder：`[CLS] s1 [SEP] s2 [SEP]` + 分类头 + CrossEntropy
- 训练：Bi 2 epoch / batch 32 / max_len 64；Cross 2 epoch / batch 16 / max_len 128；lr 2e-5；CPU
- 结果（500 条验证集，seed=42）：

| 基模 | 方法 | Accuracy | F1(weighted) | F1(正例) | AUC | 阈值 | 耗时 |
|---|---|---|---:|---:|---:|---:|---:|
| — | TF-IDF + LR | 0.5380 | 0.5364 | 0.5633 | 0.5735 | 0.50 | 0.0 s |
| rbt3（3 层） | BiEncoder + Cosine | 0.7500 | 0.7433 | 0.7849 | 0.8298 | 0.93 | ~180 s |
| rbt3（3 层） | CrossEncoder + CE | 0.7220 | 0.7166 | 0.7557 | 0.8252 | argmax | 186 s |
| roberta4（4 层） | BiEncoder + Cosine | 0.6900 | 0.6733 | 0.7471 | 0.7997 | 0.95 | 226 s |
| roberta4（4 层） | CrossEncoder + CE | 0.6100 | 0.5849 | 0.6870 | 0.6831 | argmax | 256 s |

- 评测条件：
  - 训练集 1,000 条，验证集 500 条，2 epoch，单 seed
  - 两个基模使用相同训练数据、epoch、batch、lr；层数分别为 3 / 4；BiEncoder 阈值由验证集搜索，CrossEncoder 使用 argmax
- 运行：
  - `python compare.py --model hfl/rbt3 --layers 3 --out results.csv`
  - `python compare.py --model hfl/chinese-roberta-wwm-ext --layers 4 --out results_roberta4.csv`
- 文件：`compare.py`、`data/train.jsonl`、`data/validation.jsonl`、`results.csv`、`results_roberta4.csv`
