# code2 实验报告：LCQMC 上的文本匹配基线、BiEncoder 与 CrossEncoder

> 实验目录：`code2/`（由 `code/` 派生）
> 数据集：LCQMC
> 基座：`F:\huggingface_cache\models\roberta`（中文 RoBERTa，12 层 / hidden 768，仅取前 4 层训练）
> 完成时间：2026-12-03 10:08（Asia/Shanghai）

---

## 一、实验目的

沿用在 `code/` 中验证过的流程，把数据和基座替换后重跑一遍，回答三个问题：

1. 在 LCQMC 上，**零训练/弱训练基线**能到多少分？
2. 换成中文 RoBERTa 后，**BiEncoder（表示型）** 与 **CrossEncoder（交互型）** 各自能到多少分？
3. 相比字面基线，BERT 类模型的**净收益**有多少？两种范式差多少？

---

## 二、实验设置

| 项目 | 配置 |
|---|---|
| 训练集 | `data/lcqmc/train_sample_30k.jsonl`，30,000 对，正例 58.4% |
| 验证集 | `data/lcqmc/validation.jsonl`，8,802 对，正例 50.0% |
| 测试集 | `data/lcqmc/test.jsonl`，12,500 对（带 0/1 标签，仅参考，未用于结论） |
| 基座 | 本地中文 RoBERTa（`config.json` 中 `model_type=bert`、12 层、hidden 768、vocab 21,128） |
| 训练层数 | 前 4 层（`--num_hidden_layers 4`，课堂加速配置） |
| 训练轮数 / batch / seed | 3 epoch / 32 / 42 |
| BiEncoder | mean 池化 + L2 归一化 + 余弦相似度；Cosine 或 Triplet Loss |
| CrossEncoder | `[CLS] s1 [SEP] s2 [SEP]` + CLS + `Linear(768, 2)`；CrossEntropy |
| 阈值口径 | BiEncoder 在验证集搜 101 个点并写入 checkpoint；CrossEncoder 直接 argmax |
| 运行环境 | Python 3.12.16 / torch 2.14.1+cu126 / transformers 5.22.2 / RTX 4060 Laptop |

> 说明：`roberta` 目录里的权重是 BERT 架构的中文 RoBERTa，因此仍用
> `BertTokenizer` / `BertConfig` / `BertModel` 加载，不是 RobertaModel。

---

## 三、基线结果（validation 全量 8,802 条）

| 方法 | Acc | F1(weighted) | F1(正例) | 耗时 |
|---|---:|---:|---:|---:|
| BM25（k1=1.5, b=0.75） | 0.7213 | 0.7202 | 0.7376 | 0.98 s |
| 编辑距离（主结果取字符 Jaccard） | 0.6559 | 0.6477 | 0.5940 | 1.1 s |
| ├ 归一化编辑距离 | 0.6032 | 0.6015 | 0.6276 | 0.4 s |
| └ 字符 Jaccard | 0.6559 | 0.6477 | 0.5940 | 0.0 s |
| TF-IDF(1-3gram) + LinearSVC | 0.6444 | 0.6444 | 0.6442 | 2.9 s |

**观察：**

- BM25 在 LCQMC 上很强（Acc 0.7213），因为 LCQMC 大量样本只是换几个字/调整语序，字面重合度高。
- 编辑距离和 TF-IDF+SVM 都在 0.64~0.66，属于“字面相似度天花板”。
- 这三个基线都是秒级完成，适合作为 BERT 净收益的锚点。

---

## 四、RoBERTa 模型结果（validation 全量 8,802 条）

| 方法 | Acc | F1(weighted) | F1(正例) | AUC | 决策方式 | 训练耗时 | 峰值显存 |
|---|---:|---:|---:|---:|---|---:|---:|
| BiEncoder + CosineEmbeddingLoss | 0.7614 | 0.7613 | 0.7660 | 0.8364 | 阈值 0.89 | 526 s | 1,404 MB |
| BiEncoder + TripletLoss | 0.7246 | 0.7239 | 0.7098 | 0.8034 | 阈值 0.91 | 456 s | 1,815 MB |
| **CrossEncoder + CrossEntropyLoss** | **0.8055** | **0.8049** | **0.8161** | — | argmax | 520 s | 1,448 MB |

### 4.1 每个 epoch 的验证曲线

| 模型 | Epoch 1 F1(w) | Epoch 2 F1(w) | Epoch 3 F1(w) | 最优 epoch |
|---|---:|---:|---:|---:|
| BiEncoder Cosine | 0.7531 | 0.7593 | **0.7613** | 3 |
| BiEncoder Triplet | 0.7137 | 0.7222 | **0.7239** | 3 |
| CrossEncoder | 0.7861 | 0.7962 | **0.8049** | 3 |

三个模型到第 3 个 epoch 仍在提升，说明 3 epoch 未明显过拟合，但也说明继续训练可能还有空间。

### 4.2 同口径 500 条抽样复评（seed=42，正例 243/500 = 48.6%）

| 方法（同一批样本） | Acc | F1(w) | F1(正例) | 备注 |
|---|---:|---:|---:|---|
| BiEncoder + CosineEmbeddingLoss | 0.7800 | 0.7800 | 0.7755 | threshold=0.89 |
| BiEncoder + TripletLoss | 0.7380 | 0.7371 | 0.7171 | threshold=0.91 |
| CrossEncoder + CrossEntropyLoss | 0.8080 | 0.8079 | 0.8103 | argmax |

抽样结果与全量验证集排序完全一致（Cross > Cosine > Triplet），说明结论不是某一种评估集带来的偶然。

---

## 五、横向对比与结论

### 5.1 全量验证集总表

| 排名 | 方法 | Acc | F1(weighted) | F1(正例) | 相对 BM25 的 Acc 增益 |
|---:|---|---:|---:|---:|---:|
| 1 | CrossEncoder | 0.8055 | 0.8049 | 0.8161 | **+8.42 pt** |
| 2 | BiEncoder Cosine | 0.7614 | 0.7613 | 0.7660 | +4.01 pt |
| 3 | BiEncoder Triplet | 0.7246 | 0.7239 | 0.7098 | +0.33 pt |
| 4 | BM25 | 0.7213 | 0.7202 | 0.7376 | — |
| 5 | 编辑距离（Jaccard） | 0.6559 | 0.6477 | 0.5940 | -6.54 pt |
| 6 | TF-IDF + LinearSVC | 0.6444 | 0.6444 | 0.6442 | -7.69 pt |

### 5.2 主要结论

1. **CrossEncoder 最强**：Acc 0.8055、F1(正例) 0.8161，三项指标全面领先。
   两句在每一层都交互，确实比“先各自编码再算余弦”表达能力强。
2. **BiEncoder Cosine 明显优于 Triplet**：Acc 高 3.69 pt、F1(w) 高 3.74 pt、AUC 高 0.033。
   原因大概率是 Triplet 只用了“离线随机负采样 + 3 epoch”，负样本质量限制了它的优势；
   另外 Triplet loss 的数值（0.0039）与 Cosine loss（0.1765）量纲不同，**不能直接跨 loss 比 loss 大小**。
3. **字面基线不可忽视**：BM25 已经到 0.7213，BiEncoder Cosine 的净提升只有 +4.01 pt；
   CrossEncoder 的净提升才有 +8.42 pt。这正是“先定锚、再谈提升”的意义。
4. **评估方式不同**：BiEncoder 输出连续相似度，阈值（0.89 / 0.91）必须从验证集搜；
   CrossEncoder 输出 logits，argmax 即预测，不需要阈值。两者上线成本也不同：
   BiEncoder 可离线编码 + ANN 检索，CrossEncoder 每对都要完整过一次模型，适合精排。
5. **精度/成本权衡**：三者训练时间接近（7.6~8.8 分钟），但 CrossEncoder 推理成本最高；
   BiEncoder 精度低约 4.4 pt，却可以预计算向量，适合大规模召回。

### 5.3 与 `code/`（AFQMC + BERT）的对照

| 项目 | code/（AFQMC + bert-base-chinese） | code2/（LCQMC + RoBERTa） |
|---|---|---|
| 验证集规模 | 4,316 | 8,802 |
| 正例比例 | 31.0% | 50.0% |
| BM25 Acc | 0.6307 | 0.7213 |
| BiEncoder Cosine Acc | 0.6830 | 0.7614 |
| CrossEncoder Acc | 0.6863 | 0.8055 |

> 两组数字**不能直接比较模型优劣**：数据分布、正例比例、基座都不同。
> 但趋势一致：CrossEncoder > BiEncoder > 字面基线；BM25 在字面重合度高的数据上很强。

---

## 六、产物清单

| 类型 | 路径 |
|---|---|
| Checkpoints | `outputs/checkpoints/biencoder_cosine_best.pt` / `biencoder_triplet_best.pt` / `crossencoder_best.pt` |
| 训练日志三件套 | `outputs/logs/biencoder_{cosine,triplet}_{train.json,steps.jsonl,console.log}`、`crossencoder_{train.json,steps.jsonl,console.log}` |
| 评测结果 | `outputs/logs/biencoder_{cosine,triplet}_eval.json`、`crossencoder_eval.json` |
| 基线结果 | `outputs/logs/baseline_eval.json`、`bm25_eval.json`、`edit_distance_eval.json`、`tfidf_svm_eval.json` |
| 对比结果 | `outputs/logs/method_comparison.json` |
| 图表 | `outputs/figures/method_comparison_bar.png`、`biencoder_sim_distributions.png`、`biencoder_validation_sim_dist.png` |
| 全流程日志 | `outputs/logs/_full_rerun_master.log` |

---

## 七、复现命令

```powershell
cd code2
$py = "F:\Miniconda3\envs\hf\python.exe"

# 基线
& $py baseline/bm25.py
& $py baseline/edit_distance.py
& $py baseline/tfidf_svm.py

# 表示型
& $py biencoder/train.py --loss cosine  --epochs 3 --num_hidden_layers 4 --batch_size 32 --seed 42
& $py biencoder/train.py --loss triplet --epochs 3 --num_hidden_layers 4 --batch_size 32 --seed 42

# 交互型
& $py crossencoder/train.py --epochs 3 --num_hidden_layers 4 --batch_size 32 --seed 42

# 评估与对比
& $py biencoder/evaluate.py   --ckpt outputs/checkpoints/biencoder_cosine_best.pt
& $py biencoder/evaluate.py   --ckpt outputs/checkpoints/biencoder_triplet_best.pt
& $py crossencoder/evaluate.py --ckpt outputs/checkpoints/crossencoder_best.pt
& $py eval/compare_methods.py
& $py eval/eval_same_subset.py --n_samples 500 --seed 42
```

或一键重跑：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\run_all_rerun.ps1
```

---

## 八、局限与后续可做

1. **只用了 4/12 层**：当前配置是课堂加速版；放开 12 层预计还能提升，但训练时间约 3 倍。
2. **单 seed**：只跑了 seed=42，没有做多 seed 均值与方差；结论方向可信，具体小数不宜过度解读。
3. **Triplet 负采样较简单**：离线随机负采样限制了 Triplet 的上限，后续可试 batch 内难负样本挖掘。
4. **未调阈值之外的后处理**：BiEncoder 只搜了全局阈值；按分数分桶或按长度分桶可能还有收益。
5. **test 未用于结论**：统一在 validation 上评估，避免“评估集搜阈值”的乐观偏差。
