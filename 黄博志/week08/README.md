# 第八周 文本匹配 —— LCQMC 数据集重训

本项目是第八周「文本匹配」任务的完整交付：在原 `week8-文本匹配` 教学代码基础上，
把训练/验证/测试数据从 **AFQMC（蚂蚁金融）** 换成 **LCQMC（通用领域）**，
重新训练并评估 BM25、TF-IDF + LinearSVC、编辑距离/Jaccard、BiEncoder（Cosine / Triplet）、
CrossEncoder，并给出统一口径的对比、Bad Case 与服务 demo。

> 原项目 `code/data/afqmc` 的 test 集标签全为 `-1`，且正例仅约 31%，只能拿 validation 调参兼报告；
> 这次换成 LCQMC 后三个 split 都有标签，**test 可以真正作为最终评测集**，不再只是“陪跑”。

---

## 一、任务与数据

### 1.1 任务

给定两句中文，判断是否语义相同（1 相似 / 0 不相似）。这是搜索、FAQ、意图识别、
去重与 RAG 向量召回的核心子问题。

### 1.2 数据来源与切分

**LCQMC**（哈工大讯飞联合实验室发布的中文语义相似度数据集，通用领域，公开数据）。

| split | 条数 | 正例 | 字符长度均值 | 用途 |
|---|---:|---:|---:|---|
| train | 30,000 | 17,525（58.4%） | 10.9 | 训练 |
| validation | 8,802 | 4,402（50.0%） | 12.5 | 调阈值、选 checkpoint |
| test | 12,500 | 6,250（50.0%） | 9.7 | 最终评测 |

数据文件：`data/lcqmc/{train,validation,test}.jsonl`，UTF-8 JSONL，
字段 `{"sentence1","sentence2","label"}`。

### 1.3 数据检查（不是照抄旧文档，是本次实测）

- 单句字符长度：train p50=10、p95=19、max=49；`max_length=64` 覆盖 100%。
- 正/负样本长度差：正例均值 1.5，负例均值 2.7 —— **存在可利用的长度偏置**，
  所以本报告同时看 F1(w) 与 F1(正例)，避免只看 Acc/F1(w) 被长度特征“喂”出虚高。
- 跨 split 重复：train ∩ validation 的**句对级**精确重叠 70 条（占 val 0.8%，其中 2 条标签冲突）；
  train ∩ test 重叠 30 条（占 test 0.24%，标签无冲突）；单句重叠 18.7%（同一问题换了配对，属正常）。
  LCQMC 原始数据本身有少量重复问法，本次**未删除**这些样本，影响有限，在“局限”中明确标注。

---

## 二、方法

| 方法 | 类型 | 决策方式 | 能否预计算 |
|---|---|---|---|
| BM25 | 词面 | 验证集搜 101 个阈值 | 能（倒排） |
| 字符 Jaccard / 归一化编辑距离 | 字面 | 验证集搜 101 个阈值 | 能 |
| TF-IDF(char 1–3gram) + LinearSVC | 浅层分类 | decision_function 搜阈值 | 能 |
| BiEncoder + CosineEmbeddingLoss | 表示型 | 验证集搜阈值，存进 checkpoint | **能**（句向量） |
| BiEncoder + TripletLoss | 表示型 | 同上 | **能** |
| CrossEncoder + CrossEntropy | 交互型 | argmax，无需阈值 | 不能（每对一次前向） |

统一口径：Acc、F1(weighted)、F1(正例, pos_label=1) 三个都报；阈值只在 validation 上搜，
test 只做最终报告。

---

## 三、实验结果

> 条件：LCQMC validation 8,802 条全量；4 层 BERT；3 epoch；batch 32（CrossEncoder 因 4GB 显存用 16）；
> seed 42；GPU 为 GTX 1650 Ti 4GB。

### 3.1 主表（validation）

| 方法 | Acc | F1(w) | F1(正例) | 阈值 | 训练/推理耗时 |
|---|---:|---:|---:|---:|---:|
| BM25（k1=1.5, b=0.75） | 0.7213 | 0.7202 | 0.7376 | 67.76 | 1.8 s |
| TF-IDF + LinearSVC | 0.6444 | 0.6444 | 0.6442 | -0.0325 | 3.1 s |
| 字符 Jaccard | 0.6559 | 0.6477 | 0.5940 | 0.73 | <0.1 s |
| 归一化编辑距离 | 0.6032 | 0.6015 | 0.6276 | 0.51 | 0.6 s |
| **BiEncoder + Cosine** | 0.7370 | 0.7365 | 0.7480 | 0.86 | 1855 s |
| BiEncoder + Triplet | 0.7140 | 0.7137 | 0.7039 | 0.88 | 1385 s |
| **CrossEncoder + CE** | **0.8085** | **0.8081** | **0.8165** | argmax | 1910 s |

### 3.2 主表（test，最终评测）

| 方法 | Acc | F1(w) | F1(正例) | 阈值（来自 val） |
|---|---:|---:|---:|---:|
| BM25 | 0.6766 | 0.6733 | 0.6408 | 67.76 |
| TF-IDF + LinearSVC | 0.6830 | 0.6776 | 0.7196 | -0.0325 |
| 字符 Jaccard | 0.7009 | 0.6938 | 0.6473 | 0.73 |
| 归一化编辑距离 | 0.6118 | 0.6093 | 0.6407 | 0.51 |
| BiEncoder + Cosine | 0.7719 | 0.7669 | 0.8012 | 0.86 |
| BiEncoder + Triplet | 0.7878 | 0.7878 | 0.7840 | 0.88 |
| **CrossEncoder** | **0.8225** | **0.8200** | **0.8410** | argmax |

> 口径：所有阈值都**冻结自 validation**，在 test 上不重搜。作为对照，若在 test 上重搜：
> BM25 最优阈值会从 67.76 漂到 59.57，TF-IDF 从 -0.0325 漂到 0.193；
> 这种「test 上调阈值」会虚高 1~3pp，不能写进最终结论。
> 另外 test 句子更短（平均 9.7 字 vs val 12.5 字），三个神经模型的 test F1 反而略高于 val，
> 这不是模型变强，而是**测试集分布不同**——所以主对比仍以 validation 为准，test 只做最终确认。

### 3.3 逐 epoch（validation F1(w)）

| epoch | BiEncoder-Cosine | BiEncoder-Triplet | CrossEncoder |
|---|---:|---:|---:|
| 1 | 0.7332 | 0.7000 | 0.7848 |
| 2 | 0.7355 | 0.7083 | 0.7948 |
| 3 | **0.7365** | **0.7137** | **0.8081** |

### 3.4 读法

1. **BM25 是强基线**：F1(w) 0.7202，只比最好的 BiEncoder 低 1.6pp，但比 CrossEncoder 低 8.8pp。
   LCQMC 里大量样本词面高度重叠，词面方法本身就能吃掉大部分收益；这也说明“上 BERT”不是无条件的，
   要看用哪种 BERT、以及是否让两句充分交互。
2. **CrossEncoder 明显最强**：F1(w) 0.8081 / F1(pos) 0.8165，比 BiEncoder-Cosine 高 7.2pp。
   两句从第一层起就做跨文本 attention，能捕捉“词面不重叠但语义相同”的改写；
   代价是不能预计算，只能做精排。这正好对应生产里的「Bi 召回 → Cross 精排」级联。
3. **BiEncoder-Cosine 是性价比最高的表示型方案**：F1(w) 0.7365 / F1(pos) 0.7480，
   句向量可离线建索引，适合大规模召回；只训 3 epoch、4 层 BERT，提升空间还很大。
4. **Triplet 反而低于 BM25**：训练 loss 从 epoch2 起就接近 0。根因是
   `F.triplet_margin_loss` 默认用**欧氏距离**，embedding 又做了 L2 归一化，
   随机负例的距离天然大于 `margin=0.3`，三元组几乎不产生梯度。
   这不是“Triplet 方法不行”，而是**负例难度 + 距离度量 + margin 三者没配好**，
   正确做法是 in-batch / BM25 难负例 + 余弦 margin，或先把 margin 调大。
5. **阈值不可跨模型复用**：Cosine 0.86、Triplet 0.88，两者都比“直觉上的 0.5”高得多；
   阈值必须按模型 + 数据重新搜，并写进 checkpoint。CrossEncoder 是 argmax，不需要阈值。
6. **训练/验证 gap**：CrossEncoder 训练 Acc 0.9347、验证 Acc 0.8085，已出现明显过拟合迹象；
   3 epoch 内 val 仍在涨，但更长的训练需要早停/正则，不能只看训练集。

### 3.5 同批 200 条复评（seed=42，正例 91/200）

| 方法 | Acc | F1(w) | F1(正例) |
|---|---:|---:|---:|
| BiEncoder + Cosine | 0.7850 | 0.7853 | 0.7795 |
| BiEncoder + Triplet | 0.7450 | 0.7451 | 0.7213 |
| **CrossEncoder** | **0.8350** | **0.8353** | **0.8272** |

同一批样本上排序与全量一致：Cross > Cosine > Triplet。200 条样本小、正例占比 45.5% 略低于 50%，
绝对值会波动，只看相对排序。

### 3.6 Bad Case 速览（validation）

| 模型 | 错误数 | FP（假阳） | FN（假阴） | FP 平均字符 Jaccard | FN 平均字符 Jaccard |
|---|---:|---:|---:|---:|---:|
| BiEncoder-Cosine | 2,315 | 1,348 | 967 | 0.673 | 0.585 |
| CrossEncoder | 1,686 | 1,036 | 650 | 0.705 | 0.532 |

- **FP**：词面很像但语义不同，如「左眼皮跳」vs「右眼皮跳」、「如何扔扑克牌」vs「如何洗扑克牌」。
- **FN**：语义相同但说法不同，如「怎么快速长头发」vs「刘海剪短了怎么让头发快速长长」。
- CrossEncoder 的 1,036 个 FP 里有 **890 个是高置信度错误**，其中不少是**标签噪声**：
  「前女友想复合」vs「想和前女友复合」被标成 0，模型却给 1.000。说明 0.82 的天花板有一部分来自标注质量，
  继续堆模型之前应先做数据复核。详细分析见 [`ARCHITECTURE.md`](ARCHITECTURE.md) 第七节。

---

## 四、复现

```bash
# 0) 环境（Python 3.12 / torch 2.6 / transformers 5.19）
pip install -r requirements.txt
# 把课程提供的 bert-base-chinese/ 放到 pretrain_models/ 下

# 1) 数据探索（出图到 outputs/figures/）
python tools/explore_data.py

# 2) 基线
python baseline/bm25.py
python baseline/edit_distance.py
python baseline/tfidf_svm.py

# 3) BiEncoder 两版
python biencoder/train.py --loss cosine  --epochs 3 --num_hidden_layers 4 --batch_size 32 --seed 42
python biencoder/train.py --loss triplet --epochs 3 --num_hidden_layers 4 --batch_size 32 --seed 42

# 4) CrossEncoder（4GB 显存用 batch 16）
python crossencoder/train.py --epochs 3 --num_hidden_layers 4 --batch_size 16 --seed 42

# 5) 评测：先 validation，再 test（--tag test 避免覆盖）
python biencoder/evaluate.py --ckpt outputs/checkpoints/biencoder_cosine_best.pt
python biencoder/evaluate.py --ckpt outputs/checkpoints/biencoder_cosine_best.pt --split test --tag test
python biencoder/evaluate.py --ckpt outputs/checkpoints/biencoder_triplet_best.pt
python biencoder/evaluate.py --ckpt outputs/checkpoints/biencoder_triplet_best.pt --split test --tag test
python crossencoder/evaluate.py --ckpt outputs/checkpoints/crossencoder_best.pt
python crossencoder/evaluate.py --ckpt outputs/checkpoints/crossencoder_best.pt --split test --tag test

# 6) 横向对比 / 同批复评 / Bad Case
python eval/compare_methods.py
python eval/eval_same_subset.py --n_samples 200 --seed 42
python eval/analyze_badcases.py

# 7) 服务 demo（match / search / merge）
python service/demo.py
```

完整参数说明见 [`USAGE_GUIDE.md`](USAGE_GUIDE.md)。

---

## 五、目录结构

```
week08/
├── common/                 # 数据/模型/阈值/指标/日志/路径公共底座
├── baseline/               # BM25、编辑距离/Jaccard、TF-IDF+SVM
├── biencoder/              # 表示型：训练 + 评估
├── crossencoder/           # 交互型：训练 + 评估
├── eval/                   # 三路对比、同批复评、Bad Case
├── service/                # match / search / merge + demo
├── tools/                  # 数据探索（下载脚本已移除）
├── data/lcqmc/             # 本次使用的数据集（train/validation/test.jsonl）
├── outputs/
│   ├── checkpoints/        # 训练产物（体积大，未纳入 git）
│   ├── figures/            # 数据分布、方法对比、相似度分布
│   └── logs/               # 训练三件套 + 评测 JSON
├── requirements.txt
├── .gitignore
├── README.md               # 本文件
├── ARCHITECTURE.md         # 技术方案与教学说明
└── USAGE_GUIDE.md          # 逐命令使用指南
```

---

## 六、与原项目的差异（只保留相关部分）

- **数据**：`afqmc` → `lcqmc`，并把 `train_sample_30k.jsonl` 规范为 `train.jsonl`；
  `common/data.py`、所有脚本的 `DATA_DIR` 默认值、阈值/指标注释、Bad Case 文案全部同步。
- **移除**：旧 PPT、旧 `outputs`、`llm_api_zero_shot/`（依赖 API Key，与本次重训无关）、
  `tools/download_data.py`（数据已随仓库提供）。
- **修正**：`biencoder/evaluate.py` 的相似度分布图文件名加入 loss 名，避免 Cosine/Triplet 互相覆盖；
  新增 `common/metrics.setup_cn_font()`，保证中文图标题不出现方块；`service`/`baseline` 中
  金融域示例（花呗/借呗）改为通用示例。
- **保留**：原教学代码的结构、分层学习率、101 点阈值搜索、三件套日志、服务降级逻辑。

---

## 七、局限与改进

1. **训练预算小**：4 层 BERT、3 epoch、单 seed、单次运行；没有做 seed 方差与超参搜索。
2. **数据泄漏未清理**：val/test 中分别有 70/30 条句对与 train 精确重复（标签冲突 2/0 条）。
   严谨做法是先按句对去重再切分；本次为保持“换数据集、同代码”的可比性没有动数据，影响有限。
3. **长度偏置**：正负样本长度差均值 1.5 vs 2.7，模型可能学到“长度差小→相似”的捷径；
   可做长度平衡采样或对抗去偏。
4. **Triplet 负例太弱**：静态随机负例 + 欧氏距离 + margin 0.3 导致 loss 塌缩；
   下一步用 in-batch 负例或 BM25 难负例，并改用余弦 margin。
5. **CrossEncoder 未做级联评估**：生产应是 Bi 召回 Top-K → Cross 精排，本项目只比较单模型。

---

## 八、交付说明

- 代码与 LCQMC 数据均在仓库内，`python` 命令从本目录直接可跑。
- `outputs/checkpoints/*.pt` 保留在本地便于复现/演示，但被 `.gitignore` 排除（单文件约 182MB）。
- `pretrain_models/` 是本地权重目录，不随仓库提交；按 README 放好
  `bert-base-chinese/`（或创建同名软链）即可。
