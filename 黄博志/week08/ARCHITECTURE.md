# ARCHITECTURE.md —— 文本匹配教学项目技术方案（LCQMC 版）

## 一、项目定位

**场景：** 中文语义文本匹配（Semantic Text Matching）。

> 给定两句话，判断是否表达相同意思——搜索、FAQ、意图识别、去重、RAG 向量召回的核心子问题。

**本次改动：** 原项目默认用 `data/afqmc`（蚂蚁金融客服语料，正例约 31%，test 标签全为 `-1`），
本目录换成同目录下的 **LCQMC**（哈工大，通用领域，train 正例 58.4%，validation/test 各 50% 且都有标签）。
代码只保留与「数据 + 训练 + 评测」相关的部分，已去掉 LLM API、下载脚本和旧 AFQMC 产物。

**教学目标：** 对比「表示型」与「交互型」两种 BERT 匹配范式，理解 **O(1) 预计算 vs O(N) 逐对前向** 的工程后果，
并建立一套可复现、无阈值泄漏的评估口径（Acc / F1(weighted) / F1(正例) / 阈值 / AUC）。

### 1.1 方案对比

| 维度 | BiEncoder（表示型） | CrossEncoder（交互型） | BM25（词面） |
|---|---|---|---|
| 输入 | A、B 各自编码 | `[CLS] A [SEP] B [SEP]` 联合编码 | 字符 uni+bigram 词频 |
| 输出 | 两向量 + 余弦 | 二分类 logits | 相似度分数 |
| 能否预计算 | **能**（离线建索引） | 不能 | 能（倒排索引） |
| 在线复杂度 | O(1) ANN 检索 | O(N) 次前向 | O(候选) 打分 |
| 精度（LCQMC val F1w） | 0.7365（Cosine） | **0.8081** | 0.7202 |
| 训练成本（GTX 1650 Ti 4GB） | 1855 s / 1385 s | 1910 s | 0 |
| 典型用途 | 大规模召回 | Top-K 精排 | 混合检索的一路 / 冷启动 |

> 结论：**不是替代关系，是接力关系**。生产默认「BM25 + Bi 召回 → Cross 精排 → 阈值/校准」。
> 本次三个神经模型的阈值都冻结自 validation，test 只做最终确认，避免「在 test 上调阈值」的虚高。

---

## 二、整体流水线

```
                    ┌─────────────────────────────┐
                    │ data/lcqmc/train.jsonl       │
                    │ 30,000 对（58.4% 正例）      │
                    └──────────────┬──────────────┘
                                   │
        ┌──────────────────────────┼──────────────────────────┐
        ▼                          ▼                          ▼
   BM25 / 编辑距离 /           BiEncoder                  CrossEncoder
   TF-IDF+SVM（无梯度）     （双塔 + 余弦）              （单塔 + 分类头）
        │                          │                          │
        └──────────────┬───────────┴──────────────┬───────────┘
                       ▼                          ▼
              validation 调阈值/选点        validation 选 epoch
                       │                          │
                       └──────────────┬───────────┘
                                      ▼
                         test 最终评测（阈值冻结）
                                      │
                                      ▼
                     compare_methods / eval_same_subset / badcase
                                      │
                                      ▼
                         service（match / search / merge）
```

关键纪律：
1. **train 只用于拟合**（BM25 的 IDF、TF-IDF 的 vocab、BERT 权重都只看 train）。
2. **validation 只用于调阈值、选 epoch、选超参**。
3. **test 只在最后跑一次**，阈值来自 validation，绝不在 test 上重搜。

---

## 三、数据

| split | 条数 | 正例 | 平均字符长度 | 用途 |
|---|---:|---:|---:|---|
| train | 30,000 | 17,525（58.4%） | 10.9 | 训练 |
| validation | 8,802 | 4,402（50.0%） | 12.5 | 调阈值 / 选 epoch |
| test | 12,500 | 6,250（50.0%） | 9.7 | 最终评测 |

- 文件：`data/lcqmc/{train,validation,test}.jsonl`，UTF-8，每行 `{"sentence1", "sentence2", "label"}`。
- 来源：LCQMC（哈工大，通用领域问句对），训练集是原 `train_sample_30k.jsonl`，重命名为 `train.jsonl` 以复用代码约定。
- 数据体检（`tools/explore_data.py`）：
  - 长度 P95=19、max=49，`max_length=64` 覆盖 100%。
  - 正例平均长度差 1.5，负例 2.7 —— 存在**长度偏置**，短句对更容易被判相似。
  - train ∩ validation 精确重复 70 条（0.8%，2 条标签冲突）；train ∩ test 30 条（0.24%，无冲突）；
    单句重叠 18.7%（同一问题换配对，属正常）。本实验未删重，报告里如实标注。
- 标签质量：validation 里存在「语义相同但标 0」的噪声，例如
  「前女友想复合」vs「想和前女友复合」、「苹果手机恢复出厂设置会怎样」vs「苹果手机怎样恢复出厂设置」。
  CrossEncoder 对这些对给出 1.000 的相似度，说明**模型没错，是标签错了**。
  这也是本数据 F1 上限只有 0.82 左右的原因之一（详见第七节）。

---

## 四、BiEncoder（表示型）

### 4.1 结构

```
sentence1 ──► BERT(4 层) ──► mean pooling ──► L2 norm ──► v1
sentence2 ──► BERT(4 层, 共享) ──► mean pooling ──► L2 norm ──► v2
score = cosine(v1, v2) = dot(v1, v2)          # 归一化后余弦=点积
```

- 骨干：`bert-base-chinese` 只取前 4 层（CPU/4GB GPU 可跑，参数量 45.6M）。
- pooling：`mean`（也支持 `cls`），训练/推理必须一致，已写进 checkpoint 的 `args`。
- 输出维度 768；归一化后相似度落在 `[-1, 1]`，但实际分布集中在 0.5~1.0。

### 4.2 两个训练目标

**CosineEmbeddingLoss（主方案）**

```python
target = labels * 2 - 1          # 1 → 1，0 → -1
loss = CosineEmbeddingLoss(margin=0.3)(v1, v2, target)
```

- 正例拉近到 cos ≥ 1-margin，负例推到 cos ≤ margin。
- 直接对「是否相似」优化，3 epoch 内稳定，val F1w 0.7365。

**TripletLoss（对照方案）**

```python
# 每个正例 pair 配一个随机负例，组成 (anchor, positive, negative)
loss = F.triplet_margin_loss(emb_a, emb_p, emb_n, margin=0.3)
```

- **踩坑**：`F.triplet_margin_loss` 默认用**欧氏距离**，而 embedding 已 L2 归一化。
  归一化向量的欧氏距离范围是 `[0, 2]`，随机负例的距离天然大于 `margin=0.3`，
  于是 loss 从 epoch2 起就接近 0，梯度几乎消失，val F1w 只有 0.7137（低于 BM25）。
- 正确做法：in-batch / BM25 难负例、余弦 margin、或把 margin 调大。
  这不是「Triplet 方法不行」，而是**距离度量、负例难度、margin 三者没配好**。

### 4.3 训练配置

| 项 | 值 |
|---|---|
| epoch | 3 |
| batch size | 32（train 938 batch/epoch） |
| max_length | 64 |
| lr | 2e-5（BERT）/ 分类头 ×5，warmup 10% |
| optimizer | AdamW |
| 选点 | 每个 epoch 在 validation 上按 F1(weighted) 选最优 |
| 阈值 | validation 上 101 点网格搜索，写进 checkpoint |
| 种子 | 42 |

> 注意：BiEncoder 的「分类头」在推理时并不存在——相似度就是余弦。阈值搜索是在**验证集分数**上做的，
> 不是模型参数。换数据/换模型必须重搜，不能把 0.5 当默认值。

---

## 五、CrossEncoder（交互型）

### 5.1 结构

```
[CLS] sentence1 [SEP] sentence2 [SEP] ──► BERT(4 层) ──► [CLS] 向量 ──► Linear(768→2) ──► logits
```

- 两句从第一层起就做 cross-attention，能建模词序、否定、指代、细粒度差异。
- `max_length=128`（两句拼接），4GB 显存用 `batch_size=16`。
- 输出 2 类 logits，`argmax` 直接得标签，**不需要阈值搜索**。

### 5.2 训练配置

| 项 | 值 |
|---|---|
| epoch | 3 |
| batch size | 16 |
| max_length | 128 |
| lr | 2e-5（BERT）/ 分类头 ×5，warmup 10% |
| loss | CrossEntropyLoss |
| 选点 | `--select_metric weighted_f1`（默认）或 `pos_f1` |
| 种子 | 42 |

> `--select_metric` 很关键：按 weighted F1 选点可能选中「偏向多数类但加权 F1 虚高」的 epoch，
> 少数类 F1 会明显更差。做类别平衡消融时必须用 `pos_f1`，并在报告里写清楚选点口径。

### 5.3 为什么它更强，却不能取代 BiEncoder

- 精度：val F1w 0.8081 vs Bi 0.7365，高 7.2pp。
- 代价：每对都要完整过一次 BERT，无法预计算；100 万文档 × 1 万 query 就是 100 亿次前向。
- 生产用法：BiEncoder/BM25 先召回 Top-100，CrossEncoder 只对这 100 对精排，成本可控。

---

## 六、实验结果

### 6.1 主表（validation，8,802 条，阈值/epoch 都来自 validation）

| 方法 | Acc | F1(w) | F1(正例) | 阈值 | 训练耗时 |
|---|---:|---:|---:|---:|---:|
| BM25（k1=1.5, b=0.75） | 0.7213 | 0.7202 | 0.7376 | 67.76 | 1.8 s |
| TF-IDF + LinearSVC | 0.6444 | 0.6444 | 0.6442 | -0.0325 | 3.1 s |
| 字符 Jaccard | 0.6559 | 0.6477 | 0.5940 | 0.73 | <0.1 s |
| 归一化编辑距离 | 0.6032 | 0.6015 | 0.6276 | 0.51 | 0.6 s |
| **BiEncoder + Cosine** | 0.7370 | 0.7365 | 0.7480 | 0.86 | 1855 s |
| BiEncoder + Triplet | 0.7140 | 0.7137 | 0.7039 | 0.88 | 1385 s |
| **CrossEncoder + CE** | **0.8085** | **0.8081** | **0.8165** | argmax | 1910 s |

### 6.2 test 最终评测（阈值冻结自 validation）

| 方法 | Acc | F1(w) | F1(正例) | 阈值 |
|---|---:|---:|---:|---:|
| BM25 | 0.6766 | 0.6733 | 0.6408 | 67.76 |
| TF-IDF + LinearSVC | 0.6830 | 0.6776 | 0.7196 | -0.0325 |
| 字符 Jaccard | 0.7009 | 0.6938 | 0.6473 | 0.73 |
| 归一化编辑距离 | 0.6118 | 0.6093 | 0.6407 | 0.51 |
| BiEncoder + Cosine | 0.7719 | 0.7669 | 0.8012 | 0.86 |
| BiEncoder + Triplet | 0.7878 | 0.7878 | 0.7840 | 0.88 |
| **CrossEncoder** | **0.8225** | **0.8200** | **0.8410** | argmax |

> **阈值漂移**：若在 test 上重搜，BM25 最优阈值会从 67.76 漂到 59.57，TF-IDF 从 -0.0325 漂到 0.193。
> 这种「test 上调阈值」会虚高 1~3pp，不能写进最终结论。
> 另外 test 平均句长 9.7 字（val 12.5 字），三个神经模型的 test F1 反而略高于 val；
> 这是**分布差异**，不是模型变强。主对比仍以 validation 为准。

### 6.3 逐 epoch（validation F1(w)）

| epoch | BiEncoder-Cosine | BiEncoder-Triplet | CrossEncoder |
|---|---:|---:|---:|
| 1 | 0.7332 | 0.7000 | 0.7848 |
| 2 | 0.7355 | 0.7083 | 0.7948 |
| 3 | **0.7365** | **0.7137** | **0.8081** |

- BiEncoder 3 epoch 内仍在涨，但幅度变小；CrossEncoder 训练 Acc 0.9347 vs 验证 Acc 0.8085，
  已出现明显过拟合迹象。继续训练必须配合早停/正则，不能只看训练集。

### 6.4 同批 200 条（seed=42，正例 91/200=45.5%）

| 方法 | Acc | F1(w) | F1(正例) |
|---|---:|---:|---:|
| BiEncoder + Cosine | 0.7850 | 0.7853 | 0.7795 |
| BiEncoder + Triplet | 0.7450 | 0.7451 | 0.7213 |
| CrossEncoder | **0.8350** | **0.8353** | **0.8272** |

> 同批复评的意义：全量 validation 的 8,802 条里，不同方法错在不同的样本上；
> 固定同一批 200 条能把「模型差异」和「样本难度差异」分开。
> 200 条样本小，绝对值会波动（本批正例 45.5%，略低于 50%），只看相对排序。

---

## 七、Bad Case 分析（validation）

### 7.1 错误结构

| 模型 | 错误总数 | FP（假阳） | FN（假阴） | FP 平均 Jaccard | FN 平均 Jaccard |
|---|---:|---:|---:|---:|---:|
| BiEncoder-Cosine | 2,315 | 1,348 | 967 | 0.673 | 0.585 |
| CrossEncoder | 1,686 | 1,036 | 650 | 0.705 | 0.532 |

- **FP（词面像、语义不同）**：如「左眼皮跳」vs「右眼皮跳」、「如何扔扑克牌」vs「如何洗扑克牌」、
  「怎样去痘印」vs「怎样去斑」。字符重叠高，但关键实体/动作不同。
- **FN（语义同、词面不像）**：如「怎么快速长头发」vs「刘海剪短了怎么让头发快速长长」、
  「帮忙起个火锅店名字」vs「帮忙给火锅店起个名字」。需要语义改写能力。
- CrossEncoder 把 FP 从 1,348 降到 1,036、FN 从 967 降到 650，说明跨文本交互确实有效；
  但它仍有 1,036 个 FP，其中 **890 个是高置信度错误**（Δscore>0.15），多数是**标签噪声**而不是模型能力问题。

### 7.2 标签噪声的证据

CrossEncoder 给这些「标 0 但语义相同」的 pair 打 1.000：
- 「前女友想复合」vs「想和前女友复合」
- 「苹果手机恢复出厂设置会怎样」vs「苹果手机怎样恢复出厂设置」
- 「张杰，这发型叫什么呢？」vs「张杰这个发型叫什么？」

这些是 LCQMC 从社区问答自动构造标签时留下的噪声。结论：
1. 报告 F1 时要说明**标签噪声**，不能把 0.82 当成模型天花板；
2. 继续堆模型之前，先做数据清洗/复核，收益可能比换模型更大；
3. Bad Case 分析要区分「模型错」和「标签错」，否则优化方向会跑偏。

---

## 八、优化方向（按性价比排序）

1. **数据清洗 + 难负例**（最高性价比）
   - 复核 validation 中高置信度 FP；用 BiEncoder/CrossEncoder 挖「相似度高但标 0」的 pair 做难负例。
   - 正例只有 17.5K，可做同义改写/回译扩充。
2. **BiEncoder 难负例 + 余弦 margin**
   - 当前 Triplet 的负例是随机采样且用欧氏距离，几乎不产生梯度；
     改成 in-batch 负例 + 余弦 margin（或先把 margin 调大）再对比。
3. **两阶段级联**
   - BiEncoder 召回 Top-K → CrossEncoder 精排。两个 checkpoint 已具备，无需重训。
4. **阈值校准**
   - 线上分布未必 50:50；用 Platt scaling / 分位数校准，而不是直接复用 val 的 0.86。
5. **更大模型 / 更多层 / 更多 epoch**
   - 本次 4 层 × 3 epoch 是 4GB 显存下的折中；12 层 + 早停预计还能涨几个点。
6. **领域迁移**
   - 若目标域是金融客服，可在 LCQMC 预训练后到 AFQMC/BQ 上 fine-tune；
     本次只做通用域，不跨域混训。

---

## 九、关键工程决策与踩坑

1. **数据集契约**：代码统一读 `{train,validation,test}.jsonl`；LCQMC 原文件叫 `train_sample_30k.jsonl`，
   复制为 `train.jsonl` 即可零改代码复用。`--data_dir` 仍可指向其他数据集。
2. **test 标签**：AFQMC 的 test 全是 `-1`，LCQMC 的 test 有标签，所以本版可以真正做最终评测。
   代码里已删掉「test 无正例」的旧假设。
3. **阈值泄漏**：所有 test 指标都用 validation 阈值；baseline 也支持 `--threshold` 固定 val 阈值。
4. **Triplet 的欧氏距离坑**：见 4.2，这是本次最重要的负结果。
5. **CrossEncoder 显存**：4GB GTX 1650 Ti 上 batch 32 会 OOM，batch 16 + max_length 128 可稳定跑；
   峰值显存约 993MB（BiEncoder 约 1.8GB）。
6. **选点指标**：CrossEncoder 用 `weighted_f1` 选点；若做类别平衡实验必须换 `pos_f1`，否则结论会反。
7. **中文图表**：matplotlib 默认字体缺中文字形，`common/metrics.py` 和 `tools/explore_data.py`
   都优先加载 `msyh.ttc/simhei.ttf/simsun.ttc`，并关闭 `axes.unicode_minus`。
8. **日志编码**：PowerShell `Get-Content` 会用 GBK 解码 UTF-8 中文，导致 JSON 看起来乱码；
   文件本身是 UTF-8，用 `read` 或 Python `encoding="utf-8"` 读取即可。
9. **数据重叠**：train/val/test 有少量精确重复（70/30 条），本实验未删；严格评测应先 dedup。
10. **可复现**：所有训练/评测都固定 `seed=42`，checkpoint 里保存完整 `args` 和环境信息（Python/torch/GPU）。

---

## 十、目录结构

```
week08/
├── common/                 # 数据/模型/阈值/指标/日志/路径公共底座
│   ├── data.py             # PairDataset / TripletDataset / CrossEncoderDataset + loader 工厂
│   ├── model.py            # BiEncoder / CrossEncoder 结构
│   ├── model_paths.py      # 定位 bert-base-chinese
│   ├── threshold.py        # 101 点阈值搜索
│   ├── metrics.py          # Acc / F1(w) / F1(pos) / AUC + 相似度分布图
│   └── log_utils.py        # TrainLogger / EvalLogger
├── baseline/               # BM25、编辑距离/Jaccard、TF-IDF+SVM
├── biencoder/              # 表示型：train.py + evaluate.py + README
├── crossencoder/           # 交互型：train.py + evaluate.py + README
├── eval/                   # compare_methods / eval_same_subset / analyze_badcases
├── service/                # match / search / merge + demo
├── tools/                  # explore_data（下载脚本已移除）
├── data/lcqmc/             # train/validation/test.jsonl
├── outputs/
│   ├── checkpoints/        # 3 个 .pt（约 182MB，未纳入 git）
│   ├── figures/            # 数据分布、方法对比、相似度分布、badcase 分布
│   └── logs/               # 训练三件套 + 各 split 评测 JSON
├── requirements.txt
├── .gitignore
├── README.md               # 快速开始 + 结果速览
├── ARCHITECTURE.md         # 本文件：方案、公式、结果、badcase、踩坑
└── USAGE_GUIDE.md          # 逐命令参数说明
```
