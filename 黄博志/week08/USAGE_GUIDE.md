# USAGE_GUIDE.md —— 代码调用与测试指南

> 所有命令都在**项目根目录**（即本文件所在目录）执行。
> 本项目在 LCQMC 上重新训练；数据已随仓库放在 `data/lcqmc/`。

## 一、环境准备

```bash
pip install -r requirements.txt
# 等价于
pip install torch transformers scikit-learn matplotlib tqdm
```

- 实测环境：Python 3.12.14、torch 2.6.0+cu124、transformers 5.19.0、GTX 1650 Ti 4GB。
- 训练需要 GPU（CPU 也能跑，只是慢很多）；4GB 显存下 CrossEncoder 用 `--batch_size 16`。
- 本地模型：课程提供的 `bert-base-chinese/`，放到 `pretrain_models/` 或 `models/` 下
  （查找逻辑见 `common/model_paths.py`，会向上逐级搜索并在报错时列出候选路径）。

---

## 二、数据

```bash
python tools/explore_data.py       # 数据分布与长度统计，出图到 outputs/figures/
```

数据契约：`{"sentence1","sentence2","label"}`，1 相似 / 0 不相似。

| split | 条数 | 正例 | 说明 |
|---|---:|---:|---|
| train | 30,000 | 17,525（58.4%） | LCQMC 训练集的 30K 子集 |
| validation | 8,802 | 4,402（50.0%） | 调阈值、选 checkpoint |
| test | 12,500 | 6,250（50.0%） | 有标签，用于最终评测 |

**评测统一先看 validation**；test 只用于最终报告，避免调参污染。

---

## 三、基线（秒级，先定锚）

```bash
python baseline/bm25.py
python baseline/edit_distance.py
python baseline/tfidf_svm.py
```

产物：`outputs/logs/bm25_eval.json`、`edit_distance_eval.json`、`tfidf_svm_eval.json`，
并合并更新 `baseline_eval.json`。validation 上按 101 个阈值取最优 F1(w)；
评 test 时用 `--threshold/--lev_threshold/--jac_threshold` 固定 validation 阈值，避免泄漏。

---

## 四、BiEncoder（表示型）

### 4.1 训练

```bash
# CosineEmbeddingLoss（默认）
python biencoder/train.py --loss cosine --epochs 3 --num_hidden_layers 4 --batch_size 32 --seed 42

# TripletLoss（教学对照，见 ARCHITECTURE 的 loss 设计讨论）
python biencoder/train.py --loss triplet --epochs 3 --num_hidden_layers 4 --batch_size 32 --seed 42
```

| 参数 | 说明 |
|---|---|
| `--loss` | `cosine` / `triplet` |
| `--pool` | `cls` / `mean` / `max`（默认 mean） |
| `--num_hidden_layers` | 4 = 课堂加速；不填 = 12 层 |
| `--epochs` / `--batch_size` / `--lr` | 默认 3 / 32 / 2e-5 |
| `--balance_train N` | 正负各取 N/2 条做平衡采样（消融用） |
| `--seed` / `--log_every` | 随机种子 / 每 N 步写一次 steps.jsonl |

产物：
- `outputs/checkpoints/biencoder_cosine_best.pt`（含 `threshold` / `args` / 指标）
- `outputs/logs/biencoder_cosine_train.json` / `_steps.jsonl` / `_console.log`

### 4.2 评估

```bash
# validation（默认）
python biencoder/evaluate.py --ckpt outputs/checkpoints/biencoder_cosine_best.pt
# test：加 --tag test，避免覆盖 validation 的评测文件
python biencoder/evaluate.py --ckpt outputs/checkpoints/biencoder_cosine_best.pt \
    --split test --tag test
```

默认读 checkpoint 里的阈值；加 `--search_threshold` 会在当前 split 上重搜（结果偏乐观，仅参考）。

---

## 五、CrossEncoder（交互型）

```bash
python crossencoder/train.py --epochs 3 --num_hidden_layers 4 --batch_size 16 --seed 42
python crossencoder/evaluate.py --ckpt outputs/checkpoints/crossencoder_best.pt
python crossencoder/evaluate.py --ckpt outputs/checkpoints/crossencoder_best.pt \
    --split test --tag test
```

- 默认按 F1(w) 选 checkpoint；`--select_metric pos_f1` 改为按正例 F1 选。
- 4GB 显存用 `--batch_size 16`；显存更小就再降。
- 产物：`crossencoder_best.pt` + `crossencoder_train.json` / `_steps.jsonl` /
  `_console.log` / `crossencoder_eval.json`（test 为 `crossencoder_test_eval.json`）。

---

## 六、横向对比与同口径复评

```bash
python eval/compare_methods.py                  # 三路同一 val + 柱状图/分布图
python eval/eval_same_subset.py --n_samples 200 --seed 42   # 同一批 200 条三列指标
```

- `compare_methods.py` 从 checkpoint 的 `args.epochs` 读训练轮数，不写死。
- `eval_same_subset.py` 固定 seed 采样，三路 BERT 都在同一批样本上重评，
  避免“全量 val vs 200 条”混比。
- 图保存到 `outputs/figures/`：`method_comparison_bar.png`、`biencoder_sim_distributions.png`。

---

## 七、Bad Case 分析

```bash
python eval/analyze_badcases.py
python eval/analyze_badcases.py --model_type crossencoder \
    --ckpt outputs/checkpoints/crossencoder_best.pt --n_cases 20
```

输出：FP/FN × 高置信/临界的四格统计、字符 Jaccard 与长度差、典型样例、优化建议。

---

## 八、服务 demo

```bash
python service/demo.py
```

三个接口：

```python
from service.match_service import MatchService
svc = MatchService()                 # 自动找 outputs/checkpoints/biencoder_cosine_best.pt
svc.match("今天天气不错", "天气真好")   # {"score", "label", "model", "degraded"}
svc.search("冬天用什么护肤品好", k=5)  # [{"id", "score", "rank"}]
svc.merge(events, high=0.85, low=0.60)  # {"groups", "needs_review"}
```

模型缺失时 `degraded=True`，`match/search/merge` 仍可用字符 Jaccard 返回，不崩。

---

## 九、FAQ

**Q: 报 `FileNotFoundError: 未找到本地模型：bert-base-chinese`**
> 把课程提供的 `bert-base-chinese/` 放到 `pretrain_models/` 或 `models/`；
> 报错信息会列出所有已尝试路径。

**Q: 训练 loss 降但 F1 不动**
> 先看 `outputs/logs/<method>_train.json` 的 `val_f1_weighted` / `val_f1_pos`。
> LCQMC 训练集正例 58.4%，若模型退化成“全判相似/全判不相似”，
> Acc 会虚高而 F1(pos) 很差；可用 `--balance_train 5000` 或按 `--select_metric pos_f1` 选点。

**Q: 阈值到底用多少**
> 不要写死。BiEncoder 用验证集搜 101 点（训练脚本自动做，存进 checkpoint）；
> 换数据/换模型必须重新搜。

**Q: 为什么 Triplet 的阈值高达 0.86–0.90**
> TripletLoss 只约束“正例比负例近”，相似度整体被推到高位，阈值与 Cosine 不可互换。
> 本项目 Triplet 用欧氏距离 + L2 归一化 embedding，margin 0.3 很容易被满足，
> loss 迅速降到 0；这是 loss 设计问题，详见 ARCHITECTURE 第 9 节。

**Q: 为什么 CrossEncoder 显存不够**
> 它要把两句话拼成 128 token 一起过 BERT。降 `--batch_size`（16 或 8）、
> 降 `--num_hidden_layers`（4）、缩短 `--max_length`。

**Q: 评测结果文件重名**
> test 评测加 `--tag test`，会写成 `biencoder_cosine_test_eval.json` /
> `crossencoder_test_eval.json`，不覆盖 validation。
