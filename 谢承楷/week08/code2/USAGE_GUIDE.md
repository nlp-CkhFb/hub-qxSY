# USAGE_GUIDE.md —— code2 代码调用与测试指南（LCQMC + RoBERTa）

> 所有命令都在**本文件所在目录**（`code2/`）执行。
> 本目录是 `code/` 的实验副本：数据集换成 LCQMC，基座换成本地中文 RoBERTa。

## 一、环境准备

```powershell
# 已装好依赖的 conda 环境（torch 2.14 + transformers 5.22 + sklearn 1.9，CUDA 可用）
F:\Miniconda3\envs\hf\python.exe -c "import torch; print(torch.cuda.is_available())"
```

- 训练需要 GPU（CPU 也能跑，只是慢）；本项目按 RTX 4060 Laptop 实测。
- 基座：`F:\huggingface_cache\models\roberta`（中文 RoBERTa，`model_type=bert`、12 层、hidden 768）。
- `common/model_paths.py` 已把默认模型目录指向上面这个绝对路径，无需再复制到 `pretrain_models/`。
- 下面命令中的 `python` 均指 `F:\Miniconda3\envs\hf\python.exe`。

---

## 二、数据

数据集已复制到 `data/lcqmc/`：

| 文件 | 条数 | 正例比例 | 用途 |
|---|---:|---:|---|
| `train_sample_30k.jsonl` | 30,000 | 58.4% | 训练 |
| `validation.jsonl` | 8,802 | 50.0% | 训练中验证 + 最终评测 |
| `test.jsonl` | 12,500 | — | 官方 test（带 0/1 标签，仅参考） |

数据契约：`{"sentence1","sentence2","label"}`，1 相似 / 0 不相似；**评测统一用 validation**。

```bash
python tools/explore_data.py       # 可选：数据分布与长度统计，出图到 outputs/figures/
```

> LCQMC 训练文件名为 `train_sample_30k.jsonl`，`common/data.py` 会自动识别
> `train.jsonl` 或 `train_sample_30k.jsonl`，不用手动改名。

---

## 三、基线（秒级，先定锚）

```bash
python baseline/bm25.py
python baseline/edit_distance.py
python baseline/tfidf_svm.py
```

产物：`outputs/logs/bm25_eval.json`、`edit_distance_eval.json`、`tfidf_svm_eval.json`，
并合并更新 `baseline_eval.json`。

---

## 四、BiEncoder（表示型）

### 4.1 训练

```bash
# CosineEmbeddingLoss（默认）
python biencoder/train.py --loss cosine --epochs 3 --num_hidden_layers 4 --batch_size 32 --seed 42

# TripletLoss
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
python biencoder/evaluate.py --ckpt outputs/checkpoints/biencoder_cosine_best.pt
```

默认读 checkpoint 里的阈值；加 `--search_threshold` 在验证集上重搜（会标注"偏乐观，仅参考"）。

---

## 五、CrossEncoder（交互型）

```bash
python crossencoder/train.py --epochs 3 --num_hidden_layers 4 --batch_size 32 --seed 42
python crossencoder/evaluate.py --ckpt outputs/checkpoints/crossencoder_best.pt
```

- 默认按 F1(w) 选 checkpoint；`--select_metric pos_f1` 改为按正例 F1 选。
- 产物：`crossencoder_best.pt` + `crossencoder_train.json` / `_steps.jsonl` / `_console.log` / `crossencoder_eval.json`。

---

## 六、横向对比与同口径复评

```bash
python eval/compare_methods.py                              # 三路同一 val + 柱状图/分布图
python eval/eval_same_subset.py --n_samples 500 --seed 42   # 同一批 500 条三列指标
```

- `compare_methods.py` 从 checkpoint 的 `args.epochs` 读训练轮数，不写死。
- `eval_same_subset.py` 固定 seed 采样，三路 RoBERTa 都在同一批样本上重评，避免"全量 val vs 抽样"混比。

---

## 七、Bad Case 分析

```bash
python eval/analyze_badcases.py
python eval/analyze_badcases.py --model_type crossencoder \
    --ckpt outputs/checkpoints/crossencoder_best.pt --n_cases 20
```

---

## 八、一键重跑

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\run_all_rerun.ps1
```

顺序为：3 个训练 → 3 个单模型评估 → 横向对比 → 同口径 500 条复评，
master log 在 `outputs/logs/_full_rerun_master.log`。

---

## 九、FAQ

**Q: 报 `FileNotFoundError: 未找到本地模型`**
> 确认 `F:\huggingface_cache\models\roberta` 下有 `pytorch_model.bin`；
> 路径可在 `common/model_paths.py` 的 `BERT_MODEL_DIR` 修改。

**Q: 报找不到训练集**
> `common/data.py` 依次找 `train.jsonl`、`train_sample_30k.jsonl`；
> 两个都不在 `data/lcqmc/` 下时才会报错。

**Q: 训练 loss 降但 F1 不动**
> 先看 `outputs/logs/<method>_train.json` 的 `val_f1_weighted` / `val_f1_pos`；
> 必要时用 `--balance_train 10000` 做平衡采样对照。

**Q: 显存不够**
> 降 `--batch_size`（16 或 8）、降 `--num_hidden_layers`（4）、缩短 `--max_length`。

**Q: 没有 API Key 能跑吗**
> 能。除 `llm_api_zero_shot/` 外，其余脚本全部离线可跑。
