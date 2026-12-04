# crossencoder/ —— 交互型文本匹配（Cross-Encoder）

**一句话定位**：把两句拼成 `[CLS] s1 [SEP] s2 [SEP]` **一起**送进 BERT，让它们在每一层
都通过 Self-Attention 交互，最后用 `[CLS]` 接一个二分类头。

## 怎么跑

```bash
# 训练（4GB 显存用 batch 16；本项目配置：3 epoch / 4 层 BERT / seed 42）
python crossencoder/train.py --epochs 3 --num_hidden_layers 4 \
    --batch_size 16 --seed 42 --log_every 50

# 评测（默认 validation）
python crossencoder/evaluate.py --ckpt outputs/checkpoints/crossencoder_best.pt
# test 评测
python crossencoder/evaluate.py --ckpt outputs/checkpoints/crossencoder_best.pt \
    --split test --tag test
```

## 和 BiEncoder 的取舍（这是本项目的主线对比之一）

| 维度 | CrossEncoder（本文件夹） | BiEncoder（`biencoder/`） |
|---|---|---|
| 精度（LCQMC val F1w） | **0.8081** | 0.7365（Cosine） |
| 能否预计算 | **不能**，每对都要完整过一次 BERT | 能，文档向量可离线算好 |
| 适用场景 | **Reranker 精排**（对召回的 Top-K 重排） | **向量召回**（百万级文档里找候选） |
| 生产组合 | 通常和 BiEncoder 级联：BiEncoder 召回 → CrossEncoder 精排 | |

## 产物

| 路径 | 内容 |
|---|---|
| `outputs/checkpoints/crossencoder_best.pt` | 最优 checkpoint（含 `args`、`select_metric`） |
| `outputs/logs/crossencoder_train.json` | 每 epoch 的 loss / val_acc / val_f1_weighted / val_f1_pos / epoch_time_s + 总结 |
| `outputs/logs/crossencoder_steps.jsonl` | 每 `--log_every` 步一行，画 loss 曲线用 |
| `outputs/logs/crossencoder_console.log` | 本次运行的完整屏幕输出 |
| `outputs/logs/crossencoder_eval.json` | validation 评测结果 |
| `outputs/logs/crossencoder_test_eval.json` | test 评测结果（加 `--tag test`） |

## 两个必须知道的口径问题

1. **1 epoch 就能看出方向。** 本项目 LCQMC 上 1 epoch 的 val F1(w)=0.7848，
   Acc=0.7856；3 epoch 到 0.8081。训练 Acc 0.9347 而验证 Acc 0.8085，
   已出现明显过拟合迹象——继续训练必须配合早停/正则，不能只看训练集。
2. **`--select_metric` 决定挑哪个 checkpoint。** 默认按 `weighted_f1` 挑（与历史结果可比）；
   做「类别平衡采样」消融时**必须**用 `--select_metric pos_f1`，否则可能选中
   “偏向多数类但 weighted F1 虚高”的那个 epoch，少数类 F1 会很差。
   同一份训练按不同指标选点，结论可能差很多，报告里必须写清楚。

## 实现细节

- `train.py`：交叉熵训练，分层学习率（BERT 2e-5 / 分类头 ×5），
  `max_length=128`（两句拼接），每 epoch 在 val 上评估并保存最优。
- `evaluate.py`：argmax 直接得标签（**不需要阈值搜索** —— 这就是它和 BiEncoder 评估方式的根本差别）。
- 公共部分在 `common/`。
