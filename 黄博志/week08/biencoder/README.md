# biencoder/ —— 表示型文本匹配（Bi-Encoder / Sentence-BERT）

**一句话定位**：两句**各自独立**过同一个 BERT 编码成向量，用余弦相似度判断是否同义。
训练一次后可以**预计算句向量**，所以它既能做判重，也能做大规模向量召回（`service/search`）。

## 怎么跑

```bash
# 训练（本项目配置：3 epoch / 4 层 BERT / batch 32 / seed 42）
python biencoder/train.py --loss cosine --epochs 3 --num_hidden_layers 4 \
    --batch_size 32 --seed 42 --log_every 50

# 换 Loss 再训一版（TripletLoss 需要三元组，Dataset 会自动构造）
python biencoder/train.py --loss triplet --epochs 3 --num_hidden_layers 4 \
    --batch_size 32 --seed 42 --log_every 50

# 评测（默认读 checkpoint 里存的阈值，不偷看评估集）
python biencoder/evaluate.py --ckpt outputs/checkpoints/biencoder_cosine_best.pt
# test 评测加 --tag test
python biencoder/evaluate.py --ckpt outputs/checkpoints/biencoder_cosine_best.pt \
    --split test --tag test
```

## 两个 Loss 的区别（本文件夹唯一的“算法选择”）

| Loss | 输入 | 优化目标 | 本项目 LCQMC 实测 |
|---|---|---|---|
| `--loss cosine` | (s1, s2, label) | 正例余弦→+1；负例低于 margin=0.3 就无梯度 | **更优**：val F1(w) 0.7365 / F1(pos) 0.7480 / thr 0.86 |
| `--loss triplet` | (anchor, pos, neg) | sim(a,p) − sim(a,n) > margin | val F1(w) 0.7137 / F1(pos) 0.7039 / thr 0.88；**低于 BM25** |

> Triplet 的最优阈值偏高（0.88 vs Cosine 0.86）：它只约束相对距离，不约束绝对量级。
> 更关键的是：`F.triplet_margin_loss` 默认用**欧氏距离**，而 embedding 已 L2 归一化，
> 随机负例的距离天然大于 margin=0.3，loss 很快掉到 0（训练日志里 epoch2 起就接近 0）。
> 这等于没学到多少判别信号，是 loss 设计与负例难度的问题，不能归因于“Triplet 一定差”。

## 产物

| 路径 | 内容 |
|---|---|
| `outputs/checkpoints/biencoder_<loss>_best.pt` | 最优 checkpoint（含 `threshold`、`val_*`、完整 `args`） |
| `outputs/logs/biencoder_<loss>_train.json` | 每 epoch 的 loss / val_acc / val_f1_weighted / val_f1_pos / epoch_time_s + 总结 |
| `outputs/logs/biencoder_<loss>_steps.jsonl` | 每 `--log_every` 步一行，学生画 loss 曲线用 |
| `outputs/logs/biencoder_<loss>_console.log` | 本次运行的完整屏幕输出 |
| `outputs/logs/biencoder_<loss>_eval.json` | validation 评测（Acc / F1(w) / F1(pos) / AUC / 阈值） |
| `outputs/logs/biencoder_<loss>_test_eval.json` | test 评测（加 `--tag test`） |
| `outputs/figures/biencoder_<loss>_<split>_sim_dist.png` | 正负样本相似度分布图（文件名含 loss，避免两版互相覆盖） |

## 代码结构

- `train.py`：训练入口。分层学习率（BERT `lr=2e-5`，head 层 ×5）、线性 warmup、梯度裁剪 1.0、
  每个 epoch 在 val 上**搜阈值**并保存最优 checkpoint。
- `evaluate.py`：评测入口。**默认用 checkpoint 里的阈值**（在评估集上重搜阈值会偏乐观，
  加 `--search_threshold` 才能复现那种行为，脚本会把两套数字都打出来做对照）。
- 公共部分（Dataset / 模型 / 阈值 / 指标 / 日志）全部在 `common/`，本文件夹只写“表示型特有的东西”。

## 关键实现细节（学生最容易踩的三个坑）

1. `encode()` 输出**已 L2 归一化**，所以余弦相似度 == 点积，可以直接塞进 FAISS 的 `IndexFlatIP`。
2. `num_hidden_layers=4` 是**只加载前 4 层权重**，参数量 45.6M（全量 12 层的 38%），课堂跑得快。
   想看全量效果就传 `--num_hidden_layers 12`（或干脆不传，但要自己确认默认值）。
3. `TripletDataset` 是**离线静态构建**（从 17,525 个正样本对 + 负样本池配三元组），
   不是“在线难负样本挖掘”。后者效果更好，留给学生当练习。
