# tools/ —— 数据探索

**一句话定位**：把数据看清楚，再谈建模。

| 脚本 | 职责 | 命令 |
|---|---|---|
| `explore_data.py` | 数据统计 + 4 张分布图（长度、标签、长度差、token 数） | `python tools/explore_data.py` |

> 本项目的数据已经落盘在 `data/lcqmc/` 下（`train.jsonl` / `validation.jsonl` / `test.jsonl`），
> 不需要联网下载。

## 为什么"先探索数据"这一步不能跳

1. **max_length 该设多少？** 看 token 长度分布：
   LCQMC 句子平均约 11 字，`max_length=64` 已覆盖绝大多数样本 —— 所以 BiEncoder 用 64、
   CrossEncoder 拼接后用 128。不探索就拍一个 512，训练会慢好几倍还没收益。
2. **类别比例是多少？** LCQMC 训练集正例约 58.4%，验证/测试集各约 50%。
   这决定了：要同时看 F1(正例) 而不只看 Acc、是否需要做正负平衡采样、checkpoint 按什么指标挑。
3. **有没有"长度捷径"？** 如果正负样本的长度分布差异很大，模型可能学会"长句判不相似"这种
   与语义无关的捷径，指标虚高。`length_diff_distribution.png` 就是查这个的。

## 产物

`outputs/figures/` 下四张图：

| 图 | 看什么 |
|---|---|
| `label_distribution.png` | 各 split 的正负比（训练集约 58:42，验证/测试约 50:50） |
| `char_length_distribution.png` | 字符长度分布（决定 max_length） |
| `token_length_distribution.png` | BERT token 数分布（含 [CLS]/[SEP]） |
| `length_diff_distribution.png` | 正负样本内的长度差分布（查长度捷径） |

## 依赖

```bash
pip install matplotlib transformers
```
