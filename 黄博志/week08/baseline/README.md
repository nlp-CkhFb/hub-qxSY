# baseline/ —— 三个「不训 BERT」的基线

**一句话定位**：先用最传统的方法把地板量出来，后面的 BERT 提升才有参照系。

为什么必须做基线（面试/汇报时最容易被问的一句）：
你说"我的模型 F1 0.67"，面试官会问"**基线多少？**"。答不出来，这个数字就没有意义。
这三个基线给出了一条**不一定单调**的能力阶梯（本次 LCQMC 实测，validation F1(w)）：

```
归一化编辑距离 0.6015  <  TF-IDF+SVM 0.6444  ≈  字符 Jaccard 0.6477  <  BM25 0.7202  <  BiEncoder-Cosine 0.7365
```

> 注意：BM25 反而明显强于 TF-IDF+SVM。原因是 TF-IDF 把两句话拼成一个字符串再分类，
> 学到的更像“主题分类”，而不是“两句是否同义”；BM25 直接对两句做词面匹配，更贴合任务。

## 三个脚本

| 脚本 | 方法 | 是否训练 | 阈值来源 |
|---|---|---|---|
| `edit_distance.py` | 归一化编辑距离 + 字符 Jaccard（两个变体） | 否 | 在 val 上搜 101 个阈值点 |
| `bm25.py` | 手写 Okapi BM25（单字 + 双字 token，IDF 来自**训练集**） | 否 | 在 val 上用 `search_threshold` 自适应区间搜索 |
| `tfidf_svm.py` | 字符 1~3 gram TF-IDF + LinearSVC | 是（秒级~分钟级） | `decision_function` 上也搜阈值 |

```bash
python baseline/edit_distance.py
python baseline/bm25.py
python baseline/tfidf_svm.py
```

## 产物

每个脚本写自己的 `<method>_eval.json` + `<method>_console.log`，
并**合并**写一份 `outputs/logs/baseline_eval.json`（谁跑就更新自己那行），方便一张表看全。

```json
{
  "dataset": "lcqmc / validation.jsonl（全量 8,802 条）",
  "methods": {
    "edit_distance": {"metrics": {...}, "variants": {...}},
    "bm25":          {"metrics": {...}, "k1": 1.5, "b": 0.75},
    "tfidf_svm":     {"metrics": {...}, "n_features": 114225}
  }
}
```

## 三个实现选择的原因（学生常问）

1. **为什么 BM25 自己写、不用 `rank_bm25`？**
   `BM25Okapi.get_scores(q)` 只能对**整个语料库**打分，没法给"某一对句子"打分。
   本项目要 pair 级打分，手写公式反而更短更清楚（还能讲清 k1/b 各管什么）。
   本机装了 `rank_bm25`，但用在这里会绕。
2. **为什么中文不分词、用「单字 + 双字」？**
   词典分词在"苹果手机/小米手机"这类新词上常切错，而 BM25 对切错很敏感（词对不上 → IDF 失真）。
   单字 + bigram 不需要词典、离线确定、对 11 字左右的短句足够。
3. **为什么 SVM 也要搜阈值？**
   `LinearSVC` 的 `decision_function` 默认切点是 0，但类别比例不完全均衡时（LCQMC 训练集正例约 58%），
   0 几乎从来不是最优切点。脚本会同时打印"阈值=0 时"的分数做对照，差多少一目了然。

## 注意

- 阈值只能在 **validation** 上搜（`--split` 默认就是 validation）。
- LCQMC 的 `test.jsonl` 带 0/1 标签，可以用于最终评测；但阈值仍然只在 validation 上搜。
  评 test 时显式传 validation 阈值，避免脚本默认在 test 上重搜：
  `--threshold 67.7620`（BM25）、`--lev_threshold 0.51 --jac_threshold 0.73`（编辑距离）、
  `--threshold -0.032467`（TF-IDF）。
- 这三个脚本**纯 CPU**，不占显存，可以边训 BERT 边跑。
- 如需 test 结果，加 `--split test --tag test`，结果写进 `*_test_eval.json`，不会覆盖 validation。
