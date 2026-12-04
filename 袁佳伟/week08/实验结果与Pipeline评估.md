# 文本匹配实验报告

## 一、实验设置

本实验使用 AFQMC、BQCorpus、LCQMC 三个中文语义相似度数据集，对比两类文本匹配方法：

- **BiEncoder：** 分别编码两条句子，通过余弦相似度判断语义相似性；需要在验证集上确定分类阈值。
- **CrossEncoder：** 将句对拼接后由 BERT 联合编码，通过 logits 的 `argmax` 判断类别，无需人工阈值。
- **Pipeline：** 使用 Cosine BiEncoder 进行召回，再使用 CrossEncoder 对召回候选进行精排。

评价指标：

- `Accuracy`：预测正确的句对比例。
- `F1(weighted)`：正例与负例 F1 的加权平均。
- `F1(正例)`：衡量相似句对的识别能力。
- `AUC`：衡量模型相似度排序能力，与具体分类阈值无关。
- `Recall@K`：Top-K 候选中覆盖真实相关文档的比例。
- `MRR@K`：第一个相关文档排名倒数的平均值，越靠前越好。

## 二、各数据集验证集结果

| 模型配置 | AFQMC | BQCorpus | LCQMC |
|---|---:|---:|---:|
| BiEncoder 阈值 | 0.48 | 0.69 | 0.88 |
| BiEncoder Accuracy | 0.6671 | 0.7688 | 0.7337 |
| BiEncoder F1(weighted) | 0.6740 | 0.7688 | 0.7335 |
| CrossEncoder Accuracy | 0.6914 | 0.7816 | 0.7988 |
| CrossEncoder F1(weighted) | 0.6690 | 0.7815 | 0.7984 |
| CrossEncoder F1(正例) | 0.3929 | 0.7805 | 0.8078 |

**结论：**

- 在三个数据集上，CrossEncoder 的 Accuracy 均高于对应阈值下的 BiEncoder。
- LCQMC 上的 CrossEncoder 整体表现最好：Accuracy 为 `0.7988`，F1(weighted) 为 `0.7984`。
- 不同数据集的最优阈值分别为 `0.48 / 0.69 / 0.88`，说明阈值不能直接跨数据集复用。

## 三、跨数据集迁移：训练后评估 AFQMC

| 训练集 | 模型 | 固定阈值/决策方式 | Accuracy | F1(weighted) | F1(正例) | AUC |
|---|---|---|---:|---:|---:|---:|
| BQCorpus | BiEncoder | 0.6900 | 0.5741 | 0.5900 | 0.4793 | 0.6318 |
| BQCorpus | CrossEncoder | argmax | 0.4115 | 0.3535 | 0.4982 | — |
| LCQMC | BiEncoder | 0.8800 | 0.6793 | 0.6051 | 0.1683 | 0.5941 |
| LCQMC | CrossEncoder | argmax | 0.6559 | 0.6233 | 0.2905 | — |

**结论：**

- 使用 BQCorpus 训练时，BiEncoder 的整体指标优于 CrossEncoder；CrossEncoder 的正例 F1 更高。
- 使用 LCQMC 训练时，CrossEncoder 的 weighted F1 为 `0.6233`，高于固定阈值下 BiEncoder 的 `0.6051`；但 BiEncoder 的 Accuracy 略高。
- 从训练集迁移到 AFQMC 后，模型表现受到数据分布差异影响。

## 四、阈值口径说明

相似度阈值应在验证集上搜索，并保存到 checkpoint 中。评估其他数据集时应使用固定阈值，避免随目标集反复调整。

若在 AFQMC 验证集上重新搜索阈值：

| 迁移来源 | 固定阈值 | 重搜阈值 | 重搜结果 |
|---|---:|---:|---|
| BQCorpus | 0.69 | 0.81 | Accuracy 0.6643，F1(weighted) 0.6559 |
| LCQMC | 0.88 | 0.82 | Accuracy 0.6589，F1(weighted) 0.6249 |

上述重搜结果仅用于说明阈值迁移，属于目标验证集上的乐观口径，不作为公平方案对比或最终测试成绩。

## 五、AFQMC 上的 Pipeline 检索与精排评估

### 5.1 实验口径

使用 AFQMC 训练好的模型，在 AFQMC validation 上进行检索评估：

- **训练集：** AFQMC train
- **验证集：** AFQMC validation
- **查询：** validation 中的唯一 `sentence1`，共 `4,313` 条
- **候选文档池：** validation 中的唯一 `sentence2`，共 `4,313` 条
- **含正例标签的查询：** `1,338 / 4,313`
- **召回模型：** `biencoder_cosine_best.pt`
- **精排模型：** `crossencoder_best.pt`
- **评估 Top-K：** `5 / 10 / 20 / 50`

其中：

```text
BiEncoder：在候选池中召回 Top-K
CrossEncoder：对召回的 Top-K 候选重新排序
Pipeline：BiEncoder召回 + CrossEncoder精排
```

### 5.2 检索与精排结果

| Top-K | Recall@K | MRR（BiEncoder） | MRR（Pipeline） | MRR提升 |
|---:|---:|---:|---:|---:|
| 5 | 0.3505 | 0.2075 | 0.2172 | +0.0097 |
| 10 | 0.4963 | 0.2267 | 0.2512 | +0.0245 |
| 20 | 0.6465 | 0.2372 | 0.2625 | +0.0253 |
| 50 | 0.8079 | 0.2426 | 0.2650 | +0.0224 |

**结果分析：**

- 随 Top-K 增大，BiEncoder 的召回能力提高：Top-5 为 `0.3505`，Top-50 提升至 `0.8079`。
- CrossEncoder 精排后，所有 Top-K 设置下的 MRR 均高于纯 BiEncoder。
- Top-20 时 MRR 绝对提升最大，为 `+0.0253`；从 `0.2372` 提升到 `0.2625`。
- Top-50 时，Pipeline MRR 为 `0.2650`，比纯 BiEncoder 的 `0.2426` 提升 `0.0224`。

**注意：** 精排不会改变候选集合，因此精排前后的 Recall@K 相同；CrossEncoder 的主要作用是改善相关文档的排名位置。报告中的提升应主要通过 MRR 衡量。

## 六、综合结论

1. 在三个独立数据集内，CrossEncoder 的 Accuracy 略优于 Cosine BiEncoder；在正例识别和整体分类方面，仍需同时参考 F1(weighted) 与 F1(正例)。
2. 跨数据集迁移时固定阈值和固定模型结构更能真实反映泛化能力。
3. 在 AFQMC 的 Pipeline 检索实验中，Cosine BiEncoder 能随着 Top-K 增大持续提高召回率。
4. CrossEncoder 精排能够改善相关文档排序：Top-20 下 MRR提升幅度最大；Top-50 下 Pipeline MRR 达到 `0.2650`。
5. Pipeline 适合兼顾效率与精度：BiEncoder负责大规模候选召回，CrossEncoder负责少量候选精排。
