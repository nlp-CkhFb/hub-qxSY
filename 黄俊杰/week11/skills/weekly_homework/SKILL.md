---
name: weekly_homework
description: 每周作业提交前自检：目录、README、结果文件、git 状态
when_to_use: 用户要准备提交某周作业、检查作业目录、补 README 或做提交前自检时
triggers: 作业,提交,自检,README,week,周作业
version: 1
---

# 每周作业提交前自检

## 步骤

1. **定位目录**：找到 `黄俊杰/weekXX/`，确认只包含本周文件，不改其他周。
2. **检查 README**：标题 + 至少包含“工具/方法”“运行”“结果”“文件”四类信息；不写主观评价；不写 token/密码。
3. **检查结果**：README 中的数字与 `results.csv` 或 `outputs/` 一致；代码入口存在。
4. **检查 git**：当前分支是 `weekXX`；`git status` 只包含本周；停在 push 前。
5. **输出自检**：目录、文件数、README、结果、git、待处理。

## 输出格式

```text
weekXX 自检
- 目录：
- 文件：
- README：
- 结果：
- git：
- 待处理：
```

## 红线

- 用户没有明确确认时，不执行 push
- 不编造运行结果；没跑就写“未运行”
- 不提交 token、密码、模型权重、缓存
- 不修改其他周或其他同学的目录

## 验收

- [ ] 目录只包含本周
- [ ] README 有四类信息
- [ ] 结果文件存在且与 README 对应
- [ ] git 状态已检查
- [ ] 待处理项已列出
