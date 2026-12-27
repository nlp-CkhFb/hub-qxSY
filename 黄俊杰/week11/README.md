# week11 作业：weekly_homework skill + 课程 harness

- 技能：`skills/weekly_homework/SKILL.md`
  - frontmatter：`description` / `when_to_use` / `triggers`
  - 正文：提交前自检步骤、输出格式、红线、验收
- harness 骨架：课程 week11 `code` 的
  - `harness/react.py`：ReAct 主循环、上下文管理、工具调用、轨迹
  - `harness/context.py`：预算与消息组装
  - `skills/registry.py`：技能索引、triggers 匹配、正文加载
  - `common/trajectory.py`：课程轨迹格式
- 本作业补充：
  - `tools/provider.py`：`list_files` / `read_file` / `git_status` 三个工具
  - `main.py`：加载技能、注入正文、调用 `run_agent`
  - `common/llm_client.py`：OpenAI 兼容接口 + 离线 mock（课程原版依赖 openai SDK）
  - `outputs/demo.json`：一次加载/执行轨迹

## 运行

```bash
# 无 key：mock 后端，执行真实工具
python main.py --target 黄俊杰/week11 "提交前自检"
python main.py --target 黄俊杰/week11 "提交前自检" --save outputs/demo.json

# 真实模型：需要 LLM_API_KEY
set LLM_API_KEY=sk-xxxx
set LLM_BASE_URL=https://api.deepseek.com
set LLM_MODEL=deepseek-chat
python main.py --backend api --target 黄俊杰/week11 "提交前自检"
```

## 技能加载与执行

1. `skills/registry.py` 扫描 `skills/`，`index_block()` 生成技能索引。
2. 问题 `"提交前自检"` 命中 `weekly_homework` 的 triggers。
3. `main.py` 取正文，拼入 system prompt。
4. `harness/react.py` 调 `run_agent`，模型按技能选择工具。
5. 工具结果回填，最终输出自检。

本机无 `LLM_API_KEY`，`--backend mock` 依次执行：

1. `list_files {"path": "黄俊杰/week11"}`
2. `read_file {"path": "黄俊杰/week11/README.md"}`
3. `git_status {}`

输出见 `outputs/demo.json`。

## 文件

- `main.py`：入口
- `harness/`：课程 react/context
- `skills/`：课程 registry + 自制 weekly_homework
- `tools/provider.py`：3 个自检工具
- `common/`：llm_client / trajectory
- `outputs/demo.json`：轨迹
