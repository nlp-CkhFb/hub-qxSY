# CLI 模式

工具以**子进程命令**的形式暴露：模型输出一条命令，父进程开子进程执行 `toolcli.py`，
再把 stdout 作为观察回填。证明「Agent 的循环与工具接入方式无关」。

## 运行

```bash
export LLM_API_KEY=sk-xxx TAVILY_API_KEY=tvly-xxx
python main.py "国内专病库数据标准有哪些案例" --mode cli
# 也可单独手敲工具，确认工具本身能返回数据：
python modes/cli/toolcli.py search --query "专病库 建设规范"
```

## 关键点

- 子命令白名单 `search / extract`：模型拼的命令不在白名单里一律拒绝，不进子进程。
- argparse 的 `--max-results` 存成 `max_results`，正好对上工具参数名，无需额外映射。
