# 本地一拖二异步 Subagent Web 工作台

结合第 11 周「ReAct Harness」与第 12 周「开源 Harness 对比（Subagent 生命周期 / 并发槽位 / 权限隔离 / 轨迹回放）」设计并落地的单机多智能体桌面 Web 工作台：

1. **真并发一拖二架构**：依托本地 `llama-server -np 4` 多槽位并行推理服务，主协调 Agent 通过异步 `spawn_subagent` 一次派生最多 2 个后台 Subagent 同时占槽位推理，最后调用 `wait_subagents` 回收汇报结果。
2. **严格安全与防死循环护栏**：
   - **深度硬隔离（`depth=1`）**：Subagent 工具箱仅包含只读本地文件调研与 `web_search` 联网检索工具，彻底移除 `spawn_subagent` 等派生工具，杜绝递归套娃；
   - **未回收门禁**：主 Agent 派生子代理后若尝试跳过 `wait_subagents` 直接总结，会被 Harness 拦截纠正；
   - **白纸初始上下文**：Subagent 不继承父对话冗余历史，避免小参数模型（如 `Qwen2.5-3B`）注意力污染。
3. **实时双栏可视化 Web 界面**：
   - 左侧支持真正多轮对话、历史各轮轨迹点击切换回放、一键示例问题；
   - 右侧提供「主 Agent + 子代理 #1 + 子代理 #2」三泳道实时状态卡片与毫秒级 SSE 轨迹时间轴，支持按成员过滤与展开完整工具参数及返回值。

---

## 目录结构

```text
2026-12-29_本地一拖二Subagent工作台/
├── common/
│   └── llm_client.py            # OpenAI 兼容客户端 + 3B <tool_call> 容错解析 + /slots 探测
├── harness/
│   ├── tools.py                 # WorkspaceToolSet（list_dir / read_file_lines / search_text / web_search）
│   ├── react.py                 # 通用 ReAct 循环 + 事件总线 + 门禁 + 强制收口
│   ├── subagent_manager.py      # 异步一拖二线程池 + spawn/check/wait_subagents
│   └── orchestrator.py          # WorkbenchService（多轮会话管理 + RunState SSE 发布）
├── page/
│   └── index.html               # 零依赖单文件双栏 Web UI（对话 + 泳道 + 时间轴）
├── scripts/
│   └── start_llama_server.ps1   # 一键拉起本地 llama-server -np 4 并发模型服务
├── tests/
│   └── test_subagent_harness.py # 并发速度实证、深度隔离、门禁与 Web SSE 回归测试
├── serve.py                     # Python 标准库 ThreadingHTTPServer（SSE + REST）
├── requirements.txt
├── .env.example
├── .gitignore
└── LICENSE
```

---

## 快速启动步骤

1. **安装 Python 依赖**：
   ```bash
   pip install -r requirements.txt
   ```
2. **配置环境变量**：复制 `.env.example` 为 `.env`，修改 `LLAMA_SERVER_EXE` 与 `LLAMA_MODEL_GGUF` 为你本机路径（也可把 `LLM_BASE_URL` 改为 DeepSeek / OpenAI 兼容接口）。
3. **启动本地多槽位模型服务（终端 1）**：
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\scripts\start_llama_server.ps1
   ```
   等待看到 `llama-server` 监听 `http://127.0.0.1:8081`（`-np 4`, `-c 16384`, `-ngl -1`）。
4. **启动 Web 工作台（终端 2）**：
   ```bash
   python serve.py
   ```
5. 浏览器打开 `http://127.0.0.1:8000/` 即可开始对话与实时轨迹监控！

## 运行自动化测试
```bash
python -m unittest discover -s tests -v
```
