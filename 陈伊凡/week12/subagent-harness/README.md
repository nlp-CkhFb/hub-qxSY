# subagent-harness

可复用的「子 agent 派发 harness」：以固定并发上限派发一批子任务（子 agent），失败自动按指数退避重试，结束后返回结构化汇总报告（成功/失败/重试统计/失败详情）。

- 零第三方依赖：仅需 Node.js ≥ 18
- 三种内置子 agent 形态：回调函数、Node 子进程脚本、LLM 适配器（内置离线模拟实现）
- 配置可覆盖：并发上限、超时、重试次数与退避参数（全局 / 单任务均可）

## 快速上手

```bash
cd subagent-harness
node demo/demo.js     # 演示：并发派发 + 重试 + 汇总报告
node test/smoke.js    # 冒烟测试：核心行为校验
```

## 目录结构

```
subagent-harness/
├── README.md          # 本文件
├── package.json       # 元信息与脚本入口（无依赖）
├── src/
│   ├── harness.js     # 门面：create() / dispatch() / 配置与 LLM 注入
│   ├── scheduler.js   # 并发调度器（worker 池 + 重试循环）
│   ├── aggregator.js  # 结构化汇总
│   ├── retry.js       # 指数退避策略
│   ├── types.js       # 运行时校验与默认配置
│   ├── types.ts       # 类型契约（TS 参考；运行实现为 JS，见下文说明）
│   └── adapters/
│       ├── function.js # 回调适配器
│       ├── process.js  # 子进程适配器
│       └── llm.js      # LLM 适配器接口 + SimulatedLlmAdapter
├── demo/
│   ├── demo.js        # 演示脚本（含预期失败场景）
│   └── worker.js      # 子进程适配器的示例脚本
├── test/
│   └── smoke.js       # 零依赖冒烟测试
└── docs/
    ├── DESIGN.md      # 架构设计说明
    └── API.md         # 接口签名、配置、适配器约定、扩展指南
```

## 说明：运行版本与类型契约

本构建环境没有 TypeScript 编译器（`tsc` 不在 PATH，npm 安装被沙箱禁用），按约定提供**可运行的等价 JS 版本**为运行实现（`src/*.js`，以 JSDoc 标注类型），`src/types.ts` 为类型契约参考，可在具备 tsc 的环境中用于编译校验或 IDE 类型提示。二者接口一一对应。

## 环境限制

在受限沙箱中 `child_process.spawn` 的管道 stdio 可能被禁止（抛 EPERM），子进程适配器无法运行。demo 启动时自动探测并跳过子进程任务；在普通 Node 环境中该任务正常执行。详见 [docs/DESIGN.md](./docs/DESIGN.md) 与 [docs/API.md](./docs/API.md)。