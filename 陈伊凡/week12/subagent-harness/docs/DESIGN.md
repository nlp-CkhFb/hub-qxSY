# 架构设计说明

## 1. 目标

提供一个可复用、可测试的「子 agent 派发 harness」：上层业务只需描述任务清单（id + 执行形态 + 数据），harness 负责并发调度、超时控制、失败重试和结构化汇总。使用者不关心调度细节，只消费 `Summary`。

## 2. 模块划分

```
┌──────────────────────────────────────────────────────────────┐
│ 使用者（demo / 业务代码）                                      │
│   tasks[] + 配置覆盖 + 事件回调                                │
└───────────────────────────┬──────────────────────────────────┘
                            │ dispatch(tasks, overrides, events)
┌───────────────────────────▼──────────────────────────────────┐
│ src/harness.js  （门面）                                      │
│  · 校验任务 / 合并配置（create 基础配置 + per-dispatch 覆盖）   │
│  · 装配 adapters（function / process / llm）                  │
│  · 返回 Promise<Summary>                                      │
└───────────┬───────────────────────────────┬──────────────────┘
            │                               │
┌───────────▼────────────┐   ┌──────────────▼─────────────────┐
│ src/scheduler.js       │   │ src/aggregator.js              │
│  · worker 池，并发上限  │   │  · 收集 SubagentResult          │
│  · 单任务重试循环       │──▶│  · 产出 Summary（统计 + 详情）  │
│  · 事件触发             │   │  · 重复 id 拒绝                 │
└───────────┬────────────┘   └────────────────────────────────┘
            │ 按任务.adapter 路由
┌───────────▼──────────────────────────────────────────────────┐
│ src/adapters/ （子 agent 执行适配器）                         │
│  · function.js  回调函数                                      │
│  · process.js   Node 子进程脚本（stdin/stdout JSON 约定）      │
│  · llm.js       LLM 适配器接口 + SimulatedLlmAdapter          │
└──────────────────────────────────────────────────────────────┘
        ▲ 重试退避由 scheduler 调用
┌───────┴──────────────────────────────────────────────────────┐
│ src/retry.js   指数退避 delay(k) = min(base·factor^k, max)    │
└──────────────────────────────────────────────────────────────┘
```

依赖方向单向向下：`harness → scheduler / aggregator / adapters → retry`。适配器彼此独立，新增适配器不改动调度与汇总逻辑。

## 3. 核心概念

### 3.1 任务描述符（SubagentTask）

任务的「声明」与「执行」分离：

- 声明：`{ id, adapter, payload, ... }` —— id 全局唯一，payload 是传给子 agent 的数据
- 执行：由 `adapter` 决定 —— 回调、子进程脚本或 LLM 调用

这样同一份任务清单可以在不同执行形态间切换（例如先模拟 LLM 联调，再换成真实 API），且 demo 无需真实网络。

### 3.2 适配器（Adapter）

适配器是 harness 与各种「子 agent 载体」之间的唯一接触面，统一签名：

```
run(task, context) → Promise<输出>；抛错 = 该次尝试失败
```

- **function**：直接执行 `task.exec(payload)`。返回约定见 API 文档；`{ ok:false, error }` 与抛错都视为失败。
- **process**：`spawn(node, [script])`，payload 经 stdin 传入 JSON，stdout 读取结果（合法 JSON 自动解析），非 0 退出码或超时判失败。
- **llm**：仅约定接口 `run(task, context)`。内置 `SimulatedLlmAdapter` 提供确定性离线实现（可按任务 id 模拟前 N 次失败，用于演示/测试）；真实实现由使用者注入。

适配器抛出的错误**只代表一次尝试失败**，重试与否由调度器统一裁决 —— 这是刻意设计：不同子 agent 载体共享同一套重试/汇总语义，行为可预期。

### 3.3 调度器（Scheduler）

**worker 池模型**：创建 `min(concurrency, 任务数)` 个长期 worker，各自循环取下一个任务执行。与「按并发数分批派发」相比：

- 短任务完成后立即腾出槽位，队列尾部不被长任务阻塞（同一并发上限下吞吐更高）
- 实现简单且无锁：JS 单线程内 `_nextIndex` 递增天然原子

每个任务进入 `runOne` 重试循环：

```
attempt #1 → 失败? → 可重试? → sleep(退避) → attempt #2 → … → 成功 / 达到上限
```

单次尝试超时由适配器层处理（回调用 Promise 定时器，子进程用 kill）。

### 3.4 重试策略（Retry）

指数退避：

```
delay(k) = min(baseDelayMs × factor^k, maxDelayMs)   // k = 0, 1, 2, …
最多尝试 maxRetries + 1 次（maxRetries = 额外重试次数）
```

默认 `{ maxRetries: 2, baseDelayMs: 200, maxDelayMs: 4000, factor: 2 }` → 等待 200ms、400ms，至多 3 次尝试。策略可全局配置（`dispatch` 覆盖或 `create` 基础配置），也可单任务覆盖（`task.retry`）。

### 3.5 汇总（Aggregator → Summary）

按提交顺序收集每个 `SubagentResult`，产出：

- 计数：`total / succeeded / failed`
- 尝试与重试总量：`attemptsTotal / retriesTotal`
- 排序索引：`succeededIds / failedIds`
- 详情：`byId`（Map）+ `failures`（失败任务的全部尝试记录，含时间与原因）
- 总耗时：`totalDurationMs`

重复任务 id 会在汇总阶段被拒绝（抛错并使批次失败）。

## 4. 数据流（一次 dispatch 的时序）

```
dispatch(tasks)
  1. 校验任务描述符（id/适配器字段）
  2. 合并配置（create 基础配置 ← per-dispatch 覆盖），normalize 收敛到合法区间
  3. 创建 Aggregator 与 Scheduler；启动 min(concurrency, N) 个 worker
  4. 每个 worker：取下一个任务 → runOne：
       a. 触发 onTaskStart(id, attemptNo)
       b. 路由到对应 adapter.run(task, config)  （适配器内部含单次超时）
       c. 成功 → 记录 AttemptRecord(ok) → 结束；失败 → 记录失败 AttemptRecord
       d. 若失败且 retriesUsed < maxRetries → sleep(退避) → 回到 a
  5. 触发 onTaskEnd(result)；Aggregator.add(result)
  6. 全部 worker 完结 → 返回 aggregator.summary(总耗时)
```

## 5. 设计决策与取舍

| 决策 | 理由 |
| --- | --- |
| 适配器抛错 = 单次尝试失败，重试由调度层裁决 | 所有载体共享统一重试/汇总语义；适配器保持极薄 |
| 子进程用 stdin/stdout JSON 传递数据 | 规避命令行长度限制；结构清晰；脚本可独立调试 |
| worker 池而非分批派发 | 短任务即时腾出槽位，吞吐更高，实现无锁 |
| 零第三方依赖（仅 Node 内置模块） | 环境无 tsc、npm 被沙箱禁用；harness 可直接 `node` 运行 |
| 运行实现为 JS，另附 types.ts 契约 | 满足类型契约可读性；在 tsc 环境的团队可自行编译校验 |
| 单次超时在适配器层实现 | 三种载体的超时机制不同（回调定时器 / 子进程 kill），抽象到适配器最贴切 |

## 6. 可观测性

`events.onTaskStart(id, attempt)` / `events.onTaskEnd(result)` 提供进度钩子，demo 用它打印 `[start]/[end]` 日志。汇总报告本身也是观测手段（每次尝试的时间与原因都保留在 `attempts` 里）。

## 7. 扩展点

1. **新增子 agent 形态**：实现 `run(task, context)` 的适配器模块，在 `harness.js` 的 `adapters` 表注册即可（例如：内嵌 Lua/脚本引擎、远程 worker 队列、WebWorker）。
2. **接入真实 LLM**：实现 `LlmAdapter.run`，经 `create({ llmAdapter })` 注入或 `setLlmAdapter()` 热替换（示例见 API.md）。
3. **自定义重试策略**：替换 `src/retry.js`（canRetry/computeDelay 两函数即为策略的全部接触面），或为某一任务单独配 `task.retry`。
4. **阶段编排（未来）**：当前是单批派发；可在上层把多个 `dispatch` 串成 phase，以 Summary 决定下游任务清单 —— 不侵入调度器。

## 8. 环境限制（本交付环境的实测说明）

- 本沙箱禁止 `child_process.spawn` 的管道 stdio（同步抛 EPERM；`stdio:'ignore'/'inherit'` 可行），因此 **process 适配器在本环境无法演示**。demo 启动时用 `spawnPipeSupported()` 探测并跳过该任务，普通 Node 环境不受影响。
- 本环境无 `tsc` 且 npm 安装被拒绝，故运行版本为 JS + JSDoc 类型标注，`types.ts` 为契约参考（见 README「说明」一节）。