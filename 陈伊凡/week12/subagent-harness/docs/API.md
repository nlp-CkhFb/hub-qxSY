# API 参考

## 1. 快速上手

```js
const { create } = require("../src/harness.js");

const harness = create(); // 默认配置：并发 4、超时 30s、重试 2 次（200ms → 400ms）

const summary = await harness.dispatch(
  [
    { id: "t1", adapter: "function", payload: { a: 1 }, exec: (p) => p.a * 2 },
    { id: "t2", adapter: "function", payload: "hi", exec: (p) => p.toUpperCase() },
  ],
  { concurrency: 2, retry: { maxRetries: 1, baseDelayMs: 100 } }
);

console.log(summary.succeeded, summary.failed, summary.byId.get("t1").output);
```

## 2. harness 工厂

### `create(userConfig?)` → Harness

| 字段 | 默认值 | 说明 |
| --- | --- | --- |
| `concurrency` | 4 | 同时在飞的子任务上限（1–1024） |
| `timeoutMs` | 30000 | 单次尝试默认超时（ms，1–86400000） |
| `retry.maxRetries` | 2 | 额外重试次数（0–100） |
| `retry.baseDelayMs` | 200 | 第一次重试等待（ms） |
| `retry.maxDelayMs` | 4000 | 退避上限（ms） |
| `retry.factor` | 2 | 指数因子（≥1） |
| `llmAdapter` | SimulatedLlmAdapter | LLM 适配器实例（必须实现 `run(task, context)`） |

超出范围的数值会被静默收敛到合法区间。

### Harness 实例方法

| 方法 | 说明 |
| --- | --- |
| `dispatch(tasks, overrides?, events?)` → `Promise<Summary>` | 派发一批任务；`overrides` 与 `create` 字段相同，per-dispatch 覆盖基础配置；返回汇总 |
| `getConfig()` → `DispatchConfig` | 当前生效的基础配置（浅拷贝） |
| `setLlmAdapter(adapter)` | 替换 LLM 适配器（`{ run(task, context) }` 结构） |

`dispatch` 会校验所有任务描述符（非数组 / 缺 id / 非法 adapter / 缺对应字段直接抛 TypeError），重复 id 在汇总阶段抛错。

## 3. 任务描述符（SubagentTask）

| 字段 | 必填 | 说明 |
| --- | --- | --- |
| `id` | ✅ | 全局唯一字符串，复用会被拒绝 |
| `adapter` | ✅ | `"function"` \| `"process"` \| `"llm"` |
| `exec` | adapter=function | 回调：`(payload) => 输出`，见 §4.1 返回约定 |
| `script` | adapter=process | Node 脚本绝对路径（相对路径基于进程 cwd） |
| `payload` | 可选 | 传给子 agent 的数据（任意可 JSON 化结构） |
| `model` | 可选 | LLM 模型名（仅 llm 适配器读取） |
| `timeoutMs` | 可选 | 单次尝试超时覆盖 |
| `retry` | 可选 | 单任务重试配置覆盖（字段同全局 `retry`） |

## 4. 适配器约定

### 4.1 function（回调）

`exec(payload)` 的返回约定：

| 行为 | 结果 |
| --- | --- |
| 返回任意值 / Promise 值 | 成功，返回值即结构化输出 |
| 返回 `{ ok: false, error: "原因" }` | 失败 |
| 抛错 / Promise reject | 失败 |

超时（`timeoutMs`）由 harness 用 Promise 定时器实现。

### 4.2 process（Node 子进程脚本）

脚本需遵守：

- `payload` 以 JSON 写入子进程 **stdin**；脚本从 stdin 读取
- 脚本向 **stdout** 输出结果文本；合法 JSON 会被解析为结构化输出，否则为字符串
- **stderr** 的内容视为失败原因；退出码非 0 → 失败
- 超时 → 强杀子进程并判失败

示例脚本见 `demo/worker.js`。受限环境无法创建管道 stdio（spawn 抛 EPERM）时该适配器不可用，可用 `require("../src/adapters/process.js").spawnPipeSupported()` 探测。

### 4.3 llm（LLM 适配器）

接口：

```ts
interface LlmAdapter {
  run(task: SubagentTask, context: DispatchConfig): Promise<any>;
}
```

返回任意结构化输出（成功）；抛错（一次尝试失败）。内置 `SimulatedLlmAdapter`：

```js
const { SimulatedLlmAdapter } = require("../src/harness.js");
const llm = new SimulatedLlmAdapter({
  latencyMs: 20,                    // 模拟推理耗时
  failFirstTimes: { "llm-2": 1 },   // llm-2 前 1 次调用必定失败（验证重试）
  answers: { "llm-1": "固定回复" },   // 按任务 id 覆写回复文本
});
const harness = create({ llmAdapter: llm });
```

### 扩展：接入真实 LLM

```js
const { create } = require("../src/harness.js");

class OpenAiAdapter {
  constructor({ apiKey, endpoint = "https://api.openai.com/v1/chat/completions" }) {
    this.apiKey = apiKey; // 自行管理密钥；本 harness 不内置任何鉴权
    this.endpoint = endpoint;
  }
  async run(task) {
    const resp = await fetch(this.endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: `Bearer ${this.apiKey}` },
      body: JSON.stringify({
        model: task.model || "gpt-4o-mini",
        messages: [{ role: "user", content: String(task.payload) }],
      }),
    });
    if (!resp.ok) throw new Error(`LLM 返回 ${resp.status}`);
    const data = await resp.json();
    return { text: data.choices[0].message.content, usage: data.usage };
  }
}

const harness = create({ llmAdapter: new OpenAiAdapter({ apiKey: process.env.OPENAI_API_KEY }) });
```

错误即触发调度器重试；若希望“不可恢复错误不重试”，可在返回结构上约定（见 §4.1 的 `{ ok:false }` 约定）并自行在适配器内区分。

## 5. 事件

| 回调 | 参数 | 时机 |
| --- | --- | --- |
| `onTaskStart` | `(id, attempt)` | 每次尝试开始（attempt 从 1 起） |
| `onTaskEnd` | `(result)` | 任务最终完结（无论成败），result 为 SubagentResult |

## 6. Summary 结构

```js
{
  total: 7,            // 任务总数
  succeeded: 6,        // 最终成功数
  failed: 1,           // 最终失败数
  attemptsTotal: 12,   // 所有任务尝试次数之和
  retriesTotal: 5,     // 所有任务实际重试次数之和
  totalDurationMs: 375,
  byId: Map,           // id → SubagentResult
  succeededIds: ["…"], // 按提交顺序
  failedIds: ["…"],
  failures: [          // 失败详情
    { id, error, retries, attempts: [ { attempt, startedAt, finishedAt, ok, output?, error?, durationMs } ] }
  ]
}
```

`SubagentResult`：`{ id, status, attempts[], retries, durationMs, output?, error? }`，其中 `retries === attempts.length - 1`。

## 7. 完整示例

```js
const { create } = require("../src/harness.js");

const harness = create({ concurrency: 2 });
const summary = await harness.dispatch(
  [
    { id: "a", adapter: "function", exec: () => 1 },
    {
      id: "b", // 单任务覆盖：重试 5 次、超时 200ms
      adapter: "function",
      timeoutMs: 200,
      retry: { maxRetries: 5, baseDelayMs: 10, maxDelayMs: 50, factor: 1 },
      exec: () => { throw new Error("总是失败"); },
    },
  ],
  { concurrency: 2 },
  {
    onTaskStart: (id, n) => console.log(`start ${id} #${n}`),
    onTaskEnd: (r) => console.log(`end ${r.id} ${r.status} attempts=${r.attempts.length}`),
  }
);
console.log(summary.failures[0].error); // "总是失败"
```

## 8. 故障排查

| 现象 | 原因 / 处理 |
| --- | --- |
| `spawn EPERM` | 受限沙箱禁止管道 stdio；process 适配器不可用，用 `spawnPipeSupported()` 探测并降级 |
| `重复的任务 id` | 汇总阶段拒绝重复 id；任务清单需保证 id 唯一 |
| `task(...).adapter 必须是…` | 任务描述符字段不合法，检查 adapter/exec/script |
| 任务一直失败但无重试 | `maxRetries: 0`，或单任务 `task.retry` 覆盖了全局配置 |
| 结果输出是字符串而非对象 | process 脚本输出的文本不是合法 JSON，适配器按原文返回字符串 |