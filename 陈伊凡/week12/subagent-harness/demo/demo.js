"use strict";

/**
 * 演示：并发派发多种形态的“子 agent”（回调 / 子进程 / 模拟 LLM），
 * 内含预期失败场景，验证失败重试与最终汇总报告。
 *
 * 运行：node demo/demo.js
 *
 * 环境说明：本沙箱禁止管道 stdio 的 spawn（EPERM），demo 启动时会探测，
 * 不支持则跳过子进程任务并打印说明（在普通 Node 环境中该任务会正常执行）。
 */

const path = require("node:path");
const { create, SimulatedLlmAdapter } = require("../src/harness.js");
const { spawnPipeSupported } = require("../src/adapters/process.js");

async function main() {
  // ---------- 构造任务 ----------

  // 回调适配器：利用闭包模拟“前 2 次失败、第 3 次成功”的瞬态故障
  let flakyCall = 0;
  const flakyFn = () => {
    flakyCall += 1;
    if (flakyCall < 3) {
      throw new Error(`瞬态故障（第 ${flakyCall} 次调用）`);
    }
    return { ok: true, final: true, value: 42 };
  };

  const tasks = [
    // 回调适配器：立即成功
    { id: "fn-quick-1", adapter: "function", payload: { n: 1 }, exec: (p) => ({ n: p.n, squared: p.n * p.n }) },
    { id: "fn-quick-2", adapter: "function", payload: { n: 2 }, exec: (p) => ({ n: p.n, squared: p.n * p.n }) },
    { id: "fn-quick-3", adapter: "function", payload: { n: 3 }, exec: (p) => ({ n: p.n, squared: p.n * p.n }) },
    // 回调适配器：失败 2 次后成功 → 验证重试成功路径
    { id: "fn-flaky", adapter: "function", payload: { n: 7 }, exec: (p) => flakyFn() },
    // 回调适配器：永远失败 → 验证重试上限与失败汇总
    { id: "fn-unstable", adapter: "function", payload: null, exec: () => { throw new Error("不可恢复的故障"); } },
  ];

  // 子进程适配器：仅在当前环境允许管道 spawn 时加入
  if (spawnPipeSupported()) {
    tasks.push({
      id: "proc-echo",
      adapter: "process",
      script: path.join(__dirname, "worker.js"),
      payload: { n: 21, kind: "demo" },
    });
  } else {
    console.log("[跳过] 当前环境禁止子进程管道 spawn（EPERM），proc-echo 任务不加入本次演示。");
  }

  // LLM 适配器（内置模拟）：llm-2 前 1 次调用失败 → 验证 LLM 适配器的重试
  const llm = new SimulatedLlmAdapter({
    latencyMs: 20,
    failFirstTimes: { "llm-2": 1 },
  });
  tasks.push(
    { id: "llm-1", adapter: "llm", model: "sim-v1", payload: "你好，请总结要点" },
    { id: "llm-2", adapter: "llm", model: "sim-v1", payload: "你好，请再总结一次" }
  );

  // ---------- 派发并观察 ----------

  const harness = create({ llmAdapter: llm });
  console.log(`[harness] 派发 ${tasks.length} 个任务，并发上限 3，重试上限 2 次\n`);

  const summary = await harness.dispatch(
    tasks,
    {
      concurrency: 3,
      timeoutMs: 5000,
      retry: { maxRetries: 2, baseDelayMs: 120, maxDelayMs: 1000, factor: 2 },
    },
    {
      onTaskStart: (id, attempt) => console.log(`  [start] ${id}（第 ${attempt} 次尝试）`),
      onTaskEnd: (r) =>
        console.log(
          `  [end]   ${r.id} → ${r.status}（尝试 ${r.attempts.length} 次，重试 ${r.retries} 次，${r.durationMs}ms）`
        ),
    }
  );

  // ---------- 汇总报告 ----------

  const line = "=".repeat(58);
  console.log(`\n${line}`);
  console.log("汇总报告");
  console.log(line);
  console.log(`总任务     : ${summary.total}`);
  console.log(`成功       : ${summary.succeeded}`);
  console.log(`失败       : ${summary.failed}`);
  console.log(`总尝试次数 : ${summary.attemptsTotal}`);
  console.log(`总重试次数 : ${summary.retriesTotal}`);
  console.log(`总耗时     : ${summary.totalDurationMs}ms`);
  if (summary.byId.size) {
    console.log("");
    for (const id of summary.succeededIds) {
      const r = summary.byId.get(id);
      console.log(`  ✓ ${id}  (${r.durationMs}ms；尝试 ${r.attempts.length} 次)`);
    }
    for (const id of summary.failedIds) {
      const r = summary.byId.get(id);
      console.log(`  ✗ ${id}  (${r.durationMs}ms；尝试 ${r.attempts.length} 次；最后原因: ${r.error})`);
    }
  }
  if (summary.failures.length) {
    console.log("\n失败详情（全部尝试）：");
    for (const f of summary.failures) {
      console.log(`  - ${f.id}：`);
      for (const a of f.attempts) {
        console.log(
          `      #${a.attempt}  ${a.ok ? "成功" : "失败"}  ${a.durationMs}ms  ${(a.error || "").slice(0, 80)}`
        );
      }
    }
  }
  console.log(`\n${line}\n演示结束。成功 ${summary.succeeded}/${summary.total}，失败 ${summary.failed} 个（含预期注入的失败演示）。`);
}

main().catch((e) => {
  console.error("演示失败：", e);
  process.exit(1);
});