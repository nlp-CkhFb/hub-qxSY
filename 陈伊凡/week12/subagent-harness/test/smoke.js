"use strict";

/**
 * 零依赖冒烟测试。
 * 运行：node test/smoke.js
 *
 * 覆盖：
 *   1. 批量成功汇总（统计、byId、顺序）
 *   2. 重试成功路径（失败 1 次后成功）
 *   3. 重试上限失败路径（maxRetries=2 → 共 3 次尝试）
 *   4. 并发上限（观测峰值不得超过配置，且确实并行）
 *   5. 重复任务 id 报错
 */

const assert = require("node:assert");
const { create } = require("../src/harness.js");

const harness = create();

async function main() {
  // 1. 批量成功 + 事件回调
  let endEvents = 0;
  const ok = await harness.dispatch(
    [
      { id: "a", adapter: "function", exec: () => 1 },
      { id: "b", adapter: "function", exec: () => ({ x: 2 }) },
      { id: "c", adapter: "function", exec: () => "three" },
    ],
    { concurrency: 2, retry: { maxRetries: 1, baseDelayMs: 10 } },
    { onTaskEnd: (r) => { endEvents += 1; } }
  );
  assert.strictEqual(ok.total, 3);
  assert.strictEqual(ok.succeeded, 3);
  assert.strictEqual(ok.failed, 0);
  assert.deepStrictEqual(ok.succeededIds, ["a", "b", "c"]);
  assert.strictEqual(ok.byId.get("b").output.x, 2);
  assert.strictEqual(ok.retriesTotal, 0);
  assert.strictEqual(endEvents, 3, "onTaskEnd 应每个任务触发一次");

  // 2. 重试成功路径
  let calls = 0;
  const flaky = await harness.dispatch(
    [
      {
        id: "flaky",
        adapter: "function",
        exec: () => {
          calls += 1;
          if (calls < 2) throw new Error("boom");
          return "recovered";
        },
      },
    ],
    { concurrency: 1, retry: { maxRetries: 2, baseDelayMs: 5 } }
  );
  const fr = flaky.byId.get("flaky");
  assert.strictEqual(fr.status, "success");
  assert.strictEqual(fr.retries, 1);
  assert.strictEqual(fr.attempts.length, 2);
  assert.strictEqual(fr.output, "recovered");
  assert.strictEqual(calls, 2);

  // 3. 重试上限失败路径
  const always = await harness.dispatch(
    [{ id: "always", adapter: "function", exec: () => { throw new Error("nope"); } }],
    { concurrency: 1, retry: { maxRetries: 2, baseDelayMs: 5 } }
  );
  const ar = always.byId.get("always");
  assert.strictEqual(ar.status, "failure");
  assert.strictEqual(ar.attempts.length, 3);
  assert.strictEqual(ar.retries, 2);
  assert.match(ar.error, /nope/);
  assert.strictEqual(always.failed, 1);
  assert.strictEqual(always.failures[0].id, "always");
  assert.strictEqual(always.retriesTotal, 2);

  // 4. 并发上限：4 个 30ms 任务在并发 2 下，峰值必须 ≤ 2，且 ≥ 2（证明并行）
  let inFlight = 0;
  let peak = 0;
  const mk = (id) => ({
    id,
    adapter: "function",
    exec: async () => {
      inFlight += 1;
      peak = Math.max(peak, inFlight);
      await new Promise((r) => setTimeout(r, 30));
      inFlight -= 1;
      return id;
    },
  });
  await harness.dispatch([mk("c1"), mk("c2"), mk("c3"), mk("c4")], {
    concurrency: 2,
    retry: { maxRetries: 0 },
  });
  assert.ok(peak <= 2, `并发峰值 ${peak} 超过上限 2`);
  assert.ok(peak >= 2, `并发峰值 ${peak} 低于 2，调度未真正并行`);

  // 5. 重复任务 id 报错
  await assert.rejects(
    harness.dispatch([
      { id: "dup", adapter: "function", exec: () => 1 },
      { id: "dup", adapter: "function", exec: () => 2 },
    ]),
    /重复的任务 id/
  );

  console.log("smoke：全部通过 ✓");
  console.log(`  - 批量成功汇总 / 重试成功路径 / 重试上限失败路径 / 并发上限（峰值 ${peak}）/ 重复 id 校验`);
}

main().catch((e) => {
  console.error("smoke 失败：", e);
  process.exit(1);
});