"use strict";

/**
 * 并发调度器：固定并发上限的 worker 池。
 *
 * 职责：
 *   - 按提交顺序取出任务，任意时刻最多 concurrency 个任务在飞（in-flight）
 *   - 每个任务：循环执行尝试 → 失败按重试策略指数退避重试 → 产出 SubagentResult
 *   - 结果交给 Aggregator，同时触发 onTaskStart / onTaskEnd 事件
 *
 * 模型说明：worker 池而非“按并发数批量派发”，可让短任务快速腾出槽位，
 * 长任务不会阻塞队列尾部（同一并发上限下吞吐更高）。
 */

const { canRetry, computeDelay, sleep } = require("./retry.js");

const iso = (t) => new Date(t).toISOString();

class Scheduler {
  constructor({ config, aggregator, adapters, events }) {
    this.config = config;
    this.aggregator = aggregator;
    this.adapters = adapters;
    const ev = events || {};
    if (ev.onTaskStart && typeof ev.onTaskStart !== "function") {
      throw new TypeError("events.onTaskStart 必须是函数");
    }
    if (ev.onTaskEnd && typeof ev.onTaskEnd !== "function") {
      throw new TypeError("events.onTaskEnd 必须是函数");
    }
    this.events = ev;
    this._nextIndex = 0;
    this.inFlight = 0;
    this.maxInFlight = 0;
  }

  async runAll(tasks) {
    const workerCount = Math.max(0, Math.min(this.config.concurrency, tasks.length));
    if (workerCount === 0) return;
    const workers = [];
    for (let i = 0; i < workerCount; i++) {
      workers.push(this.worker(tasks));
    }
    await Promise.all(workers);
  }

  async worker(tasks) {
    while (true) {
      const idx = this._nextIndex;
      this._nextIndex += 1;
      if (idx >= tasks.length) return;
      const task = tasks[idx];
      this.inFlight += 1;
      this.maxInFlight = Math.max(this.maxInFlight, this.inFlight);
      try {
        const result = await this.runOne(task);
        this.aggregator.add(result);
        if (this.events.onTaskEnd) {
          this.events.onTaskEnd(result);
        }
      } finally {
        this.inFlight -= 1;
      }
    }
  }

  /** 执行单个任务（含重试），返回 SubagentResult。 */
  async runOne(task) {
    const retryPolicy = task.retry || this.config.retry;
    const attempts = [];
    const anchorStart = Date.now();
    let retriesUsed = 0;

    while (true) {
      const attemptNo = attempts.length + 1;
      if (this.events.onTaskStart) {
        this.events.onTaskStart(task.id, attemptNo);
      }

      const aStart = Date.now();
      let ok = false;
      let output;
      let error;
      try {
        const adapter = this.adapters[task.adapter];
        if (!adapter) {
          throw new Error(`未知 adapter：${task.adapter}`);
        }
        output = await adapter.run(task, this.config);
        ok = true;
      } catch (e) {
        error = e && e.message ? e.message : String(e);
      }
      const aEnd = Date.now();

      attempts.push({
        attempt: attemptNo,
        startedAt: iso(aStart),
        finishedAt: iso(aEnd),
        ok,
        output: ok ? output : undefined,
        error: ok ? undefined : error,
        durationMs: aEnd - aStart,
      });

      if (ok) break;
      if (!canRetry(retryPolicy, retriesUsed)) break;
      await sleep(computeDelay(retryPolicy, retriesUsed)); // 指数退避
      retriesUsed += 1;
    }

    const okFinal = attempts[attempts.length - 1].ok;
    return {
      id: task.id,
      status: okFinal ? "success" : "failure",
      attempts,
      retries: retriesUsed,
      durationMs: Date.now() - anchorStart,
      output: okFinal ? attempts[attempts.length - 1].output : undefined,
      error: okFinal ? undefined : attempts[attempts.length - 1].error,
    };
  }
}

module.exports = { Scheduler };