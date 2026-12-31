"use strict";

/**
 * 结果汇总：按提交顺序收集 SubagentResult，产出 Summary。
 */

class Aggregator {
  constructor() {
    this.byId = new Map();
    this.order = [];
  }

  add(result) {
    if (this.byId.has(result.id)) {
      throw new Error(`重复的任务 id：${result.id}`);
    }
    this.byId.set(result.id, result);
    this.order.push(result.id);
  }

  /** 汇总统计；totalDurationMs 传入整批派发耗时。 */
  summary(totalDurationMs) {
    const list = this.order.map((id) => this.byId.get(id));
    const succeeded = list.filter((r) => r.status === "success");
    const failed = list.filter((r) => r.status === "failure");
    return {
      total: list.length,
      succeeded: succeeded.length,
      failed: failed.length,
      attemptsTotal: list.reduce((s, r) => s + r.attempts.length, 0),
      retriesTotal: list.reduce((s, r) => s + r.retries, 0),
      totalDurationMs,
      byId: this.byId,
      succeededIds: succeeded.map((r) => r.id),
      failedIds: failed.map((r) => r.id),
      failures: failed.map((r) => ({
        id: r.id,
        error: r.error,
        retries: r.retries,
        attempts: r.attempts,
      })),
    };
  }
}

module.exports = { Aggregator };