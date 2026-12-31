"use strict";

/**
 * LLM 适配器。
 *
 * 接口约定（真实实现需遵守，见 docs/API.md「扩展：接入真实 LLM」）：
 *   { run(task, context): Promise<any> }
 *   - task.payload 为发给模型的输入（字符串或结构化数据）
 *   - 返回结构化输出；抛错视为该次尝试失败（调度器会按重试策略重试）
 *   - context 为当前派发配置（timeoutMs 等）
 *
 * 本包内置 SimulatedLlmAdapter（确定性、无网络依赖），供离线演示与测试。
 */

/** 内置模拟 LLM 适配器：确定性返回结构化结果，可按任务 id 模拟前 N 次失败。 */
class SimulatedLlmAdapter {
  /**
   * @param {object} [opts]
   * @param {number} [opts.latencyMs=30]           每次“推理”模拟耗时（ms）
   * @param {Record<string, number>} [opts.failFirstTimes] 任务 id → 前几次调用必定失败
   * @param {Record<string, string>} [opts.answers]          任务 id → 覆写返回文本
   */
  constructor(opts) {
    const o = opts || {};
    this.latencyMs = o.latencyMs ?? 30;
    this.failFirstTimes = o.failFirstTimes || {};
    this.answers = o.answers || {};
    this.counts = {};
  }

  async run(task) {
    const callNo = (this.counts[task.id] = (this.counts[task.id] || 0) + 1);
    const failFirst = this.failFirstTimes[task.id] || 0;
    if (callNo <= failFirst) {
      throw new Error(`[模拟LLM] ${task.id} 第 ${callNo} 次调用失败（failFirstTimes=${failFirst}）`);
    }
    await new Promise((r) => setTimeout(r, this.latencyMs));
    const text =
      typeof task.payload === "string"
        ? task.payload
        : JSON.stringify(task.payload ?? {});
    return {
      model: task.model || "simulated-v1",
      text: this.answers[task.id] || `[模拟LLM] 收到：${text}`,
      tokens: text.length,
      simulated: true,
      call: callNo,
    };
  }
}

module.exports = { SimulatedLlmAdapter };