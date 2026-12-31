"use strict";

/**
 * 子 agent 派发 Harness —— 门面入口。
 *
 *   const { create, SimulatedLlmAdapter } = require("./src/harness.js");
 *   const harness = create({ llmAdapter: new SimulatedLlmAdapter() });
 *   const summary = await harness.dispatch(tasks, {
 *     concurrency: 4,
 *     retry: { maxRetries: 2, baseDelayMs: 200, maxDelayMs: 4000, factor: 2 },
 *   }, { onTaskStart: (id, n) => {}, onTaskEnd: (r) => {} });
 *
 * 内置适配器：
 *   - function：exec 回调（见 adapters/function.js 返回约定）
 *   - process ：Node 子进程脚本（见 adapters/process.js 的 stdin/stdout 约定）
 *   - llm     ：LLM 适配器，默认 SimulatedLlmAdapter，可用 create({ llmAdapter }) 注入真实实现
 */

const { DEFAULT_CONFIG, assertTask, normalizeConfig } = require("./types.js");
const { Scheduler } = require("./scheduler.js");
const { Aggregator } = require("./aggregator.js");
const functionAdapter = require("./adapters/function.js");
const processAdapter = require("./adapters/process.js");
const { SimulatedLlmAdapter } = require("./adapters/llm.js");

function create(userConfig = {}) {
  const baseConfig = normalizeConfig(userConfig);
  let llm = userConfig.llmAdapter || new SimulatedLlmAdapter();
  if (!llm || typeof llm.run !== "function") {
    throw new TypeError("llmAdapter 必须实现 run(task, context)");
  }

  const adapters = {
    function: functionAdapter,
    process: processAdapter,
    llm: { run: (task, ctx) => llm.run(task, ctx) },
  };

  /**
   * 派发一批任务，返回 Promise<Summary>。
   * @param {Array<object>} tasks      任务描述符数组（见 docs/API.md）
   * @param {object} [overrides]       本次派发的配置覆盖（concurrency/timeoutMs/retry）
   * @param {object} [events]          onTaskStart / onTaskEnd 回调
   */
  function dispatch(tasks, overrides = {}, events = {}) {
    if (!Array.isArray(tasks)) {
      throw new TypeError("tasks 必须是数组");
    }
    tasks.forEach(assertTask);
    // 合并 create() 的基础配置与本次派发覆盖
    const merged = {
      ...baseConfig,
      ...overrides,
      retry: { ...baseConfig.retry, ...(overrides.retry || {}) },
    };
    const config = normalizeConfig(merged);
    const aggregator = new Aggregator();
    const startedAt = Date.now();
    const scheduler = new Scheduler({ config, aggregator, adapters, events });
    return scheduler.runAll(tasks).then(() => aggregator.summary(Date.now() - startedAt));
  }

  return {
    dispatch,
    /** 当前生效的基础配置（含默认值） */
    getConfig() {
      return { ...baseConfig, retry: { ...baseConfig.retry } };
    },
    /** 替换 LLM 适配器（例如注入真实 OpenAI 客户端） */
    setLlmAdapter(adapter) {
      if (!adapter || typeof adapter.run !== "function") {
        throw new TypeError("llmAdapter 必须实现 run(task, context)");
      }
      llm = adapter;
    },
  };
}

module.exports = { create, SimulatedLlmAdapter, DEFAULT_CONFIG };