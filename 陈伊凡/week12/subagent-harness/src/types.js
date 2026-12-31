"use strict";

/**
 * 运行时校验与默认配置。
 * 类型契约见 src/types.ts（本环境无 tsc，运行实现为 JS，types.ts 作为类型参考）。
 */

const ADAPTERS = ["function", "process", "llm"];

const DEFAULT_CONFIG = {
  concurrency: 4,
  timeoutMs: 30000,
  retry: { maxRetries: 2, baseDelayMs: 200, maxDelayMs: 4000, factor: 2 },
};

/** 校验单个任务描述符；不合规直接抛出 TypeError。 */
function assertTask(task) {
  if (!task || typeof task.id !== "string" || task.id.length === 0) {
    throw new TypeError("task.id 必须是非空字符串");
  }
  if (!ADAPTERS.includes(task.adapter)) {
    throw new TypeError(
      `task(${task.id}).adapter 必须是 ${ADAPTERS.join("|")}，实际为 ${String(task.adapter)}`
    );
  }
  if (task.adapter === "function" && typeof task.exec !== "function") {
    throw new TypeError(`task(${task.id}) 使用 adapter=function 时必须提供 exec 回调`);
  }
  if (task.adapter === "process" && typeof task.script !== "string") {
    throw new TypeError(`task(${task.id}) 使用 adapter=process 时必须提供 script 路径`);
  }
}

function clampInt(value, lo, hi, dflt) {
  const n = value === undefined || value === null ? dflt : Number(value);
  if (!Number.isFinite(n)) return dflt;
  return Math.max(lo, Math.min(hi, Math.round(n)));
}

function clampNum(value, lo, hi, dflt) {
  const n = value === undefined || value === null ? dflt : Number(value);
  if (!Number.isFinite(n)) return dflt;
  return Math.max(lo, Math.min(hi, n));
}

function normalizeRetry(retry) {
  const r = retry || {};
  const baseDelayMs = clampNum(r.baseDelayMs, 0, 3600000, DEFAULT_CONFIG.retry.baseDelayMs);
  return {
    maxRetries: clampInt(r.maxRetries, 0, 100, DEFAULT_CONFIG.retry.maxRetries),
    baseDelayMs,
    maxDelayMs: clampNum(r.maxDelayMs, baseDelayMs, 3600000, DEFAULT_CONFIG.retry.maxDelayMs),
    factor: clampNum(r.factor, 1, 100, DEFAULT_CONFIG.retry.factor),
  };
}

/** 合并默认值并校验取值范围（静默收敛到合法区间）。 */
function normalizeConfig(overrides) {
  const o = overrides || {};
  return {
    concurrency: clampInt(o.concurrency, 1, 1024, DEFAULT_CONFIG.concurrency),
    timeoutMs: clampNum(o.timeoutMs, 1, 86400000, DEFAULT_CONFIG.timeoutMs),
    retry: normalizeRetry(o.retry),
  };
}

module.exports = { ADAPTERS, DEFAULT_CONFIG, assertTask, normalizeConfig };