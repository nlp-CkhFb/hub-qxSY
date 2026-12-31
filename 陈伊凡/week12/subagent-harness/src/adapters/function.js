"use strict";

/**
 * FunctionAdapter —— 把任务描述符里的 exec 回调当作子 agent 的执行体。
 *
 * exec 返回约定：
 *   - 返回任意值 / Promise<任意值>            → 成功（返回值即结构化输出）
 *   - 返回 { ok: false, error: "原因" }       → 失败（error 为原因）
 *   - 抛错 / Promise reject                   → 失败
 */

function withTimeout(promise, ms, label) {
  return new Promise((resolve, reject) => {
    let done = false;
    const timer = setTimeout(() => {
      if (done) return;
      done = true;
      reject(new Error(`${label} 超时（${ms}ms）`));
    }, ms);
    promise.then(
      (v) => {
        if (!done) {
          done = true;
          clearTimeout(timer);
          resolve(v);
        }
      },
      (e) => {
        if (!done) {
          done = true;
          clearTimeout(timer);
          reject(e);
        }
      }
    );
  });
}

async function run(task, context) {
  const timeoutMs = task.timeoutMs || context.timeoutMs;
  const invoke = Promise.resolve().then(() => task.exec(task.payload));
  const output = await withTimeout(invoke, timeoutMs, `task(${task.id})`);
  if (output && output.ok === false) {
    throw new Error(output.error || `task(${task.id}) 返回 { ok:false }`);
  }
  return output;
}

module.exports = { run };