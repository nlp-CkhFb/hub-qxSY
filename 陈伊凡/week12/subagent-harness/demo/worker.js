"use strict";

/**
 * ProcessAdapter 演示用的子进程脚本。
 * 遵循适配器约定（见 src/adapters/process.js）：
 *   stdin  ← payload JSON
 *   stdout = 结果文本（合法 JSON 会被解析为结构化输出）
 *   stderr = 失败原因；退出码 0 成功 / 非 0 失败
 */

let raw = "";
process.stdin.on("data", (d) => {
  raw += d;
});
process.stdin.on("end", () => {
  try {
    const payload = JSON.parse(raw || "{}");
    if (payload.boom) {
      console.error(`worker(pid=${process.pid}) 收到 boom，拒绝处理`);
      process.exit(1);
    }
    const n = Number(payload.n || 0);
    const result = {
      worker: process.pid,
      input: payload,
      doubled: n * 2,
      kind: payload.kind || "process-worker",
      at: new Date().toISOString(),
    };
    console.log(JSON.stringify(result));
    process.exit(0);
  } catch (e) {
    console.error(`worker 解析失败：${e.message}`);
    process.exit(1);
  }
});