"use strict";

/**
 * ProcessAdapter —— 以 Node 子进程运行脚本作为子 agent。
 *
 * 约定（子进程脚本需遵循）：
 *   - payload 以 JSON 写入子进程 stdin（脚本从 stdin 读取，规避命令行长度限制）
 *   - 脚本向 stdout 输出结果文本；若为合法 JSON 则解析为结构化输出，否则为字符串
 *   - stderr 被视为失败原因；退出码非 0 → 该次尝试失败
 *   - 单次尝试超时（timeoutMs）会强杀子进程并判失败
 *
 * 环境提示：某些受限环境禁止创建管道 stdio（spawn 抛 EPERM），
 * 该适配器无法在其中运行；调用方可用 spawnPipeSupported() 预先探测并按需降级。
 */

const { spawn } = require("node:child_process");

/** 探测当前环境是否允许管道 stdio 的 spawn（受限沙箱下 spawn 会同步抛 EPERM）。 */
function spawnPipeSupported() {
  try {
    const child = spawn(process.execPath, ["-e", "0"]);
    child.unref();
    return true;
  } catch {
    return false;
  }
}

function run(task, context) {
  const timeoutMs = task.timeoutMs || context.timeoutMs;
  const script = task.script;
  return new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [script], {
      stdio: ["pipe", "pipe", "pipe"],
    });
    let stdout = "";
    let stderr = "";
    let settled = false;

    const timer = setTimeout(() => {
      if (settled) return;
      settled = true;
      try {
        child.kill();
      } catch {}
      reject(new Error(`task(${task.id}) 子进程超时（${timeoutMs}ms）`));
    }, timeoutMs);

    child.stdout.on("data", (d) => {
      stdout += d;
    });
    child.stderr.on("data", (d) => {
      stderr += d;
    });
    child.on("error", (err) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      reject(new Error(`task(${task.id}) 子进程出错：${err.message}`));
    });
    child.on("close", (code) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      if (code !== 0) {
        const reason = (stderr.trim() || "(无 stderr)").slice(0, 500);
        reject(new Error(`task(${task.id}) 子进程退出码 ${code}：${reason}`));
        return;
      }
      const text = stdout.trim();
      try {
        resolve(text ? JSON.parse(text) : "");
      } catch {
        resolve(text);
      }
    });

    try {
      child.stdin.write(JSON.stringify(task.payload ?? {}));
    } catch (e) {
      if (!settled) {
        settled = true;
        clearTimeout(timer);
        reject(new Error(`task(${task.id}) 无法写入 stdin：${e.message}`));
      }
      return;
    }
    child.stdin.end();
  });
}

module.exports = { run, spawnPipeSupported };