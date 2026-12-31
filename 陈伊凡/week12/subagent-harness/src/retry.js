"use strict";

/**
 * 重试策略：指数退避。
 * 第 k 次重试（k 从 0 开始）的等待时长：
 *   delay(k) = min(baseDelayMs * factor^k, maxDelayMs)
 */

function computeDelay(policy, retryIndex) {
  const raw = policy.baseDelayMs * Math.pow(policy.factor, retryIndex);
  return Math.min(raw, policy.maxDelayMs);
}

/** retriesUsed 为已消耗的重试次数；小于 maxRetries 时允许再重试一次。 */
function canRetry(policy, retriesUsed) {
  return retriesUsed < policy.maxRetries;
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

module.exports = { computeDelay, canRetry, sleep };