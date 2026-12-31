/**
 * 类型契约（类型参考；在具备 tsc 的环境中也可直接编译校验）。
 * 运行实现为 src/ 下的 JS 模块：本交付环境无 tsc 且 npm 安装被禁用，
 * 因此以 JS 为运行版本，此文件与 docs/API.md 共同给出类型约定。
 */

/** 适配器类型：function=回调，process=Node 子进程脚本，llm=LLM 适配器。 */
export type AdapterKind = "function" | "process" | "llm";

export interface RetryConfig {
  /** 额外重试次数（0 = 不重试；总计最多 maxRetries+1 次尝试） */
  maxRetries: number;
  /** 第一次重试前的等待时长（ms） */
  baseDelayMs: number;
  /** 退避上限（ms）；delay(k) = min(baseDelayMs * factor^k, maxDelayMs) */
  maxDelayMs: number;
  /** 指数因子（>= 1） */
  factor: number;
}

export interface DispatchConfig {
  /** 同时在飞的子任务上限 */
  concurrency: number;
  /** 单次尝试默认超时（ms）；任务可用 task.timeoutMs 覆盖 */
  timeoutMs: number;
  retry: RetryConfig;
}

export interface SubagentTask {
  /** 全局唯一任务 id（复用会被拒绝） */
  id: string;
  adapter: AdapterKind;
  /** adapter=function 时的回调；返回 { ok:false, error? } 或抛错即失败 */
  exec?: (payload: any) => any;
  /** adapter=process 时的脚本路径（Node 脚本，随子进程的第一个参数传入） */
  script?: string;
  /** LLM 模型名（仅 llm 适配器读取） */
  model?: string;
  /** 传给子 agent 的数据 */
  payload?: any;
  /** 单次尝试超时覆盖（ms） */
  timeoutMs?: number;
  /** 单任务重试配置覆盖 */
  retry?: RetryConfig;
}

export interface AttemptRecord {
  attempt: number; // 1-based
  startedAt: string; // ISO 8601
  finishedAt: string; // ISO 8601
  ok: boolean;
  output?: any;
  error?: string;
  durationMs: number;
}

export interface SubagentResult {
  id: string;
  status: "success" | "failure";
  attempts: AttemptRecord[];
  retries: number; // = attempts.length - 1
  durationMs: number; // 首次尝试开始到最后一次尝试结束
  output?: any; // 最终成功输出
  error?: string; // 最终失败原因
}

export interface SummaryFailure {
  id: string;
  error: string;
  retries: number;
  attempts: AttemptRecord[];
}

/** 结构化汇总：dispatch() 的返回值。 */
export interface Summary {
  total: number;
  succeeded: number;
  failed: number;
  attemptsTotal: number;
  retriesTotal: number;
  totalDurationMs: number;
  byId: Map<string, SubagentResult>;
  succeededIds: string[];
  failedIds: string[];
  failures: SummaryFailure[];
}

export interface DispatchEvents {
  onTaskStart?: (id: string, attempt: number) => void;
  onTaskEnd?: (result: SubagentResult) => void;
}

/** LLM 适配器接口：真实实现见 docs/API.md「扩展：接入真实 LLM」。 */
export interface LlmAdapter {
  run(task: SubagentTask, context: DispatchConfig): Promise<any>;
}

export interface Harness {
  dispatch(
    tasks: SubagentTask[],
    overrides?: Partial<DispatchConfig>,
    events?: DispatchEvents
  ): Promise<Summary>;
  getConfig(): DispatchConfig;
  setLlmAdapter(adapter: LlmAdapter): void;
}

export function create(
  userConfig?: Partial<DispatchConfig> & { llmAdapter?: LlmAdapter }
): Harness;