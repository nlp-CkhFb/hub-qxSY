import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import json
import re
import time
from pathlib import Path
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parents[2]  # d:\工作\vscode\nlp-study

base_model = "Qwen/Qwen1.5-1.8B-Chat"
# 直接加载 11/28 训练完毕的最终 checkpoint（F1≈0.84 那版）
# 注：checkpoint 目录里 optimizer/rng_state 等是训练附属文件，推理时会被 PeftModel 自动忽略
lora_path = "qwen_event_ckpt/checkpoint-2157"

# 加载前先检查 LoRA 权重是否存在，给出友好提示
if not os.path.isfile(os.path.join(lora_path, "adapter_config.json")) or \
   not os.path.isfile(os.path.join(lora_path, "adapter_model.safetensors")):
    raise FileNotFoundError(
        f"LoRA 权重不存在或损坏: {lora_path}\n"
        f"可用其中保留的 checkpoint：qwen_event_ckpt\\checkpoint-{1438} / {2157}"
    )

SYSTEM_PROMPT = """你是金融公告事件抽取专家。
输入一段金融公告文本，请完成事件抽取：
1.识别事件类型、事件触发词trigger;
2.识别该事件所有论元,每个论元包含role(角色名)和value(原文片段);
输出严格为JSON,不要多余解释，格式如下：
{
    "event_type":"xxx",
    "trigger":"xxx",
    "arguments": [{"role":"xxx","value":"xxx"},...]
}
如果没有对应论元,arguments为空数组[]。"""

tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
base = AutoModelForCausalLM.from_pretrained(
    base_model, device_map="auto", trust_remote_code=True
)
model = PeftModel.from_pretrained(base, lora_path)


def predict(text):
    """单条推理，返回模型生成文本。"""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"文本：{text}"}
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    outputs = model.generate(
        **inputs,
        max_new_tokens=400,
        temperature=0.1,
        top_p=0.9
    )
    res = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return res


def extract_json(text):
    """
    容错提取模型输出中的 JSON 对象。
    策略：先截 assistant 之后的内容，再用括号深度配对找完整 JSON。
    """
    text = re.sub(r'^```(?:json)?\s*', '', text.strip())
    text = re.sub(r'\s*```$', '', text)

    # 优先截 assistant 标记之后的内容（模型正确输出一定在这里）
    for marker in ["assistant\n", "assistant:\n", "assistant: ", "<|im_start|>assistant", "<|Assistant|>"]:
        idx = text.lower().rfind(marker.lower())
        if idx != -1:
            text = text[idx + len(marker):].strip()
            break

    try:
        obj = json.loads(text)
        if isinstance(obj, dict) and "event_type" in obj:
            return obj
    except json.JSONDecodeError:
        pass

    def _bracket_match(s):
        """用括号深度配对找第一个完整的顶层 JSON 对象（正确处理嵌套）。"""
        start = s.find('{')
        if start == -1:
            return None
        depth = 0
        for i in range(start, len(s)):
            if s[i] == '{':
                depth += 1
            elif s[i] == '}':
                depth -= 1
                if depth == 0:
                    return s[start:i + 1]
        return None

    candidate = _bracket_match(text)
    if candidate:
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict) and "event_type" in obj:
                return obj
        except json.JSONDecodeError:
            pass

    fixed = candidate.replace("'", '"') if candidate else text.replace("'", '"')
    try:
        obj = json.loads(fixed)
        if isinstance(obj, dict) and "event_type" in obj:
            return obj
    except json.JSONDecodeError:
        pass

    return None


def normalize_event(data):
    """
    将解析后的 JSON 统一成标准格式：
    {
        "event_type": str,
        "trigger": str,
        "arguments": set of (role, value) tuples
    }
    解析失败返回 None。
    """
    if not isinstance(data, dict):
        return None

    event_type = data.get("event_type", "") or ""
    trigger = data.get("trigger", "") or ""
    arguments_raw = data.get("arguments", []) or []

    if not isinstance(event_type, str) or not isinstance(trigger, str):
        return None

    args = set()
    for arg in arguments_raw:
        if isinstance(arg, dict):
            role = arg.get("role", "") or ""
            value = arg.get("value", "") or ""
            if role and value:
                if isinstance(value, list):
                    value = ", ".join(str(v) for v in value)
                if isinstance(role, list):
                    role = ", ".join(str(v) for v in role)
                role = str(role).strip()
                value = str(value).strip()
                if role and value:
                    args.add((role, value))

    return {
        "event_type": event_type.strip(),
        "trigger": trigger.strip(),
        "arguments": args,
    }


def compute_metrics(gold_list, pred_list):
    """
    计算事件抽取三级指标：
      - Trigger: 触发词精确匹配
      - Argument: (role, value) 论元精确匹配
      - Event: 整个事件 (event_type, trigger, arguments) 完全匹配
    gold_list / pred_list 都是 normalize_event 后的 dict 列表。
    """

    def _has_event(e):
        """判断事件 dict 是否包含有效事件（event_type 非空）。"""
        return bool(e and e.get("event_type"))

    # ── Trigger 级（每条样本恰好贡献一个计数）────────────────────────────────
    tp_trigger = fp_trigger = fn_trigger = 0
    for gold, pred in zip(gold_list, pred_list):
        g_t = gold["trigger"] if gold else ""
        p_t = pred["trigger"] if pred else ""
        if g_t == p_t:
            if g_t:              # 都有且相同 → TP
                tp_trigger += 1
            # 都空 → TN，不计
        elif not g_t:            # gold 空，pred 有 → FP
            fp_trigger += 1
        elif not p_t:            # gold 有，pred 空 → FN
            fn_trigger += 1
        else:                    # 都有但不同 → FN（gold 的没被正确识别）
            fn_trigger += 1

    # ── Argument 级 ─────────────────────────────────────────────────────────
    tp_arg = fp_arg = fn_arg = 0
    for gold, pred in zip(gold_list, pred_list):
        g_args = gold["arguments"] if gold else set()
        p_args = pred["arguments"] if pred else set()
        tp_arg += len(g_args & p_args)
        fp_arg += len(p_args - g_args)
        fn_arg += len(g_args - p_args)

    # ── Event 级（完全匹配）─────────────────────────────────────────────────
    # 有事件 = event_type 非空；空事件不参与 FP 计数
    tp_event = fp_event = fn_event = 0
    for gold, pred in zip(gold_list, pred_list):
        g_has = _has_event(gold)
        p_has = _has_event(pred)

        if not g_has and not p_has:
            continue
        if g_has and not p_has:
            fn_event += 1
            continue
        if not g_has and p_has:
            fp_event += 1
            continue

        g_key = (gold["event_type"], gold["trigger"], frozenset(gold["arguments"]))
        p_key = (pred["event_type"], pred["trigger"], frozenset(pred["arguments"]))
        if g_key == p_key:
            tp_event += 1
        else:
            fn_event += 1

    def prf(tp, fp, fn):
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        return precision, recall, f1

    p_t, r_t, f1_t = prf(tp_trigger, fp_trigger, fn_trigger)
    p_a, r_a, f1_a = prf(tp_arg, fp_arg, fn_arg)
    p_e, r_e, f1_e = prf(tp_event, fp_event, fn_event)

    return {
        "trigger": {"tp": tp_trigger, "fp": fp_trigger, "fn": fn_trigger,
                     "precision": p_t, "recall": r_t, "f1": f1_t},
        "argument": {"tp": tp_arg, "fp": fp_arg, "fn": fn_arg,
                      "precision": p_a, "recall": r_a, "f1": f1_a},
        "event": {"tp": tp_event, "fp": fp_event, "fn": fn_event,
                   "precision": p_e, "recall": r_e, "f1": f1_e},
    }


def evaluate(dev_path="./dev_extract.jsonl", max_samples=None):
    """
    加载验证集，逐条推理，计算评测指标并打印。
    """
    dev_file = Path(dev_path)
    if not dev_file.is_absolute():
        dev_file = BASE_DIR / dev_file
    if not dev_file.exists():
        raise FileNotFoundError(f"验证集不存在: {dev_file}")

    # 读取验证集
    rows = []
    with open(dev_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    if max_samples:
        rows = rows[:max_samples]

    print(f"加载验证集: {dev_file}，共 {len(rows)} 条样本\n")

    gold_events = []
    pred_events = []
    json_ok_count = 0
    t0 = time.time()

    for i, row in enumerate(rows, 1):
        messages = row["messages"]
        user_content = messages[1]["content"]  # "文本：xxx"
        gold_json_str = messages[2]["content"]  # assistant 的金标 JSON 字符串
        text = user_content.replace("文本：", "").strip()

        # 金标解析
        gold_raw = extract_json(gold_json_str)
        gold_event = normalize_event(gold_raw)

        # 模型推理 + 解析
        raw_output = predict(text)
        pred_raw = extract_json(raw_output)
        pred_event = normalize_event(pred_raw)

        gold_events.append(gold_event)
        pred_events.append(pred_event)

        if pred_raw is not None:
            json_ok_count += 1

        if i % 50 == 0 or i == len(rows):
            elapsed = time.time() - t0
            print(f"  [{i:4d}/{len(rows)}] JSON合法 {json_ok_count} 条 | "
                  f"已耗时 {elapsed:.1f}s | 平均 {elapsed / i:.2f}s/条")

    # ── 计算并打印指标 ────────────────────────────────────────────────────
    metrics = compute_metrics(gold_events, pred_events)

    print("\n" + "=" * 60)
    print(f"评测结果（验证集 {len(rows)} 条）")
    print("=" * 60)
    print(f"  JSON 合法率: {json_ok_count}/{len(rows)} "
          f"({100 * json_ok_count / len(rows):.1f}%)")
    print(f"  总耗时: {time.time() - t0:.1f}s")
    print("-" * 60)
    for name in ("trigger", "argument", "event"):
        m = metrics[name]
        print(f"  {name:<10} P={m['precision']:.4f}  "
              f"R={m['recall']:.4f}  F1={m['f1']:.4f}  "
              f"(tp={m['tp']}, fp={m['fp']}, fn={m['fn']})")
    print("=" * 60)

    # 保存指标到文件
    out_path = BASE_DIR / "eval_metrics_qwen_sft.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"\n指标已保存 → {out_path.resolve()}")

    return metrics


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Qwen SFT 事件抽取评测")
    parser.add_argument("--mode", choices=["predict", "eval"], default="eval",
                        help="predict: 单条预测; eval: 验证集评测 (默认 eval)")
    parser.add_argument("--text", type=str,
                        default="众安集团发布公告，于2019年10月15日，公司耗资94.56万港元回购380.5万股，回购价格每股0.248-0.249港元。",
                        help="单条预测时的输入文本")
    parser.add_argument("--dev", type=str, default="./dev_extract.jsonl",
                        help="验证集路径 (默认 ./dev_extract.jsonl)")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="评测最大样本数 (默认全量)")
    args = parser.parse_args()

    if args.mode == "predict":
        out = predict(args.text)
        print("\n模型输出:")
        print(out)
        # 额外尝试解析并格式化
        parsed = extract_json(out)
        if parsed:
            print("\n解析后 JSON:")
            print(json.dumps(parsed, ensure_ascii=False, indent=2))
        else:
            print("\n⚠️ 输出解析失败")
    else:
        evaluate(dev_path=args.dev, max_samples=args.max_samples)