import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import json
import re
import time
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

BASE_DIR = Path(__file__).resolve().parent

base_model = "deepseek-ai/deepseek-llm-7b-chat"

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

# 加载前先检查 LoRA 权重是否存在，给出友好提示
# 与 train_deepseek_sft.py 的保存路径保持一致：
#   完整训练后 → deepseek_event_lora_final（save_model 产物）
#   中途 checkpoint → deepseek_event_ckpt/checkpoint-*（每 epoch 一个子目录）
def _find_adapter_dir():
    """
    查找可用的 LoRA 适配器目录。

    训练脚本有两种产出，均可能包含 adapter_config.json：
      - deepseek_event_lora_final：完整训练后由 trainer.save_model() 保存的最终产物
      - deepseek_event_ckpt/checkpoint-N：每轮 epoch 结束时自动保存的中间检查点
    因此这里不仅要检查根目录，还要用 os.walk() 递归搜索子树中的
    checkpoint-* 子目录，返回第一个命中 adapter_config.json 的目录；
    两种产物都不存在时返回 None，交由调用方给出友好报错。
    """
    for root in ("deepseek_event_lora_final", "deepseek_event_ckpt"):
        # 根目录本身不存在（未训练或产物被移动/删除），跳过
        if not os.path.isdir(root):
            continue
        # 递归扫描根目录下的所有子目录
        for dirpath, dirnames, filenames in os.walk(root):
            if "adapter_config.json" in filenames:
                return dirpath
    return None


lora_path = _find_adapter_dir()
if lora_path is None:
    raise FileNotFoundError(
        f"未找到 LoRA 权重: deepseek_event_lora_final / deepseek_event_ckpt\n"
        f"请先运行训练脚本：python train_deepseek_sft.py"
    )

tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token

# 与 train_deepseek_sft.py 完全一致的 QLoRA 4bit 量化配置。
# 基座必须 4bit 加载：7B 全精度 fp16 在 8GB 显存装不下，
# device_map="auto" 会把部分权重 offload 到磁盘导致 ValueError。
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True
)

base = AutoModelForCausalLM.from_pretrained(
    base_model,
    quantization_config=bnb_config,
    device_map={"": 0},   # 强制整模型放在 GPU 0，避免 CPU offload
    trust_remote_code=True,
)
model = PeftModel.from_pretrained(base, lora_path)


def predict(text):
    """单条推理，返回模型生成文本。"""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"文本：{text}"}
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(
        **inputs,
        do_sample=True,          # 配合 temperature/top_p 使用
        max_new_tokens=400,
        temperature=0.1,
        top_p=0.9
    )
    res = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return res


def extract_json(text):
    """
    容错提取模型输出中的 JSON 对象。
    模型可能输出多余文字、代码块标记、截断，甚至复现整个 prompt(system/user 模板里的 JSON 示例)，
    这里尽量修复：优先取最后一个 Assistant 标记之后的最后一段 JSON。
    """
    # 去掉可能的 ```json ... ``` 包裹
    text = re.sub(r'^```(?:json)?\s*', '', text.strip())
    text = re.sub(r'\s*```$', '', text)

    # 尝试直接解析
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # 从最后一个 Assistant 标记之后取内容（deepseek chat 会复现 prompt 的前半段）
    for marker in ("Assistant:", "assistant\n", "assistant"):
        idx = text.rfind(marker)
        if idx >= 0:
            tail = text[idx + len(marker):]
            parsed = _extract_json_tail(tail)
            if parsed is not None:
                return parsed

    # 没有 Assistant 标记时，直接全文本查找 JSON 对象
    parsed = _extract_json_tail(text)
    if parsed is not None:
        return parsed

    # 最后尝试修复常见问题：单引号 → 双引号，再扫描 JSON 对象
    try:
        fixed = text.replace("'", '"')
        parsed = _extract_json_tail(fixed)
        if parsed is not None:
            return parsed
    except json.JSONDecodeError:
        pass

    return None


def _extract_json_tail(tail):
    """在片段里从头扫描，返回第一个可解析的 JSON 对象（避免取到模板示例）。"""
    depth = 0
    start = -1
    for i, ch in enumerate(tail):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start >= 0:
                candidate = tail[start:i + 1]
                try:
                    obj = json.loads(candidate)
                    if isinstance(obj, dict):
                        return obj
                except json.JSONDecodeError:
                    pass
                start = -1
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
                args.add((role.strip(), value.strip()))

    return {
        "event_type": event_type.strip(),
        "trigger": trigger.strip(),
        "arguments": args,
    }


def compute_metrics(gold_list, pred_list):
    """
    计算事件抽取三级指标 + 按事件类型的宏平均 F1：
      - Trigger: 触发词精确匹配
      - Argument: (role, value) 论元精确匹配
      - Event: 整个事件 (event_type, trigger, arguments) 完全匹配
      - type_macro_f1: 每种 event_type 的 event F1 宏平均
    与 predict_qwen_sft 口径保持一致，以便两模型结果可横向对比。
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

    # ── Event 级（完全匹配）+ 按类型统计 ──────────────────────────────────
    tp_event = fp_event = fn_event = 0
    per_type = {}
    for gold, pred in zip(gold_list, pred_list):
        g_has = _has_event(gold)
        p_has = _has_event(pred)

        g_type = gold["event_type"] if g_has else ""
        p_type = pred["event_type"] if p_has else ""

        # 都无事件 → 不计，也不产生类型分组
        if not g_has and not p_has:
            continue
        # 归组：FN 归属金标类型（gold），FP/TN 归属预测类型（pred）
        group_key = g_type or p_type
        item = per_type.setdefault(group_key, {"tp": 0, "fp": 0, "fn": 0})

        if g_has and not p_has:      # gold 有事件，pred 漏报 → FN
            fn_event += 1
            item["fn"] += 1
            continue
        if not g_has and p_has:      # gold 无事件，pred 误报 → FP
            fp_event += 1
            item["fp"] += 1
            continue

        g_key = (gold["event_type"], gold["trigger"], frozenset(gold["arguments"]))
        p_key = (pred["event_type"], pred["trigger"], frozenset(pred["arguments"]))
        if g_key == p_key:           # 完全匹配 → TP
            tp_event += 1
            item["tp"] += 1
        else:                        # 不完全匹配 → FN（金标事件未正确识别）
            fn_event += 1
            item["fn"] += 1

    def prf(tp, fp, fn):
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        return precision, recall, f1

    p_t, r_t, f1_t = prf(tp_trigger, fp_trigger, fn_trigger)
    p_a, r_a, f1_a = prf(tp_arg, fp_arg, fn_arg)
    p_e, r_e, f1_e = prf(tp_event, fp_event, fn_event)

    # 按事件类型宏平均
    type_f1s = []
    type_details = {}
    for t, c in sorted(per_type.items()):
        p, r, f = prf(c["tp"], c["fp"], c["fn"])
        type_f1s.append(f)
        type_details[t] = {"precision": p, "recall": r, "f1": f,
                           "tp": c["tp"], "fp": c["fp"], "fn": c["fn"]}
    type_macro_f1 = sum(type_f1s) / len(type_f1s) if type_f1s else 0.0

    return {
        "trigger": {"tp": tp_trigger, "fp": fp_trigger, "fn": fn_trigger,
                     "precision": p_t, "recall": r_t, "f1": f1_t},
        "argument": {"tp": tp_arg, "fp": fp_arg, "fn": fn_arg,
                      "precision": p_a, "recall": r_a, "f1": f1_a},
        "event": {"tp": tp_event, "fp": fp_event, "fn": fn_event,
                   "precision": p_e, "recall": r_e, "f1": f1_e},
        "type_macro_f1": type_macro_f1,
        "per_type": type_details,
    }


def evaluate(dev_path="./dev_extract.jsonl", max_samples=None):
    """
    加载验证集，逐条推理，计算全部评测指标并打印。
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
        t_row0 = time.time()
        raw_output = predict(text)
        t_row = time.time() - t_row0
        pred_raw = extract_json(raw_output)
        pred_event = normalize_event(pred_raw)

        gold_events.append(gold_event)
        pred_events.append(pred_event)

        if pred_raw is not None:
            json_ok_count += 1

        if i % 50 == 0 or i == len(rows) or i == 1:
            elapsed = time.time() - t0
            print(f"  [{i:4d}/{len(rows)}] JSON合法 {json_ok_count} 条 | "
                  f"本条 {t_row:.1f}s | 已耗时 {elapsed:.1f}s | "
                  f"平均 {elapsed / i:.2f}s/条", flush=True)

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
    print(f"  type_macro_f1 = {metrics['type_macro_f1']:.4f}（按事件类型宏平均）")
    print("=" * 60)

    # 各事件类型的 F1 明细
    print("\n  各事件类型 F1:")
    for t, m in metrics["per_type"].items():
        print(f"    {t:<10} P={m['precision']:.3f} R={m['recall']:.3f} "
              f"F1={m['f1']:.3f} (tp={m['tp']}, fp={m['fp']}, fn={m['fn']})")

    # 保存指标到文件
    out_path = BASE_DIR / "eval_metrics_deepseek_sft.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"\n指标已保存 → {out_path.resolve()}")

    return metrics


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="DeepSeek SFT 事件抽取评测")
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