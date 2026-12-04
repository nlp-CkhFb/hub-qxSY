import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import json
import re
import time
from typing import Any, cast
import torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parents[2]

base_model = "deepseek-ai/deepseek-llm-7b-chat"

SYSTEM_PROMPT = """你是金融公告事件抽取专家。
输入一段金融公告文本，请完成事件抽取：
1.识别事件类型、事件触发词trigger;
2.识别该事件所有论元,每个论元包含role(角色名)和value(原文片段);
3.输出严格为JSON,不要多余解释，格式如下：
{
    "event_type":"xxx",
    "trigger":"xxx",
    "arguments": [{"role":"xxx","value":"xxx"},...]
}
如果没有对应论元,arguments为空数组[]。"""


_tokenizer = None
_model = None
_input_device = None


def _load_model():
    """延迟加载 deepseek-llm-7b-chat 基座模型，GPU-only 4-bit NF4 量化。"""
    global _tokenizer, _model, _input_device

    assert torch.cuda.is_available(), "需要 CUDA GPU 才能运行"

    from transformers import BitsAndBytesConfig
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    print(f"加载 tokenizer: {base_model} ...")
    _tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if _tokenizer.pad_token_id is None:
        _tokenizer.pad_token = _tokenizer.eos_token
        print(f"  pad_token 未设置，已自动设为 eos_token: {_tokenizer.pad_token!r}")

    print(f"加载模型: {base_model}（4-bit NF4 → auto device）...")
    try:
        _model = AutoModelForCausalLM.from_pretrained(
            base_model,
            trust_remote_code=True,
            low_cpu_mem_usage=True,
            device_map="auto",
            quantization_config=bnb_cfg,
        )
    except OSError as e:
        if "1455" in str(e) or "页面文件" in str(e):
            print("\n❌ Windows 物理内存不足（os error 1455）")
            print("  这是系统问题，不是代码 bug")
            print("  → 关掉浏览器/其他 Python 进程腾出物理 RAM，或重启电脑")
        raise

    _model.eval()
    _input_device = "cuda"
    print(f"✅ 加载完毕，推理设备: auto (以 cuda 为主)\n")


def predict(text):
    """单条推理，返回模型生成文本。"""
    global _tokenizer, _model
    if _tokenizer is None or _model is None:
        _load_model()
    tokenizer = _tokenizer
    model: Any = _model
    assert tokenizer is not None and model is not None

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"文本：{text}"}
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(_input_device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=400,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    res = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return res


def extract_json(text):
    """
    容错提取模型输出中的 JSON 对象。
    deepseek 会复现整个 prompt（含 SYSTEM_PROMPT 里的 JSON 模板），
    所以必须从后往前截取最后一个 Assistant 标记之后的内容，
    再在其中找最后一个完整的 {...}。
    """
    text = re.sub(r'^```(?:json)?\s*', '', text.strip())
    text = re.sub(r'\s*```$', '', text)

    assistant_pattern = re.compile(
        r'(?:assistant\s*[:：]|<\|im_start\|>\s*assistant|<\|assistant\|>)',
        re.IGNORECASE,
    )
    matches = list(assistant_pattern.finditer(text))
    if matches:
        last_match = matches[-1]
        text = text[last_match.end():].strip()

    def _bracket_match_last(s):
        start = s.rfind('{')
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

    try:
        obj = json.loads(text)
        if isinstance(obj, dict) and "event_type" in obj:
            return obj
    except json.JSONDecodeError:
        pass

    candidate = _bracket_match_last(text)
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

    tp_trigger = fp_trigger = fn_trigger = 0
    for gold, pred in zip(gold_list, pred_list):
        g_t = gold["trigger"] if gold else ""
        p_t = pred["trigger"] if pred else ""
        if g_t == p_t:
            if g_t:
                tp_trigger += 1
        elif not g_t:
            fp_trigger += 1
        elif not p_t:
            fn_trigger += 1
        else:
            fn_trigger += 1

    tp_arg = fp_arg = fn_arg = 0
    for gold, pred in zip(gold_list, pred_list):
        g_args = gold["arguments"] if gold else set()
        p_args = pred["arguments"] if pred else set()
        tp_arg += len(g_args & p_args)
        fp_arg += len(p_args - g_args)
        fn_arg += len(g_args - p_args)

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
        dev_file = PROJECT_ROOT/ "week07" / "llm_sft" / dev_file
    if not dev_file.exists():
        raise FileNotFoundError(f"验证集不存在: {dev_file}")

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
        user_content = messages[1]["content"]
        gold_json_str = messages[2]["content"]
        text = user_content.replace("文本：", "").strip()

        gold_raw = extract_json(gold_json_str)
        gold_event = normalize_event(gold_raw)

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

    out_path = BASE_DIR / "eval_metrics_deepseek.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"\n指标已保存 → {out_path.resolve()}")

    return metrics


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="DeepSeek 基座模型事件抽取评测")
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
        parsed = extract_json(out)
        if parsed:
            print("\n解析后 JSON:")
            print(json.dumps(parsed, ensure_ascii=False, indent=2))
        else:
            print("\n⚠️ 输出解析失败")
    else:
        evaluate(dev_path=args.dev, max_samples=args.max_samples)