import re
import json
from transformers import TrainerCallback
import torch

def safe_parse_json(s: str):
    try:
        pat = re.compile(r"```json\s*(.*?)\s*```", re.DOTALL)
        m = pat.search(s)
        if m:
            return json.loads(m.group(1))
        return json.loads(s)
    except Exception:
        return None

def get_spans_from_sample(obj):
    spans = set()
    if not isinstance(obj, dict):
        return spans
    event_type = obj.get("event_type", "")
    trigger = obj.get("trigger", "")
    spans.add(("event_type", event_type))
    spans.add(("trigger", trigger))
    for arg in obj.get("arguments", []):
        r = arg.get("role", "")
        v = arg.get("value", "")
        spans.add(("arg", r, v))
    return spans

def calc_metrics(gold_list, pred_list):
    tp = 0
    gold_all = 0
    pred_all = 0
    correct_sample = 0
    total_sample = len(gold_list)

    for g, p in zip(gold_list, pred_list):
        g_spans = get_spans_from_sample(g)
        p_spans = get_spans_from_sample(p)
        tp += len(g_spans & p_spans)
        gold_all += len(g_spans)
        pred_all += len(p_spans)

        # 样本级Acc：span集合完全相等才算正确
        if g_spans == p_spans:
            correct_sample += 1

    if pred_all == 0 or gold_all == 0:
        p = r = f1 = 0.0
    else:
        p = tp / pred_all
        r = tp / gold_all
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    sample_acc = correct_sample / total_sample if total_sample > 0 else 0.0

    return {
        "precision": p,
        "recall": r,
        "f1": f1,
        "sample_accuracy": sample_acc
    }

class EvalF1Callback(TrainerCallback):
    def __init__(self, val_raw_ds, tokenizer, prompt_template, max_new_tokens=256):
        self.val_raw_ds = val_raw_ds
        self.tokenizer = tokenizer
        self.prompt_template = prompt_template
        self.max_new_tokens = max_new_tokens

    def on_evaluate(self, args, state, control, model, **kwargs):
        golds = []
        preds = []
        for row in self.val_raw_ds:
            msg_list = row["messages"]
            user_content = [m["content"] for m in msg_list if m["role"] == "user"][0]
            gold_ans = [m["content"] for m in msg_list if m["role"] == "assistant"][0]
            gold_obj = safe_parse_json(gold_ans)
            golds.append(gold_obj)

            prompt = self.prompt_template.format(user=user_content)
            inputs = self.tokenizer(prompt, return_tensors="pt").to("cuda")
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
            pred_text = self.tokenizer.decode(out[0], skip_special_tokens=True)
            pred_obj = safe_parse_json(pred_text)
            preds.append(pred_obj)

        metric = calc_metrics(golds, preds)
        print(f"\n===== Epoch {state.epoch:.2f} Eval Metrics =====")
        print(f"Precision: {metric['precision']:.4f} | Recall: {metric['recall']:.4f} | F1: {metric['f1']:.4f} | SampleAcc: {metric['sample_accuracy']:.4f}")
        state.log_history.append({
            "eval_precision": metric["precision"],
            "eval_recall": metric["recall"],
            "eval_f1": metric["f1"],
            "eval_sample_acc": metric["sample_accuracy"],
            "epoch": state.epoch
        })
# ========= 模板（这里是关键修复） =========
SYSTEM_PROMPT = """你是金融公告事件抽取专家。
输入一段金融公告文本，请完成事件抽取：
1.识别事件类型、事件触发词trigger;
2.识别该事件所有论元,每个论元包含role(角色名)和value(原文片段);
输出严格为JSON,不要多余解释,格式如下:
{{
    "event_type":"xxx",
    "trigger":"xxx",
    "arguments": [{{"role":"xxx","value":"xxx"}},...]
}}
如果没有对应论元,arguments为空数组[]。
"""
prompt_template = f"{SYSTEM_PROMPT}User: {{user}}\nAssistant: "