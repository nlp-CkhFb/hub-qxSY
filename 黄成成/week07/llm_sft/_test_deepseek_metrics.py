# -*- coding: utf-8 -*-
"""
用 AST 抽取 predict_deepseek_sft.py 的真实函数体做单元测试，
避免触发模型加载 / LoRA 检查。验证修复后的 compute_metrics 与 extract_json。
"""
import ast
import json
import re
from pathlib import Path

SRC = Path(r"D:\工作\vscode\nlp-study\黄成成\week07\llm_sft\predict_deepseek_sft.py")
tree = ast.parse(SRC.read_text(encoding="utf-8"))

func_names = {"extract_json", "_extract_json_tail", "normalize_event", "compute_metrics"}
ns = {"json": json, "re": re}
for node in tree.body:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in func_names:
        code = compile(ast.Module(body=[node], type_ignores=[]), SRC.name, "exec")
        exec(code, ns)

extract_json = ns["extract_json"]
normalize_event = ns["normalize_event"]
compute_metrics = ns["compute_metrics"]


def build(event_type="", trigger="", args=None):
    a = set((r, v) for r, v in (args or []))
    return {"event_type": event_type, "trigger": trigger, "arguments": a}


fails = []

# ============ A. extract_json 测试 ============
cases_a = [
    # (输入, 期望, 描述)
    ('{"event_type":"股份回购","trigger":"回购"}',
     {"event_type": "股份回购", "trigger": "回购"}, "干净 JSON"),
    ('```json\n{"event_type":"a","trigger":"b"}\n```',
     {"event_type": "a", "trigger": "b"}, "```json 包裹"),
    ("{'event_type':'a','trigger':'b'}",
     {"event_type": "a", "trigger": "b"}, "单引号修复"),
    # deepseek 复现 prompt：模板 JSON 在前，真实输出在后
    ("你是金融公告事件抽取专家。\n输出格式如下：\n"
     '{"event_type":"xxx","trigger":"xxx","arguments":[]}\n'
     'User: 文本：xx\nAssistant:\n'
     '{"event_type":"股份回购","trigger":"回购","arguments":[{"role":"回购方","value":"A"}]}',
     {"event_type": "股份回购", "trigger": "回购",
      "arguments": [{"role": "回购方", "value": "A"}]}, "复现prompt场景(应取Assistant后真实输出)"),
    # 模型拒绝
    ("抱歉，我无法完成该任务。", None, "模型拒绝"),
    # 只输出模板示例没有实际内容（此时取不到→None，可接受）
    ("根据模板：{'event_type':'xxx','trigger':'xxx','arguments':[]}",
     {"event_type": "xxx", "trigger": "xxx", "arguments": []}, "仅模板示例"),
]
for txt, expected, desc in cases_a:
    got = extract_json(txt)
    # 比较时需把 list 转 set 处理 arguments，或直接结构相等
    if expected is None:
        ok = got is None
    else:
        ok = got == expected
    mark = "OK " if ok else "FAIL"
    if not ok:
        fails.append(f"A[{desc}]: got {got} expect {expected}")
    print(f"{mark} extract_json <{desc}> -> {got}")

# ============ B. compute_metrics 测试 ============
cases_b = [
    ("Case1 全部正确", 
     [build("股份回购", "回购", [("回购方", "A")])],
     [build("股份回购", "回购", [("回购方", "A")])],
     dict(trigger=(1, 0, 0), argument=(1, 0, 0), event=(1, 0, 0))),
    ("Case2 全部错误(trigger/event_type都错)",
     [build("股份回购", "回购", [("回购方", "A")])],
     [build("股份增持", "增持", [("回购方", "A")])],
     dict(trigger=(0, 0, 1), argument=(1, 0, 0), event=(0, 0, 1))),
    ("Case3 gold空 pred有(FP)",
     [build("", "", [])],
     [build("股份回购", "回购", [])],
     dict(trigger=(0, 1, 0), argument=(0, 0, 0), event=(0, 1, 0))),
    ("Case4 gold有 pred空(FN)",
     [build("股份回购", "回购", [("回购方", "A")])],
     [build("", "", [])],
     dict(trigger=(0, 0, 1), argument=(0, 0, 1), event=(0, 0, 1))),
    ("Case5 都空",
     [build("", "", [])],
     [build("", "", [])],
     dict(trigger=(0, 0, 0), argument=(0, 0, 0), event=(0, 0, 0))),
    ("Case6 部分论元匹配",
     [build("股份回购", "回购", [("回购方", "A"), ("数量", "100")])],
     [build("股份回购", "回购", [("回购方", "A"), ("数量", "200")])],
     dict(trigger=(1, 0, 0), argument=(1, 1, 1), event=(0, 0, 1))),
]
for label, gold, pred, expected in cases_b:
    m = compute_metrics(gold, pred)
    for lv in ("trigger", "argument", "event"):
        got = (m[lv]["tp"], m[lv]["fp"], m[lv]["fn"])
        exp = expected[lv]
        ok = got == exp
        mark = "OK " if ok else "FAIL"
        if not ok:
            fails.append(f"{label}/{lv}: got {got} expect {exp}")
        print(f"{mark} {label:<28} {lv:<9} tp,fp,fn={got} 期望={exp}")

# ============ C. per_type / type_macro_f1 检查 ============
gold = [build("", "", []), build("股份回购", "回购", [("回购方", "A")])]
pred = [build("", "", []), build("股份回购", "回购", [("回购方", "A")])]
m = compute_metrics(gold, pred)
print("\nC1 per_type keys:", list(m["per_type"].keys()), "| type_macro_f1:", m["type_macro_f1"])
if "" in m["per_type"] or sorted(m["per_type"]) != ["股份回购"]:
    fails.append("C1: 空事件样本污染 per_type 或分组错误 (per_type keys={})".format(list(m["per_type"].keys())))
if abs(m["type_macro_f1"] - 1.0) > 1e-6:
    fails.append("C1: macro_f1 应为1.0, 却是 {}".format(m["type_macro_f1"]))

gold = [build("股份回购", "回购", [("回购方", "A")]), build("股份回购", "回购", [("回购方", "B")])]
pred = [build("股份回购", "回购", [("回购方", "A")]), build("股份回购", "回购", [("回购方", "B")])]
m = compute_metrics(gold, pred)
print("C2 同类型2条正确 macro_f1:", m["type_macro_f1"], "| per_type:", m["per_type"])
if abs(m["type_macro_f1"] - 1.0) > 1e-6:
    fails.append(f"C2: macro_f1 应为1.0, 却是 {m['type_macro_f1']}")

# 混合类型
gold = [
    build("股份回购", "回购", [("回购方", "A")]),
    build("股东增持", "增持", [("增持方", "B")]),
]
pred = [
    build("股份回购", "回购", [("回购方", "A")]),
    build("股东减持", "减持", [("增持方", "B")]),
]
m = compute_metrics(gold, pred)
print("C3 混合类型 per_type:", {k: v for k, v in m["per_type"].items()})
ok = sorted(m["per_type"].keys()) == sorted(["股份回购", "股东增持"])
if not ok:
    fails.append(f"C3: 混合类型分组错误: {list(m['per_type'].keys())}")
if abs(m["type_macro_f1"] - 0.5) > 1e-6:
    fails.append(f"C3: macro_f1 应为0.5, 却是 {m['type_macro_f1']}")

print("\n" + "=" * 50)
if fails:
    print("❌ 发现问题:")
    for f in fails:
        print(f"  - {f}")
else:
    print("✅ 全部通过")