import json
import random

random.seed(42)

SYSTEM_PROMPT = """你是金融公告事件抽取专家。
输入一段金融公告文本，请完成事件抽取：
1.识别事件类型、事件触发词trigger；
2.识别该事件所有论元，每个论元包含role(角色名)和value(原文片段)；
输出严格为JSON，不要多余解释，格式如下：
{
    "event_type":"xxx",
    "trigger":"xxx",
    "arguments": [{"role":"xxx","value":"xxx"},...]
}
如果没有对应论元，arguments为空数组[]。"""
import pathlib
base_path = pathlib.Path(__file__).parent.parent
print(f"当前路径:{base_path.resolve()}")
def build_chat_sample(item):
    text = item["text"]
    event = item["event"]
    # 构造assistant输出
    out_json = {
        "event_type": event["type"],
        "trigger": event["trigger"]["text"],
        "arguments": [{"role":arg["role"], "value":arg["text"]} for arg in event["args"]]
    }
    assistant_content = json.dumps(out_json, ensure_ascii=False)
    messages = [
        {"role":"system", "content":SYSTEM_PROMPT},
        {"role":"user", "content":f"文本：{text}"},
        {"role":"assistant", "content":assistant_content}
    ]
    return {"messages": messages}


def main(filename: str):
    raw_path = base_path / "data" / filename
    dst_path = base_path / "llm_sft" / filename
    raw_samples = []
    with open(raw_path, "r", encoding="utf‑8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            raw_samples.append(d)

    def save(samples, out_name):
        out = [build_chat_sample(s) for s in samples]
        with open(out_name,"w",encoding="utf‑8") as fw:
            for s in out:
                fw.write(json.dumps(s,ensure_ascii=False)+"\n")
    save(raw_samples, dst_path)
    print(f"训练集:{len(raw_samples)}")

if __name__ == "__main__":
    main("train_extract.jsonl")
    main("dev_extract.jsonl")
