import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import torch
from datasets import load_dataset, Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model
import json
from pathlib import Path

base = Path(__file__).resolve().parent.parent

# ========== 这里只改模型名，换成你要的deepseek
model_name = "deepseek-ai/deepseek-llm-7b-chat"
train_file = "train_extract.jsonl"

# QLoRA 4bit配置 和Qwen完全一致
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True
)

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
# deepseek 很多模型pad_token默认不存在，设置eos
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

# ========= DeepSeek 专属：assistant起始标记！！重点
# DeepSeek-7B-Chat 对话格式为 "User: ...\n\nAssistant: ..."，而非 "<|Assistant|>"
resp_template = "Assistant: "

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

def load_jsonl_safe(file_path):
    rows = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                rows.append(obj)
            except Exception as e:
                print(f"⚠️ 跳过第{line_no}行，解析失败：{str(e)[:100]}")
    return Dataset.from_list(rows)
train_ds = load_jsonl_safe(os.path.join(base, "llm_sft", train_file))

# 拼接chat template
def format_sample(examples):
    texts = []
    for msg_list in examples["messages"]:
        # deepseek tokenizer自带chat_template，优先用官方模板
        text = tokenizer.apply_chat_template(msg_list, tokenize=False, add_generation_prompt=False)
        texts.append(text)
    return {"text": texts}

train_ds = train_ds.map(format_sample, batched=True)

# tokenize + mask 逻辑
def tokenize_and_mask(examples):
    """
    DeepSeek 是 ByteLevel BPE，resp_ids=[Assistant, :, 空格] 在完整上下文
    中会与前面的中文字符合并，导致按 token 序列查找永远失败。
    因此改用 return_offsets_mapping 返回的字符偏移定位 assistant 起始位置。
    """
    batch_out = tokenizer(
        examples["text"],
        truncation=True,
        max_length=1024,
        padding=False,
        return_offsets_mapping=True,
    )
    label_batch = []
    texts = examples["text"]
    for i, input_ids in enumerate(batch_out["input_ids"]):
        labels = input_ids.copy()
        # 用字符偏移定位 "Assistant: " 标记的结束位置
        pos = -1
        char_idx = texts[i].rfind(resp_template)
        if char_idx >= 0:
            end_char = char_idx + len(resp_template)
            for btok, (s, e) in enumerate(batch_out["offset_mapping"][i]):
                if e >= end_char:
                    pos = btok
                    break
        if pos > 0:
            labels[:pos] = [-100] * pos
        label_batch.append(labels)
    batch_out["labels"] = label_batch
    batch_out.pop("offset_mapping")
    return batch_out

tokenized_train = train_ds.map(tokenize_and_mask, batched=True, remove_columns=["text", "messages"])

collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

training_args = TrainingArguments(
    output_dir="./deepseek_event_ckpt",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    learning_rate=2e-4,
    num_train_epochs=3,
    logging_steps=10,
    save_strategy="epoch",
    fp16=True,
    optim="paged_adamw_8bit",
    report_to="none",
    gradient_checkpointing=True,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    data_collator=collator,
)

if __name__ == "__main__":
    trainer.train()
    save_dir = "deepseek_event_lora_final"
    trainer.save_model(save_dir)
    tokenizer.save_pretrained(save_dir)

## 对比deepseek 和 qwen模型训练结果