import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import torch
from datasets import load_dataset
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
from datasets import Dataset

from eval_callback import EvalF1Callback, prompt_template

from pathlib import Path
base = Path(__file__).resolve().parent.parent

model_name = "Qwen/Qwen1.5-1.8B-Chat"
train_file = "train_extract.jsonl"
val_file = "dev_extract.jsonl"

# QLoRA 4bit配置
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
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

# assistant 起始标记，Qwen固定模板
resp_template = "<|im_start|>assistant\n"
resp_ids = tokenizer.encode(resp_template, add_special_tokens=False)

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
            if line_no >= 100:
                break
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
val_ds = load_jsonl_safe(os.path.join(base, "llm_sft", val_file))
dataset = {"train": train_ds, "validation": val_ds}

# 第一步：拼接chat template
def format_sample(examples):
    texts = []
    for msg_list in examples["messages"]:
        text = tokenizer.apply_chat_template(msg_list, tokenize=False, add_generation_prompt=False)
        texts.append(text)
    return {"text": texts}

train_ds = train_ds.map(format_sample, batched=True)
val_ds = val_ds.map(format_sample, batched=True)

# 第二步：tokenize + 手动mask prompt部分label=-100
def tokenize_and_mask(examples):
    batch_out = tokenizer(
        examples["text"],
        truncation=True,
        max_length=1024,
        padding=False
    )
    label_batch = []
    for input_ids in batch_out["input_ids"]:
        labels = input_ids.copy()
        pos = -1
        # 查找assistant标记的位置
        for i in range(len(input_ids) - len(resp_ids) + 1):
            if input_ids[i:i+len(resp_ids)] == resp_ids:
                pos = i + len(resp_ids)
                break
        if pos > 0:
            labels[:pos] = [-100] * pos
        label_batch.append(labels)
    batch_out["labels"] = label_batch
    return batch_out

tokenized_train = train_ds.map(tokenize_and_mask, batched=True, remove_columns=["text", "messages"])
tokenized_val = val_ds.map(tokenize_and_mask, batched=True, remove_columns=["text", "messages"])

# 原生自带collator，一定能导入
collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

training_args = TrainingArguments(
    output_dir="./qwen_event_ckpt",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    per_device_eval_batch_size=1,
    learning_rate=2e-4,
    num_train_epochs=3,
    logging_steps=10,
    eval_strategy="epoch",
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
    eval_dataset=tokenized_val,
    data_collator=collator,
    callbacks=[
        EvalF1Callback(
            val_raw_ds=val_ds,
            tokenizer=tokenizer,
            prompt_template=prompt_template,
            max_new_tokens=256
        )
    ]
)

if __name__ == "__main__":
    trainer.train()
    # trainer.save_model("./qwen_event_lora_final")
    # tokenizer.save_pretrained("./qwen_event_lora_final")
