"""BERT CrossEncoder + LoRA（AFQMC 句对匹配）。"""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import BertConfig, BertModel, BertTokenizer

from common import (PairDataset, best_threshold, get_device, load_split, metrics)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"


class CrossEncoder(nn.Module):
    def __init__(self, model_dir, layers=4):
        super().__init__()
        cfg = BertConfig.from_pretrained(str(model_dir))
        if layers:
            cfg.num_hidden_layers = layers
        self.bert = BertModel.from_pretrained(str(model_dir), config=cfg)
        self.drop = nn.Dropout(0.1)
        self.fc = nn.Linear(cfg.hidden_size, 2)

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None,
                inputs_embeds=None, **kwargs):
        if inputs_embeds is not None:
            input_ids = None
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask,
                        token_type_ids=token_type_ids, inputs_embeds=inputs_embeds,
                        return_dict=True)
        return self.fc(self.drop(out.last_hidden_state[:, 0]))


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ys, probs = [], []
    for b in loader:
        logits = model(b["input_ids"].to(device), b["attention_mask"].to(device),
                       b["token_type_ids"].to(device))
        probs.extend(logits.softmax(-1)[:, 1].cpu().tolist())
        ys.extend(b["labels"].tolist())
    return ys, probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default=str(ROOT / "pretrain_models" / "bert-base-chinese"))
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora_r", type=int, default=8)
    ap.add_argument("--lora_alpha", type=int, default=16)
    ap.add_argument("--num_train", type=int, default=0)
    ap.add_argument("--n_eval", type=int, default=0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save_dir", default=str(OUT / "lora_adapter"))
    args = ap.parse_args()

    from peft import LoraConfig, get_peft_model

    torch.manual_seed(args.seed)
    device = get_device()
    tok = BertTokenizer.from_pretrained(args.model_dir)
    train = load_split("train")
    val = load_split("validation")
    if args.num_train:
        train = train[: args.num_train]
    if args.n_eval:
        val = val[: args.n_eval]
    print(f"device={device} train={len(train)} val={len(val)}")

    train_dl = DataLoader(PairDataset(train, tok, args.max_len), batch_size=args.batch_size,
                          shuffle=True, drop_last=True)
    val_dl = DataLoader(PairDataset(val, tok, args.max_len), batch_size=args.batch_size)

    base = CrossEncoder(args.model_dir, args.layers)
    model = get_peft_model(base, LoraConfig(
        task_type=None, r=args.lora_r, lora_alpha=args.lora_alpha,
        lora_dropout=0.05, target_modules=["query", "value"], modules_to_save=["fc"]))
    model.to(device)
    model.print_trainable_parameters()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    crit = nn.CrossEntropyLoss()
    steps = min(len(train_dl), args.max_steps) if args.max_steps else len(train_dl)
    total = steps * args.epochs
    warm = int(total * 0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / max(1, warm) if s < warm else max(0.0, (total - s) / max(1, total - warm)))

    best, log = -1.0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, running, n = time.time(), 0.0, 0
        for i, b in enumerate(train_dl):
            opt.zero_grad(set_to_none=True)
            logits = model(b["input_ids"].to(device), b["attention_mask"].to(device),
                           b["token_type_ids"].to(device))
            loss = crit(logits, b["labels"].to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            running += loss.item()
            n += 1
            if i % 100 == 0:
                print(f"  e{epoch} step {i}/{steps} loss={loss.item():.4f}", flush=True)
            if args.max_steps and n >= args.max_steps:
                break

        ys, probs = predict(model, val_dl, device)
        m = metrics(ys, probs, 0.5)
        thr, f1_best, _ = best_threshold(ys, probs)
        log.append({"epoch": epoch, "loss": round(running / max(1, n), 4),
                    "acc": m["acc"], "f1_weighted": m["f1_weighted"], "f1_pos": m["f1_pos"],
                    "best_thr": thr, "f1_pos_best": f1_best, "sec": round(time.time() - t0, 1)})
        print(f"epoch {epoch}: acc={m['acc']} f1w={m['f1_weighted']} f1pos={m['f1_pos']} "
              f"best_thr={thr} f1pos_best={f1_best} ({log[-1]['sec']}s)")

        if m["f1_weighted"] > best:
            best = m["f1_weighted"]
            Path(args.save_dir).mkdir(parents=True, exist_ok=True)
            model.save_pretrained(args.save_dir)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "lora_metrics.json").write_text(
        json.dumps({"best_f1_weighted": best, "log": log}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"best f1_weighted={best} -> {args.save_dir}")


if __name__ == "__main__":
    main()
