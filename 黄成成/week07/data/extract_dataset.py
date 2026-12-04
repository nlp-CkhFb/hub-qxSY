#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""中文事件论元抽取 Dataset（token-level BIO）。

适配数据格式（train_extract.jsonl / dev_extract_clean.jsonl）::

    {
      "id": "...", "sent_id": "...", "text": "...",
      "event": {
        "type": "质押",
        "trigger": {"text": "质押", "start": 38, "end": 40},
        "args": [{"role": "质押方", "text": "傅宇晨", "start": 29, "end": 32}, ...]
      }
    }

输出字段：
    input_ids       LongTensor (L,)
    attention_mask  LongTensor (L,)
    token_type_ids  LongTensor (L,)   # tokenizer 返回时才有
    labels          LongTensor (L,)   # BIO id，特殊符号/padding 为 -100
    offset_mapping  LongTensor (L, 2) # 字符级偏移，评估还原 span 用

用法::

    from transformers import AutoTokenizer, BertForTokenClassification
    from event_dataset import EventExtractDataset

    tok = AutoTokenizer.from_pretrained("bert-base-chinese", use_fast=True)
    train_ds = EventExtractDataset("train_extract.jsonl", tok, schema_path="event_schema.json")
    dev_ds   = EventExtractDataset("dev_extract_clean.jsonl", tok, schema_path="event_schema.json")

    model = BertForTokenClassification.from_pretrained(
        "bert-base-chinese", num_labels=train_ds.num_labels
    )

    loader = DataLoader(train_ds, batch_size=16, shuffle=True,
                        collate_fn=EventExtractDataset.collate_fn)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import Dataset

IGNORE_INDEX = -100
TRIGGER = "TRIGGER"


# --------------------------------------------------------------------------- #
# 读写工具
# --------------------------------------------------------------------------- #
def read_jsonl(path: str | Path) -> List[dict]:
    """逐行读取 jsonl；空行跳过，坏行带行号报错。"""
    rows: List[dict] = []
    with open(path, "r", encoding="utf-8-sig") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path} 第 {lineno} 行不是合法 JSON: {exc}") from exc
    return rows


def event_types_from_schema(schema_path: str | Path) -> List[str]:
    with open(schema_path, "r", encoding="utf-8-sig") as f:
        schema = json.load(f)
    return [k for k in schema if not k.startswith("__")]


def roles_from_schema(schema_path: str | Path) -> List[str]:
    """从 event_schema.json 取去重后的角色列表（保持文件中的出现顺序）。"""
    with open(schema_path, "r", encoding="utf-8-sig") as f:
        schema = json.load(f)
    roles: List[str] = []
    for key, value in schema.items():
        if key.startswith("__"):          # 跳过 __enums__ 等元信息
            continue
        for role in value:
            if role not in roles:
                roles.append(role)
    return roles


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
class ExtractDataset(Dataset):
    """事件论元抽取数据集（一个样本 = 一句话 + 其 trigger/args 的 BIO 标签）。

    Args:
        path: jsonl 文件路径。
        tokenizer: 必须是 fast tokenizer（需要 ``return_offsets_mapping``）。
        schema_path: ``event_schema.json``。**强烈建议传**，让 train/dev 的
            label2id 完全一致；不传则从当前文件里的角色动态构建，两个文件
            可能出现标签空间不一致。
        max_length: 截断/padding 长度。本数据 p99≈393、max≈797，512 够用。
        label_granularity:
            ``"role"``（默认）：跨事件类型共享角色，共 62 类（含 TRIGGER）；
            ``"type_role"``：标签带事件类型前缀，如 ``质押:质押方``，
            能区分同名角色在不同事件下的语义，但标签更多、更稀疏。
        include_trigger: 是否把 trigger 也作为一类实体（建议 True）。
        overlap_policy: BIO 单标签无法表达重叠实体，这里定义取舍：
            ``"keep_longest"``（默认）先放长实体，长度相同 trigger 优先；
            ``"trigger_first"`` 先放 trigger，再按长度；
            ``"first_wins"`` 按 args 原始顺序，先到先得。
            被放弃的实体会计入 ``self.stats["dropped_spans"]``。
        padding: ``"max_length"``（默认，配合 ``collate_fn`` 直接 stack）
            或 ``"longest"``（动态 padding，训练更快，需用 ``collate_fn``）。
        return_offsets: 是否返回 offset_mapping。
        return_index: 是否返回样本下标（评估时用来回查 ``self.rows[i]["text"]``）。
        verbose: 是否打印数据统计。
    """

    def __init__(
        self,
        path: str | Path,
        tokenizer,
        schema_path: Optional[str | Path] = None,
        max_length: int = 512,
        label_granularity: str = "role",
        include_trigger: bool = True,
        overlap_policy: str = "keep_longest",
        padding: str = "max_length",
        return_offsets: bool = True,
        return_index: bool = False,
        verbose: bool = True,
    ) -> None:
        if label_granularity not in ("role", "type_role"):
            raise ValueError(f"label_granularity 只能是 role / type_role，收到 {label_granularity!r}")
        if overlap_policy not in ("keep_longest", "trigger_first", "first_wins"):
            raise ValueError(f"未知 overlap_policy: {overlap_policy!r}")
        if padding not in ("max_length", "longest"):
            raise ValueError(f"padding 只能是 max_length / longest，收到 {padding!r}")
        if not getattr(tokenizer, "is_fast", False):
            raise ValueError(
                "需要 fast tokenizer（offset_mapping 依赖它）："
                "AutoTokenizer.from_pretrained(..., use_fast=True)"
            )

        self.path = str(path)
        self.tokenizer = tokenizer
        self.max_length = int(max_length)
        self.label_granularity = label_granularity
        self.include_trigger = include_trigger
        self.overlap_policy = overlap_policy
        self.padding = padding
        self.return_offsets = return_offsets
        self.return_index = return_index
        self.schema_path = str(schema_path) if schema_path else None

        # 过滤空文本，避免整条样本 loss 全被 ignore
        self.rows: List[dict] = [
            r for r in read_jsonl(self.path) if (r.get("text") or "").strip()
        ]

        names = self._build_label_names()
        self.label_list: List[str] = ["O"]
        for name in names:
            self.label_list.append(f"B-{name}")
            self.label_list.append(f"I-{name}")
        self.label2id: Dict[str, int] = {lab: i for i, lab in enumerate(self.label_list)}
        self.id2label: Dict[int, str] = {i: lab for lab, i in self.label2id.items()}
        self.num_labels: int = len(self.label_list)

        self.stats = self._scan_stats()
        if verbose:
            self._print_summary()

    # ------------------------------------------------------------------ #
    # 标签空间
    # ------------------------------------------------------------------ #
    def _build_label_names(self) -> List[str]:
        if self.label_granularity == "role":
            if self.schema_path:
                names = roles_from_schema(self.schema_path)
            else:
                names = []
                for row in self.rows:
                    event = row.get("event") or {}
                    for arg in event.get("args", []):
                        role = arg.get("role")
                        if role and role not in names:
                            names.append(role)
            if self.include_trigger and TRIGGER not in names:
                names.append(TRIGGER)
            return names

        # type_role
        if self.schema_path:
            names: List[str] = []
            with open(self.schema_path, "r", encoding="utf-8-sig") as f:
                schema = json.load(f)
            for etype, roles in schema.items():
                if etype.startswith("__"):
                    continue
                for role in roles:
                    names.append(f"{etype}:{role}")
                if self.include_trigger:
                    names.append(f"{etype}:{TRIGGER}")
            return names

        names = []
        for row in self.rows:
            event = row.get("event") or {}
            etype = event.get("type")
            if not etype:
                continue
            if self.include_trigger and event.get("trigger"):
                name = f"{etype}:{TRIGGER}"
                if name not in names:
                    names.append(name)
            for arg in event.get("args", []):
                name = f"{etype}:{arg.get('role')}"
                if name not in names:
                    names.append(name)
        return names

    def _is_trigger_name(self, name: str) -> bool:
        return name == TRIGGER or name.endswith(f":{TRIGGER}")

    def _role_name(self, etype: str, role: str) -> str:
        return role if self.label_granularity == "role" else f"{etype}:{role}"

    def _trigger_name(self, etype: str) -> str:
        return TRIGGER if self.label_granularity == "role" else f"{etype}:{TRIGGER}"

    # ------------------------------------------------------------------ #
    # span 提取与排序
    # ------------------------------------------------------------------ #
    def _raw_spans(self, row: dict) -> List[Tuple[int, int, str]]:
        """返回 [(start, end, label_name), ...]（字符级，未校验）。"""
        event = row.get("event") or {}
        if not event:
            return []
        etype = event.get("type", "")
        spans: List[Tuple[int, int, str]] = []

        if self.include_trigger and event.get("trigger"):
            trig = event["trigger"]
            spans.append((int(trig["start"]), int(trig["end"]), self._trigger_name(etype)))

        for arg in event.get("args", []):
            spans.append((int(arg["start"]), int(arg["end"]), self._role_name(etype, arg["role"])))
        return spans

    def _order_spans(self, spans: List[Tuple[int, int, str]]) -> List[Tuple[int, int, str]]:
        if self.overlap_policy == "first_wins":
            return list(spans)
        if self.overlap_policy == "trigger_first":
            return sorted(
                spans,
                key=lambda x: (0 if self._is_trigger_name(x[2]) else 1, -(x[1] - x[0]), x[0]),
            )
        # keep_longest：长实体优先，等长时 trigger 优先，再按起点
        return sorted(
            spans,
            key=lambda x: (-(x[1] - x[0]), 0 if self._is_trigger_name(x[2]) else 1, x[0]),
        )

    def _fill_char_labels(
        self, text_len: int, spans: Sequence[Tuple[int, int, str]]
    ) -> Tuple[List[int], int, int]:
        """把 span 填到字符级标签数组；冲突时整条 span 跳过，保证实体完整。"""
        char_labels = [0] * text_len          # 0 == "O"
        kept = dropped = 0

        for start, end, name in spans:
            start = max(0, start)
            end = min(text_len, end)
            if start >= end:
                dropped += 1
                continue
            if any(char_labels[start:end]):  # 已被更优先的 span 占用
                dropped += 1
                continue

            b_id = self.label2id.get(f"B-{name}")
            i_id = self.label2id.get(f"I-{name}")
            if b_id is None or i_id is None:  # 数据里出现了 schema 外的角色
                dropped += 1
                continue

            char_labels[start] = b_id
            for i in range(start + 1, end):
                char_labels[i] = i_id
            kept += 1

        return char_labels, kept, dropped

    # ------------------------------------------------------------------ #
    # 统计
    # ------------------------------------------------------------------ #
    def _scan_stats(self) -> Dict[str, int]:
        n_overlap = n_bad_span = n_trunc = n_spans = n_unknown = 0
        for row in self.rows:
            text_len = len(row.get("text") or "")
            spans = self._raw_spans(row)
            n_spans += len(spans)
            for start, end, name in spans:
                if not (0 <= start < end <= text_len):
                    n_bad_span += 1
                if f"B-{name}" not in self.label2id:
                    n_unknown += 1
            ordered = sorted((s, e) for s, e, _ in spans)
            for i in range(1, len(ordered)):
                if ordered[i][0] < ordered[i - 1][1]:
                    n_overlap += 1
                    break
            if text_len > self.max_length - 2:
                n_trunc += 1
        return {
            "samples": len(self.rows),
            "spans": n_spans,
            "overlap_rows": n_overlap,
            "bad_spans": n_bad_span,
            "unknown_spans": n_unknown,
            "truncated_rows": n_trunc,
        }

    def _print_summary(self) -> None:
        print(
            f"[EventExtractDataset] {Path(self.path).name}: "
            f"{self.stats['samples']} 条, {self.num_labels} 个标签, "
            f"span {self.stats['spans']} 个, "
            f"重叠句 {self.stats['overlap_rows']}, "
            f"越界 span {self.stats['bad_spans']}, "
            f"schema 外角色 span {self.stats['unknown_spans']}, "
            f"超长句 {self.stats['truncated_rows']}",
            flush=True,
        )

    # ------------------------------------------------------------------ #
    # 核心
    # ------------------------------------------------------------------ #
    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        row = self.rows[index]
        text: str = row["text"]

        spans = self._order_spans(self._raw_spans(row))
        char_labels, _, _ = self._fill_char_labels(len(text), spans)

        enc = self.tokenizer(
            text,
            max_length=self.max_length,
            truncation=True,
            padding="max_length" if self.padding == "max_length" else False,
            return_attention_mask=True,
            return_offsets_mapping=True,
        )

        offsets: List[Tuple[int, int]] = enc["offset_mapping"]
        labels: List[int] = []
        for start, end in offsets:
            if end <= start or start >= len(char_labels):  # [CLS]/[SEP]/[PAD]/被截断
                labels.append(IGNORE_INDEX)
                continue

            label = char_labels[start]
            if label == 0 and end - start <= 2:
                # 实体起点落在 2 字符以内的 token 内部（如 "15"）：
                # 仅当 token 自身范围内确实含实体字符时才提升，
                # 避免把紧邻实体的标点/空格 token 也标进去。
                seg = char_labels[start : min(end, len(char_labels))]
                if any(seg):
                    first = next(x for x in seg if x)
                    label = first - 1 if first % 2 == 0 else first   # I-xxx → B-xxx
            labels.append(label)

        item: Dict[str, torch.Tensor] = {
            "input_ids": torch.tensor(enc["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(enc["attention_mask"], dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }
        if "token_type_ids" in enc:
            item["token_type_ids"] = torch.tensor(enc["token_type_ids"], dtype=torch.long)
        if self.return_offsets:
            item["offset_mapping"] = torch.tensor(offsets, dtype=torch.long)
        if self.return_index:
            item["index"] = torch.tensor(index, dtype=torch.long)
        return item

    # ------------------------------------------------------------------ #
    # 评估辅助
    # ------------------------------------------------------------------ #
    def decode(
        self,
        labels: Sequence[int],
        offsets: Sequence[Sequence[int]],
        text: Optional[str] = None,
    ) -> List[Dict[str, object]]:
        """把 token 级 BIO 还原为实体列表 ``[{role, start, end, text}]``。"""
        result: List[Dict[str, object]] = []
        current: Optional[Dict[str, object]] = None

        for label, (start, end) in zip(labels, offsets):
            label = int(label)
            if label == IGNORE_INDEX:
                if current:
                    result.append(current)
                    current = None
                continue

            name = self.id2label.get(label, "O")
            if name == "O":
                if current:
                    result.append(current)
                    current = None
                continue

            prefix, role = name.split("-", 1)
            if prefix == "B":
                if current:
                    result.append(current)
                current = {"role": role, "start": int(start), "end": int(end)}
            else:  # I
                if current is not None and current["role"] == role:
                    current["end"] = int(end)
                else:
                    if current:
                        result.append(current)
                    current = {"role": role, "start": int(start), "end": int(end)}

        if current:
            result.append(current)

        if text is not None:
            for item in result:
                item["text"] = text[int(item["start"]) : int(item["end"])]
        return result

    # ------------------------------------------------------------------ #
    # collate
    # ------------------------------------------------------------------ #
    @staticmethod
    def collate_fn(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        """支持 max_length 固定长度与 longest 动态 padding 两种模式。"""
        out: Dict[str, torch.Tensor] = {}
        for key in batch[0].keys():
            seqs = [item[key] for item in batch]

            if seqs[0].dim() == 0:                           # 标量（如 index）
                out[key] = torch.stack(seqs)
                continue

            if key == "offset_mapping":                      # (L, 2)
                max_len = max(s.size(0) for s in seqs)
                padded = [
                    torch.cat([s, torch.zeros((max_len - s.size(0), 2), dtype=s.dtype)], dim=0)
                    if s.size(0) < max_len else s
                    for s in seqs
                ]
            else:                                            # (L,)
                max_len = max(s.size(0) for s in seqs)
                pad_value = IGNORE_INDEX if key == "labels" else 0
                padded = [
                    torch.cat([s, torch.full((max_len - s.size(0),), pad_value, dtype=s.dtype)])
                    if s.size(0) < max_len else s
                    for s in seqs
                ]
            out[key] = torch.stack(padded)
        return out
