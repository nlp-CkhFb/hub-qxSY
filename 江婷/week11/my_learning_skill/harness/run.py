#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""单机本地版学习接续 skill 的最小 harness（week11 作业）。

复用 week11 课程代码的两个组件，不另造一套机制：
  - code/skills/registry.py   frontmatter 解析、index_block / match / load
  - code/harness/context.py   TokenCounter（真 tokenizer 优先，缺失则估算并标口径）

本 harness 自己负责三件事：
  1. 三层渐进式披露：L1 索引常驻 → L2 正文按需 → L3 引用按需
  2. 本地真相源工具：每轮读取 state/学习进度总览.md 与当前 week 笔记，并做进度判定
  3. 可选写回：--save 把本轮结果追加到 week 笔记并刷新 manifest.json

离线可跑（不配置 API Key 也能验证完整加载链、进度判定与动作规划）；
配置了 DEEPSEEK_API_KEY / LLM_API_KEY 时，把组装好的 system 交给 OpenAI 兼容模型生成讲解。

用法：
  python3 harness/run.py "继续学习"
  python3 harness/run.py "继续学习" --verify
  python3 harness/run.py "继续学习" --save
  python3 harness/run.py "week04 代码该怎么按块讲"
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKILL_ROOT = ROOT / "local_learning_sop"
DEFAULT_STATE = ROOT / "state"
COURSE_CODE = ROOT.parent / "code"
sys.path.insert(0, str(COURSE_CODE))

import skills.registry as R                    # noqa: E402  课程 week11 的注册表
from common.paths import load_tokenizer        # noqa: E402
from harness.context import TokenCounter      # noqa: E402

R.SKILLS_DIR = ROOT                            # 注入本作业的 skill 目录（每个子目录一个 SKILL.md）

BASE_SYSTEM = """你是一名陪江江在本机学习 AI 课程的助手。
今天是 {today}。规则见下方加载的技能，严格按其中的步骤与红线执行。
实时进度一律以本轮注入的本地 state/ 文件为准，不要凭记忆编，也不要臆测。"""

# 第三层引用的路由信号：机器看的词与模型看的句分开写（课程 week11 第 17 页的坑）
REF_TRIGGERS: dict[str, list[str]] = {
    "local_state.md": ["本地", "真相源", "进度", "状态", "检查题", "排除", "hw", "manifest", "文件"],
    "teaching_quality.md": ["开场", "目录", "图片", "检查题", "讲解", "质量", "PPT", "总结"],
    "code_walkthrough.md": ["代码", "py", "逐行", "分块", "变量", "函数", "形状", "剧透"],
    "learning_map.md": ["路径", "地图", "下一节", "周", "week", "作业", "对应", "PPT"],
    "pitfalls.md": ["坑", "错", "失效", "分叉", "为什么", "404"],
}

OVERVIEW = "学习进度总览.md"
AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".aiff", ".ev4a", ".wma"}


def pick_references(question: str, explicit: str | None = None,
                    limit: int = 2, body: str = "") -> list[str]:
    if explicit:
        return [explicit] if (SKILL_ROOT / "references" / explicit).exists() else []
    scored = []
    for name, words in REF_TRIGGERS.items():
        hits = [w for w in words if w.lower() in question.lower()]
        if hits:
            scored.append((len(hits), name, hits))
    scored.sort(key=lambda x: (-x[0], x[1]))
    if scored:
        return [name for _, name, _ in scored[:limit]]
    # 问题没有具体路由词时，按正文第 1 步的指针取第一份引用（正文提到才去拿）
    fallback = re.findall(r"references/([\w.-]+\.md)", body)
    return fallback[:1] if fallback else []


def extract_steps(body: str) -> list[str]:
    m = re.search(r"^## 步骤\s*\n(.*?)(?=^## |\Z)", body, re.M | re.S)
    if not m:
        return []
    steps = []
    for line in m.group(1).splitlines():
        s = re.sub(r"^\d+\.\s*\*\*", "", line.strip())
        s = s.replace("**", "").strip()
        if s.startswith("- ") or not s:
            continue
        steps.append(s)
    return steps


def find_course_root() -> Path:
    """相对定位课程根，不写死个人绝对路径；可用 COURSE_ROOT 覆盖。"""
    env = os.getenv("COURSE_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    for base in (ROOT, *ROOT.parents):
        if (base / "01基本介绍").exists():
            return base
    return ROOT.parents[2]


def read_state(state_dir: Path) -> dict:
    """本地真相源工具：读总览 + 当前周笔记，按检查题作答情况判定是否推进。"""
    overview_path = state_dir / OVERVIEW
    overview = overview_path.read_text(encoding="utf-8") if overview_path.exists() else ""
    m = re.search(r"当前周[：:]\s*week(\d+)", overview)
    week_no = int(m.group(1)) if m else None
    week_name = f"week{week_no:02d}-复习笔记.md" if week_no else None
    week_path = state_dir / week_name if week_name else None
    week_text = week_path.read_text(encoding="utf-8") if week_path and week_path.exists() else ""

    def sec(title: str) -> str:
        return (overview.split(title, 1)[-1].split("\n## ", 1)[0].strip()
                if title in overview else "")

    cur = sec("## 当前位置")
    nxt = sec("## 下一节")
    q_block = sec("## 检查题")
    questions = re.findall(r"^- \[([ xX])\]\s+(.+)$", q_block, re.M)
    unanswered = [q.strip() for mark, q in questions if mark.lower() == " "]

    cur_sec = re.search(r"当前节[：:]\s*(.+)", cur)
    return {
        "overview": overview,
        "overview_path": overview_path,
        "week_name": week_name,
        "week_path": week_path,
        "week_text": week_text,
        "week_no": week_no,
        "current_section": cur_sec.group(1).strip() if cur_sec else "",
        "next_section": nxt.splitlines()[0].strip() if nxt else "",
        "unanswered": unanswered,
        "question_count": len(questions),
        "decision": "补题：检查题未答，仍停在当前节" if unanswered else "推进：检查题已全部作答",
        "course_root": str(find_course_root()),
    }


def refresh_manifest(state_dir: Path) -> None:
    import hashlib
    docs = {}
    paths = [state_dir / OVERVIEW] + sorted(
        (p for p in state_dir.glob("*.md") if re.search(r"week\d+-复习笔记\.md$", p.name)),
        key=lambda p: int(re.search(r"week(\d+)", p.name).group(1)),
    )
    for p in paths:
        low = p.name.lower()
        if p.exists() and "hw" not in low and Path(low).suffix not in AUDIO_EXTS:
            docs[p.name] = {"file": p.name,
                            "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    (state_dir / "manifest.json").write_text(
        json.dumps({"docs": docs}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def save_turn(state_dir: Path, st: dict, answer: str, question: str) -> Path | None:
    """写回闭环：把本轮输出追加到本地 week 笔记，并刷新派生视图。"""
    path = st["week_path"]
    if not path or not path.exists():
        return None
    text = st["week_text"].rstrip()
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    entry = f"\n\n### {stamp} · 接续「{question}」\n\n{answer.strip()}\n"
    if "## 接续记录" in text:
        text = text.replace("## 接续记录", "## 接续记录" + entry, 1)
    else:
        text = text.rstrip() + "\n\n## 接续记录" + entry
    path.write_text(text, encoding="utf-8")
    refresh_manifest(state_dir)
    return path


def build(question: str, explicit_ref: str | None = None,
          state_dir: Path = DEFAULT_STATE) -> dict:
    """这一轮到底把什么放进窗口，并逐层报账。"""
    counter = TokenCounter(load_tokenizer())
    index = R.index_block()
    hits = R.match(question)
    body = "\n\n".join(R.load(n) for n in hits if R.load(n))
    refs = pick_references(question, explicit_ref, body=body) if hits else []
    ref_texts = {n: (SKILL_ROOT / "references" / n).read_text(encoding="utf-8") for n in refs}

    st = read_state(state_dir)
    state_text = ""
    if st["overview"]:
        state_text += f"【本地真相源 · {OVERVIEW}】\n{st['overview'].strip()}"
    if st["week_name"] and st["week_text"]:
        state_text += f"\n\n【本地真相源 · {st['week_name']}】\n{st['week_text'].strip()}"
    state_text += f"\n\n[本地进度判定] {st['decision']}\n[课程根目录] {st['course_root']}"

    all_refs = sorted(REF_TRIGGERS)
    full_all = sum(counter.count(x) for x in
                   [s["body"] for s in R.list_skills()] +
                   [(SKILL_ROOT / "references" / n).read_text(encoding="utf-8") for n in all_refs])

    now = datetime.now()
    weekdays = "一二三四五六日"
    system = BASE_SYSTEM.format(today=f"{now:%Y-%m-%d}（星期{weekdays[now.weekday()]}）")
    if index:
        system += "\n\n" + index
    if body:
        system += "\n\n【已加载技能正文】\n" + body
    for name, text in ref_texts.items():
        system += f"\n\n【引用 · {name}】\n" + text
    system += "\n\n" + state_text

    t_index = counter.count(index)
    t_body = counter.count(body)
    t_refs = {n: counter.count(t) for n, t in ref_texts.items()}
    t_state = counter.count(state_text)
    loaded = t_index + t_body + sum(t_refs.values()) + t_state
    return {
        "question": question,
        "counter": "真 tokenizer (Qwen3-0.6B)" if counter.exact else "估算计数",
        "hit_skills": hits,
        "references": refs,
        "state": st,
        "layers": {"index_tokens": t_index, "body_tokens": t_body, "ref_tokens": t_refs,
                   "state_tokens": t_state, "loaded_tokens": loaded,
                   "full_all_tokens": full_all,
                   "saved_pct": round((1 - loaded / full_all) * 100, 1) if full_all else 0.0},
        "system": system,
        "steps": extract_steps(body),
    }


def maybe_llm(system: str, question: str) -> tuple[bool, str]:
    """有 Key 就真调一次模型；没有就离线按技能步骤输出动作清单。"""
    key = os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
    if not key:
        return False, ""
    try:
        from openai import OpenAI
        client = OpenAI(
            api_key=key,
            base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com"),
        )
        resp = client.chat.completions.create(
            model=os.getenv("LLM_MODEL", "deepseek-v4-flash"),
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": question}],
            temperature=0,
            max_tokens=800,
        )
        return True, (resp.choices[0].message.content or "").strip()
    except Exception as e:
        return False, f"[模型调用失败] {type(e).__name__}: {e}"


def report(ctx: dict, as_json: bool, do_verify: bool, do_save: bool,
           state_dir: Path = DEFAULT_STATE) -> int:
    st = ctx["state"]
    ok = bool(ctx["hit_skills"]) and ctx["layers"]["loaded_tokens"] < ctx["layers"]["full_all_tokens"]
    used_llm, answer = maybe_llm(ctx["system"], ctx["question"]) if ok else (False, "")
    plan = "\n".join(ctx["steps"])
    saved_path = save_turn(state_dir, st, answer or plan, ctx["question"]) if do_save else None
    out = {
        "ok": ok,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "question": ctx["question"],
        "counter": ctx["counter"],
        "hit_skills": ctx["hit_skills"],
        "references": ctx["references"],
        "progress_decision": st["decision"],
        "unanswered_questions": st["unanswered"],
        "token_ledger": ctx["layers"],
        "planned_steps": ctx["steps"],
        "mode": "LLM" if used_llm else "离线动作规划",
        "answer_or_plan": answer if used_llm else plan,
        "saved_to": str(saved_path) if saved_path else None,
        "llm_error": answer if (not used_llm and answer.startswith("[模型调用失败]")) else None,
    }
    if do_verify:
        dest = ROOT / "outputs" / "verification.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if as_json:
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0 if ok else 1

    L = ctx["layers"]
    print(f"\n[输入] {ctx['question']}    [计数口径] {ctx['counter']}")
    print(f"[L1 索引常驻] {', '.join(ctx['hit_skills']) or '未命中'}  {L['index_tokens']} tokens")
    print(f"[L2 正文按需] {L['body_tokens']} tokens")
    print("[L3 引用按需] " + (", ".join(f"{k} {v}" for k, v in L["ref_tokens"].items()) or "无"))
    print(f"[本地真相源] {OVERVIEW} + {st['week_name'] or '无本周笔记'}  {L['state_tokens']} tokens")
    print(f"[本轮加载] {L['loaded_tokens']} / 全量 {L['full_all_tokens']} tokens（省 {L['saved_pct']}%）")
    print(f"[进度判定] {st['decision']}" + (f" · {len(st['unanswered'])} 题待答" if st["unanswered"] else ""))
    print(f"[模式] {out['mode']}")
    for i, s in enumerate(ctx["steps"], 1):
        print(f"  {i}. {s}")
    if out["llm_error"]:
        print(out["llm_error"])
    if saved_path:
        print(f"[写回] {saved_path} + manifest.json 已刷新")
    if do_verify:
        print("[验证记录] outputs/verification.json")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="单机本地版学习接续 skill 的最小 harness")
    ap.add_argument("question", nargs="?", default="继续学习")
    ap.add_argument("--reference", default=None, help="手动指定一份 references 文件名")
    ap.add_argument("--state-dir", default=str(DEFAULT_STATE), help="本地真相源目录")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--verify", action="store_true", help="把真跑出的结果写进 outputs/verification.json")
    ap.add_argument("--save", action="store_true", help="把本轮输出写回本地 week 笔记并刷新 manifest")
    args = ap.parse_args()
    state_dir = Path(args.state_dir).expanduser().resolve()
    ctx = build(args.question, args.reference, state_dir)
    return report(ctx, args.json, args.verify, args.save, state_dir)


if __name__ == "__main__":
    raise SystemExit(main())
