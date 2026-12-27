#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""离线自测：不联网、不调模型，验证本地版 skill 的三层披露、真相源工具与写回闭环。

用法：
  python3 tests/test_skill_harness.py
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness"))

import run as H                                # noqa: E402
import skills.registry as R                    # noqa: E402

ok = fail = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global ok, fail
    if cond:
        ok += 1
        print(f"  ✓ {name}")
    else:
        fail += 1
        print(f"  ✗ {name}" + (f"  [{detail}]" if detail else ""))


def main() -> int:
    print("[1] frontmatter 与注册表")
    items = R.list_skills()
    check("扫到 1 个自有技能", [s["name"] for s in items] == ["local_learning_sop"],
          str([s["name"] for s in items]))
    s = items[0]
    check("description / when_to_use / triggers 分离",
          all(s.get(k) for k in ("description", "when_to_use", "triggers"))
          and s["triggers"] != s["when_to_use"])
    check("triggers 是可切分的短词表", len(R.triggers_of(s)) >= 5, str(R.triggers_of(s)))
    check("正文含步骤 / 红线 / 验收 / 引用",
          all(k in s["body"] for k in ("## 步骤", "## 红线", "## 验收", "## 引用")))

    print("[2] 命中与误命中")
    cases = [
        ("继续学习", ["local_learning_sop"]),
        ("本地进度怎么看", ["local_learning_sop"]),
        ("下一节讲什么", ["local_learning_sop"]),
        ("帮我对比太极股份和海康威视的营收", []),
        ("太极股份最近有没有什么风险", []),
    ]
    for q, expect in cases:
        got = R.match(q)
        check(f"「{q}」→ {got or '不触发'}", got == expect, f"期望 {expect}")

    print("[3] 三层披露与 token 账本")
    ctx = H.build("继续学习")
    L = ctx["layers"]
    check("索引层远短于全量", L["index_tokens"] * 4 < L["full_all_tokens"],
          f"索引 {L['index_tokens']} / 全量 {L['full_all_tokens']}")
    check("本轮加载小于全量", L["loaded_tokens"] < L["full_all_tokens"],
          f"{L['loaded_tokens']} / {L['full_all_tokens']}")
    check("引用按需（无路由词时按正文第 1 步取 local_state）",
          ctx["references"] == ["local_state.md"], str(ctx["references"]))
    ctx_next = H.build("下一节讲什么")
    check("换问题后引用随之改变", ctx_next["references"] != ctx["references"],
          f"{ctx['references']} vs {ctx_next['references']}")
    ctx_code = H.build("继续学习：week04 代码该怎么按块讲")
    check("代码问题命中讲码规范", "code_walkthrough.md" in ctx_code["references"],
          str(ctx_code["references"]))
    check("计数口径已标明", "tokenizer" in ctx["counter"] or "估算" in ctx["counter"],
          ctx["counter"])

    print("[4] 本地真相源与进度判定")
    st = ctx["state"]
    check("system 注入本地总览与本周笔记",
          H.OVERVIEW in ctx["system"] and st["week_name"] in ctx["system"])
    check("真相源 token 单列报账", L["state_tokens"] > 0, str(L["state_tokens"]))
    check("检查题未答则停在当前节", "补题" in st["decision"] and len(st["unanswered"]) == 2,
          st["decision"])
    check("课程根相对定位可用", (Path(st["course_root"]) / "01基本介绍").exists(),
          st["course_root"])
    # 运行时拼接，避免禁用词清单本身在作业文件里留下明文
    forbidden = ["sync_" + "notes.py", "workbuddy.cn/space/" + "d",
                 "Mac / " + "Win", "dl-code-" + "notes"]
    corpus = "\n".join(p.read_text(encoding="utf-8")
                       for p in ROOT.rglob("*") if p.is_file()
                       and p.suffix in {".md", ".py", ".json"})
    for word in forbidden:
        check(f"全作业无跨端残留 · {word}", word not in corpus)

    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        shutil.copy(ROOT / "state" / H.OVERVIEW, tdir / H.OVERVIEW)
        shutil.copy(ROOT / "state" / st["week_name"], tdir / st["week_name"])
        txt = (tdir / H.OVERVIEW).read_text(encoding="utf-8").replace("- [ ]", "- [x]")
        (tdir / H.OVERVIEW).write_text(txt, encoding="utf-8")
        st2 = H.read_state(tdir)
        check("检查题全答后判定推进", "推进" in st2["decision"] and not st2["unanswered"],
              st2["decision"])
        saved = H.save_turn(tdir, st2, "测试写回内容", "继续学习")
        check("--save 写回本周笔记", bool(saved) and "测试写回内容" in saved.read_text(encoding="utf-8"))
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "check_local.py"), "--state-dir", str(tdir)],
            capture_output=True, text=True)
        check("写回后 manifest 自动刷新且验收通过", proc.returncode == 0,
              (proc.stdout + proc.stderr).strip()[-200:])

    print("[5] 本地验收检查器")
    proc = subprocess.run([sys.executable, str(ROOT / "scripts" / "check_local.py")],
                          capture_output=True, text=True)
    check("check_local.py 可执行且通过", proc.returncode == 0,
          (proc.stdout + proc.stderr).strip()[-200:])
    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        shutil.copytree(ROOT / "state", tdir / "state")
        mf = tdir / "state" / "manifest.json"
        mf.write_text(mf.read_text(encoding="utf-8").replace('"sha256": "', '"sha256": "BAD'),
                      encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "check_local.py"), "--state-dir", str(tdir / "state")],
            capture_output=True, text=True)
        check("篡改 sha256 能被查出", proc.returncode != 0)

    print(f"\n结果：{ok} 通过 / {fail} 失败")
    return 1 if fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
