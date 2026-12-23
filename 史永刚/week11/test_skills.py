"""技能注册表自测：索引/正文分层、触发、正文加载。"""

import sys

from agent import skill_layer
from skills import registry as R


def main():
    failed = 0

    def check(name, cond, detail=""):
        nonlocal failed
        if not cond:
            failed += 1
        print(("PASS  " if cond else "FAIL  ") + name + (f"（{detail}）" if detail else ""))

    items = R.list_skills()
    check("扫描到技能", len(items) >= 1, str([s["name"] for s in items]))
    check("frontmatter 解析", all(s["description"] and s["triggers"] for s in items))

    idx, body = R.index_block(), R.load("research_brief")
    check("索引含技能名", "research_brief" in idx)
    check("索引明显短于正文",
          R.estimate_tokens(idx) < R.estimate_tokens(body),
          f"索引 {R.estimate_tokens(idx)} / 正文 {R.estimate_tokens(body)}")

    positives = [
        "帮我调研一下 RAG 技术的发展趋势，写一份简报",
        "查资料：2026 年 AI Agent 的趋势",
        "给我一份关于 DeepSeek 的综述",
    ]
    negatives = ["现在几点", "帮我算 12*8", "DeepSeek 最近有什么消息", "什么是 RAG"]
    for q in positives:
        check(f"触发：{q[:16]}", "research_brief" in R.match(q))
    for q in negatives:
        check(f"不触发：{q[:16]}", "research_brief" not in R.match(q))

    layer, meta = skill_layer("帮我调研一下 RAG 技术的发展趋势，写一份简报")
    check("命中时注入正文", "【技能正文：research_brief】" in layer and meta["matched"] == ["research_brief"])
    layer2, meta2 = skill_layer("现在几点")
    check("未命中只注入索引", "【技能正文" not in layer2 and meta2["matched"] == [])

    print(f"\n{'全部通过' if not failed else f'{failed} 项失败'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
