"""调研简报自检：检索组数、正文核验数、来源 URL、独立域名、必要小节。"""

import argparse
import json
import re
import sys
from pathlib import Path

URL_RE = re.compile(r"https?://[^\s)>\]]+")
REQUIRED = ("结论摘要", "证据表", "分歧与未证实", "检索词")


def check_trajectory(traj):
    answer = traj.get("answer", "") or ""
    steps = traj.get("steps", []) or []

    searches = [s for s in steps if s.get("tool") == "web_search"]
    fetches = [s for s in steps if s.get("tool") == "fetch_page"]
    queries = {str((s.get("args") or {}).get("query", "")).strip() for s in searches}
    queries.discard("")

    observed = set()
    for s in steps:
        observed |= set(URL_RE.findall(s.get("observation", "") or ""))
        for v in (s.get("args") or {}).values():
            if isinstance(v, str):
                observed |= set(URL_RE.findall(v))

    cited = [u.rstrip("，。.,;；)") for u in URL_RE.findall(answer)]
    domains = {re.sub(r"^https?://", "", u).split("/")[0].lower() for u in cited}

    checks = [
        ("至少 2 组不同检索词", len(queries) >= 2, f"{len(queries)} 组"),
        ("至少 2 次正文抓取", len(fetches) >= 2, f"{len(fetches)} 次"),
        ("简报含来源 URL", len(cited) >= 2, f"{len(cited)} 条"),
        ("至少 2 个独立域名", len(domains) >= 2, "、".join(sorted(domains)) or "无"),
        ("URL 都来自工具返回", set(cited) <= observed,
         "全部可追溯" if set(cited) <= observed else f"多出 {sorted(set(cited) - observed)[:3]}"),
        ("必要小节齐全", all(h in answer for h in REQUIRED),
         "、".join(h for h in REQUIRED if h not in answer) or "ok"),
    ]
    return {
        "ok": all(ok for _, ok, _ in checks),
        "checks": [{"name": n, "ok": ok, "detail": d} for n, ok, d in checks],
    }


def main():
    ap = argparse.ArgumentParser(description="调研简报自检")
    ap.add_argument("trajectory", help="agent.py --save 生成的轨迹 JSON")
    args = ap.parse_args()
    traj = json.loads(Path(args.trajectory).read_text(encoding="utf-8"))
    res = check_trajectory(traj)
    for c in res["checks"]:
        print(("PASS  " if c["ok"] else "FAIL  ") + c["name"] + f"（{c['detail']}）")
    print("\n通过" if res["ok"] else "\n未通过")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
