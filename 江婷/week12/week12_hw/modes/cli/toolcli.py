"""
命令行工具本体：把 registry 里的联网工具做成子命令。

这个文件可以**脱离 Agent 单独使用**，这一点很重要：
学生可以先用终端亲自敲一遍，确认工具真的能返回数据，再去看 Agent 怎么调它。
否则「工具」永远是个黑盒。

这里提供三个子命令：
  search   → web_search（联网检索）
  extract  → extract_url（读原文）
  dispatch → dispatch_subagent（派发子代理，只回结论）
"""

import argparse
import sys
from pathlib import Path

# 允许直接 `python toolcli.py` 运行（此时没有包上下文，需要手动加路径）
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from tools import registry  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="toolcli",
        description="联网搜索工具命令行。Agent 走 CLI 模式时，它拼的就是这里的命令。",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("search", help="联网搜索网页，返回标题/链接/摘要")
    p.add_argument("--query", required=True)
    p.add_argument("--max-results", type=int, default=5)
    # dest 必须写成工具的真参数名 search_depth：CLI 层没有 schema 帮我们映射，
    # 名字对不上 dispatch 会报「参数不匹配」，模型还会一直原样重试。
    p.add_argument("--depth", dest="search_depth", choices=["basic", "advanced"], default="basic")
    p.add_argument("--topic", choices=["general", "news"], default="general")
    p.add_argument("--days", type=int, default=None)

    p = sub.add_parser("extract", help="按链接读取网页正文")
    p.add_argument("--urls", nargs="+", required=True)
    p.add_argument("--max-chars", type=int, default=1200)

    p = sub.add_parser("dispatch", help="把独立子任务派发给子代理，只回结论")
    p.add_argument("--task", required=True)
    p.add_argument("--role", default="资料核查员")
    p.add_argument("--max-steps", type=int, default=3)

    args = parser.parse_args()
    params = {k: v for k, v in vars(args).items() if k != "command"}
    # argparse 把 --max-results 存成 max_results，正好就是工具的参数名，无需额外映射。

    # 子命令名 → 工具名。命令行用短名便于手敲，内部仍映射到统一工具名。
    impl_name = {
        "search": "web_search",
        "extract": "extract_url",
        "dispatch": "dispatch_subagent",
    }[args.command]

    result = registry.dispatch(impl_name, params)
    print(result.get("content", ""))
    if not result.get("ok"):
        print(f"\n[失败] error_type={result.get('error_type')}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
