"""
命令行工具本体：把 registry 里的六个计算器工具做成子命令。

可以脱离 Agent 单独敲：
  python toolcli.py add --a 3 --b 5
  python toolcli.py divide --a 81 --b 9
确认工具真的能算，再去看 Agent 怎么调它。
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
        description="计算器工具命令行。Agent 走 CLI 模式时，它拼的就是这里的命令。",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    for cmd in ("add", "subtract", "multiply", "divide"):
        p = sub.add_parser(cmd, help={
            "add": "加法", "subtract": "减法", "multiply": "乘法", "divide": "除法",
        }[cmd])
        p.add_argument("--a", type=float, required=True)
        p.add_argument("--b", type=float, required=True)

    p = sub.add_parser("power", help="乘方")
    p.add_argument("--base", type=float, required=True)
    p.add_argument("--exponent", type=float, required=True)

    p = sub.add_parser("sqrt", help="开平方")
    p.add_argument("--value", type=float, required=True)

    args = parser.parse_args()
    params = {k: v for k, v in vars(args).items() if k != "command"}

    # 子命令名与工具名一致，无需映射
    result = registry.dispatch(args.command, params)
    print(result.get("content", ""))
    if not result.get("ok"):
        print(f"\n[失败] error_type={result.get('error_type')}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
