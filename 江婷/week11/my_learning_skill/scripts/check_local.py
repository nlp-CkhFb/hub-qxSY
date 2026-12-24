#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""验收检查器：本地真相源完整性、sha256 派生视图、排除项合规。

不联网、不改动真相源；只有 --refresh 时才刷新 manifest.json。
对应 SKILL.md 验收项：`python3 scripts/check_local.py`。

用法：
  python3 scripts/check_local.py
  python3 scripts/check_local.py --refresh
  python3 scripts/check_local.py --json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STATE = ROOT / "state"
AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".aiff", ".ev4a", ".wma"}
OVERVIEW = "学习进度总览.md"
WEEK_RE = re.compile(r"week(\d+)-复习笔记\.md$")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def allowed(name: str) -> bool:
    low = name.lower()
    return "hw" not in low and Path(name).suffix.lower() not in AUDIO_EXTS


def tracked_files(state: Path) -> list[Path]:
    """真相源 = 总览 + 全部 weekNN 复习笔记；按文件名自动发现新增周。"""
    if not (state / OVERVIEW).exists():
        return []
    return [state / OVERVIEW] + sorted(
        (p for p in state.glob("*.md") if WEEK_RE.search(p.name) and p.name != OVERVIEW),
        key=lambda p: int(WEEK_RE.search(p.name).group(1)),
    )


def refresh_manifest(state: Path) -> dict:
    docs = {
        p.name: {"file": p.name, "sha256": sha(p)}
        for p in tracked_files(state)
        if allowed(p.name)
    }
    manifest = {"docs": docs}
    (state / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state-dir", default=str(DEFAULT_STATE))
    ap.add_argument("--refresh", action="store_true", help="刷新 manifest.json 的 sha256")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    state = Path(args.state_dir).expanduser().resolve()
    checks: list[dict] = []

    def record(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"check": name, "ok": ok, "detail": detail})

    if args.refresh:
        refresh_manifest(state)
        record("manifest 已刷新", True, str(state / "manifest.json"))
        return _report(checks, args.json)

    overview = state / OVERVIEW
    record("总览存在", overview.exists(), OVERVIEW)
    if not overview.exists():
        return _report(checks, args.json)

    text = overview.read_text(encoding="utf-8")
    for section in ("## 当前位置", "## 下一节", "## 检查题"):
        record(f"总览含 {section}", section in text)
    m = re.search(r"当前周[：:]\s*week(\d+)", text)
    record("当前周可解析", bool(m), m.group(0) if m else "未找到 weekNN")
    if m:
        week_file = state / f"week{m.group(1)}-复习笔记.md"
        record(f"本周笔记存在 · {week_file.name}", week_file.exists())
    qs = re.findall(r"^- \[([ xX])\]\s+\S", text.split("## 检查题", 1)[-1].split("## ", 1)[0], re.M)
    record("检查题为可判定复选框", bool(qs), f"{len(qs)} 题，未答 {sum(1 for q in qs if q.lower() == ' ')}")

    bad = [p.name for p in state.iterdir() if p.is_file() and not allowed(p.name)]
    record("state 目录无违规文件（hw / 音频）", not bad, ", ".join(bad) or "无")

    manifest_path = state / "manifest.json"
    record("manifest 存在", manifest_path.exists(), manifest_path.name)
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            docs = manifest.get("docs", {})
            record("manifest 含已登记真相源", bool(docs), f"{len(docs)} 份")
            for name, entry in sorted(docs.items()):
                path = state / entry.get("file", name)
                ok = allowed(name) and path.exists() and sha(path) == entry.get("sha256")
                detail = "一致" if ok else (
                    "命中排除项" if not allowed(name) else
                    "文件不存在" if not path.exists() else "sha256 不符，需跑 --refresh"
                )
                record(f"派生视图一致 · {name}", ok, detail)
            actual = {p.name for p in tracked_files(state)}
            record("新增周已登记", actual == {e.get("file") for e in docs.values()},
                   f"真相源 {sorted(actual)}")
        except Exception as e:
            record("manifest 可解析", False, str(e))

    return _report(checks, args.json)


def _report(checks: list[dict], as_json: bool) -> int:
    failed = [c for c in checks if not c["ok"]]
    if as_json:
        print(json.dumps({"ok": not failed, "passed": len(checks) - len(failed),
                          "failed": len(failed), "checks": checks}, ensure_ascii=False, indent=2))
    else:
        for c in checks:
            print(f"  {'✓' if c['ok'] else '✗'} {c['check']}" + (f"  [{c['detail']}]" if c["detail"] else ""))
        print(f"\n结果：{len(checks) - len(failed)} 通过 / {len(failed)} 失败")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
