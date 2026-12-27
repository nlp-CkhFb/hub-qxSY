"""
确定性仓库体检扫描脚本（Skill 第 3 层：scripts/）。

既可被 Harness 工具模块直接导入调用，也可作为独立 CLI 运行：
    python scripts/scan_repo.py <目标项目目录> [--json]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

# 扫描时默认跳过的噪音/依赖/缓存目录
SKIP_DIRS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "node_modules",
    ".venv",
    "venv",
    "env",
    "dist",
    "build",
    ".idea",
    ".vscode",
    "egg-info",
}

# 需要重点审计源码路径/密钥的文本扩展名
TEXT_EXTS = {
    ".py", ".js", ".ts", ".tsx", ".jsx", ".ps1", ".sh", ".bat", ".cmd",
    ".yaml", ".yml", ".toml", ".json", ".ini", ".cfg", ".env", ".md", ".txt",
}

# 可疑个人绝对路径正则（Windows 盘符路径、macOS/Linux 用户目录）
RE_ABS_PATH = re.compile(
    r"(?:[A-Za-z]:\\(?:Users|CK|Antigravity|study|workspace|projects|huggingface)[^\s\"'`<>]*|"
    r"/(?:Users|home)/[A-Za-z0-9_.-]+/[^\s\"'`<>]*)",
    re.IGNORECASE,
)

# 可疑硬编码凭证特征（仅提示风险位置，输出时严格脱敏）
RE_SECRET = re.compile(
    r"(?:sk-[A-Za-z0-9]{16,}|AIza[0-9A-Za-z\-_]{20,}|ghp_[A-Za-z0-9]{20,}|"
    r"(?:API_KEY|SECRET_KEY|ACCESS_TOKEN)\s*=\s*[\"'][A-Za-z0-9\-_]{12,}[\"'])"
)

# 不应直接提交 GitHub 的二进制/权重/大模型后缀
HEAVY_EXTS = {".gguf", ".safetensors", ".pt", ".pth", ".bin", ".ckpt", ".onnx", ".sqlite", ".db"}

# 用于提取真实量化指标线索的正则
RE_METRIC_LINE = re.compile(
    r"(?:\d+(?:\.\d+)?\s*(?:%|ms|s|秒|tokens?|条|个|项|次|MB|GB|KB)|"
    r"(?:通过|pass|passed|准确率|召回率|覆盖率|耗时|延迟|压缩比)[^\n]{0,30}\d+)",
    re.IGNORECASE,
)

REQUIRED_OPENSOURCE_FILES = [
    "README.md",
    "LICENSE",
    ".gitignore",
    ".env.example",
]


def _mask_secret(match_text: str) -> str:
    """对匹配到的敏感串进行严格脱敏，避免日志或报告反向泄露。"""
    s = match_text.strip()
    if len(s) <= 8:
        return "***"
    return f"{s[:4]}...{s[-3:]}"


def _is_placeholder_path(line: str) -> bool:
    """识别文档/示例里常见的教学占位符，降低误报。"""
    lower = line.lower()
    return any(tok in lower for tok in ("/path/to/", "<your", "example", "示例", "说明"))


def scan_repository(target_dir: str, max_hits: int = 8, max_files: int = 600) -> dict:
    """
    对目标目录执行只读、确定性合规与简历线索扫描。

    Args:
        target_dir: 待扫描项目根目录路径。
        max_hits: 每类问题最多返回的代表性命中条数，避免上下文过长。
        max_files: 最多遍历文件数上限，防止误扫超大盘符目录。
    """
    root = Path(target_dir).resolve()
    if not root.exists() or not root.is_dir():
        return {"ok": False, "error": f"目标路径不存在或不是目录：{target_dir}"}

    top_entries = sorted(
        [p.name + ("/" if p.is_dir() else "") for p in root.iterdir() if p.name not in SKIP_DIRS]
    )[:30]

    ext_counts: Counter[str] = Counter()
    total_files = 0
    truncated_walk = False
    path_hits: list[dict] = []
    secret_hits: list[dict] = []
    large_or_heavy: list[dict] = []
    metric_clues: list[dict] = []
    key_docs: list[str] = []

    for cur_dir, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.endswith(".egg-info"))
        for fname in sorted(filenames):
            total_files += 1
            if total_files > max_files:
                truncated_walk = True
                break
            fpath = Path(cur_dir) / fname
            rel = fpath.relative_to(root).as_posix()
            ext = fpath.suffix.lower() or "(no_ext)"
            ext_counts[ext] += 1

            lower_name = fname.lower()
            if lower_name.startswith("readme") or "eval" in rel.lower() or "test" in rel.lower() or "项目记录" in fname:
                if len(key_docs) < 15:
                    key_docs.append(rel)

            try:
                size_bytes = fpath.stat().st_size
            except OSError:
                continue

            if ext in HEAVY_EXTS or size_bytes >= 2 * 1024 * 1024:
                if len(large_or_heavy) < max_hits:
                    large_or_heavy.append({
                        "file": rel,
                        "size_mb": round(size_bytes / (1024 * 1024), 2),
                        "ext": ext,
                    })

            if ext not in TEXT_EXTS or size_bytes > 512 * 1024:
                continue

            try:
                text = fpath.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue

            # 仅对代码/配置文件严格检查绝对路径，Markdown 记录类单独标注
            is_doc = ext in {".md", ".txt"}
            for lineno, line in enumerate(text.splitlines(), start=1):
                if len(path_hits) < max_hits and not is_doc and not _is_placeholder_path(line):
                    m_path = RE_ABS_PATH.search(line)
                    if m_path:
                        path_hits.append({
                            "file": rel,
                            "line": lineno,
                            "snippet": m_path.group(0)[:60],
                        })

                if len(secret_hits) < max_hits:
                    m_sec = RE_SECRET.search(line)
                    if m_sec and "your_" not in line.lower() and "example" not in line.lower():
                        secret_hits.append({
                            "file": rel,
                            "line": lineno,
                            "masked": _mask_secret(m_sec.group(0)),
                        })

                if (lower_name.startswith("readme") or "eval" in rel.lower() or "项目记录" in fname) and len(metric_clues) < max_hits:
                    stripped = line.strip()
                    if stripped and RE_METRIC_LINE.search(stripped):
                        metric_clues.append({
                            "file": rel,
                            "line": lineno,
                            "text": stripped[:90],
                        })
        if truncated_walk:
            break

    missing_files = [name for name in REQUIRED_OPENSOURCE_FILES if not (root / name).exists()]
    # 检查是否有常见依赖描述与测试目录
    has_deps_manifest = any(
        (root / f).exists() for f in ("requirements.txt", "pyproject.toml", "package.json", "environment.yml")
    )
    has_tests_dir = any((root / d).exists() for d in ("tests", "test")) or any("test_" in p for p in key_docs)

    return {
        "ok": True,
        "target_dir": str(root),
        "project_name": root.name,
        "total_files_scanned": min(total_files, max_files),
        "truncated_walk": truncated_walk,
        "top_entries": top_entries,
        "top_extensions": ext_counts.most_common(8),
        "missing_opensource_files": missing_files,
        "has_deps_manifest": has_deps_manifest,
        "has_tests": has_tests_dir,
        "key_docs_and_tests": key_docs,
        "hardcoded_path_hits": path_hits,
        "secret_risk_hits": secret_hits,
        "large_or_heavy_files": large_or_heavy,
        "metric_clues": metric_clues,
    }


def format_scan_summary(report: dict) -> str:
    """将扫描结果格式化为适合小模型阅读的紧凑摘要文本。"""
    if not report.get("ok"):
        return f"扫描失败：{report.get('error', '未知错误')}"

    lines = [
        f"项目名称：{report['project_name']}",
        f"扫描路径：{report['target_dir']}",
        f"文件计数：{report['total_files_scanned']}" + ("（已达上限截断）" if report.get("truncated_walk") else ""),
        f"顶层条目：{', '.join(report['top_entries']) or '空'}",
        f"主要后缀：{', '.join(f'{k}({v})' for k, v in report['top_extensions'])}",
        f"缺失开源常规文件：{', '.join(report['missing_opensource_files']) or '无'}",
        f"依赖清单：{'有' if report['has_deps_manifest'] else '缺失'} | 测试文件/目录：{'有' if report['has_tests'] else '缺失'}",
        f"关键文档/测试路径：{', '.join(report['key_docs_and_tests']) or '无'}",
    ]

    if report["hardcoded_path_hits"]:
        lines.append("【硬编码本地路径线索】")
        for h in report["hardcoded_path_hits"]:
            lines.append(f"  - {h['file']}:{h['line']} -> {h['snippet']}")
    else:
        lines.append("【硬编码本地路径线索】源码中未发现")

    if report["secret_risk_hits"]:
        lines.append("【疑似密钥/凭证线索（已脱敏）】")
        for h in report["secret_risk_hits"]:
            lines.append(f"  - {h['file']}:{h['line']} -> {h['masked']}")
    else:
        lines.append("【疑似密钥/凭证线索】未发现")

    if report["large_or_heavy_files"]:
        lines.append("【大文件或权重文件线索】")
        for h in report["large_or_heavy_files"]:
            lines.append(f"  - {h['file']} ({h['size_mb']} MB, {h['ext']})")
    else:
        lines.append("【大文件或权重文件线索】未发现")

    if report["metric_clues"]:
        lines.append("【文档中已记录的量化指标线索（可用于核验出处）】")
        for c in report["metric_clues"]:
            lines.append(f"  - {c['file']}:{c['line']} | {c['text']}")
    else:
        lines.append("【文档中已记录的量化指标线索】暂无")

    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="开源项目合规与简历亮点扫描器")
    parser.add_argument("target", help="待扫描的项目目录路径")
    parser.add_argument("--json", action="store_true", help="输出原始 JSON 结构")
    args = parser.parse_args()

    res = scan_repository(args.target)
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print(format_scan_summary(res))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
