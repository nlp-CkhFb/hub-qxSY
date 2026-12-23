"""
三层渐进式披露技能注册表（兼容第 11 周课程 skills/registry.py 约定，并补充 Tier-3 references 加载）。

三层结构：
  Tier 1（启动索引）：index_block() -> 只放 name / description / when_to_use，几十个 token/条，常驻上下文
  Tier 2（正文指令）：load(name) -> 触发或模型调用 load_skill 时加载 SKILL.md 完整步骤与约束
  Tier 3（按需细则与脚本）：load_reference(name, ref_name) -> 读取 references/*.md；scripts/*.py 由工具层执行
"""

from __future__ import annotations

import re
from pathlib import Path

SKILLS_DIR = Path(__file__).resolve().parent

_FRONT = re.compile(r"^---\s*\n(.*?)\n---\s*\n(.*)$", re.S)
_NAME = re.compile(r"^[a-z][a-z0-9_]{2,40}$")


def _parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """解析 YAML 风格前置元信息与正文。"""
    m = _FRONT.match(text)
    if not m:
        return {}, text
    meta: dict[str, str] = {}
    for line in m.group(1).splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
    return meta, m.group(2).strip()


def _skill_dirs(skills_dir: Path | None = None) -> list[Path]:
    root = Path(skills_dir) if skills_dir else SKILLS_DIR
    if not root.exists():
        return []
    return sorted(
        d for d in root.iterdir()
        if d.is_dir() and (d / "SKILL.md").exists() and not d.name.startswith(("__", "."))
    )


def list_skills(skills_dir: Path | None = None) -> list[dict]:
    """只读取各技能 frontmatter + 附属资源清单，不加载正文与 references 内容。"""
    out = []
    for d in _skill_dirs(skills_dir):
        meta, _ = _parse_frontmatter((d / "SKILL.md").read_text(encoding="utf-8"))
        refs_dir = d / "references"
        scripts_dir = d / "scripts"
        refs = sorted(p.name for p in refs_dir.glob("*.md")) if refs_dir.exists() else []
        scripts = sorted(p.name for p in scripts_dir.glob("*.py")) if scripts_dir.exists() else []
        out.append({
            "name": meta.get("name", d.name),
            "description": meta.get("description", ""),
            "when_to_use": meta.get("when_to_use", ""),
            "triggers": meta.get("triggers", ""),
            "version": int(meta.get("version", "1") or 1),
            "references": refs,
            "scripts": scripts,
            "path": str(d / "SKILL.md"),
        })
    return out


def index_block(skills_dir: Path | None = None) -> str:
    """Tier 1：拼进 System Prompt 末尾的精简技能索引，不放具体流程与细则。"""
    items = list_skills(skills_dir)
    if not items:
        return ""
    lines = ["## 可用技能索引（仅索引，需要执行规程时请先调用 load_skill 加载正文）"]
    for s in items:
        refs = f"（含按需参考：{', '.join(s['references'])}）" if s["references"] else ""
        lines.append(f"- {s['name']}：{s['description']}。何时使用：{s['when_to_use']}{refs}")
    return "\n".join(lines)


def triggers_of(skill_meta: dict) -> list[str]:
    """提取触发关键词列表（优先读 frontmatter 的 triggers，缺失时回退 name）。"""
    raw = skill_meta.get("triggers", "")
    parts = [p.strip() for p in re.split(r"[,，、\s]+", raw) if p.strip()]
    return parts or [skill_meta["name"]]


def match(user_query: str, skills_dir: Path | None = None) -> list[str]:
    """基于关键词的确定性前置触发匹配（大小写不敏感）。"""
    q = (user_query or "").lower()
    hits = []
    for s in list_skills(skills_dir):
        if any(kw.lower() in q for kw in triggers_of(s)):
            hits.append(s["name"])
    return hits


def load(name: str, skills_dir: Path | None = None) -> str | None:
    """Tier 2：按名字加载 SKILL.md 完整正文（剥离 frontmatter）。"""
    root = Path(skills_dir) if skills_dir else SKILLS_DIR
    p = root / name / "SKILL.md"
    if not p.exists():
        return None
    _, body = _parse_frontmatter(p.read_text(encoding="utf-8"))
    return body


def load_reference(name: str, ref_name: str, skills_dir: Path | None = None) -> str | None:
    """Tier 3：按需加载 skills/<name>/references/<ref_name>，带路径逃逸防护。"""
    root = Path(skills_dir) if skills_dir else SKILLS_DIR
    refs_dir = (root / name / "references").resolve()
    target = (refs_dir / ref_name).resolve()
    # 严防 ../ 路径穿越
    if refs_dir not in target.parents or not target.is_file():
        return None
    return target.read_text(encoding="utf-8")


def load_full_bundle(name: str, skills_dir: Path | None = None) -> str:
    """将 Tier 2 正文与全部 Tier 3 references 合并返回（用于评测「全量注入 vs 渐进披露」对照）。"""
    body = load(name, skills_dir) or ""
    root = Path(skills_dir) if skills_dir else SKILLS_DIR
    refs_dir = root / name / "references"
    parts = [body]
    if refs_dir.exists():
        for p in sorted(refs_dir.glob("*.md")):
            parts.append(f"### 参考文档：{p.name}\n{p.read_text(encoding='utf-8')}")
    return "\n\n".join(part for part in parts if part)


def propose(
    name: str,
    description: str,
    when_to_use: str,
    body: str,
    triggers: str = "",
    skills_dir: Path | None = None,
) -> Path:
    """把总结好的经验规程按标准结构落盘为 SKILL.md（与第 11 周课程保持一致）。"""
    if not _NAME.match(name):
        raise ValueError(f"非法 skill 名：{name!r}，要求匹配 {_NAME.pattern}")
    root = Path(skills_dir) if skills_dir else SKILLS_DIR
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    header = (
        f"---\n"
        f"name: {name}\n"
        f"description: {description}\n"
        f"when_to_use: {when_to_use}\n"
    )
    if triggers:
        header += f"triggers: {triggers}\n"
    header += "version: 1\n---\n\n"
    path = d / "SKILL.md"
    path.write_text(header + body.strip() + "\n", encoding="utf-8")
    return path
