"""技能加载器：把 SKILL.md 做成“索引常驻、正文按需”的渐进式披露。

和 week11 的 skills/registry.py 保持同一思路：
- 索引只放 name / description / when_to_use，每轮都读也不会太贵；
- 触发词单独放 triggers，给规则匹配用；
- 命中后才读正文，正文里再引用 references/ 下的长文档。
"""

from __future__ import annotations

import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SKILLS_DIR = PROJECT_ROOT / "skills"

_FRONT = re.compile(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", re.S)


def _parse(text: str) -> tuple[dict, str]:
    """解析 frontmatter；格式不对就退回纯正文，不因为一个坏技能中断启动。"""
    match = _FRONT.match(text.lstrip("\ufeff"))
    if not match:
        return {}, text
    meta: dict[str, str] = {}
    for line in match.group(1).splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        meta[key.strip()] = value.strip().strip('"').strip("'")
    return meta, match.group(2)


def list_skills(skills_dir: Path | None = None) -> list[dict]:
    """每个子目录一个技能，缺少 SKILL.md 的目录直接跳过。"""
    root = Path(skills_dir) if skills_dir else SKILLS_DIR
    out: list[dict] = []
    if not root.exists():
        return out
    for folder in sorted(root.iterdir()):
        file = folder / "SKILL.md"
        if not folder.is_dir() or not file.exists():
            continue
        meta, body = _parse(file.read_text(encoding="utf-8"))
        out.append(
            {
                "name": meta.get("name") or folder.name,
                "description": meta.get("description", ""),
                "when_to_use": meta.get("when_to_use", ""),
                "triggers": meta.get("triggers", ""),
                "version": meta.get("version", "1"),
                "body": body.strip(),
                "path": file,
            }
        )
    return out


def _terms(text: str) -> list[str]:
    raw = re.sub(r"[，。、；：（）()/|｜「」\"'']", " ", text)
    return [term for term in raw.split() if len(term) >= 2]


def triggers_of(skill: dict) -> list[str]:
    """优先用显式 triggers；没有时退回 when_to_use 中能直接命中的中文短语。"""
    raw = (skill.get("triggers") or "").strip()
    if raw:
        return [term for term in re.split(r"[,，、\s]+", raw) if term]
    return _terms(skill.get("when_to_use", ""))


def match(question: str, threshold: int = 1, skills_dir: Path | None = None) -> list[str]:
    """规则匹配，返回按命中词数降序排列的技能名。"""
    question = question or ""
    hits: list[tuple[str, int]] = []
    for skill in list_skills(skills_dir):
        score = sum(1 for term in triggers_of(skill) if term.lower() in question.lower())
        if score >= threshold:
            hits.append((skill["name"], score))
    hits.sort(key=lambda item: item[1], reverse=True)
    return [name for name, _ in hits]


def load(name: str, skills_dir: Path | None = None) -> str:
    for skill in list_skills(skills_dir):
        if skill["name"] == name:
            return skill["body"]
    return ""


def index_block(skills_dir: Path | None = None) -> str:
    skills = list_skills(skills_dir)
    if not skills:
        return ""
    lines = ["【可用技能】（需要时展开完整流程）"]
    for skill in skills:
        lines.append(
            f"- {skill['name']}：{skill['description']}｜何时用：{skill['when_to_use']}"
        )
    return "\n".join(lines)


def context_for(question: str, skills_dir: Path | None = None) -> dict:
    """返回本轮 harness 需要的技能上下文。

    命中一个或多个技能时全部展开；未命中但用户显式提到技能名时也允许加载。
    """
    root = Path(skills_dir) if skills_dir else SKILLS_DIR
    names = match(question, skills_dir=root)
    if not names:
        names = [s["name"] for s in list_skills(root) if s["name"] in question]
    loaded = []
    bodies = []
    for name in names:
        body = load(name, root)
        if body:
            loaded.append(name)
            bodies.append(f"## 已加载技能：{name}\n\n{body}")
    return {
        "index": index_block(root),
        "matched": names,
        "loaded": loaded,
        "body": "\n\n".join(bodies),
    }
