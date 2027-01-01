"""技能注册表：索引常驻、正文按需（渐进式披露）。"""

import re
from pathlib import Path

SKILLS_DIR = Path(__file__).resolve().parent

_FRONT = re.compile(r"^---\n(.*?)\n---\n?(.*)$", re.S)


def _parse(text):
    m = _FRONT.match(text)
    if not m:
        return {}, text
    meta = {}
    for line in m.group(1).splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        meta[k.strip()] = v.strip().strip('"').strip("'")
    return meta, m.group(2)


def list_skills():
    out = []
    if not SKILLS_DIR.exists():
        return out
    for p in sorted(SKILLS_DIR.iterdir()):
        f = p / "SKILL.md"
        if not p.is_dir() or not f.exists():
            continue
        meta, body = _parse(f.read_text(encoding="utf-8"))
        out.append({
            "name": meta.get("name") or p.name,
            "description": meta.get("description", ""),
            "when_to_use": meta.get("when_to_use", ""),
            "triggers": meta.get("triggers", ""),
            "version": meta.get("version", "1"),
            "body": body.strip(),
            "dir": p,
            "path": f,
        })
    return out


def index_block():
    items = list_skills()
    if not items:
        return ""
    lines = ["【可用技能】（命中后会加载完整流程）"]
    for s in items:
        lines.append(f"- {s['name']}：{s['description']}｜何时用：{s['when_to_use']}")
    return "\n".join(lines)


def triggers_of(skill):
    raw = (skill.get("triggers") or "").strip()
    if raw:
        return [t for t in re.split(r"[,，、\s]+", raw) if t]
    return [t for t in re.split(r"[,，、；;。\s]+", skill.get("when_to_use", "")) if len(t) >= 2]


def match(question, threshold=1):
    q = question or ""
    hits = []
    for s in list_skills():
        score = sum(1 for t in triggers_of(s) if t and t in q)
        if score >= threshold:
            hits.append((s["name"], score))
    hits.sort(key=lambda x: x[1], reverse=True)
    return [n for n, _ in hits]


def load(name):
    for s in list_skills():
        if s["name"] == name:
            return s["body"]
    return ""


def estimate_tokens(text):
    """粗略估算：每个汉字/标点 1 token，英文/数字按词。没有本地 tokenizer 时使用。"""
    return len(re.findall(r"[\u4e00-\u9fff]|[A-Za-z0-9_]+|[^\s]", text or ""))


def stats():
    items = list_skills()
    return {
        "count": len(items),
        "index_tokens": estimate_tokens(index_block()),
        "skills": [{"name": s["name"], "body_tokens": estimate_tokens(s["body"])} for s in items],
    }


if __name__ == "__main__":
    for s in list_skills():
        print(s["name"], "|", s["path"])
    print()
    print("index_tokens(est) =", estimate_tokens(index_block()))
    for s in list_skills():
        print(f"body_tokens(est) {s['name']} =", estimate_tokens(s["body"]))
