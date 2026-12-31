import os
import re
from config import BASE_DIR, SKILLS_DIR


def read_skill(name: str, section: str = "") -> str:
    """读取 skills/<name>.md 正文；private_discipline 会自动追加 my_notes.txt"""
    if not re.fullmatch(r"[a-zA-Z0-9_]+", str(name)):
        return "技能名不合法。"

    path = os.path.join(SKILLS_DIR, f"{name}.md")
    if not os.path.exists(path):
        return f"未找到技能文档：{name}"

    try:
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()
    except Exception as e:
        return f"读取技能失败：{e}"

    if name == "private_discipline":
        notes_path = os.path.join(BASE_DIR, "my_notes.txt")
        if os.path.exists(notes_path):
            try:
                with open(notes_path, "r", encoding="utf-8") as f:
                    extra = f.read().strip()
                if extra:
                    content += f"\n\n## 我的历史复盘笔记\n{extra}"
            except Exception:
                pass

    if section:
        marker = f"## {section}"
        if marker in content:
            content = marker + content.split(marker, 1)[1]
        else:
            return f"技能 {name} 中没有 section：{section}"

    return content[:4000]