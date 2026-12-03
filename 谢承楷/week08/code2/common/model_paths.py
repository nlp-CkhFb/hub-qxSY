"""
预训练模型路径解析（code2：基座换成本地 RoBERTa）

与 code/ 的区别：
  code/  用课程提供的 bert-base-chinese；
  code2/ 用本地中文 RoBERTa（F:\\huggingface_cache\\models\\roberta）。
  该目录的 config.json 里 model_type=bert、hidden_size=768、12 层，
  属于 BERT 架构的中文 RoBERTa 权重，因此 BertTokenizer / BertModel 可直接加载。

使用方式（脚本里先 sys.path.insert 到项目根，再）：
  from common.model_paths import resolve_model_path, BERT_MODEL_DIR
  BERT_PATH = resolve_model_path(BERT_MODEL_DIR)

路径解析优先级：
  1. 绝对路径（本项目的默认值就是绝对路径）
  2. 调用方显式给的目录（extra_roots）
  3. 项目内 models/<dir_name>
  4. 向上逐级查找 pretrain_models/<dir_name>
"""

from pathlib import Path

# ── 模型目录（默认使用本地 RoBERTa）────────────────────────────────────────
BERT_MODEL_DIR = r"F:\huggingface_cache\models\roberta"

PRETRAIN_DIR_NAME = "pretrain_models"


def _is_model_dir(path: Path) -> bool:
    """目录里必须有真实权重文件才算模型（避免拿到半下载的空目录）"""
    if not path.is_dir():
        return False
    if any(path.glob("*.safetensors")):
        return True
    return (path / "pytorch_model.bin").exists()


def candidate_paths(dir_name: str, extra_roots: list[Path] | None = None) -> list[Path]:
    """列出所有候选路径（供 resolve_model_path 使用，也便于报错时展示）"""
    here = Path(__file__).resolve()
    candidates: list[Path] = []

    # 绝对路径直接作为唯一候选
    p = Path(dir_name)
    if p.is_absolute():
        return [p]

    for root in (extra_roots or []):
        candidates.append(Path(root) / dir_name)

    # 项目内 models/
    for parent in here.parents:
        candidates.append(parent / "models" / dir_name)
        if (parent / "README.md").exists() or (parent / "requirements.txt").exists():
            break

    # 向上逐级查找 pretrain_models/
    for parent in here.parents:
        candidates.append(parent / PRETRAIN_DIR_NAME / dir_name)

    return candidates


def resolve_model_path(dir_name: str = BERT_MODEL_DIR,
                       extra_roots: list[Path] | None = None) -> Path:
    """
    定位本地模型目录：
      1. 绝对路径直接校验
      2. 调用方显式给的目录（extra_roots）
      3. 项目内 models/<dir_name>
      4. 向上逐级查找 pretrain_models/<dir_name>
      5. 报错并给出已尝试路径（不静默回退到联网下载，保证离线可用）
    """
    for path in candidate_paths(dir_name, extra_roots):
        if _is_model_dir(path):
            return path

    raise FileNotFoundError(
        f"未找到本地模型：{dir_name}\n"
        f"已尝试的路径：\n  " + "\n  ".join(str(c) for c in candidate_paths(dir_name, extra_roots)) + "\n\n"
        f"请确认 RoBERTa 目录存在且包含 pytorch_model.bin（当前默认：{BERT_MODEL_DIR}）。"
    )


if __name__ == "__main__":
    print(f"{BERT_MODEL_DIR} -> {resolve_model_path(BERT_MODEL_DIR)}")
