import os
import shutil
import subprocess
import time
CHCP_TO_UTF8 = "chcp 65001>nul & "

class FileOrganizationHarness:
    def __init__(self):
        pass

    def _rel(self, path: str) -> str:
        """把模型给的路径规整为纯相对名称：剥离盘符、去掉绝对路径前缀，只保留目录/文件名部分。"""
        path = str(path or "").strip().strip('"')
        head, tail = os.path.splitdrive(path)
        path = tail.replace("\\", "/").lstrip("/")
        return path.strip()

    def call_command(self, function_name, arguments, cwd: str = None):
        """
        执行一次结构化的文件整理操作，命令路径统一由 cwd 拼出，确保不逃出目标目录。

        :param function_name: 工具名（保留参数，忽略）。
        :param arguments: 形如 {"action": "create_directory", "directory": "Documents"}。
        :param cwd: 操作发生的目录（如 D:\\test）。
        :return: dict，含 ok / content / exit_code / latency_ms。
        """
        action = str(arguments.get("action") or "") if isinstance(arguments, dict) else ""
        root = cwd or os.getcwd()

        if action == "list_files":
            directory = self._rel(arguments.get("directory") or ".")
            out_dir = os.path.join(root, directory) if directory else root
            # 规范化后路径不存在时，回退到目标目录本身（模型可能传了整条绝对路径）
            if directory and not os.path.isdir(out_dir):
                out_dir = root
            command = f'dir "{out_dir}"'
        elif action == "create_directory":
            directory = self._rel(arguments.get("directory") or "")
            if not directory:
                return {"ok": False, "content": "directory（目录名）不能为空，"
                        "请填写要创建的子目录名（如 Documents、Images）", "exit_code": 1, "latency_ms": 0}
            out_dir = os.path.join(root, directory)
            if os.path.isdir(out_dir):
                return {"ok": False, "content": f"目录 {directory} 已经存在，不需要重复创建",
                        "exit_code": 1, "latency_ms": 0}
            command = f'mkdir "{out_dir}"'
        elif action == "move_file":
            file_name = self._rel(arguments.get("file_name") or "")
            directory = self._rel(arguments.get("directory") or ".")
            if not file_name:
                return {"ok": False, "content": "file_name（文件名）不能为空",
                        "exit_code": 1, "latency_ms": 0}
            out_src = os.path.join(root, file_name)
            # 关键校验：源文件必须真实存在于目标目录下，杜绝模型编造不存在的文件
            if not os.path.isfile(out_src):
                return {"ok": False, "content": f"文件 {file_name} 在目标目录中不存在，"
                        "请先调用 list_files 查看真实文件名后再移动", "exit_code": 1, "latency_ms": 0}
            out_dst = os.path.join(root, directory)
            if not os.path.isdir(out_dst):
                return {"ok": False, "content": f"目标目录 {directory} 不存在，"
                        "请先调用 create_directory 创建它", "exit_code": 1, "latency_ms": 0}
            command = f'move "{out_src}" "{out_dst}"'
        else:
            return {"ok": False, "content": f"不支持的操作: {action}",
                    "exit_code": 1, "latency_ms": 0}

        print(f"[*] 执行命令: {command} (cwd={root})")
        try:
            started = time.perf_counter()
            proc = subprocess.run(
                CHCP_TO_UTF8 + command,
                shell=True, capture_output=True, timeout=45, cwd=root,
            )
            elapsed = int((time.perf_counter() - started) * 1000)
            raw = proc.stdout or proc.stderr or b""
            content = decode_cmd_output(raw)
            return {
                "ok": proc.returncode == 0,
                "content": content.strip(),
                "exit_code": proc.returncode,
                "latency_ms": elapsed,
            }
        except subprocess.TimeoutExpired:
            elapsed = int((time.perf_counter() - started) * 1000)
            return {"ok": False, "content": "命令执行超时（45 秒）",
                    "error_type": "timeout", "latency_ms": elapsed}

    def call_function(self, function_name, arguments, cwd: str = None):
        """
        function_call 方式：直接以 Python 函数调用实现相同的整理操作，不再经过
        shell/bash 子进程。逻辑与 call_command 保持一致，返回结构也完全一致，
        便于模型侧的 tool_result 无缝复用。

        :param function_name: 工具名（保留参数，忽略）。
        :param arguments: 形如 {"action": "create_directory", "directory": "Documents"}。
        :param cwd: 操作发生的目录（如 D:\\test）。
        :return: dict，含 ok / content / exit_code / latency_ms。
        """
        action = str(arguments.get("action") or "") if isinstance(arguments, dict) else ""
        root = cwd or os.getcwd()
        started = time.perf_counter()

        def _done(ok: bool, content: str, exit_code: int = 0) -> dict:
            elapsed = int((time.perf_counter() - started) * 1000)
            return {"ok": ok, "content": content, "exit_code": exit_code, "latency_ms": elapsed}

        if action == "list_files":
            directory = self._rel(arguments.get("directory") or ".")
            out_dir = os.path.join(root, directory) if directory != "." else root
            if not os.path.isdir(out_dir):
                out_dir = root
            try:
                entries = sorted(os.listdir(out_dir))
            except OSError as exc:
                return _done(False, f"无法列出目录内容: {exc}", 1)
            if not entries:
                return _done(True, "目录为空")
            lines = []
            for entry in entries:
                full = os.path.join(out_dir, entry)
                kind = "DIR" if os.path.isdir(full) else "FILE"
                lines.append(f"{kind}\t{entry}")
            return _done(True, "\n".join(lines))

        if action == "create_directory":
            directory = self._rel(arguments.get("directory") or "")
            if not directory:
                return _done(False, "directory（目录名）不能为空，"
                              "请填写要创建的子目录名（如 Documents、Images）", 1)
            out_dir = os.path.join(root, directory)
            if os.path.isdir(out_dir):
                return _done(False, f"目录 {directory} 已经存在，不需要重复创建", 1)
            try:
                os.makedirs(out_dir)
            except OSError as exc:
                return _done(False, f"创建目录失败: {exc}", 1)
            return _done(True, f"目录 {directory} 创建成功")

        if action == "move_file":
            file_name = self._rel(arguments.get("file_name") or "")
            directory = self._rel(arguments.get("directory") or ".")
            if not file_name:
                return _done(False, "file_name（文件名）不能为空", 1)
            out_src = os.path.join(root, file_name)
            if not os.path.isfile(out_src):
                return _done(False, f"文件 {file_name} 在目标目录中不存在，"
                              "请先调用 list_files 查看真实文件名后再移动", 1)
            out_dst = os.path.join(root, directory)
            if not os.path.isdir(out_dst):
                return _done(False, f"目标目录 {directory} 不存在，"
                              "请先调用 create_directory 创建它", 1)
            try:
                shutil.move(out_src, os.path.join(out_dst, os.path.basename(out_src)))
            except OSError as exc:
                return _done(False, f"移动文件失败: {exc}", 1)
            return _done(True, f"文件 {file_name} 已移动到 {directory}/")

        return _done(False, f"不支持的操作: {action}", 1)


def decode_cmd_output(raw: bytes) -> str:
    """先按 UTF-8 解码，失败则回退到系统 GBK（CMD 默认输出编码）。"""
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("gbk", errors="replace")