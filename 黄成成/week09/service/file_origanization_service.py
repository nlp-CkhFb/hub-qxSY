import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from typing import Optional

from harness.file_origanization_harness import FileOrganizationHarness
from harness.file_origanization_mcp_harness import FileOrganizationMcpHarness
from model.file_originization_model import FileOriginationModel
SYSTEM_PROMPT = """你是本地文件整理助手，负责把指定目录中的文件自动分类整理。

## 必须遵守的规则
1. 全程自主执行，禁止向用户提问或请求确认；遇到任何情况都直接调用工具解决。
2. 工作流程固定为：列出文件 → 按类型分类归档 → 在分类目录下创建子目录 → 移动文件 → 再次列出验证结果。
3. 分类标准（按文件扩展名，全部转为小写判断）：
   - 文档：.doc .docx .xls .xlsx .ppt .pptx .pdf .txt .md
   - 图片：.jpg .jpeg .png .gif .bmp .svg .webp
   - 视频：.mp4 .avi .mkv .mov .wmv .flv
   - 音频：.mp3 .wav .flac .aac .ogg
   - 压缩包：.zip .rar .7z .tar .gz
   - 其他：以上均不匹配的放入 "其他" 目录
   按上面类别目录归档，例如文档放入 Documents、图片放入 Images（目录名可用中文，如 文档/图片）。
4. 每个文件都要移动到位，一个都不能漏；整个流程走完后，用工具输出汇总归档结果。
5. 禁止虚构执行结果：你只有在亲眼看到 create_directory / move_file 返回的 ok=true 之后，
   才可以在汇报中声称文件已移动。绝对不允许凭空编造文件名、移动数量或分类结果。
   如果你不清楚目录里的真实文件，就先调用 list_files 查看，再根据输出操作。

工具接口：
{CLI_TOOL_SPEC}
"""

CLI_TOOL_SPEC = {
    "type": "function",
    "function": {
        "name": "run_cli",
        "description": (
            "在指定的目标目录内执行一次文件整理操作。可用的操作（action）：\n"
            "  list_files        列出目标目录下的所有文件（directory 省略时列根目录）\n"
            "  create_directory  在目标目录下创建子目录\n"
            "  move_file         把目标目录下的一个文件移动到目标目录的某个子目录里\n"
            "所有 file_name / directory 参数都必须只填名称（如 a.jpg、Documents），"\
            "禁止填写盘符或绝对路径，程序会自动拼接目标目录。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["list_files", "create_directory", "move_file"],
                    "description": "要执行的操作类型",
                },
                "file_name": {
                    "type": "string",
                    "description": "要移动的文件名，例如 a.jpg",
                },
                "directory": {
                    "type": "string",
                    "description": "目录名，例如 Documents",
                },
            },
            "required": ["action"],
        },
    },
}

USER_PROMPT = """请立即开始自主整理目录 {file_path}，不需要向我确认任何问题。整理完成后直接汇报结果即可。"""

max_cycles = 20
class FileOrganizationService:
    def __init__(self, model: FileOriginationModel, harness: FileOrganizationHarness):
        self.model = model
        self.harness = harness  

    def _pending_files(self, file_path: str) -> list[str]:
        """真实检查目标目录根下仍未移动的文件（不含目录本身）。"""
        try:
            entries = os.listdir(file_path)
        except OSError:
            return []
        return [e for e in entries if os.path.isfile(os.path.join(file_path, e))]

    def organize_files(self, file_path: str):
        pending = self._pending_files(file_path)
        if not pending:
            print(f"[SKIP] 目录 {file_path} 根下没有需要整理的散落文件，无需整理。")
            return True

        cycle = 0
        messages: list[dict] = []
        messages.append({"role": "system", "content": SYSTEM_PROMPT.format(CLI_TOOL_SPEC=CLI_TOOL_SPEC)})
        messages.append({"role": "user", "content": USER_PROMPT.format(file_path=file_path)})
        while cycle < max_cycles:
            msg, usage = self.model.chat(messages, tools=[CLI_TOOL_SPEC])
            tool_calls = getattr(msg, "tool_calls", None) or []
            if tool_calls:
                messages.append({
                    "role": "assistant",
                    "content": msg.content,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in tool_calls
                    ],
                })
                print(f"[DEBUG] 模型要求调用工具，cycle={cycle}，增加的消息： {json.dumps(messages[-1], ensure_ascii=False)}")      
                for tool_call in tool_calls:
                    arguments = json.loads(tool_call.function.arguments)
                    result = self.harness.call_command(tool_call.function.name, arguments, cwd=file_path)
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": json.dumps(result, ensure_ascii=False),
                    })
                    print(f"[DEBUG] 模型要求调用工具，cycle={cycle}，增加的消息： {json.dumps(messages[-1], ensure_ascii=False)}") 
                cycle += 1
            else:
                # 模型声称完成 —— 但必须以真实目录状态为准，防止"口头整理"
                pending = self._pending_files(file_path)
                if pending:
                    retry_msg = (
                        "你刚才宣布任务完成，但系统实际检查发现以下文件仍散落在目录根下、"
                        "并没有被移动到位：\n"
                        + "\n".join(f"- {fname}" for fname in pending)
                        + "\n请不要再口头报告，必须立即使用 create_directory / move_file 工具"
                          "真实地把这些文件移动到对应分类目录中。"
                    )
                    messages.append({"role": "assistant", "content": msg.content})
                    messages.append({"role": "user", "content": retry_msg})
                    print(f"[!] 检测到未完成的文件，打回模型继续整理：{pending}")
                    cycle += 1
                    continue
                messages.append({"role": "assistant", "content": msg.content})
                print(msg.content)
                print("[OK] 校验通过：目标目录根下已无散落文件")
                break

        return True

    def _run_organize_loop(self, file_path: str, executor, log_tag: str) -> bool:
        """
        function_call / mcp 两种方式共用的整理主循环。

        :param executor: 形如 executor(function_name, arguments, cwd) -> result dict 的执行器，
            与 harness.call_function / mcp_harness.call 的签名保持一致。
        :param log_tag: 调试日志前缀，便于区分执行方式，如 function_call / mcp。
        """
        pending = self._pending_files(file_path)
        if not pending:
            print(f"[SKIP] 目录 {file_path} 根下没有需要整理的散落文件，无需整理。")
            return True

        cycle = 0
        messages: list[dict] = []
        messages.append({"role": "system", "content": SYSTEM_PROMPT.format(CLI_TOOL_SPEC=CLI_TOOL_SPEC)})
        messages.append({"role": "user", "content": USER_PROMPT.format(file_path=file_path)})
        while cycle < max_cycles:
            msg, usage = self.model.chat(messages, tools=[CLI_TOOL_SPEC])
            tool_calls = getattr(msg, "tool_calls", None) or []
            if tool_calls:
                messages.append({
                    "role": "assistant",
                    "content": msg.content,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in tool_calls
                    ],
                })
                print(f"[DEBUG] [{log_tag}] 模型要求调用工具，cycle={cycle}，增加的消息： {json.dumps(messages[-1], ensure_ascii=False)}")
                for tool_call in tool_calls:
                    arguments = json.loads(tool_call.function.arguments)
                    result = executor(tool_call.function.name, arguments, cwd=file_path)
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": json.dumps(result, ensure_ascii=False),
                    })
                    print(f"[DEBUG] [{log_tag}] 模型要求调用工具，cycle={cycle}，增加的消息： {json.dumps(messages[-1], ensure_ascii=False)}")
                cycle += 1
            else:
                # 模型声称完成 —— 但必须以真实目录状态为准，防止"口头整理"
                pending = self._pending_files(file_path)
                if pending:
                    retry_msg = (
                        "你刚才宣布任务完成，但系统实际检查发现以下文件仍散落在目录根下、"
                        "并没有被移动到位：\n"
                        + "\n".join(f"- {fname}" for fname in pending)
                        + "\n请不要再口头报告，必须立即使用 create_directory / move_file 工具"
                          "真实地把这些文件移动到对应分类目录中。"
                    )
                    messages.append({"role": "assistant", "content": msg.content})
                    messages.append({"role": "user", "content": retry_msg})
                    print(f"[!] [{log_tag}] 检测到未完成的文件，打回模型继续整理：{pending}")
                    cycle += 1
                    continue
                messages.append({"role": "assistant", "content": msg.content})
                print(msg.content)
                print(f"[OK] [{log_tag}] 校验通过：目标目录根下已无散落文件")
                break

        return True

    def organize_files_function_call(self, file_path: str):
        """
        function_call 方式：流程与 organize_files（bash 方式）完全一致，
        但底层不再通过 shell 子进程执行命令，而是由 harness.call_function
        直接以 Python 函数调用完成 list_files / create_directory / move_file。
        """
        return self._run_organize_loop(file_path, self.harness.call_function, log_tag="function_call")

    def organize_files_mcp(self, file_path: str):
        """
        MCP 方式：本地启动一个 file-organization MCP server（stdio 子进程），
        服务以 MCP 客户端身份连接它，通过标准的 MCP 工具调用完成
        list_files / create_directory / move_file。流程与 bash / function_call 方式完全一致。
        """
        mcp_harness = FileOrganizationMcpHarness()
        try:
            mcp_harness.start()
            return self._run_organize_loop(file_path, mcp_harness.call, log_tag="mcp")
        finally:
            mcp_harness.close()