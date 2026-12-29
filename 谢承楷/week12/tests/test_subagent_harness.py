"""
本地一拖二异步 Subagent 工作台自动化测试套件。

覆盖：
1. 工具调用文本与畸形 JSON 容错恢复（<tool_call> + BFS 修复）
2. 异步一拖二并发证明（两个子代理各耗时 0.25s，并发总耗时 < 0.45s）
3. 深度与权限护栏（子代理 tools 不包含 spawn_subagent；未回收子代理拦截门禁）
4. 多轮连续对话上下文传递
5. 标准库 Web 服务端 API 与 SSE 流式轨迹端到端验证
"""

from __future__ import annotations

import json
import sys
import threading
import time
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.llm_client import _loads_loose, tool_calls_from_text
from harness.orchestrator import WorkbenchService
from harness.subagent_manager import SubagentManager
from harness.tools import WorkspaceToolSet
from serve import WorkbenchHandler


def _tc(cid: str, name: str, args: dict):
    return SimpleNamespace(
        id=cid,
        type="function",
        function=SimpleNamespace(name=name, arguments=json.dumps(args, ensure_ascii=False)),
    )


class TestLLMRecovery(unittest.TestCase):
    def test_recover_multi_tool_calls_and_loose_json(self):
        raw = '{{"name": "spawn_subagent", "arguments": {"role": "侦察员", "task_desc": "查目录"}}}'
        obj = _loads_loose(raw)
        self.assertIsNotNone(obj)
        self.assertEqual(obj["name"], "spawn_subagent")

        text = (
            '<tool_call>\n'
            '{"name": "spawn_subagent", "arguments": {"role": "A", "task_desc": "t1"}}\n'
            ',{"name": "spawn_subagent", "arguments": {"role": "B", "task_desc": "t2"}}\n'
            '</tool_call>'
        )
        tcs = tool_calls_from_text(text)
        self.assertEqual(len(tcs), 2)
        self.assertEqual(json.loads(tcs[1].function.arguments)["role"], "B")


class TestParallelSubagents(unittest.TestCase):
    def test_concurrent_one_drag_two_speed_and_depth_guard(self):
        seen_sub_tool_names: list[list[str]] = []

        def fake_chat(messages, tools=None, temperature=0.0, max_tokens=800):
            sys_msg = messages[0]["content"]
            last_user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
            # 区分是子代理还是主代理请求
            if "后台子代理" in sys_msg:
                seen_sub_tool_names.append([t["function"]["name"] for t in (tools or [])])
                has_tool_resp = any(m["role"] == "tool" for m in messages)
                if not has_tool_resp:
                    time.sleep(0.25)
                    return SimpleNamespace(
                        content="",
                        tool_calls=[_tc("sub_tc", "list_dir", {"dir_path": str(ROOT)})],
                    ), {"prompt": 50, "completion": 20}
                return SimpleNamespace(
                    content=f"子代理完成：{last_user[:20]} 核实目录含 serve.py。",
                    tool_calls=[],
                ), {"prompt": 80, "completion": 30}

            # 主代理逻辑
            tool_results = [m for m in messages if m["role"] == "tool"]
            if len(tool_results) == 0:
                # 第1轮：同时派生 2 个后台子代理
                return SimpleNamespace(
                    content="我将派出 2 个子代理并行调研。",
                    tool_calls=[
                        _tc("m1", "spawn_subagent", {"role": "目录侦察员", "task_desc": "列出目录"}),
                        _tc("m2", "spawn_subagent", {"role": "入口核查员", "task_desc": "检查入口"}),
                    ],
                ), {"prompt": 100, "completion": 40}
            if len(tool_results) == 2:
                # 第2轮：调用 wait_subagents 回收
                return SimpleNamespace(
                    content="",
                    tool_calls=[_tc("m3", "wait_subagents", {})],
                ), {"prompt": 120, "completion": 20}
            return SimpleNamespace(
                content="综合 2 个子代理汇报，工作台结构完整。",
                tool_calls=[],
            ), {"prompt": 150, "completion": 40}

        svc = WorkbenchService(chat_fn=fake_chat)
        t0 = time.perf_counter()
        run_state = svc.start_chat_run(query="用一拖二检查项目", target_dir=str(ROOT))
        # 等待结束
        for _ in range(100):
            if run_state.status != "running":
                break
            time.sleep(0.03)
        elapsed = time.perf_counter() - t0

        snap = run_state.to_dict()
        self.assertEqual(snap["status"], "completed")
        self.assertEqual(len(snap["subagents"]), 2)
        # 两个子代理各自 sleep 0.25s，若真并发耗时应远小于串行 0.50s
        self.assertLess(elapsed, 0.45, f"未体现真实并发，耗时 {elapsed:.3f}s")
        # 深度护栏：子代理工具列表中严禁出现 spawn_subagent，且应包含 web_search
        for names in seen_sub_tool_names:
            self.assertNotIn("spawn_subagent", names)
            self.assertNotIn("wait_subagents", names)
            self.assertIn("web_search", names)

    def test_web_search_parses_rss(self):
        from unittest.mock import MagicMock, patch

        sample_rss = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<rss><channel><item>'
            '<title>香港近期焦点动态 - 测试媒体</title>'
            '<pubDate>Tue, 29 Dec 2026 01:00:00 GMT</pubDate>'
            '<link>https://example.com/news/1</link>'
            '<description>&lt;a href="https://example.com"&gt;详情&lt;/a&gt; 经贸数据发布</description>'
            '</item></channel></rss>'
        ).encode("utf-8")

        mock_resp = MagicMock()
        mock_resp.read.return_value = sample_rss
        mock_resp.__enter__.return_value = mock_resp
        mock_resp.__exit__.return_value = False

        ws = WorkspaceToolSet(default_root=str(ROOT))
        with patch("urllib.request.urlopen", return_value=mock_resp):
            res = ws.call("web_search", {"query": "香港", "max_results": 3})
        self.assertTrue(res["ok"])
        self.assertIn("香港近期焦点动态", res["content"])
        self.assertIn("29 Dec 2026", res["content"])

    def test_uncollected_subagent_guard_blocks_early_exit(self):
        events: list[dict] = []

        def fake_chat(messages, tools=None, temperature=0.0, max_tokens=800):
            sys_msg = messages[0]["content"]
            if "后台子代理" in sys_msg:
                return SimpleNamespace(content="子代理已完成。", tool_calls=[]), {"prompt": 10, "completion": 10}

            has_spawn = any(m["role"] == "tool" and "sub_1" in m["content"] for m in messages)
            has_wait = any(m["role"] == "tool" and "results" in m["content"] for m in messages)
            if not has_spawn:
                return SimpleNamespace(
                    content="",
                    tool_calls=[_tc("c1", "spawn_subagent", {"role": "R", "task_desc": "T"})],
                ), {"prompt": 10, "completion": 10}
            if has_spawn and not has_wait:
                # 模型尝试不调 wait_subagents 就偷懒回答，应该被拦截
                if not any(m["role"] == "user" and "wait_subagents" in m["content"] for m in messages):
                    return SimpleNamespace(content="偷懒直接答完", tool_calls=[]), {"prompt": 10, "completion": 10}
                return SimpleNamespace(content="", tool_calls=[_tc("c2", "wait_subagents", {})]), {"prompt": 10, "completion": 10}
            return SimpleNamespace(content="回收子代理后的最终回答。", tool_calls=[]), {"prompt": 10, "completion": 10}

        svc = WorkbenchService(chat_fn=fake_chat)
        run_state = svc.start_chat_run(query="测试门禁", target_dir=str(ROOT))
        for _ in range(100):
            if run_state.status != "running":
                break
            time.sleep(0.02)
        snap = run_state.to_dict()
        self.assertEqual(snap["status"], "completed")
        self.assertTrue(any(e["type"] == "intervention" for e in snap["events"]))
        self.assertIn("回收子代理后", snap["final_answer"])

    def test_max_concurrent_limit(self):
        def slow_chat(messages, tools=None, temperature=0.0, max_tokens=800):
            time.sleep(0.2)
            return SimpleNamespace(content="ok", tool_calls=[]), {"prompt": 5, "completion": 5}

        mgr = SubagentManager(default_root=str(ROOT), max_concurrent=2, chat_fn=slow_chat)
        try:
            r1 = mgr.call("spawn_subagent", {"role": "A", "task_desc": "t1"})
            r2 = mgr.call("spawn_subagent", {"role": "B", "task_desc": "t2"})
            r3 = mgr.call("spawn_subagent", {"role": "C", "task_desc": "t3"})
            self.assertTrue(r1["ok"])
            self.assertTrue(r2["ok"])
            self.assertFalse(r3["ok"])
            self.assertIn("上限", r3["content"])
            mgr.call("wait_subagents", {})
        finally:
            mgr.shutdown()


class TestWebServerAPI(unittest.TestCase):
    def test_http_endpoints_and_sse_stream(self):
        import serve

        def mock_chat(messages, tools=None, temperature=0.0, max_tokens=800):
            return SimpleNamespace(content="Web 端测试回答正常。", tool_calls=[]), {"prompt": 20, "completion": 10}

        old_service = serve.SERVICE
        serve.SERVICE = WorkbenchService(chat_fn=mock_chat)
        server = ThreadingHTTPServer(("127.0.0.1", 0), WorkbenchHandler)
        port = server.server_address[1]
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()

        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=3) as r:
                self.assertEqual(r.status, 200)
                self.assertIn("本地一拖二", r.read().decode("utf-8"))

            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/chat",
                data=json.dumps({"query": "你好", "session_id": "s_test"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=3) as r:
                run_id = json.loads(r.read().decode("utf-8"))["run_id"]

            # 读取 SSE 流直到 run_finished
            stream_lines = []
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/runs/{run_id}/stream", timeout=5) as r:
                for raw_line in r:
                    line = raw_line.decode("utf-8").strip()
                    if line.startswith("data: "):
                        ev = json.loads(line[6:])
                        stream_lines.append(ev)
                        if ev.get("type") == "run_finished":
                            break
            self.assertTrue(any(e["type"] == "run_finished" and "正常" in e["final_answer"] for e in stream_lines))

            # 校验多轮会话已入历史
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/sessions/s_test", timeout=3) as r:
                sess = json.loads(r.read().decode("utf-8"))
                self.assertEqual(len(sess["messages"]), 2)
        finally:
            server.shutdown()
            server.server_close()
            serve.SERVICE = old_service


if __name__ == "__main__":
    unittest.main(verbosity=2)
