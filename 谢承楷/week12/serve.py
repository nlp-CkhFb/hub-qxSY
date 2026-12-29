"""
单机 Web 工作台服务端（Python 标准库 ThreadingHTTPServer + 原生 SSE 流）。

启动：
    python serve.py [--host 127.0.0.1] [--port 8000]
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common import llm_client
from harness.orchestrator import WorkbenchService

PAGE_PATH = ROOT / "page" / "index.html"
SERVICE = WorkbenchService()


def _json_bytes(obj: dict | list) -> bytes:
    return json.dumps(obj, ensure_ascii=False).encode("utf-8")


class WorkbenchHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args) -> None:
        # 仅保留简短非阻塞日志
        sys.stderr.write(f"[http] {self.address_string()} - {fmt % args}\n")

    def _send_json(self, status: int, data: dict | list) -> None:
        raw = _json_bytes(data)
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> dict:
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path in ("/", "/index.html"):
            if not PAGE_PATH.is_file():
                self._send_json(404, {"error": "缺少 page/index.html"})
                return
            raw = PAGE_PATH.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)
            return

        if path == "/api/health":
            server_info = llm_client.probe_server()
            default_dir = os.getenv("DEFAULT_TARGET_DIR", str(ROOT))
            self._send_json(200, {
                "web_ok": True,
                "default_target_dir": default_dir,
                "llm": server_info,
            })
            return

        if path.startswith("/api/sessions/"):
            sid = path.split("/api/sessions/", 1)[1].strip("/")
            self._send_json(200, SERVICE.get_session_state(sid))
            return

        if path.startswith("/api/runs/") and path.endswith("/stream"):
            run_id = path[len("/api/runs/"):-len("/stream")].strip("/")
            run_state = SERVICE.get_run(run_id)
            if not run_state:
                self._send_json(404, {"error": f"未找到运行实例 {run_id}"})
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.end_headers()

            backlog, q = run_state.subscribe()
            try:
                for ev in backlog:
                    chunk = f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode("utf-8")
                    self.wfile.write(chunk)
                    self.wfile.flush()
                    if ev.get("type") == "run_finished":
                        return

                while True:
                    try:
                        ev = q.get(timeout=15.0)
                        chunk = f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode("utf-8")
                        self.wfile.write(chunk)
                        self.wfile.flush()
                        if ev.get("type") == "run_finished":
                            break
                    except queue.Empty:
                        # 心跳保活
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            finally:
                run_state.unsubscribe(q)
            return

        if path.startswith("/api/runs/"):
            run_id = path[len("/api/runs/"):].strip("/")
            run_state = SERVICE.get_run(run_id)
            if not run_state:
                self._send_json(404, {"error": f"未找到运行实例 {run_id}"})
                return
            self._send_json(200, run_state.to_dict())
            return

        self._send_json(404, {"error": f"未知路径：{path}"})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        try:
            body = self._read_json_body()
        except Exception as e:
            self._send_json(400, {"error": f"请求 JSON 无效：{e}"})
            return

        if path == "/api/chat":
            query = (body.get("query") or "").strip()
            if not query:
                self._send_json(400, {"error": "query 不能为空"})
                return
            target_dir = (body.get("target_dir") or os.getenv("DEFAULT_TARGET_DIR", str(ROOT))).strip()
            session_id = (body.get("session_id") or "").strip() or None
            max_steps = max(2, min(12, int(body.get("max_steps") or 8)))
            run_state = SERVICE.start_chat_run(
                query=query,
                target_dir=target_dir,
                session_id=session_id,
                max_steps=max_steps,
            )
            self._send_json(200, {
                "run_id": run_state.run_id,
                "session_id": run_state.session_id,
                "target_dir": run_state.target_dir,
            })
            return

        if path == "/api/sessions/reset":
            session_id = (body.get("session_id") or "").strip() or None
            sess = SERVICE.reset_session(session_id)
            self._send_json(200, {"ok": True, "session_id": sess["session_id"]})
            return

        self._send_json(404, {"error": f"未知接口：{path}"})


def main() -> None:
    parser = argparse.ArgumentParser(description="本地一拖二 Subagent Web 工作台")
    parser.add_argument("--host", default=os.getenv("WEB_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("WEB_PORT", "8000")))
    args = parser.parse_args()

    httpd = ThreadingHTTPServer((args.host, args.port), WorkbenchHandler)
    print(f"Web 工作台已启动：http://{args.host}:{args.port}/")
    print(f"期望 llama-server 地址：{llm_client.get_base_url()}（模型：{llm_client.get_model()}）")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n正在关闭服务...")
        httpd.server_close()


if __name__ == "__main__":
    main()
