"""
Week 11 Skill + Harness 自动化回归测试套件。

覆盖：
1. 三层渐进式披露注册表（index_block / match / load / load_reference 防穿越 / propose）
2. 确定性仓库扫描器（硬编码路径、脱敏密钥、缺失文件、指标线索）
3. LLM 工具调用宽容修复（_loads_loose / _tool_calls_from_text）
4. 上下文管理器（五区块账本、externalize 句柄化与 recall_result 取回）
5. ReAct Harness 端到端闭环（Mock 模式下验证 progressive vs no_skill vs full_skill）
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.llm_client import _loads_loose, _tool_calls_from_text
from harness.context import ContextManager, TokenCounter, Turn
from harness.react import run_agent
from skills import registry
from skills.project_resume_audit.scripts.scan_repo import format_scan_summary, scan_repository
from tools.audit_tools import AuditToolProvider


class TestSkillRegistry(unittest.TestCase):
    def test_progressive_disclosure_size_ratio(self):
        counter = TokenCounter()
        idx = registry.index_block()
        tier2 = registry.load("project_resume_audit") or ""
        full_bundle = registry.load_full_bundle("project_resume_audit")

        self.assertIn("project_resume_audit", idx)
        self.assertGreater(len(tier2), len(idx))
        self.assertGreater(len(full_bundle), len(tier2))
        # Tier-1 启动索引应明显小于完整技能包（目标控制在 25% 以内）
        ratio = counter.count(idx) / max(1, counter.count(full_bundle))
        self.assertLess(ratio, 0.25, f"Tier-1 索引占比过高：{ratio:.2%}")

    def test_trigger_match_and_reference_security(self):
        hits = registry.match("帮我做一个 GitHub 开源检查并提取简历亮点")
        self.assertIn("project_resume_audit", hits)
        self.assertEqual(registry.match("今天天气不错"), [])

        # 正常读取 Tier-3 references
        rubric = registry.load_reference("project_resume_audit", "resume_rubric.md")
        self.assertIsNotNone(rubric)
        self.assertIn("待实测", rubric)

        # 路径逃逸必须被拦截返回 None
        self.assertIsNone(registry.load_reference("project_resume_audit", "../../registry.py"))

    def test_propose_creates_valid_skill(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = registry.propose(
                name="demo_audit_skill",
                description="测试技能",
                when_to_use="测试触发",
                body="# 步骤\n1. 测试",
                triggers="测试词",
                skills_dir=Path(tmp),
            )
            self.assertTrue(p.exists())
            self.assertIn("demo_audit_skill", registry.match("请触发测试词", skills_dir=Path(tmp)))
            with self.assertRaises(ValueError):
                registry.propose("Invalid-Name", "d", "w", "b", skills_dir=Path(tmp))


class TestRepoScanner(unittest.TestCase):
    def test_detects_hardcoded_path_and_masks_secret(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            fake_secret = "sk-" + "AbCdEfGh1234567890XyZ"
            (repo / "app.py").write_text(
                f'DATA_PATH = r"C:\\Users\\Alice\\secret_data"\nKEY = "{fake_secret}"\n',
                encoding="utf-8",
            )
            (repo / "README.md").write_text(
                "# Demo\n端到端准确率达到 92.5%，平均耗时 180 ms。\n",
                encoding="utf-8",
            )

            report = scan_repository(str(repo))
            self.assertTrue(report["ok"])
            self.assertEqual(len(report["hardcoded_path_hits"]), 1)
            self.assertEqual(len(report["secret_risk_hits"]), 1)
            # 脱敏校验：完整密钥绝不能出现在输出里
            summary = format_scan_summary(report)
            self.assertNotIn(fake_secret, summary)
            self.assertIn("LICENSE", report["missing_opensource_files"])
            self.assertTrue(any("92.5%" in c["text"] for c in report["metric_clues"]))


class TestLLMToolCallRecovery(unittest.TestCase):
    def test_bfs_brace_repair(self):
        cases = [
            '{{"name": "load_skill", "arguments": {"skill_name": "project_resume_audit"}}}',
            '{{"name": "scan_project", "arguments": {{"target_dir": "demo"}}}}',
            '{"name": "recall_result", "arguments": {"handle": "res_001"}}',
            # 真机 Qwen2.5-3B 实测遇到的典型引号错位畸形：
            '{"name": "load_skill", "arguments": {"name: ": project_resume_audit"}}',
        ]
        for raw in cases:
            obj = _loads_loose(raw)
            self.assertIsNotNone(obj, f"解析失败：{raw}")
            self.assertIn("name", obj)

    def test_extract_from_tool_call_tags(self):
        content = '我先加载技能：\n<tool_call>{{"name": "load_skill", "arguments": {{"skill_name": "project_resume_audit"}}}}</tool_call>'
        tcs = _tool_calls_from_text(content)
        self.assertEqual(len(tcs), 1)
        self.assertEqual(tcs[0].function.name, "load_skill")
        self.assertEqual(json.loads(tcs[0].function.arguments)["skill_name"], "project_resume_audit")

        multi = (
            '<tool_call>\n'
            '{"name": "read_project_file", "arguments": {"file_path": "README.md", "start_line": 1, "end_line": 5}}\n'
            ',{"name": "read_project_file", "arguments": {"file_path": "main.py", "start_line": 1, "end_line": 5}}\n'
            '</tool_call>'
        )
        tcs_multi = _tool_calls_from_text(multi)
        self.assertEqual(len(tcs_multi), 2)
        self.assertEqual(json.loads(tcs_multi[1].function.arguments)["file_path"], "main.py")


class TestContextAndHarness(unittest.TestCase):
    def test_externalize_and_recall_result(self):
        ctx = ContextManager(strategy="externalize", input_budget=300, trigger_ratio=0.7)
        provider = AuditToolProvider(default_target=str(ROOT))
        provider.bind_result_store(ctx.results)

        long_output = "重要代码审计结论：第 42 行存在隐患。" + ("细节填充文本。" * 120)
        history = [
            Turn(role="user", content="开始审计", kind="chat"),
            Turn(
                role="assistant",
                content="",
                kind="tool_call",
                tool_calls=[
                    SimpleNamespace(
                        id="c1",
                        type="function",
                        function=SimpleNamespace(name="scan_project", arguments="{}"),
                    )
                ],
            ),
            Turn(
                role="tool",
                content=long_output,
                kind="tool_result",
                tool_name="scan_project",
                tool_call_id="c1",
            ),
            Turn(role="assistant", content="我看到了扫描结果，继续检查。", kind="chat"),
            Turn(role="user", content="请给出最终报告", kind="chat"),
        ]
        _, ledger = ctx.build(system="sys", history=history)
        self.assertEqual(ledger.compaction.get("externalized"), 1)

        recalled = provider.call("recall_result", {"handle": "res_001"})
        self.assertTrue(recalled["ok"])
        self.assertIn("第 42 行存在隐患", recalled["content"])

    def test_mocked_react_progressive_loop(self):
        step_calls = [
            # Step 1: 模型先调 load_skill
            SimpleNamespace(
                content="",
                tool_calls=[
                    SimpleNamespace(
                        id="t1",
                        type="function",
                        function=SimpleNamespace(
                            name="load_skill",
                            arguments='{"skill_name": "project_resume_audit"}',
                        ),
                    )
                ],
            ),
            # Step 2: 再调 scan_project
            SimpleNamespace(
                content="",
                tool_calls=[
                    SimpleNamespace(
                        id="t2",
                        type="function",
                        function=SimpleNamespace(
                            name="scan_project",
                            arguments=json.dumps({"target_dir": str(ROOT)}),
                        ),
                    )
                ],
            ),
            # Step 3: 输出最终答案
            SimpleNamespace(
                content="## 1. 项目一句话定位与技术栈\n- 测试闭环通过。",
                tool_calls=[],
            ),
        ]
        idx = {"i": 0}

        def fake_chat(messages, tools=None, temperature=0.0):
            m = step_calls[idx["i"]]
            idx["i"] += 1
            return m, {"prompt": 100, "completion": 30}

        provider = AuditToolProvider(default_target=str(ROOT))
        res = run_agent(
            "帮我检查这个项目并提炼简历亮点",
            provider=provider,
            skill_mode="progressive",
            chat_fn=fake_chat,
        )
        self.assertEqual(res["finished_reason"], "completed")
        self.assertEqual(res["steps_used"], 3)
        self.assertEqual([t["tool"] for t in res["tool_calls"]], ["load_skill", "scan_project"])
        self.assertIn("project_resume_audit", res["matched_skills"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
