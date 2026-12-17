"""Offline unit tests: no network and no real LLM calls."""

from __future__ import annotations

import base64
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.llm_client import ChatResult
from knowledge.answer import normalize_citations, plan_queries
from knowledge.chunk import chunk_pages, chunk_text
from knowledge.fetch import _is_public_http_url, extract_readable
from knowledge.index import BM25Index, tokenize
from knowledge.pipeline import RAGSettings, WebRAG, merge_search_results
from knowledge.retrieve import build_context, retrieve
from knowledge.web_search import (
    _parse_bing_rss,
    dedupe_key,
    normalize_result_url,
)


class FakeLLM:
    model = "fake-model"
    auth_mode = "fake"

    def __init__(self, plan: dict | None = None, answer: str = "答案 [1]"):
        self.plan = plan or {
            "queries": ["DeepSeek 最新模型", "DeepSeek V4 发布"],
            "time_sensitive": True,
            "keywords": ["DeepSeek", "模型"],
        }
        self.answer = answer
        self.calls: list[str] = []

    def chat(self, messages, tools=None, *, temperature=None, max_tokens=None):
        system = messages[0]["content"]
        self.calls.append(system)
        content = json.dumps(self.plan, ensure_ascii=False) if "查询规划器" in system else self.answer
        return ChatResult(
            content=content,
            usage={"prompt": 10, "completion": 5, "total": 15, "cached": 0},
        )


def fake_search(query, limit=8, provider="bing", timeout=15.0):
    results = [
        {
            "title": "DeepSeek 发布最新模型 V4",
            "url": "https://news.example.com/deepseek-v4?utm_source=x",
            "snippet": "DeepSeek 在 2026 年发布了 V4 模型。",
            "source": "bing",
            "published": "",
            "rank": 1,
        },
        {
            "title": "另一条无关新闻",
            "url": "https://news.example.com/other",
            "snippet": "苹果公司发布新款手机。",
            "source": "bing",
            "published": "",
            "rank": 2,
        },
    ]
    return {
        "ok": True,
        "provider": provider,
        "query": query,
        "results": results[:limit],
        "error_type": "",
        "error": "",
        "elapsed_ms": 5,
    }


def fake_fetch(results, limit=5, timeout=12.0, max_chars=12000):
    pages = []
    for result in results[:limit]:
        pages.append(
            {
                "url": result["url"],
                "final_url": result["url"],
                "title": result["title"],
                "site": "news.example.com",
                "published": "2026-12-01",
                "text": (
                    "DeepSeek 最新模型是 V4，支持更长的上下文。"
                    "公司表示该模型在推理和代码任务上有所提升。"
                ),
                "chars": 50,
                "ok": True,
                "from_snippet": False,
                "error_type": "",
                "error": "",
                "elapsed_ms": 3,
                "source": "bing",
            }
        )
    return pages


class TokenizeAndIndexTests(unittest.TestCase):
    def test_chinese_bigrams_and_english_tokens(self):
        tokens = tokenize("DeepSeek 最新模型 v4！")
        self.assertIn("deepseek", tokens)
        self.assertIn("最新", tokens)
        self.assertIn("新模", tokens)
        self.assertIn("模型", tokens)
        self.assertIn("v4", tokens)

    def test_bm25_prefers_relevant_document(self):
        docs = [
            "DeepSeek 发布了最新模型 V4，推理能力提升。",
            "苹果公司今天发布新款手机，售价五千元。",
            "央行宣布维持利率不变。",
        ]
        index = BM25Index(docs)
        ranked = index.search("DeepSeek 最新模型")
        self.assertTrue(ranked)
        self.assertEqual(ranked[0][0], 0)
        self.assertGreater(ranked[0][1], 0)


class ChunkTests(unittest.TestCase):
    def test_chunk_text_overlap_and_size(self):
        paragraphs = [f"第{i}段。" + "这是用于测试分块的中文文本。" * 6 for i in range(12)]
        text = "\n".join(paragraphs)
        chunks = chunk_text(text, max_chars=300, overlap=60)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 300 for chunk in chunks))
        joined = "\n".join(chunks)
        for paragraph in paragraphs:
            self.assertIn(paragraph, joined)

    def test_chunk_pages_adds_metadata(self):
        pages = [
            {
                "url": "https://a.example/1",
                "title": "标题",
                "site": "a.example",
                "text": "第一段。\n第二段。",
            }
        ]
        chunks = chunk_pages(pages, max_chars=300, overlap=30)
        self.assertTrue(chunks)
        self.assertEqual(chunks[0]["chunk_id"], "p01c01")
        self.assertEqual(chunks[0]["url"], "https://a.example/1")
        self.assertEqual(chunks[0]["page_index"], 1)


class ExtractionTests(unittest.TestCase):
    def test_extract_readable_drops_scripts_and_nav(self):
        html = """
        <html><head><title>页面标题</title>
        <meta property="article:published_time" content="2026-12-01T10:00:00+08:00">
        </head><body>
        <nav>首页 登录 注册</nav>
        <article>
          <h1>真实标题</h1>
          <p>这是正文第一段，包含足够多的文字来通过长度阈值，讨论 DeepSeek 最新模型。</p>
          <p>这是正文第二段，继续提供可检索的信息和细节内容，方便测试抽取效果。</p>
          <script>alert('x')</script>
        </article>
        <footer>版权所有</footer>
        </body></html>
        """
        extracted = extract_readable(html, "https://www.example.com/a")
        self.assertEqual(extracted["title"], "页面标题")
        self.assertEqual(extracted["published"], "2026-12-01T10:00:00+08:00")
        self.assertIn("真实标题", extracted["text"])
        self.assertIn("正文第一段", extracted["text"])
        self.assertNotIn("alert", extracted["text"])
        self.assertNotIn("首页 登录 注册", extracted["text"])
        self.assertEqual(extracted["site"], "example.com")

    def test_public_url_guard(self):
        self.assertTrue(_is_public_http_url("https://example.com/a"))
        self.assertFalse(_is_public_http_url("http://127.0.0.1/a"))
        self.assertFalse(_is_public_http_url("http://localhost/a"))
        self.assertFalse(_is_public_http_url("file:///etc/passwd"))


class URLAndSearchTests(unittest.TestCase):
    def test_bing_redirect_unwrap_and_tracking_removal(self):
        target = "https://example.com/news/1"
        payload = base64.urlsafe_b64encode(target.encode()).decode().rstrip("=")
        url = f"https://www.bing.com/ck/a?!&&p=abc&u=a1{payload}&ntb=1"
        self.assertEqual(normalize_result_url(url), target)
        self.assertEqual(
            normalize_result_url("https://example.com/news/1?utm_source=x&id=2#part"),
            "https://example.com/news/1?id=2",
        )
        self.assertEqual(
            dedupe_key("https://www.example.com/news/1?utm_source=x"),
            "example.com/news/1",
        )

    def test_parse_bing_rss(self):
        xml = """<?xml version="1.0" encoding="utf-8"?>
        <rss><channel><item>
          <title>测试标题</title>
          <link>https://example.com/a</link>
          <description>测试摘要 &amp; 更多</description>
        </item></channel></rss>"""
        results = _parse_bing_rss(xml.encode("utf-8"))
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].title, "测试标题")
        self.assertEqual(results[0].url, "https://example.com/a")
        self.assertEqual(results[0].snippet, "测试摘要 & 更多")


class RetrievalTests(unittest.TestCase):
    def test_retrieve_and_context_grouping(self):
        chunks = [
            {
                "chunk_id": "p01c01",
                "text": "DeepSeek 最新模型 V4 已发布。",
                "url": "https://a.example/1",
                "title": "DeepSeek V4",
                "site": "a.example",
            },
            {
                "chunk_id": "p01c02",
                "text": "DeepSeek V4 支持长上下文。",
                "url": "https://a.example/1",
                "title": "DeepSeek V4",
                "site": "a.example",
            },
            {
                "chunk_id": "p02c01",
                "text": "苹果手机发布。",
                "url": "https://b.example/2",
                "title": "手机",
                "site": "b.example",
            },
        ]
        hits = retrieve("DeepSeek 最新模型", chunks, top_k=3)
        self.assertTrue(hits)
        self.assertEqual(hits[0]["url"], "https://a.example/1")
        packed = build_context(hits, max_sources=5, max_chars=2000)
        self.assertEqual(len(packed["sources"]), 1)
        self.assertIn("[1] 标题：DeepSeek V4", packed["context"])
        self.assertIn("URL：https://a.example/1", packed["context"])
        self.assertTrue(all(hit["chunk_id"] != "p02c01" for hit in packed["used_hits"]))

    def test_build_context_respects_char_budget(self):
        hits = [
            {
                "chunk_id": f"p0{i}c01",
                "text": "很长的内容" * 80,
                "url": f"https://a.example/{i}",
                "title": f"标题{i}",
                "site": "a.example",
                "published": "",
                "from_snippet": False,
            }
            for i in range(1, 5)
        ]
        packed = build_context(hits, max_sources=4, max_chars=350)
        self.assertLessEqual(packed["context_chars"], 350)
        self.assertGreaterEqual(len(packed["sources"]), 1)


class AnswerTests(unittest.TestCase):
    def test_plan_fallback(self):
        plan = plan_queries(None, "今天的最新消息是什么？")
        self.assertEqual(plan["planner"], "fallback")
        self.assertTrue(plan["time_sensitive"])
        self.assertGreaterEqual(len(plan["queries"]), 2)
        self.assertEqual(plan["queries"][0], "今天的最新消息是什么？")

    def test_plan_bad_json_falls_back(self):
        class BadPlanLLM(FakeLLM):
            def chat(self, messages, tools=None, **kwargs):
                return ChatResult(content="这不是 JSON")

        plan = plan_queries(BadPlanLLM(), "DeepSeek 最新模型")
        self.assertEqual(plan["planner"], "fallback")
        self.assertTrue(plan["error"])

    def test_citation_normalization(self):
        result = normalize_citations("结论 [1]，另一说法 [2, 3] 以及 [99]。", 2)
        self.assertEqual(result["cited"], [1, 2])
        self.assertEqual(result["invalid_citations"], [3, 99])
        self.assertEqual(result["answer"], "结论 [1]，另一说法 [2] 以及 。")


class PipelineTests(unittest.TestCase):
    def test_full_pipeline_with_fake_dependencies(self):
        llm = FakeLLM(answer="DeepSeek 最新模型是 V4 [1]，旧说法 [9]。")
        rag = WebRAG(llm, search_fn=fake_search, fetch_fn=fake_fetch)
        result = rag.run(
            "DeepSeek 最新模型是什么？",
            RAGSettings(fetch_top=2, top_k=3, max_sources=2),
        )
        self.assertTrue(result["ok"], result.get("error"))
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["error"], "")
        self.assertEqual(result["usage"]["total"], 30)
        self.assertEqual(len(llm.calls), 2)
        self.assertEqual(len(result["search"]["queries"]), 3)
        self.assertEqual(result["search"]["merged"][0]["url"], "https://news.example.com/deepseek-v4?utm_source=x")
        self.assertEqual(result["citations"]["invalid_citations"], [9])
        self.assertTrue(result["sources"])
        self.assertTrue(result["quality"]["has_citations"])
        self.assertIn("[1]", result["answer"])
        self.assertEqual([stage["stage"] for stage in result["timeline"]], [
            "plan", "search", "fetch", "chunk", "retrieve", "context", "answer"
        ])

    def test_retrieve_only_does_not_call_llm(self):
        rag = WebRAG(None, search_fn=fake_search, fetch_fn=fake_fetch)
        result = rag.run("DeepSeek 最新模型是什么？", retrieve_only=True)
        self.assertTrue(result["ok"], result.get("error"))
        self.assertEqual(result["status"], "retrieved")
        self.assertEqual(result["answer"], "")
        self.assertEqual(result["usage"]["total"], 0)
        self.assertTrue(result["sources"])
        self.assertTrue(result["context"])

    def test_no_search_results_is_not_a_crash(self):
        def empty_search(query, limit=8, provider="bing", timeout=15.0):
            return {"ok": True, "provider": provider, "query": query, "results": [], "error_type": "empty", "error": "", "elapsed_ms": 1}

        rag = WebRAG(FakeLLM(), search_fn=empty_search, fetch_fn=fake_fetch)
        result = rag.run("不存在的问题")
        self.assertTrue(result["ok"])
        self.assertEqual(result["status"], "no_evidence")
        self.assertEqual(result["error_type"], "search_empty")
        self.assertEqual(result["answer"], "")

    def test_rrf_merge_ranks_duplicate_higher(self):
        runs = [
            {
                "ok": True,
                "query": "q1",
                "results": [
                    {"title": "A", "url": "https://a.example/1", "snippet": "", "rank": 1},
                    {"title": "B", "url": "https://b.example/1", "snippet": "", "rank": 2},
                ],
            },
            {
                "ok": True,
                "query": "q2",
                "results": [
                    {"title": "B", "url": "https://b.example/1", "snippet": "b", "rank": 1},
                ],
            },
        ]
        merged = merge_search_results(runs)
        self.assertEqual(merged[0]["url"], "https://b.example/1")
        self.assertEqual(merged[0]["from_queries"], ["q1", "q2"])
        self.assertGreater(merged[0]["rrf_score"], merged[1]["rrf_score"])


if __name__ == "__main__":
    unittest.main()
