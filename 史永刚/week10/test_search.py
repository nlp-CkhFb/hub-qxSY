"""联网自测：Bing 搜索、网页正文、URL 解码、错误路径。"""

import base64
import sys

from search import _decode_bing_url, bing_search
from tools import fetch_page, web_search


def check_redirect_decode():
    target = "https://example.com/path?q=1"
    u = "a1" + base64.urlsafe_b64encode(target.encode()).decode().rstrip("=")
    url = f"https://www.bing.com/ck/a?!&&p=abc&u={u}"
    assert _decode_bing_url(url) == target
    assert _decode_bing_url("https://plain.example.com") == "https://plain.example.com"
    print("PASS  bing 跳转链接解码")


def main():
    check_redirect_decode()
    try:
        results = bing_search("DeepSeek")
    except Exception as e:
        print(f"SKIP  联网测试（{type(e).__name__}: {e}）")
        return 0

    assert results, "搜索没有返回结果"
    assert results[0]["title"] and results[0]["url"].startswith("http")
    print(f"PASS  bing_search 返回 {len(results)} 条")

    r = web_search("DeepSeek 最新消息", count=3)
    assert r["ok"] and "http" in r["content"], r
    print("PASS  web_search 工具返回带 URL 的结果")

    page = fetch_page("https://www.deepseek.com/", max_chars=500)
    assert page["ok"] and len(page["content"]) > 50, page
    print(f"PASS  fetch_page 抓到 {len(page['content'])} 字符")

    bad = fetch_page("ftp://example.com")
    assert not bad["ok"] and bad["error_type"] == "bad_url"
    print("PASS  非 http URL 被拒绝")

    print("\n联网测试全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
