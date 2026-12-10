from __future__ import annotations

from tools.text import regex_extract, text_stats


def test_text_stats_counts_categories():
    result = text_stats("Hello 世界\n第二行")
    assert result.ok
    assert result.data["chars"] == 12
    assert result.data["lines"] == 2
    assert result.data["english_words"] == 1
    assert result.data["chinese_chars"] == 5
    assert result.data["digits"] == 0


def test_empty_text():
    result = text_stats("")
    assert result.ok
    assert result.data["chars"] == 0
    assert result.data["lines"] == 0


def test_regex_extract_returns_matches_and_positions():
    result = regex_extract("订单 A123，订单 B456", r"[A-Z]\d+")
    assert result.ok
    assert result.data["total"] == 2
    assert result.data["matches"][0]["text"] == "A123"
    assert "A123" in result.content


def test_regex_no_match_is_empty():
    result = regex_extract("abc", r"\d+")
    assert not result.ok
    assert result.error_type == "empty"


def test_invalid_regex_is_invalid_args():
    result = regex_extract("abc", "(")
    assert not result.ok
    assert result.error_type == "invalid_args"


def test_regex_limit_validation():
    result = regex_extract("abc", r"\d+", limit=0)
    assert not result.ok
    assert result.error_type == "invalid_args"
