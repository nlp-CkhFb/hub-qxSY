"""A small, dependency-free BM25 index.

Chinese has no spaces.  Instead of requiring jieba, CJK runs are split into
character bigrams (a standard cheap baseline) while Latin words and numbers
are kept whole.  The index lives in memory for one query: the web corpus is
different on every request, so there is no global index to persist.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from typing import Any

_TOKEN_RE = re.compile(
    r"[a-z0-9]+(?:[._%+\-][a-z0-9]+)*|[\u3400-\u4dbf\u4e00-\u9fff]+"
)
_STOP_TOKENS = {
    "什么",
    "怎么",
    "如何",
    "多少",
    "哪些",
    "哪个",
    "是否",
    "可以",
    "以及",
    "我们",
    "你们",
    "他们",
    "这个",
    "那个",
    "一个",
    "进行",
    "如果",
    "但是",
    "因为",
    "所以",
}


def tokenize(text: str) -> list[str]:
    """Normalize text and return BM25 tokens."""
    text = unicodedata.normalize("NFKC", text or "").lower()
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text):
        piece = match.group(0)
        if "\u3400" <= piece[0] <= "\u9fff":
            if len(piece) == 1:
                tokens.append(piece)
            else:
                tokens.extend(piece[index : index + 2] for index in range(len(piece) - 1))
        else:
            if len(piece) > 1 or piece.isdigit():
                tokens.append(piece)
    return [token for token in tokens if token not in _STOP_TOKENS]


class BM25Index:
    def __init__(
        self,
        documents: list[str],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.documents = documents
        self.doc_tokens = [tokenize(document) for document in documents]
        self.doc_lengths = [len(tokens) for tokens in self.doc_tokens]
        self.term_frequencies = [Counter(tokens) for tokens in self.doc_tokens]
        self.average_length = (
            sum(self.doc_lengths) / len(self.doc_lengths) if self.doc_lengths else 0.0
        )
        document_frequency: Counter[str] = Counter()
        for frequencies in self.term_frequencies:
            document_frequency.update(frequencies.keys())
        total = len(self.doc_tokens)
        self.idf = {
            term: math.log(1.0 + (total - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequency.items()
        }

    def search(self, query: str, top_k: int | None = None) -> list[tuple[int, float]]:
        query_terms = Counter(tokenize(query))
        if not query_terms or not self.doc_tokens:
            return []
        average = self.average_length or 1.0
        scores: list[tuple[int, float]] = []
        for index, frequencies in enumerate(self.term_frequencies):
            length = self.doc_lengths[index]
            score = 0.0
            for term, query_frequency in query_terms.items():
                frequency = frequencies.get(term, 0)
                if not frequency:
                    continue
                idf = self.idf.get(term, 0.0)
                denominator = frequency + self.k1 * (1.0 - self.b + self.b * length / average)
                score += query_frequency * idf * frequency * (self.k1 + 1.0) / denominator
            if score > 0:
                scores.append((index, score))
        scores.sort(key=lambda pair: (-pair[1], pair[0]))
        return scores if top_k is None else scores[:top_k]

    def stats(self) -> dict[str, Any]:
        return {
            "documents": len(self.doc_tokens),
            "vocabulary": len(self.idf),
            "average_tokens": round(self.average_length, 2),
        }
