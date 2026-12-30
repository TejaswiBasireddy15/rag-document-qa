"""RAG Document Q&A — personal portfolio project.

A small retrieval-augmented generation style demo that runs with the Python
standard library only and no API key:

1. Ingest plain-text documents.
2. Chunk them into overlapping passages.
3. Retrieve the most relevant chunks for a question using TF-IDF cosine
   similarity (implemented here, no external dependencies).
4. Compose an extractive answer from the retrieved chunks, with citations
   back to the source document and chunk.

An optional LLM generation step can be layered on top of the retrieved
chunks (see README), but it is not required to run this demo.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how",
    "in", "is", "it", "of", "on", "or", "that", "the", "this", "to",
    "was", "what", "when", "where", "which", "who", "why", "with",
}


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


def chunk_text(text: str, chunk_size: int = 400, overlap: int = 80) -> list[str]:
    """Split text into overlapping character chunks on word boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")
    words = text.split()
    if not words:
        return []
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for word in words:
        added = len(word) + (1 if current else 0)
        if current and current_len + added > chunk_size:
            chunks.append(" ".join(current))
            # Keep an overlapping tail for context continuity.
            tail: list[str] = []
            tail_len = 0
            for prev in reversed(current):
                if tail_len + len(prev) + 1 > overlap:
                    break
                tail.insert(0, prev)
                tail_len += len(prev) + 1
            current = tail
            current_len = tail_len
        current.append(word)
        current_len += len(word) + 1
    if current:
        chunks.append(" ".join(current))
    return chunks


@dataclass
class Chunk:
    doc_id: str
    index: int
    text: str
    tokens: list[str] = field(default_factory=list)

    @property
    def citation(self) -> str:
        return f"[{self.doc_id}:{self.index}]"


@dataclass
class SearchResult:
    chunk: Chunk
    score: float


class DocumentStore:
    """In-memory chunk store with TF-IDF retrieval."""

    def __init__(self, chunk_size: int = 400, overlap: int = 80) -> None:
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.chunks: list[Chunk] = []

    def add_document(self, doc_id: str, text: str) -> int:
        """Ingest one document; returns the number of chunks created."""
        pieces = chunk_text(text, self.chunk_size, self.overlap)
        for i, piece in enumerate(pieces):
            self.chunks.append(
                Chunk(doc_id=doc_id, index=i, text=piece, tokens=tokenize(piece))
            )
        return len(pieces)

    def _idf(self) -> dict[str, float]:
        doc_freq: Counter[str] = Counter()
        for chunk in self.chunks:
            for token in set(chunk.tokens):
                doc_freq[token] += 1
        total = max(len(self.chunks), 1)
        return {
            token: math.log((total + 1) / (count + 1)) + 1.0
            for token, count in doc_freq.items()
        }

    @staticmethod
    def _vector(tokens: list[str], idf: dict[str, float]) -> dict[str, float]:
        counts = Counter(tokens)
        if not counts:
            return {}
        return {
            token: (count / len(tokens)) * idf.get(token, 1.0)
            for token, count in counts.items()
        }

    @staticmethod
    def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
        if not a or not b:
            return 0.0
        dot = sum(value * b.get(token, 0.0) for token, value in a.items())
        norm_a = math.sqrt(sum(v * v for v in a.values()))
        norm_b = math.sqrt(sum(v * v for v in b.values()))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    def search(self, query: str, top_k: int = 3) -> list[SearchResult]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        idf = self._idf()
        query_vec = self._vector(tokenize(query), idf)
        scored = [
            SearchResult(chunk=chunk, score=self._cosine(query_vec, self._vector(chunk.tokens, idf)))
            for chunk in self.chunks
        ]
        scored = [r for r in scored if r.score > 0]
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:top_k]

    def answer(self, query: str, top_k: int = 3) -> dict:
        """Extractive answer: best-matching sentences, each with a citation."""
        results = self.search(query, top_k=top_k)
        if not results:
            return {
                "question": query,
                "answer": "I could not find relevant information in the provided documents.",
                "citations": [],
            }
        query_tokens = set(tokenize(query))
        sentences: list[str] = []
        citations: list[str] = []
        for result in results:
            candidates = re.split(r"(?<=[.!?])\s+", result.chunk.text)
            best = max(
                candidates,
                key=lambda s: len(query_tokens & set(tokenize(s))),
                default=result.chunk.text,
            ).strip()
            if best:
                sentences.append(f"{best} {result.chunk.citation}")
                citations.append(result.chunk.citation)
        return {
            "question": query,
            "answer": " ".join(sentences),
            "citations": citations,
        }
