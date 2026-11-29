"""Deterministic retrieval over the shop's own documents.

No API key, no vector store, no network: the docs in ``docs/`` are
chunked and ranked with BM25 (Robertson & Jones). This is the *sparse*
leg of retrieval — the sibling repo ``shopify-support-agent`` covers
the dense leg (Gemini embeddings + Chroma). Keeping retrieval
deterministic here means routing, tools and verification can be tested
and evaluated offline, without an LLM key.

Why BM25 instead of plain keyword overlap: raw overlap rewards long
chunks and ignores that a rare word ("prepaid", "chargeback") is more
informative than a common one ("order", "the"). BM25 fixes both with
term-frequency saturation and inverse document frequency.
"""

from __future__ import annotations

import math
import re
import unicodedata
from pathlib import Path

from .state import PolicySnippet

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Words that carry no topical signal. Without this list, a query like
# "Do you accept Bitcoin?" matches every chunk through the word "you".
_STOPWORDS = frozenset(
    ["a", "an", "the", "and", "or", "but", "if", "of", "to", "in", "on", "at", "by", "for", "with", "from", "as", "is", "am", "are", "was", "were", "be", "been", "being", "do", "does", "did", "doing", "have", "has", "had", "having", "can", "could", "will", "would", "should", "may", "might", "must", "shall", "you", "your", "yours", "we", "our", "ours", "they", "their", "them", "he", "she", "it", "its", "this", "that", "these", "those", "there", "here", "what", "when", "where", "which", "who", "whom", "why", "how", "all", "any", "both", "each", "few", "more", "most", "other", "some", "such", "no", "nor", "not", "only", "own", "same", "so", "than", "too", "very", "just", "also", "then", "once", "about", "into", "over", "under", "after", "before", "between", "through", "during", "against", "per", "via"]
)


def _fold_accents(text: str) -> str:
    """Strip accents so "Del Dia" matches "Del Día": customers type
    product names without diacritics, and the ASCII-only tokenizer
    would otherwise split "Día" into "d" + "a" and miss the token."""
    return (
        unicodedata.normalize("NFKD", text)
        .encode("ascii", "ignore")
        .decode("ascii")
    )


def _tokens(text: str) -> list[str]:
    # Light stemming: singularise ("returns" -> "return", "refunds" ->
    # "refund"). Without it, a query for "return" misses the many
    # chunks that only say "returns" — the real Cotopaxi policy docs
    # use the plural noun far more than the verb, so return questions
    # ranked product/warranty chunks above the returns policy. Same
    # naive rule as the eval scorer's normaliser (scripts/eval.py).
    out = []
    for t in _TOKEN_RE.findall(_fold_accents(text).lower()):
        if len(t) >= 3 and t not in _STOPWORDS:
            if len(t) > 3 and t.endswith("s") and not t.endswith(("ss", "us")):
                t = t[:-1]
            out.append(t)
    return out


def load_documents(docs_dir: str | Path) -> list[tuple[str, str]]:
    """All ``*.md`` files under ``docs_dir`` as ``(source, text)``."""
    docs: list[tuple[str, str]] = []
    base = Path(docs_dir)
    if not base.is_dir():
        return docs
    for path in sorted(base.glob("*.md")):
        docs.append((f"docs/{path.name}", path.read_text(encoding="utf-8")))
    return docs


def chunk_documents(
    docs: list[tuple[str, str]], size: int = 600, overlap: int = 100
) -> list[tuple[str, int, str]]:
    """Split each document into overlapping chunks, one idea per chunk.

    Documents are split at ``##`` headings first (one policy section,
    one FAQ entry per chunk), and a section longer than ``size`` is
    split further at paragraph boundaries. A chunk that mixes several
    unrelated ideas ranks badly and answers badly — that is why the
    split is topical, not just positional.
    """
    chunks: list[tuple[str, int, str]] = []
    for source, text in docs:
        sections = _split_sections(text)
        index = 0
        for section in sections:
            if len(section) <= size:
                chunks.append((source, index, section))
                index += 1
                continue
            paragraphs = [p.strip() for p in section.split("\n\n") if p.strip()]
            buffer = ""
            for paragraph in paragraphs:
                if buffer and len(buffer) + len(paragraph) + 2 > size:
                    chunks.append((source, index, buffer))
                    index += 1
                    buffer = buffer[-overlap:] if len(buffer) > overlap else ""
                buffer = f"{buffer}\n\n{paragraph}".strip() if buffer else paragraph
            if buffer:
                chunks.append((source, index, buffer))
                index += 1
    return chunks


def _split_sections(text: str) -> list[str]:
    """Split a markdown document at ``##`` headings (keeping the
    heading with its section). Text before the first heading — the
    source line and the document title, which carry no answer
    content — is folded into the first section instead of becoming
    its own chunk: as a standalone chunk it matches
    "shipping"/"returns" queries and wastes a top-k retrieval slot."""
    sections: list[str] = []
    current: list[str] = []
    seen_heading = False
    for line in text.split("\n"):
        if line.startswith("## "):
            if seen_heading:
                sections.append("\n".join(current).strip())
                current = [line]
            else:
                # First heading: the preamble collected so far joins
                # this section, it is not a chunk of its own.
                seen_heading = True
                current.append(line)
        else:
            current.append(line)
    if current:
        sections.append("\n".join(current).strip())
    return [s for s in sections if s]


class BM25Retriever:
    """Rank chunks with BM25. ``search`` returns the top-k with scores."""

    def __init__(
        self,
        chunks: list[tuple[str, int, str]],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self._chunks = chunks
        self._k1 = k1
        self._b = b
        self._doc_tokens = [_tokens(text) for _, _, text in chunks]
        self._doc_len = [len(t) for t in self._doc_tokens]
        self._avg_len = (
            sum(self._doc_len) / len(self._doc_len) if self._doc_len else 1.0
        )
        doc_freq: dict[str, int] = {}
        for tokens in self._doc_tokens:
            for token in set(tokens):
                doc_freq[token] = doc_freq.get(token, 0) + 1
        self._doc_freq = doc_freq
        self._n_docs = len(chunks)

    def _idf(self, token: str) -> float:
        df = self._doc_freq.get(token, 0)
        return math.log(1 + (self._n_docs - df + 0.5) / (df + 0.5))

    def search(self, query: str, top_k: int = 3) -> list[PolicySnippet]:
        query_tokens = _tokens(query)
        if not query_tokens or not self._chunks:
            return []
        scored: list[tuple[float, int]] = []
        for i, tokens in enumerate(self._doc_tokens):
            tf: dict[str, int] = {}
            for token in tokens:
                tf[token] = tf.get(token, 0) + 1
            score = 0.0
            for token in set(query_tokens):
                if token not in tf:
                    continue
                f = tf[token]
                denom = f + self._k1 * (
                    1 - self._b + self._b * self._doc_len[i] / self._avg_len
                )
                score += self._idf(token) * f * (self._k1 + 1) / denom
            scored.append((score, i))
        scored.sort(reverse=True)
        results: list[PolicySnippet] = []
        for score, i in scored[:top_k]:
            if score <= 0:
                continue
            source, chunk_index, text = self._chunks[i]
            results.append(
                {"source": source, "chunk": chunk_index, "text": text, "score": score}
            )
        return results

    def available(self) -> bool:
        return len(self._chunks) > 0
