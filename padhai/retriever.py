"""A small, dependency-free BM25 retriever over data/chunks.jsonl.

Why hand-written BM25 instead of a vector DB?
- The corpus is small (~900 chunks), so an in-memory index builds in well under a second.
- No numpy/torch, so the serverless bundle stays tiny and cold starts stay fast.
- Course questions are full of exact technical terms (LoRA, HNSW, BM25, OWASP LLM01, ReAct)
  where keyword matching is strong. The agent makes up for BM25's weakness with synonyms by
  re-searching with reformulated queries.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"

STOPWORDS = set("""a an and are as at be been but by can do does for from has have how i if in into is it its
of on or our so than that the their them then there these they this to was we what when where which who why
will with you your about also more most not only other some such use used using vs via""".split())

ROMAN = {"1": "I", "2": "II", "3": "III", "4": "IV", "i": "I", "ii": "II", "iii": "III", "iv": "IV"}


def _stem(w: str) -> str:
    # deliberately tiny "stemmer": enough to match chunk/chunks/chunking, retrieve/retrieval
    for suf in ("ization", "ations", "ation", "ings", "ing", "ies", "al", "es", "s", "ed"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[: -len(suf)]
    return w


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [_stem(w) for w in words if w not in STOPWORDS and (len(w) > 1 or w.isdigit())]


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    kind: str          # "guide" (the study guide itself) or "web" (a linked page)
    title: str
    url: str
    modules: list[str]
    sessions: list[str]
    text: str

    @property
    def is_guide(self) -> bool:
        return self.kind == "guide"


@dataclass
class Hit:
    chunk: Chunk
    score: float


def parse_scope(question: str) -> tuple[str | None, str | None]:
    """Pick up 'module 2' / 'Module II' / 'session 8' mentions so we can boost matching chunks."""
    q = question.lower()
    m = re.search(r"\bmodule\s+(iv|iii|ii|i|[1-4])\b", q)
    s = re.search(r"\bsession\s+(\d{1,2})\b", q)
    return (f"Module {ROMAN[m.group(1)]}" if m else None, s.group(1) if s else None)


def _session_matches(sessions: list[str], session: str) -> bool:
    for s in sessions:
        parts = re.split(r"[–-]", s)
        if session in parts or (len(parts) == 2 and int(parts[0]) <= int(session) <= int(parts[1])):
            return True
    return False


class BM25Retriever:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.by_id = {c.chunk_id: c for c in chunks}
        self.k1, self.b = k1, b
        # index title + text so a page's title words count as evidence for every chunk of it
        self.tfs = [Counter(tokenize(c.title + " " + c.text)) for c in chunks]
        self.lens = [sum(tf.values()) for tf in self.tfs]
        self.avg_len = sum(self.lens) / len(self.lens)
        df = Counter(t for tf in self.tfs for t in tf)
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    @classmethod
    def from_jsonl(cls, path: Path = DATA / "chunks.jsonl") -> "BM25Retriever":
        with path.open() as f:
            return cls([Chunk(**json.loads(line)) for line in f if line.strip()])

    def score(self, q_tokens: list[str], i: int) -> float:
        tf, dl, s = self.tfs[i], self.lens[i], 0.0
        for t in q_tokens:
            f = tf.get(t)
            if f:
                s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avg_len))
        return s

    def search(self, query: str, k: int = 5, module: str | None = None,
               session: str | None = None, max_per_doc: int = 2) -> list[Hit]:
        q_tokens = tokenize(query)
        if not q_tokens:
            return []
        q_module, q_session = parse_scope(query)
        module, session = module or q_module, session or q_session
        scored = []
        for i, c in enumerate(self.chunks):
            s = self.score(q_tokens, i)
            if s <= 0:
                continue
            # metadata boosts: the syllabus structure is itself a retrieval signal
            if module and module in c.modules:
                s *= 1.3
            if session and _session_matches(c.sessions, session):
                s *= 1.6 if c.is_guide else 1.3
            scored.append((s, i))
        scored.sort(reverse=True)
        hits, per_doc = [], Counter()
        for s, i in scored:  # diversity: at most `max_per_doc` chunks from one page
            c = self.chunks[i]
            if per_doc[c.doc_id] >= max_per_doc:
                continue
            per_doc[c.doc_id] += 1
            hits.append(Hit(c, round(s, 3)))
            if len(hits) == k:
                break
        return hits
