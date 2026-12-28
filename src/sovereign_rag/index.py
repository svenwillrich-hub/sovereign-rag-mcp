"""Everything in one SQLite file: passages, full-text index and vectors."""

import json
import re
import sqlite3
import unicodedata
from dataclasses import astuple, dataclass
from pathlib import Path

import numpy as np

from .documents import PUBLIC, Passage
from .embed import Embedder, Lsa, Ollama, terms

RRF = 60  # usual constant of reciprocal rank fusion


@dataclass(frozen=True)
class Hit:
    passage: Passage
    score: float
    found_by: tuple[str, ...]


def build(path: Path, passages: list[Passage], embedder: Embedder) -> None:
    vectors = embedder.fit([f"{p.title}\n{p.text}" for p in passages])
    new = path.with_suffix(".new")
    new.unlink(missing_ok=True)
    con = sqlite3.connect(new)
    with con:
        con.executescript("""
            CREATE TABLE passage (n INTEGER PRIMARY KEY, id TEXT UNIQUE, source TEXT, title TEXT,
                                  text TEXT, grp TEXT, vector BLOB);
            CREATE VIRTUAL TABLE words USING fts5(content, tokenize = 'unicode61');
            CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);""")
        for n, (p, v) in enumerate(zip(passages, vectors, strict=True)):
            con.execute("INSERT INTO passage VALUES (?,?,?,?,?,?,?)",
                        (n, *astuple(p), v.astype(np.float32).tobytes()))
            # Stemmed text, so that keyword search and LSA treat words alike.
            con.execute("INSERT INTO words (rowid, content) VALUES (?, ?)",
                        (n, " ".join(terms(f"{p.title} {p.title} {p.text}"))))
        con.execute("INSERT INTO meta VALUES ('embedder', ?), ('state', ?)",
                    (embedder.name, json.dumps(embedder.state())))
    con.close()
    new.replace(path)  # readers see the old index or the new one, never a half-built one


class Index:
    def __init__(self, path: Path, groups: set[str] = frozenset()):
        if not path.exists():
            raise FileNotFoundError(f"No index at {path}. Run 'sovereign-rag-mcp index' first.")
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        meta = dict(con.execute("SELECT key, value FROM meta"))
        state = json.loads(meta["state"])
        self.embedder: Embedder = (Lsa(state) if meta["embedder"] == "lsa"
                                   else Ollama(state["model"], state["url"]))
        # Rights are applied here, once. What a user may not read is never loaded, so it cannot
        # influence a ranking, appear in an error message or be reached by guessing an id.
        allowed = sorted(groups | {PUBLIC})
        marks = ",".join("?" * len(allowed))
        rows = con.execute(f"SELECT * FROM passage WHERE grp IN ({marks}) ORDER BY n",
                           allowed).fetchall()
        self.passages = {r[0]: Passage(*r[1:6]) for r in rows}
        self.by_id = {p.id: p for p in self.passages.values()}
        self._numbers = [r[0] for r in rows]
        self._vectors = np.array([np.frombuffer(r[6], dtype=np.float32) for r in rows])
        self._con = con

    def keyword(self, query: str) -> list[int]:
        words = dict.fromkeys(terms(query))
        if not words:
            return []
        match = " OR ".join(f'"{w}"' for w in words)
        rows = self._con.execute("SELECT rowid FROM words WHERE words MATCH ? ORDER BY bm25(words)",
                                 (match,))
        return [n for (n,) in rows if n in self.passages]

    def semantic(self, query: str, minimum: float = 0.2) -> list[int]:
        if not self._numbers:
            return []
        similarity = self._vectors @ self.embedder.embed(query)
        return [self._numbers[i] for i in np.argsort(-similarity, kind="stable")
                if similarity[i] >= minimum]

    def search(self, query: str, limit: int = 5, mode: str = "hybrid") -> list[Hit]:
        """Reciprocal rank fusion: good in either ranking is good, good in both is better."""
        rankings = {}
        if mode in ("hybrid", "keyword"):
            rankings["keyword"] = self.keyword(query)
        if mode in ("hybrid", "semantic"):
            rankings["semantic"] = self.semantic(query)
        score: dict[int, float] = {}
        by: dict[int, list[str]] = {}
        for name, numbers in rankings.items():
            for rank, n in enumerate(numbers[:50], 1):
                score[n] = score.get(n, 0) + 1 / (RRF + rank)
                by.setdefault(n, []).append(name)
        best = sorted(score, key=lambda n: (-score[n], n))[:limit]
        return [Hit(self.passages[n], round(score[n], 4), tuple(by[n])) for n in best]


def normalise(text: str) -> str:
    """Ignore what does not change the meaning: line breaks, markup and typographic quotes."""
    text = unicodedata.normalize("NFKC", text).replace("’", "'").replace("“", '"')
    text = text.replace("”", '"').replace("–", "-").replace("—", "-")
    return re.sub(r"\s+", " ", re.sub(r"[*_`]", "", text)).strip().lower()


def quote_is_real(quote: str, passage: Passage) -> bool:
    wanted = normalise(quote).strip(" .\"'")
    return len(wanted.split()) >= 3 and wanted in normalise(passage.text)
