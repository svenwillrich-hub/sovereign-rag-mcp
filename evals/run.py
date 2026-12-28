"""How good is the retrieval? python evals/run.py [--ollama MODEL]"""

import argparse
import tempfile
from pathlib import Path

from sovereign_rag.documents import read_folder
from sovereign_rag.embed import Lsa, Ollama
from sovereign_rag.index import Index, build

ROOT = Path(__file__).parents[1]


def cases() -> list[tuple[str, str]]:
    lines = (ROOT / "evals/questions.txt").read_text("utf-8").splitlines()
    lines = [line for line in lines if line and not line.startswith("#")]
    return [tuple(x.strip() for x in line.split("|")) for line in lines]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ollama", metavar="MODEL")
    p.add_argument("--show-misses", action="store_true")
    a = p.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "eval.db"
        embedder = Ollama(a.ollama) if a.ollama else Lsa()
        build(path, read_folder(ROOT / "examples/handbook"), embedder)
        index = Index(path)
        answerable = [c for c in cases() if c[1] != "-"]
        assert {c[1] for c in answerable} <= set(index.by_id), "question refers to unknown passage"
        print(f"{len(answerable)} questions, {len(index.passages)} passages, {embedder.name}\n")
        print("| Search | Right passage first | Among the first three | Mean reciprocal rank |")
        print("|---|---:|---:|---:|")
        for mode in ("keyword", "semantic", "hybrid"):
            ranks = []
            for question, expected in answerable:
                ids = [h.passage.id for h in index.search(question, 10, mode)]
                ranks.append(ids.index(expected) + 1 if expected in ids else 0)
                if a.show_misses and mode == "hybrid" and ranks[-1] != 1:
                    print(f"  rank {ranks[-1]}: {question} -> {ids[0] if ids else None}")
            n = len(ranks)
            print(f"| {mode} | {sum(r == 1 for r in ranks) / n:.0%} "
                  f"| {sum(0 < r <= 3 for r in ranks) / n:.0%} "
                  f"| {sum(1 / r for r in ranks if r) / n:.2f} |")
        others = [q for q, expected in cases() if expected == "-"]
        silent = sum(not index.search(q) for q in others)
        print(f"\n{len(others)} questions without an answer: nothing found for {silent}")


if __name__ == "__main__":
    main()
