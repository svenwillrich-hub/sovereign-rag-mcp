"""Markdown files become passages. One passage is one section, never half of two."""

import re
from dataclasses import dataclass
from pathlib import Path

PUBLIC = "all"
MAX_WORDS = 220


@dataclass(frozen=True)
class Passage:
    id: str  # stable as long as file name and headings stay: travel#hotel-costs
    source: str
    title: str  # path of headings: Travel policy > Hotel costs
    text: str
    group: str  # who may read it


def slug(text: str) -> str:
    return re.sub(r"[^\w]+", "-", text.lower()).strip("-")


def split(path: Path, root: Path) -> list[Passage]:
    raw = path.read_text("utf-8").replace("\r\n", "\n")
    group, body = PUBLIC, raw
    if raw.startswith("---\n"):
        header, separator, body = raw[4:].partition("\n---\n")
        if not separator:
            raise ValueError(f"{path}: front matter is not closed")
        fields = dict(re.findall(r"^(\w+):\s*(.+?)\s*$", header, re.MULTILINE))
        group = fields.get("access", PUBLIC)
    source = path.relative_to(root).as_posix()
    base = slug(source.rsplit(".", 1)[0])

    sections: list[tuple[list[str], list[str]]] = [([], [])]
    trail: list[tuple[int, str]] = []
    fenced = False
    for line in body.splitlines():
        fenced ^= line.lstrip().startswith("```")
        heading = None if fenced else re.match(r"(#{1,6})\s+(.*)", line)
        if heading:
            level = len(heading[1])
            trail = [(n, h) for n, h in trail if n < level] + [(level, heading[2].strip())]
            sections.append(([h for _, h in trail], []))
        else:
            sections[-1][1].append(line)

    passages: list[Passage] = []
    used: set[str] = set()
    for headings, lines in sections:
        for text in _pieces("\n".join(lines).strip()):
            wanted = f"{base}#{slug(headings[-1])}" if headings else base
            pid, n = wanted, 2
            while pid in used:
                pid, n = f"{wanted}-{n}", n + 1
            used.add(pid)
            passages.append(Passage(pid, source, " > ".join(headings) or source, text, group))
    return passages


def _pieces(text: str) -> list[str]:
    """Long sections are cut between paragraphs."""
    pieces, current = [], []
    for paragraph in re.split(r"\n\s*\n", text):
        if current and len(" ".join([*current, paragraph]).split()) > MAX_WORDS:
            pieces.append("\n\n".join(current))
            current = []
        if paragraph.strip():
            current.append(paragraph)
    return pieces + (["\n\n".join(current)] if current else [])


def read_folder(root: Path) -> list[Passage]:
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in {".md", ".txt"})
    if not files:
        raise ValueError(f"No .md or .txt files in {root}")
    return [p for f in files for p in split(f, root)]
