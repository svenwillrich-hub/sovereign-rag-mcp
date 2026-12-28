import argparse
from pathlib import Path

from .documents import read_folder
from .embed import Lsa, Ollama
from .index import Index, build
from .server import create


def main() -> None:
    p = argparse.ArgumentParser(description="Private document search for AI agents")
    p.add_argument("--index", type=Path, default=Path("documents.db"))
    sub = p.add_subparsers(dest="command", required=True)
    i = sub.add_parser("index", help="read a folder of Markdown and text files")
    i.add_argument("folder", type=Path)
    i.add_argument("--ollama", metavar="MODEL", help="embedding model, e.g. nomic-embed-text")
    i.add_argument("--ollama-url", default="http://localhost:11434")
    for name, text in (("serve", "run the MCP server over stdio"),
                       ("search", "try a question on the command line")):
        s = sub.add_parser(name, help=text)
        s.add_argument("--group", action="append", default=[],
                       help="group of the current user, may be repeated")
        if name == "search":
            s.add_argument("question")
    a = p.parse_args()

    if a.command == "index":
        passages = read_folder(a.folder)
        build(a.index, passages, Ollama(a.ollama, a.ollama_url) if a.ollama else Lsa())
        print(f"{len(passages)} passages from {len({x.source for x in passages})} documents")
        return
    index = Index(a.index, set(a.group))
    if a.command == "serve":
        create(index).run()
    else:
        for h in index.search(a.question):
            print(f"{h.passage.id}  ({' + '.join(h.found_by)})\n  {h.passage.text[:200]}\n")


if __name__ == "__main__":
    main()
