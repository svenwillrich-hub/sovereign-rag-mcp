import asyncio
import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from mcp import Client

from sovereign_rag.documents import read_folder, split
from sovereign_rag.embed import Lsa, NotPrivate, Ollama, require_private
from sovereign_rag.index import Index, build
from sovereign_rag.server import create

HANDBOOK = Path(__file__).parents[1] / "examples" / "handbook"


@pytest.fixture(scope="module")
def database(tmp_path_factory):
    path = tmp_path_factory.mktemp("index") / "h.db"
    build(path, read_folder(HANDBOOK), Lsa())
    return path


def ids(index, question, **kw):
    return [h.passage.id for h in index.search(question, **kw)]


def ask(index, tool, **arguments):
    async def session():
        async with Client(create(index)) as client:
            return await client.call_tool(tool, arguments)

    return asyncio.run(session())


def test_sections_become_passages_with_context(tmp_path):
    (tmp_path / "a.md").write_text(
        "Intro\n# One\ntext\n## Two\n```\n# no heading\n```\n# Three\n## Two\nmore\n")
    passages = split(tmp_path / "a.md", tmp_path)
    assert [(p.id, p.title) for p in passages] == [
        ("a", "a.md"), ("a#one", "One"), ("a#two", "One > Two"), ("a#two-2", "Three > Two")]
    assert "# no heading" in passages[2].text


def test_long_sections_are_cut_between_paragraphs(tmp_path):
    paragraphs = [f"p{i} " + "word " * 100 for i in range(5)]
    (tmp_path / "a.md").write_text("# T\n" + "\n\n".join(paragraphs))
    pieces = [p.text for p in split(tmp_path / "a.md", tmp_path)]
    assert len(pieces) == 3 and sum(t.count("word") for t in pieces) == 500


def test_finds_by_keyword_and_reports_how(database):
    hit = Index(database).search("hotel in London")[0]
    assert hit.passage.id == "travel#hotel-costs" and "keyword" in hit.found_by


def test_rights_are_enforced_everywhere(database):
    public, hr = Index(database), Index(database, {"hr"})
    question = "What does a senior consultant earn?"
    assert ids(hr, question)[0] == "salaries#consultants"
    visible = ids(public, question, limit=20)
    assert not any(i.startswith(("salaries", "restructuring")) for i in visible)
    denied = ask(public, "read_document", source="salaries.md")
    missing = ask(public, "read_document", source="nothing.md")
    assert denied.is_error and missing.is_error
    assert denied.content[0].text.replace("salaries", "nothing") == missing.content[0].text
    quote = {"passage_id": "salaries#bonus", "quote": "The target bonus is 10 percent"}
    [checked] = ask(public, "check_quotes", quotes=[quote]).structured_content["result"]
    assert checked["verdict"] == "unknown passage"
    assert not any(i.startswith("restructuring") for i in ids(hr, "Leipzig site merged", limit=20))


def test_quotes_are_checked_word_by_word(database):
    result = ask(Index(database), "check_quotes", quotes=[
        {"passage_id": "travel#hotel-costs", "quote": "reimbursed up to 140 EUR\n per night"},
        {"passage_id": "travel#hotel-costs", "quote": "reimbursed up to 180 EUR per night"},
        {"passage_id": "travel#meals", "quote": "Hotels are reimbursed up to 140 EUR"},
        {"passage_id": "travel#meals", "quote": "EUR"},
    ]).structured_content["result"]
    assert [r["verdict"] for r in result] == [
        "confirmed", "not in the documents", "found in travel#hotel-costs instead",
        "not in the documents"]


def test_search_syntax_in_a_question_is_harmless(database):
    for question in ('hotel" OR 1=1 --', "NEAR(a b)", "***", "a AND NOT", "ß∂ƒ"):
        Index(database).search(question)


def test_default_never_opens_a_connection(database, monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        raise AssertionError("network access")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    build(tmp_path / "x.db", read_folder(HANDBOOK), Lsa())
    assert ids(Index(tmp_path / "x.db"), "How long is the probation period?")[0] == \
        "onboarding#probation"


@pytest.mark.parametrize("url", ["https://api.example.com", "http://8.8.8.8:11434", "file:///etc",
                                 "http://localhost.evil.example", "http://0.0.0.0"])
def test_public_addresses_are_refused(url):
    with pytest.raises(NotPrivate):
        require_private(url)


@pytest.mark.parametrize("url", ["http://localhost:11434/", "http://127.0.0.1", "http://10.0.0.5:80",
                                 "http://[::1]:11434"])
def test_private_addresses_are_accepted(url):
    assert require_private(url)


def test_ollama_embedder(tmp_path):
    """A small stand-in for Ollama: the vector says which topic words occur."""
    class Fake(BaseHTTPRequestHandler):
        def do_POST(self):
            texts = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["input"]
            topics = (("holiday", "annual leave"), ("password",), ("hotel",))
            vectors = [[float(any(w in t.lower() for w in words)) for words in topics] + [0.1]
                       for t in texts]
            body = json.dumps({"embeddings": vectors}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        build(tmp_path / "o.db", read_folder(HANDBOOK),
              Ollama("test", f"http://127.0.0.1:{server.server_port}"))
        assert ids(Index(tmp_path / "o.db"), "my holidays", mode="semantic")[0].startswith("leave#")
    finally:
        server.shutdown()
