# Sovereign RAG

[![CI](https://github.com/svenwillrich-hub/sovereign-rag-mcp/actions/workflows/ci.yml/badge.svg)](https://github.com/svenwillrich-hub/sovereign-rag-mcp/actions/workflows/ci.yml)

Lets an AI assistant answer from your own documents, without sending them to a search or embedding service. Retrieval, vectors and index run on your machine, and the server ships three things that simple RAG demos leave out: access rights, checked quotes and an evaluation.

```mermaid
flowchart LR
    D[Markdown files] --> I[(One SQLite file)]
    Q[Question] --> K[Keywords, BM25] & V[Meaning, vectors]
    I --- K & V
    K & V --> F[Rank fusion] --> A[Assistant] --> C[check_quotes]
```

## Try it

```bash
pip install -e ".[dev]"
sovereign-rag-mcp index examples/handbook
sovereign-rag-mcp search "Can I bring my own USB stick?"
sovereign-rag-mcp search "What is the bonus?" --group hr      # another user, other rights
```

As an MCP server, for example in Claude Code:

```bash
claude mcp add handbook -- sovereign-rag-mcp --index /path/to/documents.db serve
```

| Tool | What it does |
|---|---|
| `search_documents` | Best passages for a question, with id and source |
| `read_document` | The whole document, if one passage lacks context |
| `check_quotes` | Compares quotes with the source, word by word. An invented "180 EUR" is caught |

## What stays where

- **By default nothing leaves the process.** Vectors come from latent semantic analysis, which learns from your documents which words belong together. There is no model to download. A test blocks all network functions and runs index and search.
- **Better vectors, still in-house.** `index --ollama nomic-embed-text` uses a neural model in [Ollama](https://ollama.com). Only localhost and private IP addresses are accepted, host names are refused, proxies and redirects are ignored.
- **The assistant is your choice.** The passages it finds go to the model that asks. If that model runs in a cloud, so do the passages. [sovereign-agent](https://github.com/svenwillrich-hub/sovereign-agent) solves exactly this part.

## Access rights

A document names its readers in the first lines (`access: hr`). Rights are applied when the index is opened: what a user may not read is never loaded. It cannot appear in a ranking, be read by guessing an id, or be confirmed by an error message.

## Is it any good? Measure it

30 questions about a fictional handbook with 45 public passages, many of them deliberately worded differently from the text ("vacation" versus "annual leave"). Built-in vectors, no neural model:

| Search | Right passage first | Among the first three | Mean reciprocal rank |
|---|---:|---:|---:|
| Keywords | 77% | 83% | 0.83 |
| Meaning | 83% | 90% | 0.87 |
| Both combined | 80% | 87% | 0.85 |

Two honest observations. Combining both, the usual advice, does not win here: on this small collection the vectors alone are slightly better. And of four questions the handbook cannot answer, only two return nothing, so the assistant still has to notice that a passage does not fit. "Can I work from Spain?" shows what is missing: nothing in the texts says that Spain is an EU country. A neural model may know that. Measure it on your data:

```bash
python evals/run.py --show-misses
python evals/run.py --ollama nomic-embed-text
```

## Limits

- Markdown and plain text only. Convert PDF and Word files first.
- The group comes from the command line, so whoever starts the server decides. In a shared setup it has to come from the login.
- The index file contains all documents, including restricted ones. Protect it like the originals.
- The built-in stemmer is made for English. For German documents use a multilingual model.
- Rebuilding is all or nothing. Fine for thousands of passages, not for millions.

## Related

- [mcp-guard](https://github.com/svenwillrich-hub/mcp-guard) decides what an agent may do
- [mcp-scorecard](https://github.com/svenwillrich-hub/mcp-scorecard) checks how well a server is designed
- [agent-flight-recorder](https://github.com/svenwillrich-hub/agent-flight-recorder) shows what an agent did
- [sovereign-agent](https://github.com/svenwillrich-hub/sovereign-agent) keeps confidential data on your own models
- [mcda-mcp](https://github.com/svenwillrich-hub/mcda-mcp) gives agents a method for decisions

## Author

Dr. Sven-Erik Willrich, [svenwillrich.de](https://svenwillrich.de/en/). MIT license.
