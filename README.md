# RAG Document Q&A (Portfolio Project)

A personal portfolio project: a small retrieval-augmented generation (RAG) style question-answering demo over local text documents. It ingests documents, chunks them, retrieves the most relevant chunks for a question, and composes an answer with citations to the source chunks.

> **About this repo:** This is a personal portfolio/learning project. It runs with the Python standard library only and **no API key**: retrieval is TF-IDF cosine similarity implemented from scratch, and answers are extractive (best-matching sentences from retrieved chunks, each with a citation). It demonstrates the retrieval half of a RAG pipeline honestly, without pretending to call an LLM.

## Features actually implemented

- Document ingestion from a plain-text file with `=== doc-id ===` section markers
- Overlapping word-boundary chunking (configurable chunk size/overlap)
- Tokenization with stopword removal
- TF-IDF vectors + cosine similarity retrieval, ranked results
- Extractive answers with `[doc-id:chunk-index]` citations
- Graceful "not found in the documents" answer when nothing matches
- Command-line interface and unit tests

## Tech stack

- Python 3.10+ standard library only (no dependencies, no API key)
- `unittest` test suite

## Run it

```bash
# Ask a question over the bundled sample documents
python3 -m src.cli "What does Spring Security provide?"

# Use your own documents file
python3 -m src.cli --docs examples/sample_docs.txt "Which AWS services are mentioned?"

# Run the tests
python3 -m unittest discover -s test -v
```

## How it works

1. **Chunk** — each document is split into overlapping passages (`src/rag.py: chunk_text`).
2. **Index** — chunks are tokenized; inverse document frequency is computed over the chunk set.
3. **Retrieve** — the question is vectorized the same way and ranked against chunks by cosine similarity.
4. **Answer** — the best-matching sentence from each top chunk is returned with its citation.

## Optional LLM integration (documented, not required)

To turn this into a full RAG pipeline, pass the retrieved chunks plus the question to an LLM API (for example OpenAI, using an `OPENAI_API_KEY` environment variable) and ask it to answer only from the provided context, citing chunk IDs. That generation step is intentionally **not** wired up here so the demo runs offline and for free; the retrieval output (`DocumentStore.search`) is the exact context such a step would consume.

## Project structure

```
src/rag.py            Chunking, TF-IDF retrieval, cited extractive answers
src/cli.py            Command-line interface
examples/             Sample documents
test/test_rag.py      Unit tests
```
