"""Command-line demo for the RAG Document Q&A portfolio project.

Usage:
    python3 -m src.cli "How does the tracker handle follow-ups?"
    python3 -m src.cli --docs examples/sample_docs.txt "What stack is used?"

Documents file format: sections separated by a line like `=== doc-id ===`.
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from src.rag import DocumentStore  # noqa: E402

DEFAULT_DOCS = pathlib.Path(__file__).resolve().parent.parent / "examples" / "sample_docs.txt"


def load_documents(path: pathlib.Path) -> dict[str, str]:
    text = path.read_text(encoding="utf-8")
    parts = re.split(r"^===\s*(.+?)\s*===\s*$", text, flags=re.MULTILINE)
    docs: dict[str, str] = {}
    # parts[0] is preamble; then alternating doc-id / body.
    for i in range(1, len(parts) - 1, 2):
        docs[parts[i].strip()] = parts[i + 1].strip()
    if not docs:
        docs[path.stem] = text.strip()
    return docs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ask questions over local text documents.")
    parser.add_argument("question", help="Question to answer from the documents")
    parser.add_argument("--docs", default=str(DEFAULT_DOCS), help="Path to documents file")
    parser.add_argument("--top-k", type=int, default=3, help="Chunks to retrieve")
    args = parser.parse_args(argv)

    store = DocumentStore()
    for doc_id, text in load_documents(pathlib.Path(args.docs)).items():
        count = store.add_document(doc_id, text)
        print(f"Ingested {doc_id}: {count} chunk(s)")

    result = store.answer(args.question, top_k=args.top_k)
    print(f"\nQ: {result['question']}")
    print(f"A: {result['answer']}")
    if result["citations"]:
        print("Citations:", ", ".join(result["citations"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
