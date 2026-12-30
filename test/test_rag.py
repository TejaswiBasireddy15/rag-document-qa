import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from src.rag import DocumentStore, chunk_text, tokenize


class TestChunking(unittest.TestCase):
    def test_empty_text(self):
        self.assertEqual(chunk_text("   "), [])

    def test_chunks_respect_size_and_overlap(self):
        text = " ".join(f"word{i}" for i in range(200))
        chunks = chunk_text(text, chunk_size=200, overlap=40)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 220)

    def test_invalid_overlap(self):
        with self.assertRaises(ValueError):
            chunk_text("hello world", chunk_size=100, overlap=100)

    def test_tokenize_removes_stopwords(self):
        self.assertEqual(tokenize("What is Spring Boot?"), ["spring", "boot"])


class TestRetrievalAndAnswer(unittest.TestCase):
    def setUp(self):
        self.store = DocumentStore()
        self.store.add_document(
            "spring",
            "Spring Boot builds Java backend services. Spring Security provides role-based access control.",
        )
        self.store.add_document(
            "react",
            "React builds component-based user interfaces with TypeScript.",
        )

    def test_search_ranks_relevant_document_first(self):
        results = self.store.search("Java backend services with Spring Boot")
        self.assertTrue(results)
        self.assertEqual(results[0].chunk.doc_id, "spring")

    def test_answer_includes_citation(self):
        result = self.store.answer("What does Spring Security provide?")
        self.assertIn("role-based access control", result["answer"])
        self.assertTrue(result["citations"])
        self.assertIn(result["citations"][0], result["answer"])

    def test_answer_with_no_match(self):
        result = self.store.answer("quantum chromodynamics lattice gauge")
        self.assertEqual(result["citations"], [])
        self.assertIn("could not find", result["answer"])


if __name__ == "__main__":
    unittest.main()
