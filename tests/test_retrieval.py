from __future__ import annotations

import unittest

from src.evidence.retrieval import BM25Index, chunk_pages, cited_evidence_memo


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.chunks = chunk_pages([("deck.pdf", [
            "Annual revenue grew to $600K with three hospital pilot customers.",
            "We are raising $500K. Funds: product 50 percent and hiring 50 percent.",
        ])], chunk_words=20, overlap_words=5)

    def test_page_citations_are_preserved(self):
        result = BM25Index(self.chunks).search("hospital pilot revenue", limit=1)[0]
        self.assertEqual(result.chunk.source, "deck.pdf · Page/Slide 1")

    def test_no_match_returns_no_evidence(self):
        self.assertEqual(BM25Index(self.chunks).search("zoological elephants"), [])


if __name__ == "__main__":
    unittest.main()
