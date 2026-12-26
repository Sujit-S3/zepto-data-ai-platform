"""Real retrieval + FastAPI contract, deliberately without paid generation calls."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "support_assistant"))
from fastapi.testclient import TestClient
import ingest
import graph
from main import app


class AssistantTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.db_patch = patch.object(ingest, "CHROMA_DIR", cls.temp.name)
        cls.db_patch.start()
        cls.addClassCleanup(cls.db_patch.stop)
        cls.mode_patch = patch.dict(os.environ, {"MOCK_LLM": "1"})
        cls.mode_patch.start()
        cls.addClassCleanup(cls.mode_patch.stop)
        cls.collection = ingest.build_collection()
        cls.client = TestClient(app)
        cls.addClassCleanup(cls.client.close)

    def test_ingest_and_retrieve(self):
        self.assertEqual(self.collection.count(), 8)
        with patch.object(graph, "_call_real_llm", side_effect=AssertionError("Unexpected provider request")):
            response = self.client.post("/ask", json={"query": "How long does delivery take?"})
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertIn("doc_01_chunk_01", result["sources"])
        self.assertIn("retrieved context", result["answer"])
        self.assertLessEqual(result["confidence"], 1.0)
        self.assertGreaterEqual(result["confidence"], 0.0)

    def test_only_explicit_zero_enables_real_provider(self):
        with patch.dict(os.environ, {"MOCK_LLM": "typo"}):
            self.assertTrue(graph._is_mock_mode())
        with patch.dict(os.environ, {"MOCK_LLM": "0"}):
            self.assertFalse(graph._is_mock_mode())

    def test_general_and_invalid_requests(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        response = self.client.post("/ask", json={"query": "What is the capital of France?"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["sources"], [])
        self.assertEqual(self.client.post("/ask", json={}).status_code, 422)


if __name__ == "__main__":
    unittest.main()
