import unittest
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from src.paperbrief.inference import references, select_chunks
from tests.test_v2 import docx
from web.demo_api import _ai_slots, app


class Compare(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.files = {"file": ("sample.docx", docx())}

    def post(self, m):
        return self.client.post(
            "/api/summarize", params={"method": m}, files=self.files
        )

    def test_default_and_rejected(self):
        result = self.client.post("/api/summarize", files=self.files).json()
        self.assertIn("Ridge", result["method"])
        self.assertEqual(self.post("other").status_code, 422)

    def test_busy(self):
        with _ai_slots:
            self.assertEqual(self.post("vit5").status_code, 429)
            self.assertEqual(self.post("ridge").status_code, 200)

    def test_missing_and_recovery(self):
        with patch("src.paperbrief.inference.load_model", side_effect=OSError):
            self.assertEqual(self.post("rag").status_code, 503)
        self.assertTrue(_ai_slots.acquire(False))
        _ai_slots.release()

    def test_generated(self):
        def fixture(body, method):
            self.assertNotIn("secret", body)
            line = body.split(".")[0] + "."
            return (
                line + " Sao hỏa có nước.",
                [{"text": line, "start": 0, "id": 1}],
                ["fixture"],
            )

        with patch("src.paperbrief.inference.infer", side_effect=fixture):
            for m in ("vit5", "rag"):
                d = self.post(m).json()
                self.assertIn("ViT5", d["method"])
                self.assertEqual(d["chunk_ids"], [1])
                self.assertEqual(d["warnings"], ["fixture"])
                self.assertGreaterEqual(d["seconds"], 0)
                self.assertEqual(d["sentences"][1]["evidence_ids"], [])
                self.assertEqual(d["sentences"][0]["text"], d["evidences"][0]["quote"])

    def test_selection(self):
        texts = [
            "Văn bản",
            "Mục tiêu nghiên cứu phương pháp",
            "Kết quả và kết luận",
            "Khác",
        ]
        cs = [{"id": i, "start": i * 100, "text": t} for i, t in enumerate(texts)]
        self.assertEqual(select_chunks(cs, "vit5"), [cs[0], cs[-1]])
        vectors = np.array(
            [[1, 0], [0, 1], [0.8, 0.6], [1, 0], [-1, 0]], dtype=np.float32
        )
        with patch("src.paperbrief.semantic.embed", return_value=vectors) as encode:
            self.assertEqual([c["id"] for c in select_chunks(cs, "rag")], [1, 2])
            self.assertEqual(encode.call_args.args[0][1:], texts)
            self.assertNotIn("score", cs[1])
        for m in ("vit5", "rag"):
            self.assertEqual(len(select_chunks(cs[:1], m)), 1)
        self.assertEqual(
            next(iter(references("Đoạn hoàn toàn khác.", cs[1:3])))[1], None
        )

    def test_semantic_unavailable(self):
        from src.paperbrief.inference import ModelUnavailable

        with (
            patch("src.paperbrief.semantic.embed", side_effect=OSError),
            self.assertRaises(ModelUnavailable),
        ):
            select_chunks([{"start": i, "text": "Bài báo"} for i in range(3)], "rag")

    def test_semantic_single_document(self):
        from src.paperbrief.semantic import build_index, rank_chunks

        vectors = np.eye(3, dtype=np.float32)
        index = build_index(vectors)
        chunks = [{"id": i} for i in range(3)]
        self.assertEqual(
            rank_chunks(chunks, index, vectors[1:2], k=1), [{"id": 1, "score": 1.0}]
        )
        with self.assertRaises(ValueError):
            rank_chunks(chunks[:2], index, vectors[:1])
