import io
import itertools
import unittest

import pymupdf
from docx import Document
from fastapi.testclient import TestClient

from src.paperbrief.core import DATA, OUT, hashfile, load, prepare, read, rouge
from src.paperbrief.demo import summarize
from src.paperbrief.search import retrieve, split_chunks, tokenizer
from web.demo_api import app

SENTENCE = "This study uses evidence from three schools to assess the effects of classroom noise."


def docx():
    doc = Document()
    for s in [
        "Tóm tắt: Nhãn bí mật",
        "Abstract: secret reference",
        "1. Mở đầu",
        "💡 Nghiên cứu này phân tích kết quả khảo sát tại ba trường đại học.",
        "Kết quả cho thấy sinh viên thường học tốt hơn trong phòng yên tĩnh.",
        "Kết luận được đối chiếu với dữ liệu của hai học kỳ gần nhất.",
    ]:
        doc.add_paragraph(s)
    f = io.BytesIO()
    doc.save(f)
    return f.getvalue()


def pdf():
    with pymupdf.open() as d:
        for i in range(2):
            p = d.new_page()
            p.insert_textbox(
                (30, 40, 560, 600),
                ("Abstract: hidden\nIntroduction\n" if i == 0 else "") + SENTENCE,
            )
        return d.tobytes()


class Pipeline(unittest.TestCase):
    def test_locked(self):
        self.assertEqual(prepare()["counts"], {"train": 472, "valid": 59, "test": 59})
        with self.assertRaises(PermissionError):
            load("test")
        for n, h in read(OUT / "details/input_hashes.json").items():
            self.assertEqual(hashfile(DATA / "kaggle" / n), h)
        self.assertTrue(
            all("target" not in r for r in read(DATA / "kaggle/pb2-test.json"))
        )

    def test_metric(self):
        self.assertEqual(rouge("Tóm tắt!", "tóm tắt"), [1, 1, 1])
        self.assertEqual(rouge("a b", "b a"), [1, 0, 0.5])
        self.assertEqual(rouge("", "a"), [0, 0, 0])

    def test_chunks(self):
        text = "Học sinh nghiên cứu tác động của tiếng ồn đến kết quả học tập. " * 90
        chunks = list(split_chunks(text, tokenizer()))
        self.assertTrue(
            all(
                c["tokens"] <= 448 and text[c["start"] : c["end"]] == c["text"]
                for c in chunks
            )
        )
        self.assertTrue(
            all(a["end"] >= b["start"] for a, b in itertools.pairwise(chunks))
        )
        self.assertEqual(len(retrieve(chunks, "học tập", 2)), 2)

    def test_api(self):
        client = TestClient(app)
        for name, data in [("example.docx", docx()), ("example.pdf", pdf())]:
            res = client.post("/api/summarize", files={"file": (name, data)})
            self.assertEqual(res.status_code, 200, res.text[:300])
            r = res.json()
            blocks = {b["block_id"]: b for b in r["blocks"]}
            self.assertNotIn("secret", res.text)
            self.assertNotIn("hidden", res.text)
            self.assertNotIn("bí mật", res.text)
            self.assertGreater(len(r["sentences"]), 0)
            for ev in r["evidences"]:
                block = blocks[ev["block_id"]]
                self.assertEqual(
                    block["text"][ev["char_start"] : ev["char_end"]], ev["quote"]
                )
                if name.endswith(".docx"):
                    self.assertIsNone(block["page"])
                else:
                    self.assertIn(block["page"], [1, 2])

    def test_bad_files(self):
        for name in ("x.pdf", "x.docx", "x.txt"):
            with self.assertRaises(ValueError):
                summarize(b"bad", name)


if __name__ == "__main__":
    unittest.main()
