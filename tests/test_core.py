import tempfile
import unittest
from pathlib import Path

import torch

from src.paperbrief import papers
from src.paperbrief.train import restore, save


class Verify(unittest.TestCase):
    def test_parse(self):
        text = (
            "Tóm tắt: nhãn\nTừ khóa: số\nAbstract: target\n1. Đặt vấn đề\n"
            + "Nội dung gốc. " * 80
        )
        b, t = papers.split(text)
        self.assertNotIn("target", b)
        self.assertEqual(t, "nhãn")
        with self.assertRaises(ValueError):
            papers.split(text + "\nTóm tắt: nhãn")
        with self.assertRaises(ValueError):
            papers.split("")

    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            for step in (1, 10):
                last = save(p, {"step": step, "key": "a", "weights": torch.rand(2)})
            self.assertEqual(restore(p, "a")["step"], 10)
            last.write_bytes(b"interrupted")
            self.assertEqual(restore(p, "a")["step"], 1)
            with self.assertRaises(ValueError):
                restore(p, "b")
