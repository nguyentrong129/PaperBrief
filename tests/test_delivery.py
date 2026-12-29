import ast
import csv
import hashlib
import os
import tempfile
import unittest
from pathlib import Path

import nbformat
import numpy as np
import torch

from src.paperbrief.core import GPU, OUT, hashfile, read, rouge
from src.paperbrief.evaluate import measure


class Delivery(unittest.TestCase):
    def test_notebook(self):
        nb = nbformat.read("notebooks/PaperBrief.ipynb", as_version=4)
        nbformat.validate(nb)
        sections = [c for c in nb.cells if c.source.startswith("## ")]
        self.assertEqual(len(sections), 20)
        ns = {"hashlib": hashlib, "os": os, "torch": torch}
        for cell in nb.cells:
            if cell.cell_type != "code":
                continue
            tree = ast.parse(cell.source)
            for node in tree.body:
                if (
                    isinstance(node, ast.Assign)
                    and isinstance(node.targets[0], ast.Tuple)
                    and ast.unparse(node.targets[0]) == "(EPOCHS, BATCH, ACC, SEED)"
                ):
                    ns.update(
                        zip(
                            ["EPOCHS", "BATCH", "ACC", "SEED"],
                            ast.literal_eval(node.value),
                        )
                    )
                if isinstance(node, ast.FunctionDef) and node.name in {
                    "sha",
                    "save",
                    "restore",
                }:
                    module = ast.Module(body=[node], type_ignores=[])
                    exec(compile(module, "notebook", "exec"), ns)  # noqa: S102 - local checkpoint helpers only
        self.assertTrue(any("RESUME = False" in c.source for c in nb.cells))
        self.assertEqual((ns["EPOCHS"], ns["BATCH"], ns["ACC"]), (3, 2, 4))
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.assertIsNone(ns["restore"](root, "a"))
            ns["save"](root, {"step": 1, "key": "a", "weights": torch.ones(1)})
            marker = root / "step-000005.sha256"
            marker.write_text("incomplete")
            self.assertEqual(ns["restore"](root, "a")["step"], 1)
            (root / "step-000001.pt").unlink()
            with self.assertRaises(RuntimeError):
                ns["restore"](root, "a")

    def test_reference_metric(self):
        for a, b in [
            ("Khoa học máy tính.", "nghiên cứu khoa học"),
            ("abc abc", "abc"),
            ("", ""),
        ]:
            np.testing.assert_allclose(list(measure(a, b).values()), rouge(a, b))

    @unittest.skipUnless((OUT / "metrics.json").exists(), "private output only")
    def test_artifacts(self):
        metrics = read(OUT / "metrics.json")
        for name, sha in read(GPU / "verified.json").items():
            self.assertEqual(hashfile(GPU / name), sha)
        self.assertEqual(
            hashfile(GPU / "paperbrief-results.json"),
            read(OUT / "details/evaluation.json")["result_sha256"],
        )
        with (OUT / "per_document.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 295)
        for name, summary in metrics["methods"].items():
            part = [r for r in rows if r["method"] == name]
            self.assertEqual(len({r["id"] for r in part}), 59)
            X = np.array([[float(r[k]) for k in ("R1", "R2", "RL")] for r in part])
            np.testing.assert_allclose(X.mean(0) * 100, summary["mean"])
