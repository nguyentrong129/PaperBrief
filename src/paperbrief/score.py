"""Run only after model selection. Test labels stay local."""

import csv
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from src.paperbrief.core import (
    DATA,
    GPU,
    MODEL,
    OUT,
    extractive,
    hashfile,
    load,
    read,
    rouge,
    words,
    write,
)
from src.paperbrief.papers import select


def evaluate(result):
    if result["hashes"] != read(OUT / "details/input_hashes.json"):
        raise ValueError("Input checksum mismatch")
    for key, sha in read(OUT / "details/sources.json").items():
        if hashfile(Path(key)) != sha:
            raise ValueError("Source drift " + key)
    preds = {r["id"]: r for r in result["predictions"]}
    if len(preds) != len(result["predictions"]) or set(preds) != {
        r["id"] for r in read(DATA / "kaggle/pb2-test.json")
    }:
        raise ValueError("Incomplete predictions")
    cfg = read(MODEL / "ranker.json")
    previous = {p.stem: read(p) for p in (OUT / "details/pred-v1").glob("*.json")}
    if set(previous) != set(preds) or any(
        k != row["id"] for k, row in previous.items()
    ):
        raise ValueError("Incomplete V1")
    for p in preds.values():
        if (
            not isinstance(p["baseline"], str)
            or not isinstance(p["rag"], str)
            or len(p["eos"]) != 6
            or len(p["chunks"]) != 4
        ):
            raise ValueError("Invalid GPU result")
    docs = load("test", final=True)
    if len(docs) != 59:
        raise ValueError("Unexpected count")
    detail = []
    scores = {}
    for r in docs:
        p = preds[r["id"]]
        b = r["body"]
        rank = " ".join(m[0] for m in extractive(b, cfg["weights"], cfg["count"]))
        methods = {
            "extract4": select(b, 4),
            "ridge": rank,
            "v1": previous[r["id"]]["text"],
            "vit5": p["baseline"],
            "rag": p["rag"],
        }
        for method, s in methods.items():
            row = rouge(s, r["target"])
            scores.setdefault(method, []).append(row)
            detail.append(
                [r["id"], method, *row, len(words(s)), len(words(r["target"]))]
            )
    report = {
        "split": "test",
        "n": len(docs),
        "metric": "macro F1 x100 Unicode word characters, lower case, NFC",
        "columns": ["ROUGE-1", "ROUGE-2", "ROUGE-L"],
        "methods": {},
    }
    for name, x in scores.items():
        a = np.array(x) * 100
        report["methods"][name] = {
            "mean": a.mean(0).tolist(),
            "sd": a.std(0, ddof=1).tolist(),
        }
    diff = (np.array(scores["rag"]) - np.array(scores["vit5"])) * 100
    boot = (
        np.random.default_rng(42).choice(diff, size=(5000, len(docs)), axis=0).mean(1)
    )
    report["rag_minus_vit5"] = {
        "delta": diff.mean(0).tolist(),
        "paired_bootstrap95": np.percentile(boot, [2.5, 97.5], axis=0).tolist(),
    }
    report["eos_failures"] = {
        k: sum(not p["eos"][i] for p in preds.values())
        for i, k in [(-2, "vit5"), (-1, "rag")]
    }
    report["eos_failures"]["v1"] = sum(not p["eos"] for p in previous.values())
    report["chunk_overlap_histogram"] = {
        str(n): sum(
            len({c[0] for c in p["chunks"][:2]} & {c[0] for c in p["chunks"][2:]}) == n
            for p in preds.values()
        )
        for n in range(3)
    }
    report["intermediate_without_eos"] = sum(
        not x for p in preds.values() for x in p["eos"][:4]
    )
    report["comparison"] = (
        "Only vit5 vs rag uses identical per-stage budgets and checkpoint. Different coverage and budgets for other systems."
    )
    report["lengths"] = {
        m: float(np.mean([r[-2] for r in detail if r[1] == m])) for m in scores
    }
    report["target_length"] = float(np.mean([r[-1] for r in detail]))
    report["v1_seconds_cpu"] = sum(p["time"] for p in previous.values())
    with (OUT / "per_document.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "method", "R1", "R2", "RL", "length", "target_length"])
        w.writerows(detail)
    write(OUT / "metrics.json", report)
    return report


if __name__ == "__main__":
    path = GPU / "paperbrief-results.json"
    seal = OUT / "details/evaluation.json"
    v1_files = {p.stem: hashfile(p) for p in (OUT / "details/pred-v1").glob("*.json")}
    if len(v1_files) != 59:
        raise ValueError("Wait for 59 V1 predictions")
    if seal.exists():
        if (
            read(seal)["result_sha256"] != hashfile(path)
            or read(seal)["v1"] != v1_files
        ):
            raise ValueError("Different test run")
    else:
        write(
            seal,
            {
                "result_sha256": hashfile(path),
                "v1": v1_files,
                "utc": datetime.now(UTC).isoformat(),
            },
        )
    print(
        read(OUT / "metrics.json")
        if (OUT / "metrics.json").exists()
        else evaluate(read(path))
    )
