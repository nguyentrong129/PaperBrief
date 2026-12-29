"""CPU pipeline. Offsets are Unicode code points in the canonical block text."""

import gzip
import hashlib
import json
import os
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
from rapidfuzz.distance import LCSseq

from src.paperbrief.dataset import candidate
from src.paperbrief.papers import digest

OUT = Path("results")
GPU = Path("models/v2/kaggle")
DATA = Path("data/v2")
MODEL = Path("models/v2")
EMB = Path("data/embeddings/v2")
V1 = Path("data/paperbrief-v1.jsonl.gz")
REV = "a54febd011c0a39ce49ceacd9225e63ef3a73ad3"
NAME = "VietAI/vit5-base-vietnews-summarization"


def hashfile(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with tmp.open("w", encoding="utf8") as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(p)


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def words(s):
    return re.findall(r"\w+", unicodedata.normalize("NFC", s).lower())


def rouge(s, t):
    a, b = words(s), words(t)

    def overlap(n):
        def grams(v):
            return Counter(zip(*(v[i:] for i in range(n))))

        return (
            2
            * sum((grams(a) & grams(b)).values())
            / max(1, len(a) + len(b) - 2 * n + 2)
        )

    return [
        overlap(1),
        overlap(2),
        2 * LCSseq.similarity(a, b) / max(1, len(a) + len(b)),
    ]


def prepare():
    if (OUT / "details/sources.json").exists():
        for name, sha in read(OUT / "details/sources.json").items():
            if hashfile(Path(name)) != sha:
                raise ValueError("source drift " + name)
    if (OUT / "details/lock.json").exists():
        lock = read(OUT / "details/lock.json")
        if hashfile(V1) != lock["v1"] or any(
            hashfile(DATA / (s + ".json")) != h for s, h in lock["splits"].items()
        ):
            raise ValueError("split drift")
        return lock
    assert (
        hashfile(V1)
        == "6dd6157e5c3bac061ebd2db4abb5a4166befa1a4bb6aa7f4be9efdeeb3ff7350"
    )
    with gzip.open(V1, "rt", encoding="utf8") as f:
        index = {r["id"]: r["split"] for r in map(json.loads, f)}
    audit = read(Path("data/audit.json"))
    seen = set()
    rows = {}
    rejected = Counter()
    for i, text in records_cache():
        if i in seen:
            raise ValueError("duplicate ID")
        seen.add(i)
        if audit[str(i)] != "accepted":
            rejected[audit[str(i)]] += 1
            continue
        b, t = candidate(text)
        key = digest(b)
        if key in rows:
            raise ValueError("duplicate body")
        if re.search(r"(?i)\babstract\b|\btóm\s+tắt\s*:", b):
            raise ValueError("review " + key)
        rows[key] = {
            "id": key,
            "body": b,
            "target": t,
            "split": index[key],
            "cache_id": i,
        }
    assert set(rows) == set(index) and len(rows) == 590 and len(seen) == 809
    for split in ("train", "valid", "test"):
        part = [rows[k] for k in sorted(rows) if index[k] == split]
        write(DATA / (split + ".json"), part)
    lock = {
        "v1": hashfile(V1),
        "splits": {
            s: hashfile(DATA / (s + ".json")) for s in ("train", "valid", "test")
        },
        "counts": dict(Counter(index.values())),
        "excluded": dict(rejected),
    }
    path = OUT / "details/lock.json"
    if path.exists() and read(path) != lock:
        raise ValueError("split drift")
    write(path, lock)
    return lock


def records_cache():
    for p in sorted(Path("data/cache").glob("*.jsonl")):
        with p.open(encoding="utf8") as f:
            yield from map(json.loads, f)


def load(split, *, final=False, inputs_only=False):
    if split not in ("train", "valid", "test"):
        raise ValueError("Unknown split")
    if split == "test" and not (inputs_only or final):
        raise PermissionError("Test labels sealed")
    p = DATA / (split + ".json")
    if hashfile(p) != read(OUT / "details/lock.json")["splits"][split]:
        raise ValueError("split drift")
    rows = read(p)
    if inputs_only:
        for row in rows:
            row.pop("target", None)
    return rows


def sentences(text):
    return [
        m
        for m in re.finditer(r"\S.*?(?:[.!?](?=\s|$)|$)", text)
        if 8 <= len(m[0].split()) <= 110
    ]


def features(text):
    ms = sentences(text)
    if not ms:
        raise ValueError("No eligible sentences")
    tokens = [words(m[0]) for m in ms]
    freq = Counter(w for ts in tokens for w in set(ts))
    first = set(tokens[0])
    last = set(tokens[-1])
    X = []
    for i, ts in enumerate(tokens):
        n = max(1, len(ts))
        u = set(ts)
        pos = i / max(1, len(ms) - 1)
        X.append(
            [
                1,
                pos,
                pos**2,
                i == 0,
                i < 3,
                i >= len(ms) - 3,
                n / 50,
                (n / 50) ** 2,
                len(u) / n,
                len(u & first) / n,
                len(u & last) / n,
                sum(freq[w] for w in u) / n / len(ms),
                sum(w.isdigit() for w in ts) / n,
                *[
                    int(k in ms[i][0].lower())
                    for k in (
                        "nghiên cứu",
                        "bài viết",
                        "phân tích",
                        "kết quả",
                        "đề xuất",
                        "mục tiêu",
                        "phương pháp",
                        "cho thấy",
                        "tác giả",
                        "kết luận",
                    )
                ],
            ]
        )
    return ms, np.array(X, float)


def extractive(body, weights, count=4):
    ms, x = features(body)
    order = np.argsort(-(x @ weights), kind="stable")[:count]
    return [ms[i] for i in sorted(order)]


def train_ranker():
    lock = hashfile(OUT / "details/lock.json")
    train = load("train")
    valid = load("valid")
    start = 0
    xx = xy = 0
    for p in sorted((MODEL / "checkpoints").glob("rank-*.json"), reverse=True):
        if not p.with_suffix(".sha256").exists() or hashfile(p) != read(
            p.with_suffix(".sha256")
        ):
            continue
        ck = read(p)
        if ck["lock"] != lock:
            raise ValueError("different corpus")
        start = ck["step"]
        xx = np.array(ck["xx"])
        xy = np.array(ck["xy"])
        break
    for step, r in enumerate(train[start:], start + 1):
        ms, x = features(r["body"])
        target = Counter(words(r["target"]))
        y = np.array(
            [
                sum((Counter(words(m[0])) & target).values()) / len(words(m[0]))
                for m in ms
            ]
        )
        xx += x.T @ x
        xy += x.T @ y
        if step % 25 == 0 or step == len(train):
            p = MODEL / "checkpoints" / f"rank-{step:04}.json"
            write(p, {"step": step, "lock": lock, "xx": xx.tolist(), "xy": xy.tolist()})
            write(p.with_suffix(".sha256"), hashfile(p))
    trials = []
    for alpha in (0.1, 10, 100):
        w = np.linalg.solve(xx + np.eye(len(xy)) * alpha, xy)
        for count in (3, 4, 5):
            scores = [
                rouge(
                    " ".join(m[0] for m in extractive(r["body"], w, count)), r["target"]
                )
                for r in valid
            ]
            trials.append(
                {
                    "alpha": alpha,
                    "count": count,
                    "weights": w.tolist(),
                    "valid": np.mean(scores, axis=0).tolist(),
                }
            )
    write(OUT / "details/validation.json", trials)
    best = max(trials, key=lambda t: sum(t["valid"]))
    write(MODEL / "ranker.json", best)
    return best
