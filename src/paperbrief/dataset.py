"""Build a frozen training set from private Drive text exports or local PDFs."""

import gzip
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

from src.paperbrief.papers import digest, extract, select, split

ROOT = Path("data")


def records():
    if (ROOT / "raw").exists():
        for i, p in enumerate(sorted((ROOT / "raw").glob("*.pdf"))):
            yield i, extract(p)
    else:
        for p in sorted((ROOT / "cache").glob("*.jsonl")):
            with p.open(encoding="utf8") as f:
                for line in f:
                    yield json.loads(line)


def candidate(text):
    b, t = split(text)
    if not 200 <= len(t) <= 2400 or len(b) < 2000:
        raise ValueError("length_or_missing_target")
    if (
        re.search(r"(?i)abstract|keywords|@|từ kho[áa]|từ khóa|nhận ngày", t)
        or len(re.findall("[à-ỹ]", t.lower())) < 8
    ):
        raise ValueError("target_noise")
    if re.search(r"(?i)(abstract|tóm tắt|keywords|từ khóa|từ khoá)\s*[:.]", b):
        raise ValueError("metadata_in_body")

    def tokens(x):
        return re.findall(r"\w+", x.lower())

    target = tokens(t)
    words = tokens(b)
    if len(target) < 35 or len(re.findall("[à-ỹ]", b.lower())) < 100:
        raise ValueError("language_or_length")
    normalized = " " + " ".join(words) + " "
    if any(
        " " + " ".join(target[k : k + 24]) + " " in normalized
        for k in range(0, len(target) - 23, 5)
    ):
        raise ValueError("overlap")
    b = re.sub(r"\S+@\S+", "", b)
    return b, t


def build(review=False):
    audit = {}
    selected = []
    seen = set()
    refs = []
    data = dict(records())
    for i in sorted(data):
        try:
            body, target = candidate(data[i])
        except ValueError as e:
            audit[i] = str(e)
            continue
        # Word shingles, insensitive to whitespace, case and punctuation
        words = re.findall(r"\w+", body.lower())
        grams = set(zip(words, words[1:], words[2:]))
        signature = {hash(g) for g in grams}
        k = digest(body)
        if (
            k in seen
            or digest(target) in seen
            or any(
                len(signature & ref) > 0.82 * min(len(signature), len(ref))
                for ref in refs
            )
        ):
            audit[i] = "duplicate"
            continue
        seen.update([k, digest(target)])
        refs.append(signature)
        selected.append((i, k, body, target))
        audit[i] = "accepted"
    print(len(data), Counter(audit.values()), flush=True)
    if review:
        sample = random.Random(42).sample(
            [x for x in selected if x[0] not in (0, 1)], 30
        )
        (ROOT / "dev.json").write_text(json.dumps([x[0] for x in sample]))
        for i, _, b, t in sample:
            print(i, t[:24], t[-24:], "|", b[:32])
        return
    if len(data) != 809:
        raise ValueError("incomplete cache")
    dev = set(json.loads((ROOT / "dev.json").read_text())) | {0, 1}
    rows = [x for x in selected if x[0] not in dev]
    random.Random(42).shuffle(rows)
    n = round(0.1 * len(selected))
    test = {r[0] for r in rows[:n]}
    val = {r[0] for r in rows[n : 2 * n]}
    result = []
    for i, k, b, t in selected:
        s = select(b, 7)
        if len(s.split()) < 65:
            s = b[:1250]
        split_name = "test" if i in test else "valid" if i in val else "train"
        result.append({"id": k, "source": s, "target": t, "split": split_name})
    out = ROOT / "paperbrief-v1.jsonl.gz"
    out.write_bytes(
        gzip.compress(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in result).encode(),
            mtime=0,
        )
    )
    print(
        Counter(x["split"] for x in result),
        hashlib.sha256(out.read_bytes()).hexdigest(),
    )
    (ROOT / "audit.json").write_text(json.dumps(audit, indent=1))


if __name__ == "__main__":
    build("--review" in sys.argv)
