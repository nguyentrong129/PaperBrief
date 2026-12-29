"""PDF extraction, conservative dataset preparation and extractive baseline."""

import hashlib
import re
import unicodedata
from collections import Counter

import pymupdf

START = r"(?im)^[ \t]*(?:[1I][.)]?\s+)?(?:đặt vấn đề|mở đầu|giới thiệu|dẫn nhập|tổng quan|introduction)[ \t.:]*$"
SUMMARY = r"(?im)^[ \t]*tóm\s+tắt\b[ \t:.-]*"
END = r"(?im)^\s*(?:từ khóa|từ khoá|abstract|keywords|phân loại ngành)"
REF = r"(?im)^\s*(?:tài liệu tham khảo|references)\s*$"


def flatten(text):
    return " ".join(text.split())


def extract(path):
    with pymupdf.open(path) as pdf:
        if pdf.needs_pass:
            raise ValueError("encrypted")
        pages = [p.get_text().splitlines() for p in pdf]
    headers = Counter(flatten(p[0]) for p in pages if p)
    return "\n".join(
        line.strip()
        for p in pages
        for i, line in enumerate(p)
        if not line.strip().isdigit() and not (i == 0 and headers[flatten(line)] >= 3)
    )


def split(text):
    text = unicodedata.normalize("NFC", text.replace("\r", ""))
    if len(flatten(text)) < 300:
        raise ValueError("scan_or_short")
    start = re.search(START, text)
    if not start:
        raise ValueError("missing_body_heading")
    front = text[: start.start()]
    marker = re.search(SUMMARY, front)
    abstract = ""
    if marker:
        parts = re.split(END, front[marker.end() :], maxsplit=1)
        if len(parts) == 2:
            abstract = flatten(parts[0])
    body = re.split(REF, text[start.end() :], maxsplit=1)[0]
    if re.search(SUMMARY, body) or re.search(r"(?im)^\s*abstract\b", body):
        raise ValueError("possible_leak")
    body = flatten(re.sub(r"(?m)^\s*\d+(?:\.\d+)*[.)]?\s+[^\n]{1,75}$", "", body))
    if abstract and abstract.casefold() in body.casefold():
        raise ValueError("possible_leak")
    if len(body) < 300:
        raise ValueError("short_body")
    return body, abstract


def select(text, count=4):
    """Select salient sentences with coverage of introduction and conclusion."""
    sentences = [
        s
        for s in re.split(r"(?<=[.!?])\s+(?=[A-ZÀ-Ỹ0-9“])", text)
        if 10 <= len(s.split()) <= 110
    ]
    if not sentences:
        return text[:1200]
    terms = [set(re.findall(r"\w{3,}", s.lower())) for s in sentences]
    freq = Counter(t for ts in terms for t in ts)
    used = set()
    chosen = []
    pool = set(range(len(terms)))
    while pool and len(chosen) < count:

        def score(i):
            fresh = sum(freq[t] for t in terms[i] - used) / max(1, len(terms[i])) ** 0.7
            return (fresh * (1.3 if i < 2 or i >= len(terms) - 3 else 1), -i)

        idx = max(pool, key=score)
        chosen.append(idx)
        used.update(terms[idx])
        pool.remove(idx)
    return " ".join(sentences[i] for i in sorted(chosen))


def digest(s):
    return hashlib.sha256(flatten(s.casefold()).encode()).hexdigest()


if __name__ == "__main__":
    import sys

    print(select(split(extract(sys.argv[1]))[0]))
