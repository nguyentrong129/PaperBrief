"""Local demo. No retention. Page number only for extracted PDF text."""

import hashlib
import io
import re
import unicodedata
import zipfile
from pathlib import Path

import pymupdf
from defusedxml.ElementTree import fromstring

from src.paperbrief.papers import REF, START, flatten

from .core import MODEL, extractive, read


def blocks_for(data, filename):
    if not 0 < len(data) <= 8388608:
        raise ValueError("File size")
    ext = Path(filename).suffix.lower()
    if ext == ".pdf" and data.startswith(b"%PDF-"):
        with pymupdf.open(stream=data, filetype="pdf") as pdf:
            if pdf.needs_pass or len(pdf) > 100:
                raise ValueError("Encrypted or too many pages")
            pages = [(i + 1, p.get_text()) for i, p in enumerate(pdf)]
    elif ext == ".docx" and data.startswith(b"PK"):
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            if sum(info.file_size for info in z.infolist()) > 32000000:
                raise ValueError("Large archive")
            root = fromstring(z.read("word/document.xml"))
        ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
        pages = [
            (
                None,
                "\n".join(
                    "".join(t.text or "" for t in p.iter(ns + "t"))
                    for p in root.iter(ns + "p")
                ),
            )
        ]
    else:
        raise ValueError("Expected PDF or DOCX")
    raw = "\n".join(t for _, t in pages)
    if len(raw) > 500000:
        raise ValueError("Document too long")
    start = re.search(START, raw)
    if not start and re.search(r"(?i)\b(?:abstract|tóm\s+tắt)\b", raw):
        raise ValueError("Missing body boundary")
    lo = start.end() if start else 0
    ref = re.compile(REF).search(raw, lo)
    hi = ref.start() if ref else len(raw)
    out = []
    offset = 0
    for i, (page, t) in enumerate(pages):
        s = flatten(
            unicodedata.normalize("NFC", t[max(0, lo - offset) : max(0, hi - offset)])
        )
        offset += len(t) + 1
        if re.search(r"(?i)\b(?:abstract|tóm\s+tắt)\b", s):
            raise ValueError("Ambiguous body")
        if s:
            out.append({"block_id": str(i), "text": s, "page": page})
    if not out:
        raise ValueError("No text")
    return out


def summarize(data: bytes, filename: str, method: str = "ridge"):
    try:
        blocks = blocks_for(data, filename)
    except Exception as e:
        raise ValueError("Không đọc được thân bài PDF/DOCX.") from e

    body = " ".join(b["text"] for b in blocks)
    result = {
        "doc_id": hashlib.sha256(data).hexdigest(),
        "file_type": Path(filename).suffix[1:].lower(),
        "method": "Ridge · trích câu",
        "blocks": blocks,
        "sentences": [],
        "evidences": [],
    }
    if method == "ridge":
        cfg = read(MODEL / "ranker.json")
        rows = [
            (m[0], m.span()) for m in extractive(body, cfg["weights"], cfg["count"])
        ]
    elif method in ("vit5", "rag"):
        from .inference import infer, references

        summary, selected, notes = infer(body, method)
        result["method"] = (
            "ViT5 LoRA V2" if method == "vit5" else "RAG BGE-M3 + ViT5 LoRA V2"
        )
        result["chunk_ids"] = [c["id"] for c in selected]
        result["warnings"] = notes
        rows = references(summary, selected)
    else:
        raise ValueError("Phương pháp không hợp lệ.")
    for text, span in rows:
        ids = []
        offset = 0
        for b in blocks if span else ():
            a = max(0, span[0] - offset)
            end = min(len(b["text"]), span[1] - offset)
            offset += len(b["text"]) + 1
            if a >= end:
                continue
            eid = str(len(result["evidences"]))
            ids.append(eid)
            result["evidences"].append(
                {
                    "evidence_id": eid,
                    "block_id": b["block_id"],
                    "quote": b["text"][a:end],
                    "char_start": a,
                    "char_end": end,
                }
            )
        result["sentences"].append({"text": text, "evidence_ids": ids})
    return result
