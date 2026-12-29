"""Within-paper retrieval with normalized hashed term vectors."""

import zlib

import numpy as np
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from .core import DATA, EMB, NAME, OUT, REV, load, read, words, write

DIM = 1024


def tokenizer():
    return Tokenizer.from_file(
        hf_hub_download(NAME, "tokenizer.json", revision=REV, local_files_only=True)
    )


def split_chunks(body, tok, limit=448, overlap=48):
    enc = tok.encode(body, add_special_tokens=False)
    off = enc.offsets
    if not 0 <= overlap < limit - 4:
        raise ValueError("invalid overlap")
    i = 0
    while i < len(off):
        j = min(len(off), i + limit - 3)
        a = off[i][0] if i else 0
        while True:
            b = len(body) if j == len(off) else max(off[j][0], off[j - 1][1])
            n = len(tok.encode(body[a:b]).ids)
            if n <= limit:
                break
            j -= 1
            if j <= i + overlap:
                raise ValueError("cannot fit")
        yield {"start": a, "end": b, "text": body[a:b], "tokens": n}
        if j == len(off):
            break
        i = j - overlap


def vec(text):
    a = np.zeros(DIM, dtype=np.float32)
    for w in words(text):
        a[zlib.crc32(w.encode()) % DIM] += 1
    np.log1p(a, out=a)
    return a / max(1e-8, np.linalg.norm(a))


def index_for(matrix):
    import faiss

    idx = faiss.IndexFlatIP(DIM)
    idx.add(matrix)
    return idx


def retrieve(chunks, q, k=3, idx=None):
    if idx is None:
        idx = index_for(np.stack([vec(c["text"]) for c in chunks]))
    scores, ids = idx.search(vec(q)[None, :], min(k, len(chunks)))
    return [{**chunks[i], "score": float(s)} for i, s in zip(ids[0], scores[0])]


def build(stage):
    import faiss

    faiss.omp_set_num_threads(1)
    tok = tokenizer()
    EMB.mkdir(exist_ok=True, parents=True)
    if stage == 5:
        docs = load("train") + load("valid")
        result = {}
        for field in ("body", "target"):
            lengths = [len(tok.encode(d[field]).ids) for d in docs]
            result[field] = {
                "percentiles": np.percentile(lengths, [50, 90, 95, 99, 100]).tolist(),
                "over192": sum(n > 192 for n in lengths),
                "over512": sum(n > 512 for n in lengths),
            }
        result["retrieval"] = "hashed terms, no truncation, 1024 dimensions"
        write(OUT / "details/tokens.json", result)
        return result
    if stage == 6:
        rows = {}
        for d in load("train") + load("valid"):
            cs = list(split_chunks(d["body"], tok))
            for j, c in enumerate(cs):
                c["id"] = f"{d['id']}-{j}"
                if j:
                    assert c["start"] <= cs[j - 1]["end"]
            assert cs[0]["start"] == 0 and cs[-1]["end"] == len(d["body"])
            rows[d["id"]] = cs
        write(DATA / "chunks.json", rows)
        return sum(map(len, rows.values()))
    rows = read(DATA / "chunks.json")
    if stage == 7:
        cs = [c for v in rows.values() for c in v]
        a = np.stack([vec(c["text"]) for c in cs])
        assert np.isfinite(a).all() and np.allclose(np.linalg.norm(a, axis=1), 1)
        np.save(EMB / "embeddings.npy", a)
        write(EMB / "ids.json", [c["id"] for c in cs])
        return a.shape
    if stage == 8:
        a = np.load(EMB / "embeddings.npy", mmap_mode="r")
        i = 0
        for key, cs in rows.items():
            p = str(EMB / (key + ".faiss"))
            x = a[i : i + len(cs)]
            faiss.write_index(index_for(x), p)
            idx = faiss.read_index(p)
            assert idx.ntotal == len(cs) and idx.search(x[:1], 1)[0][0, 0] > 0.999
            i += len(cs)
        assert i == len(a)
        return i
    q = "Mục tiêu nghiên cứu phương pháp kết quả và kết luận"
    result = {
        d["id"]: retrieve(
            rows[d["id"]], q, idx=faiss.read_index(str(EMB / (d["id"] + ".faiss")))
        )
        for d in load("valid")
    }
    write(OUT / "details/retrieval.json", result)
    return len(result)
