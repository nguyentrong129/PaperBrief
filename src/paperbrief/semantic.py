"""Dense retrieval for one document. No document is persisted."""

import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

ENCODER = "Xenova/bge-m3"
VERSION = "4de13258303883538bd53b696b452bf8099f0858"
FILES = {
    "tokenizer.json": "6710678b12670bc442b99edc952c4d996ae309a7020c1fa0096dd245c2faf790",
    "onnx/model_quantized.onnx": "0826f8c1ab9edf1801db86c61919d4d108e8bfc0b809ec823ad366882ff0b77d",
}
QUERY = "Mục tiêu nghiên cứu phương pháp kết quả và kết luận"


def assets(offline=True):
    paths = []
    for name, digest in FILES.items():
        path = hf_hub_download(
            ENCODER, name, revision=VERSION, local_files_only=offline
        )
        with Path(path).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError("Sai checksum BGE-M3")
        paths.append(path)
    return paths


@lru_cache(maxsize=1)
def encoder():
    import onnxruntime as ort

    vocab, weights = assets()
    tok = Tokenizer.from_file(vocab)
    tok.no_truncation()
    tok.no_padding()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    options.enable_cpu_mem_arena = False
    options.enable_mem_pattern = False
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(weights, options, providers=["CPUExecutionProvider"])
    return tok, session


def embed(texts):
    tok, session = encoder()
    vectors = []
    for text in texts:
        ids = np.asarray([tok.encode(text).ids], dtype=np.int64)
        if ids.shape[1] > 8192:
            raise ValueError("Vượt giới hạn BGE-M3")
        inputs = {"input_ids": ids, "attention_mask": np.ones_like(ids)}
        states = session.run(["last_hidden_state"], inputs)[0]
        v = states[0, 0]
        norm = np.linalg.norm(v)
        if not np.isfinite(norm) or not norm:
            raise ValueError("Vector BGE-M3 không hợp lệ")
        vectors.append(v / norm)
    return np.ascontiguousarray(vectors, dtype=np.float32)


def build_index(vectors):
    import faiss

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def rank_chunks(chunks, index, query, k=2):
    if k < 1 or not chunks or index.ntotal != len(chunks):
        raise ValueError("Chỉ mục không khớp tài liệu")
    scores, ids = index.search(query, min(k, len(chunks)))
    return [dict(chunks[i], score=float(score)) for i, score in zip(ids[0], scores[0])]


def semantic_search(chunks):
    if len(chunks) <= 2:
        return list(chunks)
    matrix = embed([QUERY] + [c["text"] for c in chunks])
    hits = rank_chunks(chunks, build_index(matrix[1:]), matrix[:1])
    return sorted(hits, key=lambda c: c["start"])


if __name__ == "__main__":
    print(assets(offline=False))
