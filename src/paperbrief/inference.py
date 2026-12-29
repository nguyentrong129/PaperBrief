"""Offline ViT5 inference with the V2 notebook's selection and decoding policy."""

import re
from functools import lru_cache
from threading import Lock

from .core import GPU, NAME, REV, hashfile, read, words
from .search import split_chunks
from .semantic import semantic_search

ADAPTER = GPU / "vit5-lora-v2" / "best-177"
_inference_lock = Lock()


class ModelUnavailable(RuntimeError):
    pass


@lru_cache(maxsize=1)
def load_model():
    import torch
    from peft import PeftModel
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    torch.set_num_threads(min(torch.get_num_threads(), 3))
    manifest = read(GPU / "verified.json")
    for name in ("adapter_model.safetensors", "adapter_config.json", "tokenizer.json"):
        path = ADAPTER / name
        if hashfile(path) != manifest[path.relative_to(GPU).as_posix()]:
            raise ModelUnavailable("Sai checksum adapter ViT5.")
    tok = AutoTokenizer.from_pretrained(ADAPTER, local_files_only=True)
    base = AutoModelForSeq2SeqLM.from_pretrained(
        NAME, revision=REV, local_files_only=True
    )
    model = (
        PeftModel.from_pretrained(base, ADAPTER, local_files_only=True)
        .merge_and_unload()
        .eval()
    )
    model.config.use_cache = True
    return tok, model


def select_chunks(chunks, method):
    if not chunks:
        raise ValueError("Không có đoạn văn bản để tóm tắt.")
    if method == "vit5":
        return [chunks[0], chunks[-1]] if len(chunks) > 1 else chunks
    if method == "rag":
        try:
            return semantic_search(chunks)
        except Exception as exc:
            raise ModelUnavailable(
                "Không truy xuất được bằng BGE-M3. Kiểm tra bộ nhớ và cache model."
            ) from exc
    raise ValueError("Phương pháp không hợp lệ.")


def generate(tok, model, texts, limit):
    import torch

    encoded = tok(texts, padding=True, return_tensors="pt", truncation=False)
    if encoded.input_ids.shape[1] > 512:
        raise ValueError("Đầu vào ViT5 vượt 512 token.")
    with torch.inference_mode():
        output = model.generate(
            input_ids=encoded.input_ids,
            attention_mask=encoded.attention_mask,
            max_new_tokens=limit,
            num_beams=1,
            do_sample=False,
            no_repeat_ngram_size=4,
            use_cache=True,
        )
    return tok.batch_decode(output, skip_special_tokens=True), all(
        tok.eos_token_id in row for row in output.tolist()
    )


def infer(body, method):
    # The tokenizer and model are shared, but no document or generation is cached.
    with _inference_lock:
        try:
            tok, model = load_model()
        except Exception as exc:
            raise ModelUnavailable(
                "Không nạp được ViT5 hoặc adapter best-177 trên máy."
            ) from exc
        chunks = list(split_chunks(body, tok.backend_tokenizer))
        for i, c in enumerate(chunks, 1):
            c["id"] = i
        selected = select_chunks(chunks, method)
        notes = [
            "Câu do AI sinh. Phần tô sáng gợi ý văn bản liên quan theo từ trùng, chưa xác minh nội dung."
        ]
        if len(chunks) <= 2:
            notes.append(
                "Bài có tối đa hai đoạn. ViT5 và RAG dùng cùng nguồn nên có thể cho kết quả giống nhau."
            )
        parts, finished = generate(tok, model, [c["text"] for c in selected], 112)
        if not finished:
            notes.append("Có đoạn chạm giới hạn 112 token khi tóm tắt trung gian.")
        if not words(" ".join(parts)):
            raise ValueError("ViT5 không sinh được nội dung từ các đoạn đã chọn.")
        final, finished = generate(tok, model, [" ".join(parts)], 288)
        if not finished:
            notes.append(
                "Bản tổng hợp chạm giới hạn 288 token và có thể thiếu phần cuối."
            )
        if not words(final[0]):
            raise ValueError("ViT5 không sinh được bản tổng hợp có nội dung.")
        return final[0].strip(), selected, notes


def references(summary, selected):
    """Return a lexical match within actual model input, or no span."""
    candidates = []
    for c in selected:
        for m in re.finditer(r"\S.*?(?:[.!?](?=\s|$)|$)", c["text"]):
            terms = set(words(m[0]))
            if len(terms) >= 4:
                candidates.append(
                    (terms, (c["start"] + m.start(), c["start"] + m.end()))
                )
    for line in re.split(r"(?<=[.!?])\s+", summary):
        tokens = set(words(line))
        if not tokens:
            continue
        best, span = 0.0, None
        for terms, bounds in candidates:
            overlap = len(tokens & terms)
            score = 2 * overlap / (len(tokens) + len(terms))
            if overlap >= 4 and score >= 0.35 and score > best:
                best, span = score, bounds
        yield line, span
