"""Re-run the previously saved V1 adapter, without loading test references for scoring."""

import gzip
import json
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from src.paperbrief.core import NAME, OUT, REV, V1, hashfile, read, write


@torch.inference_mode()
def run():
    torch.set_num_threads(3)
    saved = Path("models/v1/vit5-lora-v1")
    assert (
        hashfile(saved / "step-000236.pt")
        == (saved / "step-000236.sha256").read_text().strip()
    )
    assert hashfile(V1) == read(OUT / "details/lock.json")["v1"]
    adapter = saved / "best-236"
    tok = AutoTokenizer.from_pretrained(NAME, revision=REV, local_files_only=True)
    m = AutoModelForSeq2SeqLM.from_pretrained(NAME, revision=REV, local_files_only=True)
    m = PeftModel.from_pretrained(m, adapter).eval()
    root = OUT / "details/pred-v1"
    with gzip.open(V1, "rt", encoding="utf8") as f:
        docs = [
            (r["id"], r["source"]) for r in map(json.loads, f) if r["split"] == "test"
        ]
    assert len(docs) == 59
    for i, (key, source) in enumerate(sorted(docs), 1):
        p = root / (key + ".json")
        if p.exists():
            continue
        start = time.monotonic()
        x = tok(source, return_tensors="pt", truncation=True, max_length=512)
        y = m.generate(
            input_ids=x.input_ids,
            attention_mask=x.attention_mask,
            max_new_tokens=192,
            num_beams=1,
            do_sample=False,
            no_repeat_ngram_size=4,
        )
        s = tok.decode(y[0], skip_special_tokens=True)
        write(
            p,
            {
                "id": key,
                "text": s,
                "time": time.monotonic() - start,
                "eos": bool(y[0][-1] == tok.eos_token_id),
                "length": len(y[0]) - 1,
            },
        )
        print(i, len(y[0]) - 1, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run()
