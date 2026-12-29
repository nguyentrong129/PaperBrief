"""Local validation and inference on a private Kaggle/Drive export."""

import argparse
import gzip
import json
import re
from collections import Counter
from pathlib import Path
from statistics import mean
from time import monotonic

import torch
from peft import PeftModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from src.paperbrief.papers import extract, select, split
from src.paperbrief.train import MAX_IN, MAX_OUT, MODEL, REV


def measure(generated, reference):
    # Whitespace/syllable-level ROUGE F1 with Unicode punctuation removed.
    a, b = [re.findall(r"\w+", s.lower()) for s in (generated, reference)]
    scores = {}
    for n in (1, 2):

        def grams(xs, n=n):
            return Counter(zip(*(xs[i:] for i in range(n))))

        x, y = grams(a), grams(b)
        scores[f"rouge{n}"] = (
            2 * sum((x & y).values()) / max(1, sum(x.values()) + sum(y.values()))
        )
    dp = [0] * (1 + len(b))
    for word in a:
        prev = dp[:]
        for j, ref in enumerate(b, 1):
            dp[j] = prev[j - 1] + 1 if ref == word else max(dp[j - 1], prev[j])
    scores["rougeL"] = 2 * dp[-1] / max(1, len(a) + len(b))
    return scores


def load(run):
    best = (run / "best.txt").read_text().strip()
    if not re.fullmatch(r"best-\d+", best):
        raise ValueError("Invalid adapter directory")
    tokenizer = AutoTokenizer.from_pretrained(run / best)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL, revision=REV)
    model = PeftModel.from_pretrained(model, run / best).eval()
    return tokenizer, model.to("cuda" if torch.cuda.is_available() else "cpu")


@torch.inference_mode()
def generate(tokenizer, model, source):
    encoded = tokenizer(
        source, return_tensors="pt", max_length=MAX_IN, truncation=True
    ).to(model.device)
    ids = model.generate(
        **encoded, num_beams=3, max_new_tokens=MAX_OUT, no_repeat_ngram_size=4
    )
    return tokenizer.decode(ids[0], skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument(
        "--data", type=Path, default=Path("data/paperbrief-v1.jsonl.gz")
    )
    parser.add_argument("--pdf", type=Path)
    parser.add_argument("--split", choices=["valid", "test"], default="valid")
    parser.add_argument("--baseline-only", action="store_true")
    args = parser.parse_args()
    if not args.baseline_only:
        tokenizer, model = load(args.run)
    if args.pdf:
        body, _ = split(extract(args.pdf))
        source = select(body, 7)
        if len(source.split()) < 65:
            source = body[:1250]
        print(
            select(source, 4)
            if args.baseline_only
            else generate(tokenizer, model, source)
        )
        return
    with gzip.open(args.data, "rt", encoding="utf8") as f:
        rows = [x for x in map(json.loads, f) if x["split"] == args.split]
    systems = ["extract"] if args.baseline_only else ["extract", "vit5", "lora"]
    for name in systems:
        metrics = []
        start = monotonic()
        for row in rows:
            source = row["source"]
            if name == "extract":
                pred = select(source, 4)
            elif name == "vit5":
                with model.disable_adapter():
                    pred = generate(tokenizer, model, source)
            else:
                pred = generate(tokenizer, model, source)
            metrics.append(measure(pred, row["target"]))
        print(
            name,
            args.split,
            len(rows),
            {k: round(mean(v[k] for v in metrics), 4) for k in metrics[0]},
            round(monotonic() - start, 2),
            "seconds",
            flush=True,
        )


if __name__ == "__main__":
    main()
