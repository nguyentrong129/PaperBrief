"""PaperBrief • resumable LoRA, one GPU, no external tracking."""

import gzip
import hashlib
import json
import math
import os
import random
import time

import torch
from peft import (
    LoraConfig,
    get_peft_model,
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq

MODEL = "VietAI/vit5-base-vietnews-summarization"
REV = "a54febd011c0a39ce49ceacd9225e63ef3a73ad3"
EPOCHS, BATCH, ACC, SEED = 4, 2, 4, 42
MAX_IN, MAX_OUT = 512, 192


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(root, state):
    root.mkdir(exist_ok=True, parents=True)
    p = root / f"step-{state['step']:06d}.pt"
    tmp = p.with_suffix(".tmp")
    with tmp.open("wb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    checksum = sha(tmp)
    tmp.replace(p)
    p.with_suffix(".sha256").write_text(checksum)
    print("Drive checkpoint", p.name, flush=True)
    return p


def restore(root, key):
    for marker in sorted(root.glob("step-*.sha256"), reverse=True):
        p = marker.with_suffix(".pt")
        try:
            if sha(p) != marker.read_text().strip():
                print("Skipping incomplete", p.name)
                continue
            state = torch.load(p, map_location="cpu", weights_only=True)
        except OSError:
            continue
        if state["key"] != key:
            raise ValueError("Dataset or config changed. Use a new run folder.")
        return state
    if any(root.glob("step-*.pt")):
        raise RuntimeError("No verified checkpoint. Inspect Drive before restarting.")
    return None


def train(root):
    assert torch.cuda.is_available(), (
        "Chọn GPU T4 trong phần Thay đổi loại thời gian chạy"
    )
    data = root / "paperbrief-v1.jsonl.gz"
    key = sha(data) + str(
        (MODEL, REV, SEED, EPOCHS, BATCH, ACC, MAX_IN, MAX_OUT, "lora8-v1")
    )
    run = root / "vit5-lora-v1"
    state = restore(run, key)
    if state and state.get("done"):
        print("Run complete", state["history"])
        return
    print(
        "GPU",
        torch.cuda.get_device_name(),
        "resume step",
        state["step"] if state else 0,
        flush=True,
    )
    torch.manual_seed(SEED)
    random.seed(SEED)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
    base = AutoModelForSeq2SeqLM.from_pretrained(MODEL, revision=REV)
    model = get_peft_model(
        base,
        LoraConfig(
            task_type="SEQ_2_SEQ_LM",
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            target_modules=["q", "v"],
        ),
    ).cuda()
    model.print_trainable_parameters()
    model.config.use_cache = False
    collate = DataCollatorForSeq2Seq(tok, pad_to_multiple_of=8)
    sets = {"train": [], "valid": []}
    with gzip.open(data, "rt", encoding="utf8") as f:
        for line in f:
            r = json.loads(line)
            if r["split"] not in sets:
                continue
            x = tok(r["source"], truncation=True, max_length=MAX_IN)
            x["labels"] = tok(
                text_target=r["target"], max_length=MAX_OUT, truncation=True
            )["input_ids"]
            sets[r["split"]].append(dict(x))
    tr, va = sets.values()
    per = math.ceil(len(tr) / (BATCH * ACC))
    print("train/validation", len(tr), len(va), "steps/epoch", per, flush=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)
    sched = torch.optim.lr_scheduler.LinearLR(
        opt, start_factor=1.0, end_factor=0.1, total_iters=per * EPOCHS
    )
    step, best, history = 0, float("inf"), []
    if state:
        set_peft_model_state_dict(model, state["weights"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        step, best, history = state["step"], state["best"], state["history"]
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state(state["gpu"])
        random.setstate(state["python"])

    def batch(rows):
        return collate([dict(r) for r in rows]).to("cuda")

    def snapshot(done=False):
        return save(
            run,
            {
                "key": key,
                "step": step,
                "weights": get_peft_model_state_dict(model),
                "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(),
                "history": history,
                "best": best,
                "cpu": torch.get_rng_state(),
                "gpu": torch.cuda.get_rng_state(),
                "python": random.getstate(),
                "done": done,
            },
        )

    start = time.monotonic()
    for epoch in range(step // per, EPOCHS):
        order = list(range(len(tr)))
        random.Random(SEED + epoch).shuffle(order)
        model.train()
        for j in range(step % per, per):
            group = order[j * BATCH * ACC : (j + 1) * BATCH * ACC]
            opt.zero_grad(set_to_none=True)
            total = 0.0
            for k in range(0, len(group), BATCH):
                x = batch([tr[i] for i in group[k : k + BATCH]])
                with torch.autocast(
                    "cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_bf16_supported()
                ):
                    loss = model(**x).loss / math.ceil(len(group) / BATCH)
                loss.backward()
                total += loss.detach().item()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            sched.step()
            step += 1
            if step == 1 or step % 5 == 0:
                print(
                    step,
                    "/",
                    per * EPOCHS,
                    "loss",
                    round(total, 4),
                    "seconds",
                    round(time.monotonic() - start),
                    flush=True,
                )
            if (step == 1 or step % 10 == 0) and j + 1 < per:
                snapshot()
        model.eval()
        with torch.no_grad():
            val = sum(
                model(**batch(va[i : i + BATCH])).loss.item() * len(va[i : i + BATCH])
                for i in range(0, len(va), BATCH)
            ) / len(va)
        if not math.isfinite(val):
            raise ValueError("Nonfinite validation loss")
        history.append({"epoch": epoch + 1, "step": step, "validation_loss": val})
        print(history[-1], flush=True)
        if val < best:
            best = val
            dest = run / f"best-{step}"
            model.save_pretrained(dest, save_embedding_layers=False)
            tok.save_pretrained(dest)
            (run / "best.txt").write_text(dest.name)
        (run / "history.json").write_text(json.dumps(history, indent=2))
        snapshot(done=epoch + 1 == EPOCHS)
    print("Finished", run)
