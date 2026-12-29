"""Assemble a private Kaggle input. Hold back labels until final scoring."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from src.paperbrief.core import DATA, MODEL, OUT, hashfile, load, read, write
from src.paperbrief.search import tokenizer


def bundle():
    read(OUT / "details/lock.json")
    paths = [
        Path("data/audit.json"),
        *sorted(Path("data/cache").glob("*.jsonl")),
        MODEL / "ranker.json",
        OUT / "details/lock.json",
    ]
    sources = {str(p): hashfile(p) for p in paths}
    lockpath = OUT / "details/sources.json"
    if lockpath.exists() and read(lockpath) != sources:
        raise ValueError("Input drift")
    write(lockpath, sources)
    dest = DATA / "kaggle"
    dest.mkdir(exist_ok=True)
    from src.paperbrief.core import extractive

    cfg = read(MODEL / "ranker.json")
    tok = tokenizer()
    for split in ("train", "valid", "test"):
        rows = []
        for d in load(split, inputs_only=split == "test"):
            body = d["body"]
            ms = extractive(body, cfg["weights"], cfg["count"])
            src = " ".join(m[0] for m in ms)
            if len(tok.encode(src).ids) > 512:
                while len(tok.encode(src).ids) > 512:
                    ms.pop()
                    src = " ".join(m[0] for m in ms)
            assert src
            r = {"id": d["id"], "source": src}
            if split == "test":
                r["body"] = body
            else:
                if len(tok.encode(d["target"]).ids) > 576:
                    raise ValueError("Check decoder budget")
                r["target"] = d["target"]
            rows.append(r)
        write(dest / f"pb2-{split}.json", rows)
    hashes = {p.name: hashfile(p) for p in sorted(dest.glob("pb2-*.json"))}
    write(OUT / "details/input_hashes.json", hashes)
    with ZipFile(DATA / "paperbrief-v2-private.zip", "w", ZIP_DEFLATED) as z:
        for name in hashes:
            z.write(dest / name, name)
    print(hashes)


if __name__ == "__main__":
    bundle()
