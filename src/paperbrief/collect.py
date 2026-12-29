"""Download only the confirmed private kernel's outputs. Never submit another run."""

import os
import re
import subprocess
import sys
import time

from src.paperbrief.core import GPU, OUT, hashfile, read, write

KERNEL = os.environ.get("PAPERBRIEF_KERNEL")
DEST = GPU
RUN = DEST / "vit5-lora-v2"


def kaggle(*args):
    res = subprocess.run(
        ["kaggle", "kernels", *args],
        env={**os.environ, "PYTHONUTF8": "1"},
        capture_output=True,
        encoding="utf8",
        timeout=300,
        check=False,
    )
    if res.returncode:
        raise RuntimeError((res.stderr or res.stdout)[:300])
    return res.stdout.strip()


def collect():
    if not KERNEL:
        raise ValueError("Set PAPERBRIEF_KERNEL to the private Kaggle owner/slug.")
    status = kaggle("status", KERNEL)
    print(time.strftime("%H:%M:%S"), status, flush=True)
    if "COMPLETE" not in status:
        if "ERROR" in status or "CANCEL" in status:
            raise ValueError("Inspect Kaggle log before retry")
        return False
    if not (DEST / "verified.json").exists():
        DEST.mkdir(parents=True, exist_ok=True)
        pattern = r".*(paperbrief-results\.json|best-[0-9]+/.*|history\.json|best\.txt|step-000177\.(pt|sha256))$"
        if not all(
            p.exists()
            for p in [
                DEST / "paperbrief-results.json",
                RUN / "step-000177.sha256",
                RUN / "step-000177.pt",
                RUN / "best.txt",
                RUN / "history.json",
                RUN / "best-177/adapter_model.safetensors",
            ]
        ):
            kaggle(
                "output",
                KERNEL,
                "-p",
                str(DEST),
                "--file-pattern",
                pattern,
                "--page-size",
                "200",
                "-q",
            )
        result = read(DEST / "paperbrief-results.json")
        best = (RUN / "best.txt").read_text().strip()
        if not re.fullmatch("best-[0-9]+", best) or best != result["best"]:
            raise ValueError("Invalid adapter")
        if (
            result["history"] != read(RUN / "history.json")
            or result["history"][-1]["step"] != 177
        ):
            raise ValueError("Invalid history")
        if (
            hashfile(RUN / "step-000177.pt")
            != (RUN / "step-000177.sha256").read_text().strip()
        ):
            raise ValueError("Invalid checkpoint")
        if len(result["predictions"]) != 59:
            raise ValueError("Incomplete predictions")
        if not (RUN / best / "adapter_model.safetensors").is_file():
            raise ValueError("No adapter")
        write(
            DEST / "verified.json",
            {
                p.relative_to(DEST).as_posix(): hashfile(p)
                for p in DEST.rglob("*")
                if p.is_file()
            },
        )
    for name, sha in read(DEST / "verified.json").items():
        if hashfile(DEST / name) != sha:
            raise ValueError(name)
    if len(list((OUT / "details/pred-v1").glob("*.json"))) != 59:
        print("Waiting for CPU predictions", flush=True)
        return False
    subprocess.run([sys.executable, "-m", "src.paperbrief.score"], check=True)
    return True


if __name__ == "__main__":
    while not collect():
        if "--wait" not in sys.argv:
            break
        time.sleep(60)
