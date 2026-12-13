"""Streaming downloader with retries and SHA-256 verification for Kaggle checkpoints."""

from __future__ import annotations

import hashlib
import sys
import time
import urllib.request
from pathlib import Path

BASE_URL = "https://api.kaggle.com/v1/kernels/output/download/adarshdixit4080/finalfix-seeds/"
REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "models"

TARGETS = [
    (
        "verifier_seed123",
        "f56f07c5a45bb813fb2c82989129523003d073980cb6e57cbb84a2cb25b1d05a",
    ),
    (
        "verifier_seed7",
        "67608efb21380c88a345fc983228f05b353f8e0c15a3724ad46ff11ddae05b3c",
    ),
]
FILES = ("config.json", "tokenizer_config.json", "tokenizer.json", "model.safetensors")
EXPECTED_WEIGHT_SIZE = 737719272


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024 * 4)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().lower()


def download_file(url: str, dest: Path, max_retries: int = 4) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, max_retries + 1):
        try:
            print(f"  [{attempt}/{max_retries}] GET {url}")
            req = urllib.request.Request(url, headers={"User-Agent": "VeriRAG-Downloader/1.0"})
            t0 = time.perf_counter()
            total = 0
            last_report = 0
            with urllib.request.urlopen(req, timeout=180) as r, dest.open("wb") as f:
                while True:
                    chunk = r.read(1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
                    total += len(chunk)
                    if total - last_report >= 100 * 1024 * 1024:
                        print(f"    ... {total / (1024*1024):.1f} MB downloaded")
                        last_report = total
            elapsed = time.perf_counter() - t0
            print(f"  [OK] {dest.name}: {total} bytes ({total/(1024*1024):.2f} MB) in {elapsed:.1f}s")
            return
        except Exception as exc:
            print(f"  [WARN] Attempt {attempt} failed: {exc}", file=sys.stderr)
            if attempt == max_retries:
                raise
            time.sleep(3 * attempt)


def main() -> None:
    for folder, expected_sha in TARGETS:
        dest_dir = MODELS_DIR / folder
        dest_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n=== Downloading {folder} ===")
        for fname in FILES:
            out_path = dest_dir / fname
            if fname == "model.safetensors" and out_path.is_file() and out_path.stat().st_size == EXPECTED_WEIGHT_SIZE:
                existing_sha = sha256_file(out_path)
                if existing_sha == expected_sha:
                    print(f"  [SKIP] {fname} already verified (SHA-256 match)")
                    continue
            if fname != "model.safetensors" and out_path.is_file() and out_path.stat().st_size > 100:
                print(f"  [SKIP] {fname} already exists ({out_path.stat().st_size} bytes)")
                continue
            url = f"{BASE_URL}{folder}/{fname}"
            download_file(url, out_path)

        weights = dest_dir / "model.safetensors"
        size = weights.stat().st_size
        actual_sha = sha256_file(weights)
        print(f"  Size check : {size} (expected {EXPECTED_WEIGHT_SIZE}) -> {'OK' if size == EXPECTED_WEIGHT_SIZE else 'MISMATCH'}")
        print(f"  SHA-256    : {actual_sha}")
        print(f"  Expected   : {expected_sha}")
        if size != EXPECTED_WEIGHT_SIZE or actual_sha != expected_sha:
            print(f"  [ERROR] Integrity check failed for {folder}!", file=sys.stderr)
            sys.exit(1)
        print(f"  [VERIFIED] {folder} passed size & SHA-256 verification!")

    print("\nALL REMAINING CHECKPOINTS DOWNLOADED AND VERIFIED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
