"""Checkpoint import helper for VeriRAG.

Supports importing Kaggle-exported fine-tuned DeBERTa-v3-base checkpoints:
  - /kaggle/working/verifier_final   (seed 42, fitted T = 1.6773)
  - /kaggle/working/verifier_seed123 (seed 123)
  - /kaggle/working/verifier_seed7   (seed 7)
as well as Hugging Face Hub model repositories.

Validates required checkpoint assets:
  - config.json
  - model.safetensors or pytorch_model.bin (or sharded index)
  - tokenizer_config.json
  - spm.model (or compatible tokenizer.json)
  - special_tokens_map.json (optional, logged if present)

Usage:
  python scripts/import_model.py --source /path/to/verifier_final --seed 42
  python scripts/import_model.py --source /path/to/verifier_seed123 --dest models/verifier_seed123 --seed 123
  python scripts/import_model.py --source your-org/deberta-v3-ragtruth --hf --seed 42
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Dict, List

WEIGHT_FILES = (
    "model.safetensors",
    "pytorch_model.bin",
    "model.safetensors.index.json",
    "pytorch_model.bin.index.json",
)
TOKENIZER_ASSET_FILES = ("spm.model", "tokenizer.json", "vocab.txt")


def inspect_checkpoint(path: Path) -> Dict[str, object]:
    """Return detailed validation report for a checkpoint directory."""
    if not path.is_dir():
        return {"valid": False, "error": f"Directory does not exist: {path}", "assets": {}}

    has_config = (path / "config.json").is_file()
    weight_present = [w for w in WEIGHT_FILES if (path / w).is_file()]
    has_tokenizer_config = (path / "tokenizer_config.json").is_file()
    tokenizer_assets = [t for t in TOKENIZER_ASSET_FILES if (path / t).is_file()]
    has_special_tokens = (path / "special_tokens_map.json").is_file()

    num_labels = None
    architectures: List[str] = []
    if has_config:
        try:
            cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
            num_labels = cfg.get("num_labels")
            architectures = cfg.get("architectures", [])
        except Exception as exc:
            return {"valid": False, "error": f"Invalid config.json: {exc}", "assets": {}}

    valid = has_config and bool(weight_present) and has_tokenizer_config and bool(tokenizer_assets)
    missing: List[str] = []
    if not has_config:
        missing.append("config.json")
    if not weight_present:
        missing.append("model.safetensors or pytorch_model.bin")
    if not has_tokenizer_config:
        missing.append("tokenizer_config.json")
    if not tokenizer_assets:
        missing.append("spm.model or tokenizer.json")

    return {
        "valid": valid,
        "missing": missing,
        "num_labels": num_labels,
        "architectures": architectures,
        "assets": {
            "config.json": has_config,
            "weights": weight_present,
            "tokenizer_config.json": has_tokenizer_config,
            "tokenizer_assets": tokenizer_assets,
            "special_tokens_map.json": has_special_tokens,
        },
    }


def _default_dest_for_source(source: Path, seed: str) -> str:
    name = source.name.lower()
    if "verifier_final" in name:
        return "models/verifier_final"
    if "seed123" in name or seed == "123":
        return "models/verifier_seed123"
    if "seed7" in name or seed == "7":
        return "models/verifier_seed7"
    return "models/verifier_final"


def import_local(source: Path, dest: Path, seed: str) -> None:
    report = inspect_checkpoint(source)
    if not report["valid"]:
        print(f"[ERROR] Invalid checkpoint directory: {source}", file=sys.stderr)
        print(f"  Missing assets: {report.get('missing')}", file=sys.stderr)
        if report.get("error"):
            print(f"  Detail: {report['error']}", file=sys.stderr)
        sys.exit(1)

    if report.get("num_labels") not in (None, 2):
        print(
            f"[ERROR] Expected num_labels=2 for binary verification, got {report.get('num_labels')}",
            file=sys.stderr,
        )
        sys.exit(1)

    dest.mkdir(parents=True, exist_ok=True)
    for item in source.iterdir():
        target = dest / item.name
        if item.is_dir():
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(item, target)
        else:
            shutil.copy2(item, target)

    meta = {
        "seed": str(seed),
        "source_name": source.name,
        "assets": report["assets"],
        "architectures": report["architectures"],
        "num_labels": report["num_labels"],
    }
    (dest / "verirag_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"[OK] Validated and imported checkpoint: {source} -> {dest}")
    print(f"     Assets: {json.dumps(report['assets'])}")
    print(f"     Seed: {seed} | Architecture: {report['architectures']}")
    print("     Restart the VeriRAG backend to enable live DeBERTa-v3-base inference.")


def import_hf(repo_id: str, dest: Path, seed: str) -> None:
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("[ERROR] Install huggingface_hub first: pip install huggingface_hub", file=sys.stderr)
        sys.exit(1)

    dest.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=repo_id, local_dir=str(dest))
    report = inspect_checkpoint(dest)
    if not report["valid"]:
        print(f"[WARNING] Downloaded files from {repo_id}, missing: {report.get('missing')}", file=sys.stderr)
        sys.exit(1)

    meta = {
        "seed": str(seed),
        "source_name": repo_id,
        "assets": report["assets"],
        "architectures": report["architectures"],
        "num_labels": report["num_labels"],
    }
    (dest / "verirag_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[OK] Downloaded and validated Hugging Face checkpoint '{repo_id}' -> {dest}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate and import fine-tuned DeBERTa-v3-base checkpoints for VeriRAG")
    parser.add_argument("--source", required=True, help="Local checkpoint directory (e.g. verifier_final) or Hugging Face repo ID")
    parser.add_argument("--dest", default="", help="Destination directory inside repository (auto-selected if omitted)")
    parser.add_argument("--seed", default="42", choices=["42", "123", "7"], help="Training seed of the checkpoint (default: 42)")
    parser.add_argument("--hf", action="store_true", help="Treat --source as a Hugging Face Hub repo ID")
    parser.add_argument("--check-only", action="store_true", help="Validate checkpoint without copying")
    args = parser.parse_args()

    if args.check_only:
        report = inspect_checkpoint(Path(args.source).resolve())
        print(json.dumps(report, indent=2))
        sys.exit(0 if report["valid"] else 1)

    repo_root = Path(__file__).resolve().parents[1]
    dest_rel = args.dest or _default_dest_for_source(Path(args.source), args.seed)
    dest = (repo_root / dest_rel).resolve() if not Path(dest_rel).is_absolute() else Path(dest_rel).resolve()

    if args.hf:
        import_hf(args.source, dest, args.seed)
    else:
        import_local(Path(args.source).resolve(), dest, args.seed)


if __name__ == "__main__":
    main()
