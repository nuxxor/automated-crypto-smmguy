#!/usr/bin/env python3
"""
Convert reviewed queue JSONL into finetune-ready JSONL files.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.ops.launch import feedback_records_to_examples, split_train_val


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True, help="Reviewed queue JSONL")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Validation split ratio")
    args = parser.parse_args()

    records = read_jsonl(args.input)
    examples = feedback_records_to_examples(records)
    train, val = split_train_val(examples, val_ratio=args.val_ratio)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_dir / "train.jsonl", train)
    write_jsonl(args.output_dir / "val.jsonl", val)
    (args.output_dir / "dataset_summary.json").write_text(
        json.dumps(
            {
                "input_records": len(records),
                "accepted_examples": len(examples),
                "train_examples": len(train),
                "val_examples": len(val),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )

    print(
        json.dumps(
            {
                "train_examples": len(train),
                "val_examples": len(val),
                "output_dir": str(args.output_dir),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

