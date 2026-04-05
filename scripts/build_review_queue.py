#!/usr/bin/env python3
"""
Generate a human-review queue from curated tweet cases.

Input JSON shape:
[
  {
    "id": "case_1",
    "project": "Aave",
    "topic": "tvl_update",
    "tone": "analytical",
    "context": "Project: Aave\\nTVL: $1.23B\\n24h Change: up 2.5%\\nMarket Cap: $10.5B"
  }
]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.generation.tweet_pipeline import TweetPipeline
from src.ops.launch import build_review_record, review_records_to_markdown


async def generate_review_records(
    *,
    cases: list[dict[str, Any]],
    model_path: str | None,
    editorial_rewrite: bool,
) -> list[dict[str, Any]]:
    pipeline = TweetPipeline(
        model_path=model_path,
        use_local_model=True,
        editorial_rewrite=editorial_rewrite,
    )
    records: list[dict[str, Any]] = []
    for index, case in enumerate(cases, 1):
        tweet = await pipeline.generate(
            project=case["project"],
            topic=case.get("topic", "general"),
            tone=case.get("tone", "neutral"),
            custom_context=case["context"],
            skip_data_collection=True,
        )
        records.append(
            build_review_record(
                tweet,
                record_id=case.get("id") or f"{case['project'].lower().replace(' ', '_')}_{index}",
            )
        )
    return records


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, required=True, help="Path to curated case JSON")
    parser.add_argument("--output-jsonl", type=Path, required=True, help="Review queue JSONL path")
    parser.add_argument("--output-markdown", type=Path, default=None, help="Optional markdown review sheet")
    parser.add_argument("--model-path", type=str, default=None, help="Optional model path override")
    parser.add_argument("--editorial-rewrite", action="store_true", help="Enable editorial rewrite pass")
    parser.add_argument("--limit", type=int, default=0, help="Only process the first N cases")
    args = parser.parse_args()

    cases = json.loads(args.cases.read_text())
    if args.limit > 0:
        cases = cases[: args.limit]

    records = await generate_review_records(
        cases=cases,
        model_path=args.model_path,
        editorial_rewrite=args.editorial_rewrite,
    )

    args.output_jsonl.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records))
    if args.output_markdown:
        args.output_markdown.write_text(review_records_to_markdown(records))

    summary = {
        "total": len(records),
        "quality_passed": sum(1 for record in records if record.get("quality_passed")),
        "output_jsonl": str(args.output_jsonl),
        "output_markdown": str(args.output_markdown) if args.output_markdown else None,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())

