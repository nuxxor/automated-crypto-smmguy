#!/usr/bin/env python3
"""
Run a small golden-set quality benchmark against the tweet pipeline.

Usage:
    python scripts/benchmark_tweet_quality.py
    python scripts/benchmark_tweet_quality.py --limit 1 --output benchmark.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CASES = PROJECT_ROOT / "data" / "golden_quality_cases.json"
sys.path.insert(0, str(PROJECT_ROOT))

from src.generation.tweet_pipeline import TweetPipeline, TweetTopic


def _topic(value: str) -> TweetTopic:
    if value in {member.value for member in TweetTopic}:
        return TweetTopic(value)
    raise ValueError(f"Unsupported topic in benchmark case: {value}")


def _normalize_numbers(pipeline: TweetPipeline, values: list[str]) -> set[str]:
    return {pipeline._normalize_numeric_token(value) for value in values}


def _keywords_present(text: str, groups: list[list[str]]) -> bool:
    normalized = text.lower()
    return all(any(keyword.lower() in normalized for keyword in group) for group in groups)


async def run_case(pipeline: TweetPipeline, case: dict[str, Any]) -> dict[str, Any]:
    topic = _topic(case["topic"])
    tweet = await pipeline.generate(
        project=case["project"],
        topic=case["topic"],
        tone=case["tone"],
        custom_context=case["context"],
        skip_data_collection=True,
    )

    generated_numbers = {
        pipeline._normalize_numeric_token(value)
        for value in pipeline._extract_numeric_tokens(tweet.text)
    }
    required_numbers = _normalize_numbers(pipeline, case.get("required_numbers", []))
    missing_numbers = sorted(required_numbers - generated_numbers)
    min_chars = case.get("min_chars", 0)
    min_chars_ok = tweet.char_count >= min_chars if min_chars else True

    forbidden_hits = [
        pattern for pattern in case.get("forbidden_regexes", [])
        if re.search(pattern, tweet.text, flags=re.IGNORECASE)
    ]
    keyword_groups = case.get("required_keyword_groups", [])
    keyword_groups_ok = _keywords_present(tweet.text, keyword_groups) if keyword_groups else True

    salience_ok, salience_issue = pipeline._check_topic_salience(tweet.text, case["context"], topic)
    unsupported_claims = pipeline._detect_unsupported_claims(tweet.text, case["context"], case["project"])
    overlap_score = pipeline._score_context_overlap(tweet.text, case["context"], case["project"], topic)
    overlap_threshold = pipeline._minimum_overlap_threshold(topic)
    style_penalty = pipeline._style_penalty(tweet.text, case["context"], case["project"])
    max_style_penalty = case.get("max_style_penalty")
    style_penalty_ok = style_penalty <= max_style_penalty if max_style_penalty is not None else True

    passed = bool(
        tweet.quality_passed
        and not missing_numbers
        and min_chars_ok
        and style_penalty_ok
        and keyword_groups_ok
        and not forbidden_hits
        and not unsupported_claims
        and salience_ok
        and overlap_score >= overlap_threshold
    )

    return {
        "id": case["id"],
        "passed": passed,
        "text": tweet.text,
        "char_count": tweet.char_count,
        "quality_passed": tweet.quality_passed,
        "warnings": tweet.warnings,
        "ai_score": tweet.ai_score,
        "missing_numbers": missing_numbers,
        "min_chars": min_chars,
        "min_chars_ok": min_chars_ok,
        "max_style_penalty": max_style_penalty,
        "style_penalty_ok": style_penalty_ok,
        "keyword_groups_ok": keyword_groups_ok,
        "forbidden_hits": forbidden_hits,
        "unsupported_claims": unsupported_claims,
        "salience_ok": salience_ok,
        "salience_issue": salience_issue,
        "context_overlap": round(overlap_score, 3),
        "overlap_threshold": overlap_threshold,
        "style_penalty": style_penalty,
    }


def load_cases(path: Path, limit: int = 0) -> list[dict[str, Any]]:
    cases = json.loads(path.read_text())
    if limit > 0:
        cases = cases[:limit]
    return cases


async def run_benchmark(
    *,
    cases_path: Path = DEFAULT_CASES,
    limit: int = 0,
    pipeline: TweetPipeline | None = None,
    model_path: str | None = None,
    editorial_rewrite: bool = False,
) -> dict[str, Any]:
    cases = load_cases(cases_path, limit=limit)
    pipeline = pipeline or TweetPipeline(model_path=model_path, editorial_rewrite=editorial_rewrite)
    results = []
    for case in cases:
        results.append(await run_case(pipeline, case))

    return {
        "total": len(results),
        "passed": sum(1 for result in results if result["passed"]),
        "failed": sum(1 for result in results if not result["passed"]),
        "results": results,
    }


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--limit", type=int, default=0, help="Run only the first N cases")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path")
    parser.add_argument("--model-path", type=str, default=None, help="Optional model path override")
    parser.add_argument("--editorial-rewrite", action="store_true", help="Enable editorial rewrite pass")
    args = parser.parse_args()

    summary = await run_benchmark(
        cases_path=args.cases,
        limit=args.limit,
        model_path=args.model_path,
        editorial_rewrite=args.editorial_rewrite,
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.output:
        args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    asyncio.run(main())
