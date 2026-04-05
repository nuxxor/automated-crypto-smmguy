#!/usr/bin/env python3
"""
Run pre-launch checks for tweet generation quality.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CASES = PROJECT_ROOT / "data" / "golden_quality_cases.json"
DEFAULT_REPORT = PROJECT_ROOT / "data" / "evals" / "preflight_release.json"
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.benchmark_tweet_quality import run_benchmark
from src.generation.tweet_pipeline import TweetPipeline
from src.ops.launch import summarize_preflight


def run_pytest() -> dict[str, Any]:
    result = subprocess.run(
        ["pytest", "-q"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return {
        "exit_code": result.returncode,
        "stdout_tail": "\n".join(result.stdout.strip().splitlines()[-20:]),
        "stderr_tail": "\n".join(result.stderr.strip().splitlines()[-20:]),
    }


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--report-out", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--min-pass-rate", type=float, default=1.0)
    parser.add_argument("--max-avg-ai-score", type=float, default=0.35)
    parser.add_argument("--skip-pytest", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--model-path", type=str, default=None)
    parser.add_argument("--editorial-rewrite", action="store_true")
    args = parser.parse_args()

    pytest_summary = None if args.skip_pytest else run_pytest()
    pipeline = TweetPipeline(
        model_path=args.model_path,
        editorial_rewrite=args.editorial_rewrite,
    )
    benchmark_summary = await run_benchmark(
        cases_path=args.cases,
        limit=args.limit,
        pipeline=pipeline,
    )
    readiness = summarize_preflight(
        pytest_exit_code=None if pytest_summary is None else pytest_summary["exit_code"],
        benchmark_summary=benchmark_summary,
        min_pass_rate=args.min_pass_rate,
        max_avg_ai_score=args.max_avg_ai_score,
    )

    report = {
        "readiness": readiness,
        "pytest": pytest_summary,
        "benchmark": benchmark_summary,
    }
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))

    if not readiness["ready"]:
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
