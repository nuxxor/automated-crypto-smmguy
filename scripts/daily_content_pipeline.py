#!/usr/bin/env python3
"""
Daily Content Pipeline

Run this script daily (via cron or manually) to:
1. Collect trending crypto tweets
2. Filter for safety
3. Generate content ideas
4. Save daily report

Usage:
    python scripts/daily_content_pipeline.py
    python scripts/daily_content_pipeline.py --skip-llm  # Rules only, no LLM

Cron example (run at 6 AM daily):
    0 6 * * * cd /path/to/SMM && python scripts/daily_content_pipeline.py
"""

import asyncio
import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ideas.generator import generate_daily_ideas


async def main(skip_llm: bool = False, verbose: bool = False):
    """Run daily content pipeline."""

    print("=" * 60)
    print(f"Daily Content Pipeline - {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("=" * 60)

    try:
        report = await generate_daily_ideas(skip_llm=skip_llm)

        print(f"\n[SUCCESS] Report generated!")
        print(f"  - Date: {report.date}")
        print(f"  - Tweets analyzed: {report.total_tweets_analyzed}")
        print(f"  - Filtered out (unsafe): {report.tweets_filtered_out}")
        print(f"  - Ideas generated: {len(report.ideas)}")

        if report.trending_themes:
            print(f"\n[TRENDING THEMES]")
            for theme in report.trending_themes[:5]:
                print(f"  * {theme}")

        if report.ideas:
            print(f"\n[TOP CONTENT IDEAS]")
            for i, idea in enumerate(report.ideas[:3], 1):
                print(f"  {i}. [{idea.format.upper()}] {idea.theme}")
                print(f"     Angle: {idea.angle}")
                if idea.hook:
                    print(f"     Hook: \"{idea.hook[:80]}...\"")

        print(f"\n[OUTPUT] Report saved to: data/ideas/ideas_{report.date}.json")

    except Exception as e:
        print(f"\n[ERROR] Pipeline failed: {e}")
        if verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Daily content ideas pipeline")
    parser.add_argument("--skip-llm", action="store_true", help="Skip LLM, use rules only")
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose output")

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    asyncio.run(main(skip_llm=args.skip_llm, verbose=args.verbose))
