#!/usr/bin/env python3
"""
VIP Discovery Script - Find high-value Twitter accounts for Reply Guy.

Usage:
    # Quick discovery with defaults
    python scripts/discover_vips.py

    # Custom seeds
    python scripts/discover_vips.py --seeds coinbase,a16zcrypto,paradigm

    # With engagement keywords
    python scripts/discover_vips.py --keywords eigenlayer,arbitrum,uniswap

    # Full discovery
    python scripts/discover_vips.py --full --output data/vip_list.json

    # Only seed discovery (faster)
    python scripts/discover_vips.py --seeds-only

Examples:
    # Discover VIPs followed by major crypto VCs
    python scripts/discover_vips.py --seeds a16zcrypto,paradigm,polyaboronkov --min-followers 50000

    # Find accounts posting about specific topics
    python scripts/discover_vips.py --keywords "liquid staking,restaking,avs" --min-followers 20000
"""

import argparse
import asyncio
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.reply_guy import VIPDiscovery, discover_vips

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


async def main():
    parser = argparse.ArgumentParser(
        description="Discover high-value Twitter accounts for Reply Guy",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    parser.add_argument(
        "--seeds",
        type=str,
        help="Comma-separated seed accounts (e.g., coinbase,a16zcrypto)",
    )
    parser.add_argument(
        "--keywords",
        type=str,
        help="Comma-separated keywords for engagement search (e.g., eigenlayer,arbitrum)",
    )
    parser.add_argument(
        "--min-followers",
        type=int,
        default=10000,
        help="Minimum follower count (default: 10000)",
    )
    parser.add_argument(
        "--min-overlap",
        type=int,
        default=2,
        help="Minimum seed overlap for seed strategy (default: 2)",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="data/vip_accounts.json",
        help="Output JSON file path (default: data/vip_accounts.json)",
    )
    parser.add_argument(
        "--seeds-only",
        action="store_true",
        help="Only run seed following strategy (faster)",
    )
    parser.add_argument(
        "--engagement-only",
        action="store_true",
        help="Only run engagement-based strategy",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Run full discovery with all strategies",
    )
    parser.add_argument(
        "--max-per-seed",
        type=int,
        default=500,
        help="Max followings to fetch per seed (default: 500)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be done without making API calls",
    )

    args = parser.parse_args()

    # Parse seeds
    seeds = None
    if args.seeds:
        seeds = [s.strip() for s in args.seeds.split(",")]
    elif not args.engagement_only:
        # Use default seeds
        seeds = VIPDiscovery.DEFAULT_SEEDS

    # Parse keywords
    keywords = None
    if args.keywords:
        keywords = [k.strip() for k in args.keywords.split(",")]
    elif args.full:
        # Default crypto keywords
        keywords = [
            "eigenlayer", "arbitrum", "optimism", "uniswap",
            "aave", "compound", "lido", "makerdao",
        ]

    # Dry run
    if args.dry_run:
        print("\n=== DRY RUN ===\n")
        print(f"Seeds: {seeds}")
        print(f"Keywords: {keywords}")
        print(f"Min followers: {args.min_followers}")
        print(f"Output: {args.output}")
        print(f"\nStrategies to run:")
        if not args.engagement_only:
            print(f"  - Seed Following ({len(seeds or [])} seeds, max {args.max_per_seed} per seed)")
        if args.keywords or args.full:
            print(f"  - Engagement Search ({len(keywords or [])} keywords)")
        return

    # Create output directory
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Run discovery
    discovery = VIPDiscovery()

    print("\n" + "=" * 60)
    print("VIP DISCOVERY")
    print("=" * 60 + "\n")

    all_discovered = []

    # Strategy 1: Seed Following
    if not args.engagement_only and seeds:
        print(f"[1/2] Seed Following Strategy")
        print(f"      Seeds: {', '.join(seeds[:5])}{'...' if len(seeds) > 5 else ''}")
        print()

        seed_results = await discovery.discover_from_seeds(
            seeds=seeds,
            min_followers=args.min_followers,
            max_per_seed=args.max_per_seed,
            min_seed_overlap=args.min_overlap,
        )
        all_discovered.extend(seed_results)

        print(f"\n      Found: {len(seed_results)} accounts\n")

    # Strategy 2: Engagement
    if not args.seeds_only and keywords:
        print(f"[2/2] Engagement Search Strategy")
        print(f"      Keywords: {', '.join(keywords[:5])}{'...' if len(keywords) > 5 else ''}")
        print()

        engagement_results = await discovery.discover_from_engagement(
            keywords=keywords,
            min_followers=args.min_followers,
        )

        # Merge and dedupe
        seen = {a.username.lower() for a in all_discovered}
        for acc in engagement_results:
            if acc.username.lower() not in seen:
                all_discovered.append(acc)
                seen.add(acc.username.lower())

        print(f"\n      Found: {len(engagement_results)} accounts (after dedup)\n")

    # Sort by discovery score and followers
    all_discovered.sort(
        key=lambda x: (x.discovery_score, x.followers_count),
        reverse=True
    )

    # Export
    discovery.export_vip_list(all_discovered, output_path)

    # Summary
    print("\n" + "=" * 60)
    print("DISCOVERY COMPLETE")
    print("=" * 60)
    print(f"\nTotal VIPs discovered: {len(all_discovered)}")

    tier_counts = {"tier_1": 0, "tier_2": 0, "tier_3": 0}
    for acc in all_discovered:
        tier_counts[acc.tier.value] += 1

    print(f"\nBy tier:")
    print(f"  Tier 1 (1M+ followers): {tier_counts['tier_1']}")
    print(f"  Tier 2 (100K-1M): {tier_counts['tier_2']}")
    print(f"  Tier 3 (10K-100K): {tier_counts['tier_3']}")

    print(f"\nTop 10 discovered:")
    for i, acc in enumerate(all_discovered[:10], 1):
        sources = ", ".join(acc.discovered_from[:2])
        print(f"  {i:2}. @{acc.username:<20} {acc.followers_count:>10,} followers  ({sources})")

    print(f"\nExported to: {output_path}")
    print()


if __name__ == "__main__":
    asyncio.run(main())
