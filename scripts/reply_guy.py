#!/usr/bin/env python3
"""
Reply Guy CLI - On-demand Twitter reply suggestions.

Usage:
    # Start monitoring (default settings)
    python scripts/reply_guy.py start

    # Quick test mode (Tier 1 only)
    python scripts/reply_guy.py start --tier-1-only

    # Fast polling mode
    python scripts/reply_guy.py start --fast

    # With keyword filter
    python scripts/reply_guy.py start --keywords eigenlayer,restaking

    # Check status
    python scripts/reply_guy.py status

    # Discover new VIPs
    python scripts/reply_guy.py discover --min-followers 10000
"""

import argparse
import asyncio
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.reply_guy import run_reply_guy, SessionConfig
from src.reply_guy.vip_discovery import VIPDiscovery

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


async def cmd_start(args):
    """Start Reply Guy monitoring session."""
    print("\n" + "=" * 60)
    print("  REPLY GUY - Starting Session")
    print("=" * 60 + "\n")

    # Check VIP list exists
    vip_path = Path(args.vip_list)
    if not vip_path.exists():
        print(f"VIP list not found: {vip_path}")
        print("\nRun discovery first:")
        print("  python scripts/reply_guy.py discover")
        return

    # Parse keywords
    keywords = None
    if args.keywords:
        keywords = [k.strip() for k in args.keywords.split(",")]
        print(f"Keywords filter: {keywords}")

    # Mode info
    if args.tier_1_only:
        print("Mode: Tier 1 Only (quick test)")
    elif args.fast:
        print("Mode: Fast Polling")
    else:
        print("Mode: Standard")

    print()

    # Run Reply Guy
    await run_reply_guy(
        tier_1_only=args.tier_1_only,
        fast_mode=args.fast,
        keywords=keywords,
        vip_list_path=args.vip_list,
    )


async def cmd_discover(args):
    """Discover VIP accounts."""
    print("\n" + "=" * 60)
    print("  VIP DISCOVERY")
    print("=" * 60 + "\n")

    # Parse seeds
    seeds = None
    if args.seeds:
        seeds = [s.strip() for s in args.seeds.split(",")]

    # Default crypto seeds
    default_seeds = [
        "coinbase", "a16zcrypto", "paradigm", "binance", "VitalikButerin",
        "punk6529", "cdixon", "MessariCrypto", "Delphi_Digital", "TheBlock__",
    ]
    seeds = seeds or default_seeds

    print(f"Seeds: {', '.join(seeds[:5])}{'...' if len(seeds) > 5 else ''}")
    print(f"Min followers: {args.min_followers:,}")
    print(f"Output: {args.output}")
    print()

    # Create output directory
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Run discovery
    discovery = VIPDiscovery()

    results = await discovery.discover_from_seeds(
        seeds=seeds,
        min_followers=args.min_followers,
        max_per_seed=500,
        min_seed_overlap=1,
    )

    # Export
    discovery.export_vip_list(results, output_path)

    # Summary
    tier_counts = {"tier_1": 0, "tier_2": 0, "tier_3": 0}
    for acc in results:
        tier_counts[acc.tier.value] += 1

    print("\n" + "=" * 60)
    print("  DISCOVERY COMPLETE")
    print("=" * 60)
    print(f"\nTotal VIPs: {len(results)}")
    print(f"  Tier 1 (1M+): {tier_counts['tier_1']}")
    print(f"  Tier 2 (100K-1M): {tier_counts['tier_2']}")
    print(f"  Tier 3 (10K-100K): {tier_counts['tier_3']}")
    print(f"\nExported to: {output_path}")
    print()


def cmd_status(args):
    """Show Reply Guy status."""
    vip_path = Path(args.vip_list)

    print("\n" + "=" * 60)
    print("  REPLY GUY STATUS")
    print("=" * 60 + "\n")

    if not vip_path.exists():
        print("VIP list: NOT FOUND")
        print(f"  Expected at: {vip_path}")
        print("\n  Run: python scripts/reply_guy.py discover")
    else:
        import json
        with open(vip_path) as f:
            accounts = json.load(f)

        tier_1 = len([a for a in accounts if a.get("tier") == "tier_1"])
        tier_2 = len([a for a in accounts if a.get("tier") == "tier_2"])
        tier_3 = len([a for a in accounts if a.get("tier") == "tier_3"])

        print(f"VIP list: {vip_path}")
        print(f"  Total accounts: {len(accounts)}")
        print(f"  Tier 1: {tier_1}")
        print(f"  Tier 2: {tier_2}")
        print(f"  Tier 3: {tier_3}")

    print()


def main():
    parser = argparse.ArgumentParser(
        description="Reply Guy - Smart Twitter reply suggestions",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    subparsers = parser.add_subparsers(dest="command", help="Commands")

    # Start command
    start_parser = subparsers.add_parser("start", help="Start monitoring session")
    start_parser.add_argument(
        "--tier-1-only",
        action="store_true",
        help="Only monitor Tier 1 accounts (quick test)",
    )
    start_parser.add_argument(
        "--fast",
        action="store_true",
        help="Use faster polling intervals",
    )
    start_parser.add_argument(
        "--keywords",
        type=str,
        help="Comma-separated keywords to filter tweets",
    )
    start_parser.add_argument(
        "--vip-list",
        type=str,
        default="data/vip_accounts.json",
        help="Path to VIP accounts JSON",
    )

    # Discover command
    discover_parser = subparsers.add_parser("discover", help="Discover VIP accounts")
    discover_parser.add_argument(
        "--seeds",
        type=str,
        help="Comma-separated seed accounts",
    )
    discover_parser.add_argument(
        "--min-followers",
        type=int,
        default=5000,
        help="Minimum follower count (default: 5000)",
    )
    discover_parser.add_argument(
        "--output", "-o",
        type=str,
        default="data/vip_accounts.json",
        help="Output JSON file",
    )

    # Status command
    status_parser = subparsers.add_parser("status", help="Show status")
    status_parser.add_argument(
        "--vip-list",
        type=str,
        default="data/vip_accounts.json",
        help="Path to VIP accounts JSON",
    )

    args = parser.parse_args()

    if args.command == "start":
        asyncio.run(cmd_start(args))
    elif args.command == "discover":
        asyncio.run(cmd_discover(args))
    elif args.command == "status":
        cmd_status(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
