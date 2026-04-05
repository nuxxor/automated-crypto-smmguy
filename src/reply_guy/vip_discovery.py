"""
VIP Discovery - Automated discovery of high-value Twitter accounts.

Strategies:
1. Seed Following: Get accounts followed by major crypto players
2. Engagement-Based: Find accounts with high-engagement tweets
3. List Mining: Extract members from curated Twitter lists
4. Snowball: Recursively discover from found VIPs

Usage:
    discovery = VIPDiscovery()

    # Discover VIPs from seed accounts
    vips = await discovery.discover_from_seeds(
        seeds=["coinbase", "a16zcrypto", "paradigm"],
        min_followers=10000,
    )

    # Export to JSON for Reply Guy
    discovery.export_vip_list(vips, "vip_accounts.json")
"""

import asyncio
import json
import logging
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

from src.api.twitter_client import TwitterAPIClient, TwitterUser, Tweet

from .models import VIPAccount, VIPTier, TweetCategory

logger = logging.getLogger(__name__)


@dataclass
class DiscoveredAccount:
    """Account discovered during VIP discovery."""

    username: str
    user_id: str
    display_name: str
    followers_count: int
    following_count: int
    verified: bool
    description: str

    # Discovery metadata
    discovered_from: list[str] = field(default_factory=list)  # Which seeds/sources
    discovery_score: float = 0.0  # How many sources mentioned this account
    categories: list[TweetCategory] = field(default_factory=list)

    @property
    def tier(self) -> VIPTier:
        """Assign tier based on follower count."""
        if self.followers_count >= 1_000_000:
            return VIPTier.TIER_1
        elif self.followers_count >= 100_000:
            return VIPTier.TIER_2
        else:
            return VIPTier.TIER_3

    def to_vip_account(self) -> VIPAccount:
        """Convert to VIPAccount for Reply Guy."""
        return VIPAccount(
            username=self.username,
            display_name=self.display_name,
            user_id=self.user_id,
            tier=self.tier,
            categories=self.categories or [TweetCategory.ANNOUNCEMENT],
            follower_count=self.followers_count,
            notes=f"Discovered from: {', '.join(self.discovered_from[:3])}",
        )


class VIPDiscovery:
    """
    Discover high-value Twitter accounts for Reply Guy targeting.

    Combines multiple strategies:
    1. Seed Following - Who do major players follow?
    2. Engagement Discovery - Who gets high engagement?
    3. List Mining - Who's in curated lists?
    """

    # Default seed accounts (major crypto players)
    DEFAULT_SEEDS = [
        "coinbase",
        "a16zcrypto",
        "paradigm",
        "binance",
        "ethereum",
        "VitalikButerin",
        "caboronkov",  # Balaji
        "punk6529",
        "coaboronkov",
    ]

    # Category keywords for classification
    CATEGORY_KEYWORDS = {
        TweetCategory.ALPHA: [
            "alpha", "trade", "trading", "degen", "ape", "yield", "apy",
            "leverage", "long", "short", "entry", "exit",
        ],
        TweetCategory.TECHNICAL: [
            "developer", "engineer", "build", "code", "solidity", "rust",
            "smart contract", "protocol", "infrastructure", "zk", "rollup",
        ],
        TweetCategory.NEWS: [
            "news", "journalist", "reporter", "media", "research", "analyst",
        ],
        TweetCategory.ANNOUNCEMENT: [
            "founder", "ceo", "cto", "co-founder", "head of", "director",
            "official", "protocol", "labs", "foundation",
        ],
    }

    def __init__(
        self,
        twitter_client: Optional[TwitterAPIClient] = None,
    ):
        """Initialize VIP discovery."""
        self.twitter_client = twitter_client
        self._discovered: dict[str, DiscoveredAccount] = {}

    async def _ensure_client(self):
        """Ensure Twitter client is initialized."""
        if self.twitter_client is None:
            self.twitter_client = TwitterAPIClient()

    async def discover_from_seeds(
        self,
        seeds: list[str] | None = None,
        min_followers: int = 10_000,
        max_per_seed: int = 500,
        min_seed_overlap: int = 2,
    ) -> list[DiscoveredAccount]:
        """
        Discover VIPs by analyzing who seed accounts follow.

        Accounts followed by multiple seeds are ranked higher.

        Args:
            seeds: List of seed account usernames
            min_followers: Minimum follower count to include
            max_per_seed: Max followings to fetch per seed
            min_seed_overlap: Min seeds that must follow an account

        Returns:
            List of discovered accounts, sorted by discovery score
        """
        await self._ensure_client()

        seeds = seeds or self.DEFAULT_SEEDS
        logger.info(f"Starting seed discovery with {len(seeds)} seeds")

        # Track how many seeds follow each account
        follow_counts: Counter[str] = Counter()
        user_data: dict[str, TwitterUser] = {}
        seed_sources: dict[str, list[str]] = {}  # username -> list of seeds

        for seed in seeds:
            logger.info(f"Fetching followings for @{seed}...")
            try:
                followings = await self.twitter_client.get_user_followings_all(
                    username=seed,
                    max_users=max_per_seed,
                )

                for user in followings:
                    username_lower = user.username.lower()
                    follow_counts[username_lower] += 1
                    user_data[username_lower] = user

                    if username_lower not in seed_sources:
                        seed_sources[username_lower] = []
                    seed_sources[username_lower].append(seed)

                logger.info(f"  Found {len(followings)} followings for @{seed}")

                # Small delay to avoid rate limits
                await asyncio.sleep(0.5)

            except Exception as e:
                logger.error(f"Failed to fetch followings for @{seed}: {e}")

        # Filter and rank accounts
        discovered = []
        for username, count in follow_counts.most_common():
            if count < min_seed_overlap:
                continue

            user = user_data.get(username)
            if not user:
                continue

            if user.followers_count < min_followers:
                continue

            # Skip seed accounts themselves
            if username in [s.lower() for s in seeds]:
                continue

            # Detect categories from bio
            categories = self._detect_categories(user.description)

            account = DiscoveredAccount(
                username=user.username,
                user_id=user.user_id,
                display_name=user.name,
                followers_count=user.followers_count,
                following_count=user.following_count,
                verified=user.verified,
                description=user.description,
                discovered_from=seed_sources.get(username, []),
                discovery_score=count / len(seeds),  # Normalized score
                categories=categories,
            )

            discovered.append(account)
            self._discovered[username] = account

        logger.info(f"Discovered {len(discovered)} VIP accounts from seeds")
        return discovered

    async def discover_from_engagement(
        self,
        keywords: list[str],
        min_likes: int = 100,
        min_followers: int = 10_000,
        hours_back: int = 24,
        max_results: int = 100,
    ) -> list[DiscoveredAccount]:
        """
        Discover VIPs by finding high-engagement tweets.

        Args:
            keywords: Keywords to search for
            min_likes: Minimum likes for a tweet
            min_followers: Minimum follower count for author
            hours_back: How many hours back to search
            max_results: Max results to return

        Returns:
            List of discovered accounts
        """
        await self._ensure_client()

        logger.info(f"Starting engagement discovery with keywords: {keywords}")

        discovered_usernames: set[str] = set()
        discovered = []

        for keyword in keywords:
            # Build search query with engagement filter
            query = f"{keyword} min_faves:{min_likes}"

            try:
                response = await self.twitter_client.search_tweets(
                    query=query,
                    count=20,
                )

                for tweet in response.tweets:
                    username_lower = tweet.author_username.lower()

                    # Skip duplicates
                    if username_lower in discovered_usernames:
                        continue

                    # Get user info
                    user = await self.twitter_client.get_user_info(tweet.author_username)
                    if not user:
                        continue

                    if user.followers_count < min_followers:
                        continue

                    discovered_usernames.add(username_lower)

                    # Detect categories
                    categories = self._detect_categories(user.description)
                    if not categories:
                        categories = self._detect_categories(tweet.text)

                    account = DiscoveredAccount(
                        username=user.username,
                        user_id=user.user_id,
                        display_name=user.name,
                        followers_count=user.followers_count,
                        following_count=user.following_count,
                        verified=user.verified,
                        description=user.description,
                        discovered_from=[f"search:{keyword}"],
                        discovery_score=tweet.likes / 1000,  # Engagement-based score
                        categories=categories,
                    )

                    discovered.append(account)
                    self._discovered[username_lower] = account

                    if len(discovered) >= max_results:
                        break

                await asyncio.sleep(0.3)

            except Exception as e:
                logger.error(f"Error searching for '{keyword}': {e}")

        # Sort by engagement score
        discovered.sort(key=lambda x: x.discovery_score, reverse=True)

        logger.info(f"Discovered {len(discovered)} accounts from engagement search")
        return discovered[:max_results]

    async def discover_from_list(
        self,
        list_id: str,
        list_name: str = "unknown",
        min_followers: int = 5_000,
    ) -> list[DiscoveredAccount]:
        """
        Discover VIPs from a Twitter list.

        Args:
            list_id: Twitter list ID
            list_name: Human-readable list name for tracking
            min_followers: Minimum follower count

        Returns:
            List of discovered accounts
        """
        await self._ensure_client()

        logger.info(f"Fetching members from list: {list_name} ({list_id})")

        try:
            members = await self.twitter_client.get_list_members_all(
                list_id=list_id,
                max_members=500,
            )

            discovered = []
            for user in members:
                if user.followers_count < min_followers:
                    continue

                username_lower = user.username.lower()

                # Detect categories
                categories = self._detect_categories(user.description)

                account = DiscoveredAccount(
                    username=user.username,
                    user_id=user.user_id,
                    display_name=user.name,
                    followers_count=user.followers_count,
                    following_count=user.following_count,
                    verified=user.verified,
                    description=user.description,
                    discovered_from=[f"list:{list_name}"],
                    discovery_score=0.8,  # Lists are curated, high quality
                    categories=categories,
                )

                discovered.append(account)
                self._discovered[username_lower] = account

            logger.info(f"Discovered {len(discovered)} accounts from list")
            return discovered

        except Exception as e:
            logger.error(f"Error fetching list {list_id}: {e}")
            return []

    async def discover_all(
        self,
        seeds: list[str] | None = None,
        keywords: list[str] | None = None,
        list_ids: list[tuple[str, str]] | None = None,
        min_followers: int = 10_000,
    ) -> list[DiscoveredAccount]:
        """
        Run all discovery strategies and merge results.

        Args:
            seeds: Seed accounts for following strategy
            keywords: Keywords for engagement strategy
            list_ids: List of (list_id, list_name) tuples
            min_followers: Minimum followers across all strategies

        Returns:
            Merged and deduplicated list of discovered accounts
        """
        all_discovered: dict[str, DiscoveredAccount] = {}

        # Strategy 1: Seed Following
        if seeds is None:
            seeds = self.DEFAULT_SEEDS

        seed_results = await self.discover_from_seeds(
            seeds=seeds,
            min_followers=min_followers,
        )
        for acc in seed_results:
            key = acc.username.lower()
            if key not in all_discovered:
                all_discovered[key] = acc
            else:
                # Merge discovery sources
                all_discovered[key].discovered_from.extend(acc.discovered_from)
                all_discovered[key].discovery_score = max(
                    all_discovered[key].discovery_score,
                    acc.discovery_score
                )

        # Strategy 2: Engagement-Based
        if keywords:
            engagement_results = await self.discover_from_engagement(
                keywords=keywords,
                min_followers=min_followers,
            )
            for acc in engagement_results:
                key = acc.username.lower()
                if key not in all_discovered:
                    all_discovered[key] = acc
                else:
                    all_discovered[key].discovered_from.extend(acc.discovered_from)

        # Strategy 3: List Mining
        if list_ids:
            for list_id, list_name in list_ids:
                list_results = await self.discover_from_list(
                    list_id=list_id,
                    list_name=list_name,
                    min_followers=min_followers,
                )
                for acc in list_results:
                    key = acc.username.lower()
                    if key not in all_discovered:
                        all_discovered[key] = acc
                    else:
                        all_discovered[key].discovered_from.extend(acc.discovered_from)

        # Sort by discovery score and followers
        results = list(all_discovered.values())
        results.sort(
            key=lambda x: (x.discovery_score, x.followers_count),
            reverse=True
        )

        logger.info(f"Total unique VIPs discovered: {len(results)}")
        return results

    def _detect_categories(self, text: str) -> list[TweetCategory]:
        """Detect categories from text (bio or tweet)."""
        if not text:
            return []

        text_lower = text.lower()
        categories = []

        for category, keywords in self.CATEGORY_KEYWORDS.items():
            if any(kw in text_lower for kw in keywords):
                categories.append(category)

        return categories or [TweetCategory.OTHER]

    def export_vip_list(
        self,
        accounts: list[DiscoveredAccount],
        output_path: str | Path,
        max_replies_per_day: int = 2,
    ) -> int:
        """
        Export discovered accounts to JSON for Reply Guy.

        Args:
            accounts: List of discovered accounts
            output_path: Path to output JSON file
            max_replies_per_day: Default max replies per account

        Returns:
            Number of accounts exported
        """
        output_path = Path(output_path)

        vip_list = []
        for acc in accounts:
            vip_list.append({
                "username": acc.username,
                "display_name": acc.display_name,
                "user_id": acc.user_id,
                "tier": acc.tier.value,
                "categories": [c.value for c in acc.categories],
                "follower_count": acc.followers_count,
                "max_replies_per_day": max_replies_per_day,
                "discovered_from": acc.discovered_from[:5],  # Limit sources
                "discovery_score": round(acc.discovery_score, 3),
                "verified": acc.verified,
                "notes": acc.description[:200] if acc.description else None,
            })

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(vip_list, f, indent=2, ensure_ascii=False)

        logger.info(f"Exported {len(vip_list)} VIP accounts to {output_path}")
        return len(vip_list)

    def get_vip_accounts(
        self,
        accounts: list[DiscoveredAccount],
    ) -> list[VIPAccount]:
        """Convert discovered accounts to VIPAccount objects."""
        return [acc.to_vip_account() for acc in accounts]


# =============================================================================
# Convenience Functions
# =============================================================================


async def discover_vips(
    seeds: list[str] | None = None,
    keywords: list[str] | None = None,
    min_followers: int = 10_000,
    output_path: str | None = None,
) -> list[DiscoveredAccount]:
    """
    Convenience function for VIP discovery.

    Args:
        seeds: Seed accounts (default: major crypto players)
        keywords: Keywords for engagement search
        min_followers: Minimum follower count
        output_path: Optional path to export JSON

    Returns:
        List of discovered accounts
    """
    discovery = VIPDiscovery()

    results = await discovery.discover_all(
        seeds=seeds,
        keywords=keywords,
        min_followers=min_followers,
    )

    if output_path:
        discovery.export_vip_list(results, output_path)

    return results


async def quick_discover(
    output_path: str = "vip_accounts.json",
) -> list[DiscoveredAccount]:
    """
    Quick discovery with sensible defaults.

    Uses default seeds + common crypto keywords.
    """
    return await discover_vips(
        keywords=[
            "eigenlayer", "arbitrum", "optimism", "uniswap",
            "aave", "compound", "makerdao", "lido",
        ],
        min_followers=10_000,
        output_path=output_path,
    )
