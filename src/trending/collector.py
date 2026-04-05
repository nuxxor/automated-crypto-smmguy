"""
Trending Crypto Tweets Collector

Collects trending/viral crypto tweets for content inspiration.
Uses twitterapi.io advanced search with crypto-specific queries.
"""

import asyncio
import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from src.api.twitter_client import TwitterAPIClient, Tweet, TweetListResponse
from src.config import get_settings, DATA_DIR

logger = logging.getLogger(__name__)

# Output directory for trending data
TRENDING_DIR = DATA_DIR / "trending"
TRENDING_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# CRYPTO SEARCH QUERIES
# =============================================================================

# High-signal crypto keywords for trending content
CRYPTO_SEARCH_QUERIES = {
    # Market & Trading
    "market_moves": [
        "crypto pump min_faves:500",
        "bitcoin ATH min_faves:1000",
        "ethereum breakout min_faves:500",
        "altcoin season min_faves:300",
        "crypto rally min_faves:500",
    ],
    # DeFi & Protocols
    "defi": [
        "DeFi TVL min_faves:200",
        "yield farming min_faves:200",
        "liquidity mining min_faves:200",
        "airdrop announcement min_faves:500",
        "token launch min_faves:300",
    ],
    # Tech & Development
    "tech": [
        "blockchain upgrade min_faves:300",
        "smart contract min_faves:200",
        "layer 2 scaling min_faves:300",
        "ZK proof min_faves:200",
        "cross-chain min_faves:200",
    ],
    # Ecosystem News
    "ecosystem": [
        "crypto partnership min_faves:500",
        "blockchain adoption min_faves:300",
        "institutional crypto min_faves:500",
        "crypto regulation min_faves:500",
        "ETF approval min_faves:1000",
    ],
    # AI + Crypto (hot topic)
    "ai_crypto": [
        "AI crypto min_faves:300",
        "AI agents crypto min_faves:200",
        "DePIN min_faves:200",
        "decentralized AI min_faves:200",
    ],
}

# Negative filters to exclude from search
EXCLUDE_TERMS = [
    "-scam", "-giveaway", "-airdrop:fake", "-pump:dump",
    "-free:crypto", "-send:BTC", "-double:your",
]


class TrendingCollector:
    """
    Collects trending crypto tweets for content inspiration.

    Features:
    - Multi-category search (market, defi, tech, ecosystem, ai)
    - Engagement-based filtering (min_faves)
    - Pagination support
    - Rate limiting
    - JSON export for analysis
    """

    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or get_settings().twitter_api_key
        self._client: TwitterAPIClient | None = None

    async def __aenter__(self) -> "TrendingCollector":
        self._client = TwitterAPIClient(api_key=self.api_key)
        return self

    async def __aexit__(self, *args: Any) -> None:
        if self._client:
            await self._client.close()

    async def search_category(
        self,
        category: str,
        max_tweets: int = 100,
        hours_back: int = 24,
    ) -> list[Tweet]:
        """
        Search trending tweets for a specific category.

        Args:
            category: Category key from CRYPTO_SEARCH_QUERIES
            max_tweets: Maximum tweets to collect per category
            hours_back: Look back period in hours

        Returns:
            List of high-engagement tweets
        """
        if category not in CRYPTO_SEARCH_QUERIES:
            logger.warning(f"Unknown category: {category}")
            return []

        queries = CRYPTO_SEARCH_QUERIES[category]
        all_tweets: list[Tweet] = []
        seen_ids: set[str] = set()

        # Add time filter
        since_date = (datetime.utcnow() - timedelta(hours=hours_back)).strftime("%Y-%m-%d")

        for query in queries:
            # Build full query with exclusions and time filter
            full_query = f"{query} since:{since_date} {' '.join(EXCLUDE_TERMS)} -is:retweet lang:en"

            logger.info(f"Searching: {query[:50]}...")

            try:
                cursor = None
                category_tweets = 0

                while category_tweets < max_tweets // len(queries):
                    response = await self._client.search_tweets(
                        query=full_query,
                        count=20,
                        cursor=cursor,
                    )

                    if not response.tweets:
                        break

                    for tweet in response.tweets:
                        if tweet.tweet_id not in seen_ids:
                            seen_ids.add(tweet.tweet_id)
                            all_tweets.append(tweet)
                            category_tweets += 1

                    cursor = response.cursor
                    if not response.has_more:
                        break

                    # Rate limiting
                    await asyncio.sleep(0.3)

            except Exception as e:
                logger.error(f"Error searching {query}: {e}")
                continue

        # Sort by engagement
        all_tweets.sort(key=lambda t: t.likes + t.retweets * 2, reverse=True)

        logger.info(f"Collected {len(all_tweets)} tweets for category '{category}'")
        return all_tweets[:max_tweets]

    async def collect_all_categories(
        self,
        max_per_category: int = 50,
        hours_back: int = 24,
    ) -> dict[str, list[Tweet]]:
        """
        Collect trending tweets from all categories.

        Args:
            max_per_category: Max tweets per category
            hours_back: Look back period

        Returns:
            Dict mapping category -> tweets
        """
        results: dict[str, list[Tweet]] = {}

        for category in CRYPTO_SEARCH_QUERIES:
            tweets = await self.search_category(
                category=category,
                max_tweets=max_per_category,
                hours_back=hours_back,
            )
            results[category] = tweets

            # Rate limiting between categories
            await asyncio.sleep(1)

        return results

    async def collect_custom_query(
        self,
        query: str,
        max_tweets: int = 100,
        min_likes: int = 100,
    ) -> list[Tweet]:
        """
        Search with a custom query.

        Args:
            query: Custom search query
            max_tweets: Maximum tweets to collect
            min_likes: Minimum likes filter

        Returns:
            List of matching tweets
        """
        full_query = f"{query} min_faves:{min_likes} {' '.join(EXCLUDE_TERMS)} -is:retweet"

        all_tweets: list[Tweet] = []
        cursor = None

        while len(all_tweets) < max_tweets:
            response = await self._client.search_tweets(
                query=full_query,
                count=20,
                cursor=cursor,
            )

            if not response.tweets:
                break

            all_tweets.extend(response.tweets)
            cursor = response.cursor

            if not response.has_more:
                break

            await asyncio.sleep(0.3)

        return all_tweets[:max_tweets]


def tweets_to_dict(tweets: list[Tweet]) -> list[dict]:
    """Convert tweets to serializable dicts."""
    return [
        {
            "id": t.tweet_id,
            "text": t.text,
            "author": t.author_username,
            "likes": t.likes,
            "retweets": t.retweets,
            "views": t.views,
            "engagement_rate": t.engagement_rate,
            "created_at": t.created_at,
        }
        for t in tweets
    ]


async def collect_daily_trends(
    output_dir: Path | None = None,
    max_per_category: int = 50,
) -> Path:
    """
    Collect daily trending tweets and save to JSON.

    Args:
        output_dir: Output directory (default: data/trending/)
        max_per_category: Max tweets per category

    Returns:
        Path to saved JSON file
    """
    output_dir = output_dir or TRENDING_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    today = datetime.utcnow().strftime("%Y-%m-%d")
    output_file = output_dir / f"trending_{today}.json"

    logger.info(f"Collecting daily trends for {today}...")

    async with TrendingCollector() as collector:
        results = await collector.collect_all_categories(
            max_per_category=max_per_category,
            hours_back=24,
        )

    # Convert to serializable format
    output_data = {
        "date": today,
        "collected_at": datetime.utcnow().isoformat(),
        "categories": {
            category: tweets_to_dict(tweets)
            for category, tweets in results.items()
        },
        "stats": {
            category: len(tweets)
            for category, tweets in results.items()
        },
        "total_tweets": sum(len(tweets) for tweets in results.values()),
    }

    # Save to JSON
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    logger.info(f"Saved {output_data['total_tweets']} trending tweets to {output_file}")

    return output_file


# =============================================================================
# CLI Entry Point
# =============================================================================

if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO)

    async def main():
        output_file = await collect_daily_trends()
        print(f"Saved to: {output_file}")

    asyncio.run(main())
