#!/usr/bin/env python3
"""
Test script for Twitter API client.

Usage:
    python scripts/test_api.py <twitter_handle>

Example:
    python scripts/test_api.py krakenfx
"""

import asyncio
import sys
import logging

# Add src to path
sys.path.insert(0, str(__file__).rsplit("/", 2)[0])

from src.api.twitter_client import TwitterAPIClient
from src.analysis.style_extractor import StyleExtractor
from src.analysis.ai_detector import InternalAIDetector


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


async def test_fetch_tweets(handle: str, max_tweets: int = 50):
    """Test fetching tweets from a handle."""

    print(f"\n{'='*60}")
    print(f"Testing Twitter API for @{handle}")
    print(f"{'='*60}\n")

    async with TwitterAPIClient() as client:
        # 1. Test user info
        print("1. Fetching user info...")
        user = await client.get_user_info(handle)
        if user:
            print(f"   Username: @{user.username}")
            print(f"   Name: {user.name}")
            print(f"   Followers: {user.followers_count:,}")
            print(f"   Tweets: {user.tweet_count:,}")
        else:
            print("   ERROR: Could not fetch user info")
            return

        # 2. Test tweet fetching
        print(f"\n2. Fetching last {max_tweets} tweets...")
        tweets = await client.get_user_tweets_all(
            username=handle,
            max_tweets=max_tweets,
            include_replies=False,
        )
        print(f"   Fetched {len(tweets)} tweets")

        if not tweets:
            print("   ERROR: No tweets fetched")
            return

        # 3. Show sample tweets
        print("\n3. Sample tweets:")
        for i, tweet in enumerate(tweets[:3]):
            content = tweet.text[:100] + "..." if len(tweet.text) > 100 else tweet.text
            print(f"\n   [{i+1}] {content}")
            print(f"       Likes: {tweet.likes}, RT: {tweet.retweets}, ER: {tweet.engagement_rate:.4f}")

        # 4. Test StyleExtractor
        print("\n4. Running StyleExtractor...")
        tweet_dicts = [
            {
                "content": t.text,
                "posted_at": t.posted_at,
                "engagement_rate": t.engagement_rate,
                "likes": t.likes,
                "retweets": t.retweets,
            }
            for t in tweets
        ]

        extractor = StyleExtractor()
        style_guide = extractor.analyze(tweet_dicts, handle=handle)

        print(f"   Emoji ratio: {style_guide.emoji_stats.emoji_ratio:.2%}")
        print(f"   Top emojis: {style_guide.emoji_stats.top_emojis[:5]}")
        print(f"   Char length: {style_guide.length_stats.char_median} (median)")
        print(f"   Optimal range: {style_guide.length_stats.optimal_range}")
        print(f"   Best hours (UTC): {style_guide.timing_stats.best_hours}")

        # 5. Test AI Detector on a sample
        print("\n5. Testing AI Detector on sample tweets...")
        detector = InternalAIDetector()

        for i, tweet in enumerate(tweets[:3]):
            result = detector.detect(tweet.text)
            status = "PASS" if result.passed else "FAIL"
            print(f"   [{i+1}] Score: {result.score:.3f} ({status})")

        # 6. Save style guide
        print("\n6. Saving style guide...")
        filepath = style_guide.save()
        print(f"   Saved to: {filepath}")

        print(f"\n{'='*60}")
        print("Test complete!")
        print(f"{'='*60}\n")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python scripts/test_api.py <twitter_handle>")
        print("Example: python scripts/test_api.py krakenfx")
        sys.exit(1)

    handle = sys.argv[1].lstrip("@")
    asyncio.run(test_fetch_tweets(handle))
