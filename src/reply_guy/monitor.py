"""
VIP Monitor - Monitor VIP Twitter accounts for reply opportunities.

Uses the existing TwitterAPIClient to fetch tweets from VIP accounts,
then scores them for reply worthiness.
"""

import asyncio
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

from src.api.twitter_client import TwitterAPIClient, Tweet

from .models import (
    ReplyCandidate,
    VIPAccount,
    VIPTier,
    TweetCategory,
    MonitoringStats,
    ReplyGuyConfig,
)
from .scorer import TweetScorer

logger = logging.getLogger(__name__)


class VIPMonitor:
    """Monitor VIP accounts for tweet opportunities."""

    def __init__(
        self,
        twitter_client: Optional[TwitterAPIClient] = None,
        scorer: Optional[TweetScorer] = None,
        config: Optional[ReplyGuyConfig] = None,
    ):
        """
        Initialize the VIP monitor.

        Args:
            twitter_client: Optional Twitter API client
            scorer: Optional tweet scorer
            config: Optional configuration
        """
        self.twitter_client = twitter_client
        self.scorer = scorer or TweetScorer()
        self.config = config or ReplyGuyConfig()

        # VIP accounts to monitor
        self.vip_accounts: dict[str, VIPAccount] = {}

        # Cache of recently seen tweet IDs to avoid duplicates
        self._seen_tweets: set[str] = set()
        self._max_seen_cache = 10000

        # Stats
        self.stats = MonitoringStats()

    async def _ensure_client(self):
        """Ensure Twitter client is initialized."""
        if self.twitter_client is None:
            self.twitter_client = TwitterAPIClient()

    def load_vip_list(self, path: str | Path) -> int:
        """
        Load VIP accounts from JSON file.

        Expected format:
        [
            {
                "username": "coinbase",
                "tier": "tier_1",
                "categories": ["announcement", "news"],
                "max_replies_per_day": 2
            },
            ...
        ]

        Args:
            path: Path to VIP list JSON file

        Returns:
            Number of accounts loaded
        """
        path = Path(path)
        if not path.exists():
            logger.error(f"VIP list not found: {path}")
            return 0

        with open(path) as f:
            data = json.load(f)

        count = 0
        for item in data:
            try:
                # Parse tier
                tier_str = item.get("tier", "tier_2")
                tier = VIPTier(tier_str) if tier_str in [t.value for t in VIPTier] else VIPTier.TIER_2

                # Parse categories
                categories = []
                for cat_str in item.get("categories", ["announcement"]):
                    try:
                        categories.append(TweetCategory(cat_str))
                    except ValueError:
                        categories.append(TweetCategory.OTHER)

                account = VIPAccount(
                    username=item["username"],
                    display_name=item.get("display_name"),
                    tier=tier,
                    categories=categories,
                    max_replies_per_day=item.get("max_replies_per_day", 2),
                    notes=item.get("notes"),
                )
                self.vip_accounts[account.username.lower()] = account
                count += 1
            except Exception as e:
                logger.warning(f"Failed to parse VIP account: {item}, error: {e}")

        logger.info(f"Loaded {count} VIP accounts from {path}")
        self.stats.vip_accounts_active = len(self.vip_accounts)
        return count

    def add_vip_account(self, account: VIPAccount):
        """Add a single VIP account to monitor."""
        self.vip_accounts[account.username.lower()] = account
        self.stats.vip_accounts_active = len(self.vip_accounts)

    def remove_vip_account(self, username: str):
        """Remove a VIP account from monitoring."""
        self.vip_accounts.pop(username.lower(), None)
        self.stats.vip_accounts_active = len(self.vip_accounts)

    async def check_account(
        self,
        account: VIPAccount,
        max_tweets: int = 10,
    ) -> list[ReplyCandidate]:
        """
        Check a single VIP account for new tweets.

        Args:
            account: VIP account to check
            max_tweets: Max tweets to fetch

        Returns:
            List of scored reply candidates
        """
        await self._ensure_client()

        try:
            response = await self.twitter_client.get_user_tweets(
                username=account.username,
                count=max_tweets,
                include_replies=False,  # Only original tweets
            )

            candidates = []
            for tweet in response.tweets:
                # Skip if already seen
                if tweet.tweet_id in self._seen_tweets:
                    continue

                # Skip retweets
                if tweet.is_retweet:
                    continue

                # Create candidate
                candidate = self._tweet_to_candidate(tweet, account)

                # Check age
                if candidate.age_minutes > self.config.max_tweet_age_minutes:
                    continue
                if candidate.age_minutes < self.config.min_tweet_age_minutes:
                    continue

                # Score the candidate
                self.scorer.score(candidate, account)

                # Only include if above threshold
                if candidate.score >= self.config.min_score_for_candidate:
                    candidates.append(candidate)
                    self._seen_tweets.add(tweet.tweet_id)

            # Update stats
            self.stats.tweets_checked += len(response.tweets)
            self.stats.candidates_found += len(candidates)
            account.last_checked = datetime.utcnow()

            # Cleanup seen tweets cache
            if len(self._seen_tweets) > self._max_seen_cache:
                # Remove oldest half
                self._seen_tweets = set(list(self._seen_tweets)[self._max_seen_cache // 2:])

            return candidates

        except Exception as e:
            logger.error(f"Error checking account @{account.username}: {e}")
            self.stats.last_error = str(e)
            return []

    async def check_all_accounts(
        self,
        max_tweets_per_account: int = 10,
        max_concurrent: int = 5,
    ) -> list[ReplyCandidate]:
        """
        Check all VIP accounts for new tweets.

        Args:
            max_tweets_per_account: Max tweets to fetch per account
            max_concurrent: Max concurrent API calls

        Returns:
            List of all candidates, sorted by score
        """
        await self._ensure_client()

        # Filter to active accounts that can still be replied to
        active_accounts = [
            acc for acc in self.vip_accounts.values()
            if acc.is_active and acc.can_reply()
        ]

        if not active_accounts:
            logger.warning("No active VIP accounts to check")
            return []

        # Semaphore for concurrency control
        semaphore = asyncio.Semaphore(max_concurrent)

        async def check_with_semaphore(account: VIPAccount):
            async with semaphore:
                return await self.check_account(account, max_tweets_per_account)

        # Check all accounts concurrently
        tasks = [check_with_semaphore(acc) for acc in active_accounts]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Flatten and filter results
        all_candidates = []
        for result in results:
            if isinstance(result, Exception):
                logger.error(f"Error in account check: {result}")
                continue
            all_candidates.extend(result)

        # Sort by score
        all_candidates.sort(key=lambda x: x.score, reverse=True)

        self.stats.last_check_at = datetime.utcnow()
        logger.info(f"Checked {len(active_accounts)} accounts, found {len(all_candidates)} candidates")

        return all_candidates

    def _tweet_to_candidate(
        self,
        tweet: Tweet,
        account: VIPAccount,
    ) -> ReplyCandidate:
        """Convert a Tweet to a ReplyCandidate."""
        # Parse created_at
        created_at = datetime.utcnow()
        if tweet.posted_at:
            created_at = tweet.posted_at

        # Detect category from content
        category = self._detect_category(tweet.text, account)

        # Build tweet URL
        tweet_url = f"https://twitter.com/{account.username}/status/{tweet.tweet_id}"

        return ReplyCandidate(
            tweet_id=tweet.tweet_id,
            author_username=account.username,
            author_display_name=account.display_name,
            author_follower_count=account.follower_count,
            author_tier=account.tier,
            tweet_text=tweet.text,
            tweet_url=tweet_url,
            created_at=created_at,
            like_count=tweet.likes,
            retweet_count=tweet.retweets,
            reply_count=tweet.replies,
            quote_count=tweet.quotes,
            view_count=tweet.views if tweet.views > 0 else None,
            category=category,
            has_media=tweet.has_media,
            has_links="http" in tweet.text.lower(),
            is_retweet=tweet.is_retweet,
            is_quote_tweet=tweet.is_quote,
        )

    def _detect_category(self, text: str, account: VIPAccount) -> TweetCategory:
        """
        Detect tweet category from content.

        Simple keyword-based detection for now.
        """
        text_lower = text.lower()

        # Check for announcement signals
        announcement_signals = [
            "announcing", "launching", "introducing", "we're live",
            "now live", "just shipped", "new feature", "update:",
            "release", "deploy",
        ]
        if any(s in text_lower for s in announcement_signals):
            return TweetCategory.ANNOUNCEMENT

        # Check for question
        if text.strip().endswith("?"):
            return TweetCategory.QUESTION

        # Check for alpha/trading
        alpha_signals = [
            "alpha", "imo", "imho", "thesis", "bullish", "bearish",
            "signal", "entry", "exit", "target", "support", "resistance",
        ]
        if any(s in text_lower for s in alpha_signals):
            return TweetCategory.ALPHA

        # Check for news
        news_signals = [
            "breaking", "just in", "news:", "report:", "according to",
            "sources say", "confirmed",
        ]
        if any(s in text_lower for s in news_signals):
            return TweetCategory.NEWS

        # Check for thread
        if "🧵" in text or "thread" in text_lower or "1/" in text:
            return TweetCategory.THREAD

        # Check for meme/engagement bait
        meme_signals = [
            "lol", "lmao", "rekt", "cope", "seethe", "based",
            "imagine", "pov:", "nobody:", "me:",
        ]
        if any(s in text_lower for s in meme_signals):
            return TweetCategory.MEME

        bait_signals = [
            "what's your", "what are your", "drop your", "share your",
            "hot take", "unpopular opinion", "controversial opinion",
        ]
        if any(s in text_lower for s in bait_signals):
            return TweetCategory.ENGAGEMENT_BAIT

        # Check for technical
        technical_signals = [
            "smart contract", "solidity", "evm", "bytecode", "gas",
            "merkle", "zk", "cryptography", "consensus", "finality",
        ]
        if any(s in text_lower for s in technical_signals):
            return TweetCategory.TECHNICAL

        # Default to account's primary category or OTHER
        if account.categories:
            return account.categories[0]
        return TweetCategory.OTHER

    async def get_thread_context(self, tweet_id: str) -> list[str]:
        """
        Get thread context for a tweet.

        Returns list of tweet texts in the thread.
        """
        await self._ensure_client()

        try:
            tweets = await self.twitter_client.get_thread(tweet_id)
            return [t.text for t in tweets]
        except Exception as e:
            logger.warning(f"Failed to get thread context for {tweet_id}: {e}")
            return []

    def reset_daily_counts(self):
        """Reset daily reply counts for all accounts."""
        for account in self.vip_accounts.values():
            account.reset_daily_count()
        logger.info("Reset daily reply counts for all VIP accounts")

    def get_stats(self) -> MonitoringStats:
        """Get current monitoring stats."""
        return self.stats

    def get_vip_account(self, username: str) -> Optional[VIPAccount]:
        """Get a VIP account by username."""
        return self.vip_accounts.get(username.lower())

    def list_vip_accounts(self) -> list[VIPAccount]:
        """List all VIP accounts."""
        return list(self.vip_accounts.values())
