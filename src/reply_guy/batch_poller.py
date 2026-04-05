"""
Batch Poller - Efficient tweet monitoring using search batching.

Instead of polling each user individually (expensive), we batch users
into OR queries: "from:user1 OR from:user2 OR from:user3..."

This reduces API calls by ~30x.
"""

import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional, AsyncIterator

from src.api.twitter_client import TwitterAPIClient, Tweet

logger = logging.getLogger(__name__)


@dataclass
class FreshTweet:
    """A fresh tweet ready for processing."""
    tweet: Tweet
    author_username: str
    author_tier: int
    author_followers: int
    discovery_source: str
    fetched_at: datetime


class BatchPoller:
    """
    Polls tweets using batched search queries.

    Instead of: 3,460 individual user timeline calls
    We do: ~116 batched search calls (30 users per query)

    Cost reduction: ~97%
    """

    # Max users per OR query (Twitter search limit)
    BATCH_SIZE = 25

    def __init__(
        self,
        twitter_client: Optional[TwitterAPIClient] = None,
    ):
        self.twitter_client = twitter_client
        self._last_poll_time: dict[int, datetime] = {}  # tier -> last poll time

    async def _ensure_client(self):
        """Ensure Twitter client is initialized."""
        if self.twitter_client is None:
            self.twitter_client = TwitterAPIClient()

    def _chunk_accounts(self, accounts: list[dict], chunk_size: int) -> list[list[dict]]:
        """Split accounts into chunks."""
        return [
            accounts[i:i + chunk_size]
            for i in range(0, len(accounts), chunk_size)
        ]

    def _build_from_query(self, usernames: list[str]) -> str:
        """
        Build OR query for multiple users.

        Example: "from:coinbase OR from:binance OR from:vitalik"
        """
        from_clauses = [f"from:{u}" for u in usernames]
        return " OR ".join(from_clauses)

    async def poll_tier(
        self,
        tier: int,
        accounts: list[dict],
        max_age_minutes: int = 60,
        seen_ids: Optional[set[str]] = None,
    ) -> AsyncIterator[FreshTweet]:
        """
        Poll a tier of accounts for fresh tweets.

        Args:
            tier: Tier number (1, 2, or 3)
            accounts: List of account dicts with 'username', 'follower_count', etc.
            max_age_minutes: Only return tweets newer than this
            seen_ids: Set of already-seen tweet IDs to skip

        Yields:
            FreshTweet objects for new, unseen tweets
        """
        await self._ensure_client()

        if not accounts:
            return

        seen_ids = seen_ids or set()
        cutoff_time = datetime.now() - timedelta(minutes=max_age_minutes)

        # Create username -> account lookup
        account_lookup = {a["username"].lower(): a for a in accounts}
        usernames = list(account_lookup.keys())

        # Split into batches
        batches = self._chunk_accounts(usernames, self.BATCH_SIZE)

        logger.info(f"Polling Tier {tier}: {len(accounts)} accounts in {len(batches)} batches")

        for batch_idx, batch in enumerate(batches):
            query = self._build_from_query(batch)

            try:
                response = await self.twitter_client.search_tweets(
                    query=query,
                    count=50,  # Get more results per batch
                )

                for tweet in response.tweets:
                    # Skip if already seen
                    if tweet.tweet_id in seen_ids:
                        continue

                    # Skip if too old
                    tweet_time = self._parse_tweet_time(tweet.created_at)
                    if tweet_time and tweet_time < cutoff_time:
                        continue

                    # Get account info
                    author_lower = tweet.author_username.lower()
                    account = account_lookup.get(author_lower)

                    if not account:
                        # Tweet from someone not in our list (quote tweet, etc)
                        continue

                    yield FreshTweet(
                        tweet=tweet,
                        author_username=tweet.author_username,
                        author_tier=tier,
                        author_followers=account.get("follower_count", 0),
                        discovery_source=", ".join(account.get("discovered_from", [])[:2]),
                        fetched_at=datetime.now(),
                    )

                # Small delay between batches to avoid rate limits
                await asyncio.sleep(0.3)

            except Exception as e:
                logger.error(f"Error polling batch {batch_idx}: {e}")
                continue

        self._last_poll_time[tier] = datetime.now()

    def _parse_tweet_time(self, created_at: str) -> Optional[datetime]:
        """Parse tweet creation time."""
        if not created_at:
            return None

        try:
            # Twitter format: "Wed Oct 10 20:19:24 +0000 2018"
            # or ISO format: "2024-01-15T10:30:00.000Z"
            if "T" in created_at:
                # ISO format
                return datetime.fromisoformat(created_at.replace("Z", "+00:00")).replace(tzinfo=None)
            else:
                # Twitter format
                from email.utils import parsedate_to_datetime
                return parsedate_to_datetime(created_at).replace(tzinfo=None)
        except Exception:
            return None

    def get_next_poll_time(self, tier: int, interval_seconds: int) -> datetime:
        """Get when the next poll should happen for a tier."""
        last_poll = self._last_poll_time.get(tier)
        if last_poll is None:
            return datetime.now()  # Poll immediately

        return last_poll + timedelta(seconds=interval_seconds)

    def seconds_until_next_poll(self, tier: int, interval_seconds: int) -> int:
        """Get seconds until next poll for a tier."""
        next_poll = self.get_next_poll_time(tier, interval_seconds)
        delta = (next_poll - datetime.now()).total_seconds()
        return max(0, int(delta))


class TieredPollerManager:
    """
    Manages polling across all tiers with different intervals.

    Tier 1 (1M+ followers): Poll every 2 minutes - these are viral opportunities
    Tier 2 (100K-1M): Poll every 5 minutes - good engagement potential
    Tier 3 (10K-100K): Poll every 15 minutes - broader coverage
    """

    def __init__(
        self,
        session,  # ReplyGuySession
        twitter_client: Optional[TwitterAPIClient] = None,
    ):
        self.session = session
        self.poller = BatchPoller(twitter_client)

        # Track polling state
        self._running = False
        self._tasks: list[asyncio.Task] = []

    async def start(self, on_fresh_tweet):
        """
        Start the tiered polling system.

        Args:
            on_fresh_tweet: Async callback called with each FreshTweet
        """
        self._running = True

        # Start a polling loop for each enabled tier
        for tier in [1, 2, 3]:
            accounts = self.session.get_tier_accounts(tier)
            if accounts:
                interval = self.session.get_tier_interval(tier)
                task = asyncio.create_task(
                    self._poll_loop(tier, accounts, interval, on_fresh_tweet)
                )
                self._tasks.append(task)
                logger.info(f"Started Tier {tier} polling: {len(accounts)} accounts, {interval}s interval")

    async def stop(self):
        """Stop all polling."""
        self._running = False

        for task in self._tasks:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

        self._tasks.clear()
        logger.info("Tiered polling stopped")

    async def _poll_loop(
        self,
        tier: int,
        accounts: list[dict],
        interval: int,
        on_fresh_tweet,
    ):
        """Polling loop for a single tier."""
        while self._running and not self.session.should_stop():
            try:
                # Poll for fresh tweets
                async for fresh_tweet in self.poller.poll_tier(
                    tier=tier,
                    accounts=accounts,
                    max_age_minutes=self.session.config.max_tweet_age_minutes,
                    seen_ids=self.session._seen_tweet_ids,
                ):
                    # Mark as seen
                    self.session.mark_tweet_seen(fresh_tweet.tweet.tweet_id)

                    # Callback
                    await on_fresh_tweet(fresh_tweet)

                # Record API calls (approximate: 1 per batch)
                num_batches = (len(accounts) + BatchPoller.BATCH_SIZE - 1) // BatchPoller.BATCH_SIZE
                self.session.record_api_call(num_batches)

            except Exception as e:
                logger.error(f"Error in Tier {tier} poll loop: {e}")

            # Wait for next poll
            await asyncio.sleep(interval)

    def get_poll_status(self) -> dict:
        """Get current polling status for all tiers."""
        status = {}

        for tier in [1, 2, 3]:
            accounts = self.session.get_tier_accounts(tier)
            if not accounts:
                status[f"tier_{tier}"] = {"enabled": False}
                continue

            interval = self.session.get_tier_interval(tier)
            next_poll_in = self.poller.seconds_until_next_poll(tier, interval)

            status[f"tier_{tier}"] = {
                "enabled": True,
                "accounts": len(accounts),
                "interval_seconds": interval,
                "next_poll_in_seconds": next_poll_in,
            }

        return status
