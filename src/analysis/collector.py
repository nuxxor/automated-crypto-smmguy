"""
Competitor Tweet Collector

Orchestrates fetching tweets from competitor accounts and storing them in the database.
Uses backfill + stream strategy for cost efficiency.
"""

from datetime import datetime
from typing import Any
import asyncio
import logging
import uuid

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert

from src.api.twitter_client import TwitterAPIClient, Tweet
from src.config import get_settings, ALL_REFERENCE_ACCOUNTS
from src.storage.database import get_session
from src.storage.models import Account, Competitor, CompetitorTweet, tweet_to_competitor_tweet


logger = logging.getLogger(__name__)


class CompetitorCollector:
    """
    Collects and stores competitor tweets for style analysis.

    Strategies:
    - Backfill: Initial fetch of last N tweets per account
    - Stream: Real-time monitoring (Phase 2)
    """

    def __init__(self, api_key: str | None = None):
        settings = get_settings()
        self.api_key = api_key or settings.twitter_api_key
        self._client: TwitterAPIClient | None = None

    async def _get_client(self) -> TwitterAPIClient:
        """Get or create Twitter API client."""
        if self._client is None:
            self._client = TwitterAPIClient(api_key=self.api_key)
        return self._client

    async def close(self) -> None:
        """Close the API client."""
        if self._client is not None:
            await self._client.close()
            self._client = None

    # -------------------------------------------------------------------------
    # Account & Competitor Management
    # -------------------------------------------------------------------------

    async def ensure_account(
        self,
        twitter_handle: str,
        project_name: str | None = None,
        project_type: str | None = None,
    ) -> uuid.UUID:
        """
        Ensure an account exists, create if not.

        Returns the account UUID.
        """
        async with get_session() as session:
            # Check if exists
            result = await session.execute(
                select(Account).where(Account.twitter_handle == twitter_handle)
            )
            account = result.scalar_one_or_none()

            if account:
                return account.id

            # Create new account
            account = Account(
                twitter_handle=twitter_handle,
                project_name=project_name or twitter_handle,
                project_type=project_type,
            )
            session.add(account)
            await session.flush()
            return account.id

    async def add_competitor(
        self,
        account_id: uuid.UUID,
        twitter_handle: str,
        category: str = "reference",
    ) -> uuid.UUID:
        """
        Add a competitor to monitor for an account.

        Returns the competitor UUID.
        """
        client = await self._get_client()

        # Fetch user info to get twitter_user_id
        user_info = await client.get_user_info(twitter_handle)
        twitter_user_id = user_info.user_id if user_info else None

        async with get_session() as session:
            # Upsert competitor
            stmt = insert(Competitor).values(
                account_id=account_id,
                twitter_handle=twitter_handle,
                twitter_user_id=twitter_user_id,
                category=category,
            ).on_conflict_do_update(
                index_elements=["account_id", "twitter_handle"],
                set_={
                    "twitter_user_id": twitter_user_id,
                    "category": category,
                },
            ).returning(Competitor.id)

            result = await session.execute(stmt)
            competitor_id = result.scalar_one()
            return competitor_id

    async def setup_reference_accounts(self, account_id: uuid.UUID) -> list[uuid.UUID]:
        """
        Add all reference accounts as competitors.

        Returns list of competitor UUIDs.
        """
        competitor_ids = []
        for handle in ALL_REFERENCE_ACCOUNTS:
            try:
                comp_id = await self.add_competitor(
                    account_id=account_id,
                    twitter_handle=handle,
                    category="reference",
                )
                competitor_ids.append(comp_id)
                logger.info(f"Added competitor: @{handle}")
            except Exception as e:
                logger.error(f"Failed to add competitor @{handle}: {e}")

        return competitor_ids

    # -------------------------------------------------------------------------
    # Tweet Collection
    # -------------------------------------------------------------------------

    async def backfill_competitor(
        self,
        competitor_id: uuid.UUID,
        max_tweets: int = 200,
    ) -> int:
        """
        Backfill tweets for a single competitor.

        Args:
            competitor_id: Competitor UUID
            max_tweets: Maximum tweets to fetch

        Returns:
            Number of new tweets stored
        """
        client = await self._get_client()

        # Get competitor info
        async with get_session() as session:
            result = await session.execute(
                select(Competitor).where(Competitor.id == competitor_id)
            )
            competitor = result.scalar_one_or_none()

            if not competitor:
                logger.error(f"Competitor not found: {competitor_id}")
                return 0

            twitter_handle = competitor.twitter_handle

        # Fetch tweets
        logger.info(f"Fetching tweets for @{twitter_handle}...")
        tweets = await client.get_user_tweets_all(
            username=twitter_handle,
            max_tweets=max_tweets,
            include_replies=False,
        )

        if not tweets:
            logger.warning(f"No tweets found for @{twitter_handle}")
            return 0

        logger.info(f"Fetched {len(tweets)} tweets for @{twitter_handle}")

        # Store tweets
        stored_count = await self._store_tweets(competitor_id, tweets)

        # Update last_fetched
        async with get_session() as session:
            result = await session.execute(
                select(Competitor).where(Competitor.id == competitor_id)
            )
            competitor = result.scalar_one()
            competitor.last_fetched = datetime.utcnow()

        logger.info(f"Stored {stored_count} new tweets for @{twitter_handle}")
        return stored_count

    async def _store_tweets(
        self,
        competitor_id: uuid.UUID,
        tweets: list[Tweet],
    ) -> int:
        """
        Store tweets in database, handling duplicates.

        Returns count of new tweets stored.
        """
        stored_count = 0

        async with get_session() as session:
            for tweet in tweets:
                # Build tweet data from API response
                tweet_data = {
                    "id": tweet.tweet_id,
                    "text": tweet.text,
                    "createdAt": tweet.created_at,
                    "likeCount": tweet.likes,
                    "retweetCount": tweet.retweets,
                    "replyCount": tweet.replies,
                    "quoteCount": tweet.quotes,
                    "viewCount": tweet.views,
                    **tweet.raw_json,
                }

                # Upsert (insert or update if exists)
                stmt = insert(CompetitorTweet).values(
                    competitor_id=competitor_id,
                    tweet_id=tweet.tweet_id,
                    content=tweet.text,
                    raw_json=tweet_data,
                    posted_at=tweet.posted_at,
                    likes=tweet.likes,
                    retweets=tweet.retweets,
                    replies=tweet.replies,
                    quotes=tweet.quotes,
                    impressions=tweet.views if tweet.views > 0 else None,
                    engagement_rate=tweet.engagement_rate if tweet.engagement_rate > 0 else None,
                ).on_conflict_do_update(
                    index_elements=["competitor_id", "tweet_id"],
                    set_={
                        "likes": tweet.likes,
                        "retweets": tweet.retweets,
                        "replies": tweet.replies,
                        "quotes": tweet.quotes,
                        "impressions": tweet.views if tweet.views > 0 else None,
                        "engagement_rate": tweet.engagement_rate if tweet.engagement_rate > 0 else None,
                    },
                )

                try:
                    await session.execute(stmt)
                    stored_count += 1
                except Exception as e:
                    logger.warning(f"Failed to store tweet {tweet.tweet_id}: {e}")

        return stored_count

    async def backfill_all_competitors(
        self,
        account_id: uuid.UUID,
        max_tweets_per_account: int = 200,
        delay_between_accounts: float = 1.0,
    ) -> dict[str, int]:
        """
        Backfill tweets for all competitors of an account.

        Args:
            account_id: Account UUID
            max_tweets_per_account: Max tweets per competitor
            delay_between_accounts: Delay between API calls (rate limiting)

        Returns:
            Dict mapping twitter_handle to tweet count
        """
        results = {}

        async with get_session() as session:
            result = await session.execute(
                select(Competitor).where(Competitor.account_id == account_id)
            )
            competitors = result.scalars().all()

        for competitor in competitors:
            try:
                count = await self.backfill_competitor(
                    competitor_id=competitor.id,
                    max_tweets=max_tweets_per_account,
                )
                results[competitor.twitter_handle] = count
                await asyncio.sleep(delay_between_accounts)
            except Exception as e:
                logger.error(f"Failed to backfill @{competitor.twitter_handle}: {e}")
                results[competitor.twitter_handle] = 0

        return results

    # -------------------------------------------------------------------------
    # Query Methods
    # -------------------------------------------------------------------------

    async def get_competitor_tweets(
        self,
        competitor_id: uuid.UUID,
        limit: int = 200,
        min_engagement_rate: float | None = None,
    ) -> list[dict[str, Any]]:
        """
        Get stored tweets for a competitor.

        Args:
            competitor_id: Competitor UUID
            limit: Maximum tweets to return
            min_engagement_rate: Filter by minimum engagement rate

        Returns:
            List of tweet dicts
        """
        async with get_session() as session:
            query = (
                select(CompetitorTweet)
                .where(CompetitorTweet.competitor_id == competitor_id)
                .order_by(CompetitorTweet.posted_at.desc())
                .limit(limit)
            )

            if min_engagement_rate is not None:
                query = query.where(
                    CompetitorTweet.engagement_rate >= min_engagement_rate
                )

            result = await session.execute(query)
            tweets = result.scalars().all()

            return [
                {
                    "id": str(t.id),
                    "tweet_id": t.tweet_id,
                    "content": t.content,
                    "posted_at": t.posted_at,
                    "likes": t.likes,
                    "retweets": t.retweets,
                    "replies": t.replies,
                    "quotes": t.quotes,
                    "impressions": t.impressions,
                    "engagement_rate": t.engagement_rate,
                }
                for t in tweets
            ]

    async def get_all_tweets_for_account(
        self,
        account_id: uuid.UUID,
        limit_per_competitor: int = 200,
    ) -> list[dict[str, Any]]:
        """
        Get all competitor tweets for an account.

        Args:
            account_id: Account UUID
            limit_per_competitor: Max tweets per competitor

        Returns:
            List of tweet dicts with competitor info
        """
        async with get_session() as session:
            # Get competitors
            result = await session.execute(
                select(Competitor).where(Competitor.account_id == account_id)
            )
            competitors = result.scalars().all()

            all_tweets = []
            for competitor in competitors:
                tweets = await self.get_competitor_tweets(
                    competitor_id=competitor.id,
                    limit=limit_per_competitor,
                )
                for tweet in tweets:
                    tweet["competitor_handle"] = competitor.twitter_handle
                    tweet["competitor_category"] = competitor.category
                all_tweets.append(tweets)

            # Flatten
            return [t for tweets in all_tweets for t in tweets]


# =============================================================================
# CLI Entry Point
# =============================================================================


async def run_backfill(
    account_handle: str,
    project_name: str | None = None,
    max_tweets: int = 200,
) -> None:
    """
    Run full backfill for an account with all reference competitors.

    Args:
        account_handle: Your Twitter handle
        project_name: Optional project name
        max_tweets: Max tweets per competitor
    """
    collector = CompetitorCollector()

    try:
        # Setup account
        account_id = await collector.ensure_account(
            twitter_handle=account_handle,
            project_name=project_name,
        )
        logger.info(f"Account ready: {account_id}")

        # Add reference competitors
        logger.info("Adding reference competitors...")
        await collector.setup_reference_accounts(account_id)

        # Backfill all
        logger.info("Starting backfill...")
        results = await collector.backfill_all_competitors(
            account_id=account_id,
            max_tweets_per_account=max_tweets,
        )

        # Summary
        total = sum(results.values())
        logger.info(f"Backfill complete! Total tweets: {total}")
        for handle, count in results.items():
            logger.info(f"  @{handle}: {count} tweets")

    finally:
        await collector.close()


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO)

    if len(sys.argv) < 2:
        print("Usage: python -m src.analysis.collector <your_twitter_handle>")
        sys.exit(1)

    handle = sys.argv[1]
    asyncio.run(run_backfill(handle))
