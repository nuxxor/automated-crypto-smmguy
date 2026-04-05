"""
Twitter API Client for twitterapi.io

Phase 1: Read operations only (user info, tweets, search)
Phase 2: Write operations (login, post tweets) - requires proxy + login_cookie
"""

from datetime import datetime
from typing import Any
import logging

import httpx
from pydantic import BaseModel, ConfigDict, Field

from src.config import get_settings, TWITTER_API_ENDPOINTS


logger = logging.getLogger(__name__)


# =============================================================================
# Response Models
# =============================================================================


class TwitterUser(BaseModel):
    """Twitter user profile data.

    Handles multiple API response formats (user_info vs followings endpoints).
    """

    user_id: str = Field(alias="id")
    username: str = ""
    name: str = ""
    description: str = ""
    followers_count: int = 0
    following_count: int = 0
    tweet_count: int = 0
    verified: bool = False
    created_at: str = ""
    profile_image_url: str = ""

    model_config = ConfigDict(populate_by_name=True)

    @classmethod
    def model_validate(cls, obj, *args, **kwargs):
        """Handle multiple API response formats."""
        if isinstance(obj, dict):
            # Normalize field names from different endpoints
            normalized = {
                "id": obj.get("id", ""),
                "username": obj.get("userName") or obj.get("screen_name", ""),
                "name": obj.get("name", ""),
                "description": obj.get("description", ""),
                # Handle both formats: followers vs followers_count
                "followers_count": obj.get("followers") or obj.get("followers_count", 0),
                "following_count": obj.get("following") or obj.get("following_count", 0),
                "tweet_count": obj.get("statusesCount") or obj.get("statuses_count", 0),
                # Handle both: isBlueVerified vs verified
                "verified": obj.get("isBlueVerified") or obj.get("verified", False),
                "created_at": obj.get("createdAt") or obj.get("created_at", ""),
                "profile_image_url": obj.get("profilePicture") or obj.get("profile_image_url_https", ""),
            }
            return super().model_validate(normalized, *args, **kwargs)
        return super().model_validate(obj, *args, **kwargs)


class Tweet(BaseModel):
    """Tweet data from API."""

    tweet_id: str = Field(alias="id")
    text: str = ""
    created_at: str = Field(default="", alias="createdAt")
    author_id: str = Field(default="", alias="authorId")
    author_username: str = Field(default="", alias="authorUsername")

    # Engagement metrics
    likes: int = Field(default=0, alias="likeCount")
    retweets: int = Field(default=0, alias="retweetCount")
    replies: int = Field(default=0, alias="replyCount")
    quotes: int = Field(default=0, alias="quoteCount")
    views: int = Field(default=0, alias="viewCount")

    # Media and links
    has_media: bool = Field(default=False, alias="hasMedia")
    is_reply: bool = Field(default=False, alias="isReply")
    is_retweet: bool = Field(default=False, alias="isRetweet")
    is_quote: bool = Field(default=False, alias="isQuote")

    # Full raw response for future use
    raw_json: dict[str, Any] = Field(default_factory=dict)

    model_config = ConfigDict(populate_by_name=True)

    @property
    def engagement_rate(self) -> float:
        """Calculate engagement rate if views available."""
        if self.views > 0:
            total_engagement = self.likes + self.retweets + self.replies + self.quotes
            return total_engagement / self.views
        return 0.0

    @property
    def posted_at(self) -> datetime | None:
        """Parse created_at to datetime."""
        if not self.created_at:
            return None
        try:
            # twitterapi.io format: "2024-01-08T12:30:00.000Z"
            return datetime.fromisoformat(self.created_at.replace("Z", "+00:00"))
        except ValueError:
            return None


class TweetListResponse(BaseModel):
    """Response from user tweets endpoint."""

    tweets: list[Tweet] = Field(default_factory=list)
    cursor: str | None = None  # For pagination
    has_more: bool = False


# =============================================================================
# Twitter API Client
# =============================================================================


class TwitterAPIClient:
    """
    Client for twitterapi.io API.

    Phase 1: Read operations only
    - get_user_info: Get user profile
    - get_user_tweets: Get user's recent tweets (paginated)
    - search_tweets: Advanced tweet search

    Phase 2 (not implemented):
    - login: Get login_cookie with proxy
    - send_tweet: Post tweet with login_cookie + proxy
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 30.0,
    ):
        settings = get_settings()
        self.api_key = api_key or settings.twitter_api_key
        self.base_url = (base_url or settings.twitter_api_base_url).rstrip("/")
        self.timeout = timeout

        if not self.api_key:
            raise ValueError("TWITTER_API_KEY is required")

        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            headers={
                "X-API-Key": self.api_key,
                "Content-Type": "application/json",
            },
            timeout=timeout,
        )

    async def close(self) -> None:
        """Close the HTTP client."""
        await self._client.aclose()

    async def __aenter__(self) -> "TwitterAPIClient":
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.close()

    # -------------------------------------------------------------------------
    # User Operations
    # -------------------------------------------------------------------------

    async def get_user_info(self, username: str) -> TwitterUser | None:
        """
        Get user profile information.

        Args:
            username: Twitter handle (without @)

        Returns:
            TwitterUser object or None if not found
        """
        endpoint = TWITTER_API_ENDPOINTS["user_info"]
        params = {"userName": username}

        try:
            response = await self._client.get(endpoint, params=params)
            response.raise_for_status()
            data = response.json()

            if not data or "data" not in data:
                logger.warning(f"No data returned for user: {username}")
                return None

            user_data = data["data"]
            return TwitterUser.model_validate(user_data)

        except httpx.HTTPStatusError as e:
            logger.error(f"HTTP error fetching user {username}: {e.response.status_code}")
            return None
        except Exception as e:
            logger.error(f"Error fetching user {username}: {e}")
            return None

    # -------------------------------------------------------------------------
    # Tweet Operations
    # -------------------------------------------------------------------------

    async def get_user_tweets(
        self,
        username: str,
        count: int = 20,
        cursor: str | None = None,
        include_replies: bool = False,
    ) -> TweetListResponse:
        """
        Get user's recent tweets.

        Args:
            username: Twitter handle (without @)
            count: Number of tweets per page (max 20)
            cursor: Pagination cursor from previous response
            include_replies: Whether to include reply tweets

        Returns:
            TweetListResponse with tweets and pagination cursor
        """
        endpoint = TWITTER_API_ENDPOINTS["user_tweets"]
        params: dict[str, Any] = {
            "userName": username,
            "count": min(count, 20),  # API max is 20
        }

        if cursor:
            params["cursor"] = cursor

        if not include_replies:
            params["includeReplies"] = "false"

        try:
            response = await self._client.get(endpoint, params=params)
            response.raise_for_status()
            data = response.json()

            tweets = []
            if "data" in data and "tweets" in data["data"]:
                for tweet_data in data["data"]["tweets"]:
                    tweet = Tweet.model_validate(tweet_data)
                    tweet.raw_json = tweet_data  # Store raw response
                    tweets.append(tweet)

            # Get pagination cursor
            next_cursor = data.get("data", {}).get("cursor")
            has_more = bool(next_cursor)

            return TweetListResponse(
                tweets=tweets,
                cursor=next_cursor,
                has_more=has_more,
            )

        except httpx.HTTPStatusError as e:
            logger.error(f"HTTP error fetching tweets for {username}: {e.response.status_code}")
            return TweetListResponse()
        except Exception as e:
            logger.error(f"Error fetching tweets for {username}: {e}")
            return TweetListResponse()

    async def get_user_tweets_all(
        self,
        username: str,
        max_tweets: int = 200,
        include_replies: bool = False,
    ) -> list[Tweet]:
        """
        Get all recent tweets for a user (paginated fetch).

        Args:
            username: Twitter handle
            max_tweets: Maximum tweets to fetch
            include_replies: Whether to include replies

        Returns:
            List of Tweet objects
        """
        all_tweets: list[Tweet] = []
        cursor: str | None = None

        while len(all_tweets) < max_tweets:
            response = await self.get_user_tweets(
                username=username,
                count=20,
                cursor=cursor,
                include_replies=include_replies,
            )

            if not response.tweets:
                break

            all_tweets.extend(response.tweets)
            cursor = response.cursor

            if not response.has_more:
                break

            logger.info(f"Fetched {len(all_tweets)} tweets for @{username}...")

        return all_tweets[:max_tweets]

    async def search_tweets(
        self,
        query: str,
        count: int = 20,
        cursor: str | None = None,
    ) -> TweetListResponse:
        """
        Search tweets with advanced query.

        Args:
            query: Search query (supports Twitter search operators)
            count: Number of results per page
            cursor: Pagination cursor

        Returns:
            TweetListResponse with matching tweets
        """
        endpoint = TWITTER_API_ENDPOINTS["advanced_search"]
        params: dict[str, Any] = {
            "query": query,
            "count": min(count, 20),
        }

        if cursor:
            params["cursor"] = cursor

        try:
            response = await self._client.get(endpoint, params=params)
            response.raise_for_status()
            data = response.json()

            tweets = []
            if "data" in data and "tweets" in data["data"]:
                for tweet_data in data["data"]["tweets"]:
                    tweet = Tweet.model_validate(tweet_data)
                    tweet.raw_json = tweet_data
                    tweets.append(tweet)

            next_cursor = data.get("data", {}).get("cursor")

            return TweetListResponse(
                tweets=tweets,
                cursor=next_cursor,
                has_more=bool(next_cursor),
            )

        except httpx.HTTPStatusError as e:
            logger.error(f"HTTP error searching tweets: {e.response.status_code}")
            return TweetListResponse()
        except Exception as e:
            logger.error(f"Error searching tweets: {e}")
            return TweetListResponse()

    # -------------------------------------------------------------------------
    # Thread Operations
    # -------------------------------------------------------------------------

    async def get_tweet_replies(
        self,
        tweet_id: str,
        count: int = 20,
        cursor: str | None = None,
    ) -> TweetListResponse:
        """
        Get replies to a specific tweet.

        Args:
            tweet_id: Tweet ID to get replies for
            count: Number of replies per page
            cursor: Pagination cursor

        Returns:
            TweetListResponse with reply tweets
        """
        endpoint = TWITTER_API_ENDPOINTS["tweet_replies"]
        params: dict[str, Any] = {
            "tweetId": tweet_id,
            "count": min(count, 20),
        }

        if cursor:
            params["cursor"] = cursor

        try:
            response = await self._client.get(endpoint, params=params)
            response.raise_for_status()
            data = response.json()

            tweets = []
            if "data" in data and "tweets" in data["data"]:
                for tweet_data in data["data"]["tweets"]:
                    tweet = Tweet.model_validate(tweet_data)
                    tweet.raw_json = tweet_data
                    tweets.append(tweet)

            next_cursor = data.get("data", {}).get("cursor")

            return TweetListResponse(
                tweets=tweets,
                cursor=next_cursor,
                has_more=bool(next_cursor),
            )

        except httpx.HTTPStatusError as e:
            logger.error(f"HTTP error fetching replies: {e.response.status_code}")
            return TweetListResponse()
        except Exception as e:
            logger.error(f"Error fetching replies: {e}")
            return TweetListResponse()

    async def get_thread(self, tweet_id: str) -> list[Tweet]:
        """
        Get full thread context for a tweet.

        Args:
            tweet_id: Any tweet ID in the thread

        Returns:
            List of tweets in the thread (ordered)
        """
        endpoint = TWITTER_API_ENDPOINTS["thread_context"]
        params = {"tweetId": tweet_id}

        try:
            response = await self._client.get(endpoint, params=params)
            response.raise_for_status()
            data = response.json()

            tweets = []
            if "data" in data and "tweets" in data["data"]:
                for tweet_data in data["data"]["tweets"]:
                    tweet = Tweet.model_validate(tweet_data)
                    tweet.raw_json = tweet_data
                    tweets.append(tweet)

            return tweets

        except httpx.HTTPStatusError as e:
            logger.error(f"HTTP error fetching thread: {e.response.status_code}")
            return []
        except Exception as e:
            logger.error(f"Error fetching thread: {e}")
            return []

    # -------------------------------------------------------------------------
    # VIP Discovery Operations
    # -------------------------------------------------------------------------

    async def get_user_followings(
        self,
        username: str,
        count: int = 200,
        cursor: str | None = None,
    ) -> tuple[list[TwitterUser], str | None]:
        """
        Get accounts that a user follows.

        Args:
            username: Twitter handle (without @)
            count: Max results per page (API returns 200 per page)
            cursor: Pagination cursor

        Returns:
            Tuple of (list of TwitterUser, next_cursor)
        """
        endpoint = TWITTER_API_ENDPOINTS["user_followings"]
        params: dict[str, Any] = {"userName": username}

        if cursor:
            params["cursor"] = cursor

        try:
            response = await self._client.get(endpoint, params=params)
            response.raise_for_status()
            data = response.json()

            users = []
            # API returns "followings" key directly, not nested in "data"
            followings_list = data.get("followings", [])
            for user_data in followings_list:
                try:
                    users.append(TwitterUser.model_validate(user_data))
                except Exception as e:
                    logger.warning(f"Failed to parse user: {e}")

            next_cursor = data.get("next_cursor")
            return users, next_cursor

        except httpx.HTTPStatusError as e:
            logger.error(f"HTTP error fetching followings for {username}: {e.response.status_code}")
            return [], None
        except Exception as e:
            logger.error(f"Error fetching followings for {username}: {e}")
            return [], None

    async def get_user_followings_all(
        self,
        username: str,
        max_users: int = 1000,
    ) -> list[TwitterUser]:
        """
        Get all accounts that a user follows (paginated).

        Args:
            username: Twitter handle
            max_users: Maximum users to fetch

        Returns:
            List of TwitterUser objects
        """
        all_users: list[TwitterUser] = []
        cursor: str | None = None

        while len(all_users) < max_users:
            users, cursor = await self.get_user_followings(
                username=username,
                cursor=cursor,
            )

            if not users:
                break

            all_users.extend(users)
            logger.info(f"Fetched {len(all_users)} followings for @{username}...")

            if not cursor:
                break

        return all_users[:max_users]

    async def get_user_followers(
        self,
        username: str,
        count: int = 200,
        cursor: str | None = None,
    ) -> tuple[list[TwitterUser], str | None]:
        """
        Get accounts that follow a user.

        Args:
            username: Twitter handle (without @)
            count: Max results per page (API returns 200 per page)
            cursor: Pagination cursor

        Returns:
            Tuple of (list of TwitterUser, next_cursor)
        """
        endpoint = TWITTER_API_ENDPOINTS["user_followers"]
        params: dict[str, Any] = {"userName": username}

        if cursor:
            params["cursor"] = cursor

        try:
            response = await self._client.get(endpoint, params=params)
            response.raise_for_status()
            data = response.json()

            users = []
            if "data" in data and "users" in data["data"]:
                for user_data in data["data"]["users"]:
                    try:
                        users.append(TwitterUser.model_validate(user_data))
                    except Exception as e:
                        logger.warning(f"Failed to parse user: {e}")

            next_cursor = data.get("data", {}).get("cursor")
            return users, next_cursor

        except httpx.HTTPStatusError as e:
            logger.error(f"HTTP error fetching followers for {username}: {e.response.status_code}")
            return [], None
        except Exception as e:
            logger.error(f"Error fetching followers for {username}: {e}")
            return [], None

    async def get_list_members(
        self,
        list_id: str,
        count: int = 20,
        cursor: str | None = None,
    ) -> tuple[list[TwitterUser], str | None]:
        """
        Get members of a Twitter list.

        Args:
            list_id: Twitter list ID
            count: Results per page (max 20)
            cursor: Pagination cursor

        Returns:
            Tuple of (list of TwitterUser, next_cursor)
        """
        endpoint = TWITTER_API_ENDPOINTS["list_members"]
        params: dict[str, Any] = {
            "listId": list_id,
            "count": min(count, 20),
        }

        if cursor:
            params["cursor"] = cursor

        try:
            response = await self._client.get(endpoint, params=params)
            response.raise_for_status()
            data = response.json()

            users = []
            if "data" in data and "users" in data["data"]:
                for user_data in data["data"]["users"]:
                    try:
                        users.append(TwitterUser.model_validate(user_data))
                    except Exception as e:
                        logger.warning(f"Failed to parse list member: {e}")

            next_cursor = data.get("data", {}).get("cursor")
            return users, next_cursor

        except httpx.HTTPStatusError as e:
            logger.error(f"HTTP error fetching list members: {e.response.status_code}")
            return [], None
        except Exception as e:
            logger.error(f"Error fetching list members: {e}")
            return [], None

    async def get_list_members_all(
        self,
        list_id: str,
        max_members: int = 500,
    ) -> list[TwitterUser]:
        """
        Get all members of a Twitter list (paginated).

        Args:
            list_id: Twitter list ID
            max_members: Maximum members to fetch

        Returns:
            List of TwitterUser objects
        """
        all_users: list[TwitterUser] = []
        cursor: str | None = None

        while len(all_users) < max_members:
            users, cursor = await self.get_list_members(
                list_id=list_id,
                cursor=cursor,
            )

            if not users:
                break

            all_users.extend(users)
            logger.info(f"Fetched {len(all_users)} list members...")

            if not cursor:
                break

        return all_users[:max_members]


# =============================================================================
# Convenience Functions
# =============================================================================


async def fetch_competitor_tweets(
    username: str,
    max_tweets: int = 200,
    api_key: str | None = None,
) -> list[Tweet]:
    """
    Convenience function to fetch competitor tweets.

    Args:
        username: Twitter handle
        max_tweets: Maximum tweets to fetch
        api_key: Optional API key override

    Returns:
        List of Tweet objects
    """
    async with TwitterAPIClient(api_key=api_key) as client:
        return await client.get_user_tweets_all(
            username=username,
            max_tweets=max_tweets,
            include_replies=False,
        )
