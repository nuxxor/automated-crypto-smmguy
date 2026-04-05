"""
Reply Guy Models - Pydantic models for the reply suggestion system.

Key models:
- VIPAccount: Twitter account to monitor
- ReplyCandidate: Tweet that could be replied to
- ReplySuggestion: Generated reply with QA results
"""

from datetime import datetime, timezone
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field


def utc_now() -> datetime:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class VIPTier(str, Enum):
    """VIP account importance tiers."""
    TIER_1 = "tier_1"  # Highest priority (1M+ followers, major protocols)
    TIER_2 = "tier_2"  # High priority (100K-1M followers)
    TIER_3 = "tier_3"  # Medium priority (10K-100K followers)


class TweetCategory(str, Enum):
    """Tweet content categories for routing."""
    ANNOUNCEMENT = "announcement"      # Product launches, updates
    ALPHA = "alpha"                    # Trading insights, alpha leaks
    THREAD = "thread"                  # Educational threads
    MEME = "meme"                      # Memes, jokes
    QUESTION = "question"              # Questions from community
    NEWS = "news"                      # Industry news
    ENGAGEMENT_BAIT = "engagement_bait"  # "What's your favorite..." posts
    TECHNICAL = "technical"            # Technical discussions
    OTHER = "other"


class VIPAccount(BaseModel):
    """VIP Twitter account to monitor for reply opportunities."""

    username: str = Field(..., description="Twitter username without @")
    display_name: Optional[str] = Field(None, description="Display name")
    user_id: Optional[str] = Field(None, description="Twitter user ID")
    tier: VIPTier = Field(default=VIPTier.TIER_2)
    categories: list[TweetCategory] = Field(
        default_factory=lambda: [TweetCategory.ANNOUNCEMENT, TweetCategory.ALPHA]
    )
    follower_count: Optional[int] = Field(None, description="Follower count at last check")
    reply_count_today: int = Field(default=0, description="Replies sent today")
    max_replies_per_day: int = Field(default=2, description="Max replies to this account per day")
    last_checked: Optional[datetime] = Field(None)
    is_active: bool = Field(default=True, description="Whether to monitor this account")
    notes: Optional[str] = Field(None, description="Custom notes about this account")

    def can_reply(self) -> bool:
        """Check if we can still reply to this account today."""
        return self.reply_count_today < self.max_replies_per_day and self.is_active

    def reset_daily_count(self):
        """Reset daily reply count (call at midnight)."""
        self.reply_count_today = 0


class ReplyCandidate(BaseModel):
    """A tweet that is a candidate for reply.

    This represents a tweet from a VIP account that has been
    scored and is potentially worth replying to.
    """

    tweet_id: str = Field(..., description="Tweet ID")
    author_username: str = Field(..., description="Tweet author username")
    author_display_name: Optional[str] = Field(None)
    author_follower_count: Optional[int] = Field(None)
    author_tier: VIPTier = Field(default=VIPTier.TIER_2)

    tweet_text: str = Field(..., description="Full tweet text")
    tweet_url: str = Field(..., description="URL to the tweet")

    created_at: datetime = Field(..., description="When the tweet was posted")
    fetched_at: datetime = Field(default_factory=utc_now)

    # Engagement metrics at fetch time
    like_count: int = Field(default=0)
    retweet_count: int = Field(default=0)
    reply_count: int = Field(default=0)
    quote_count: int = Field(default=0)
    view_count: Optional[int] = Field(None)

    # Classification
    category: TweetCategory = Field(default=TweetCategory.OTHER)
    has_media: bool = Field(default=False)
    has_links: bool = Field(default=False)
    is_thread_start: bool = Field(default=False)
    is_retweet: bool = Field(default=False)
    is_quote_tweet: bool = Field(default=False)

    # Scoring
    score: float = Field(default=0.0, description="Calculated opportunity score 0-100")
    score_breakdown: dict = Field(
        default_factory=dict,
        description="Detailed score components"
    )

    # Thread context if available
    thread_tweets: list[str] = Field(
        default_factory=list,
        description="Other tweets in thread for context"
    )

    @property
    def age_minutes(self) -> float:
        """How old is this tweet in minutes."""
        created_at = self.created_at
        if created_at.tzinfo is None:
            created_at = created_at.replace(tzinfo=timezone.utc)
        return (utc_now() - created_at).total_seconds() / 60

    @property
    def engagement_velocity(self) -> float:
        """Engagement per minute since posting."""
        age = max(self.age_minutes, 1)
        total_engagement = self.like_count + self.retweet_count * 2 + self.reply_count * 3
        return total_engagement / age


class QAResult(BaseModel):
    """Quality assurance check result for a generated reply."""

    passed: bool = Field(..., description="Whether the reply passed QA")

    # Individual checks
    has_emoji: bool = Field(default=False)
    has_ai_tells: bool = Field(default=False)  # gm, ser, fam, wagmi, etc.
    has_exclamation: bool = Field(default=False)
    is_too_long: bool = Field(default=False)
    is_too_short: bool = Field(default=False)
    is_generic: bool = Field(default=False)  # "Great post!", "This is awesome"
    has_self_promotion: bool = Field(default=False)

    # Details
    detected_issues: list[str] = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list)

    # Scores
    relevance_score: float = Field(default=0.0, ge=0, le=1)
    naturalness_score: float = Field(default=0.0, ge=0, le=1)
    value_add_score: float = Field(default=0.0, ge=0, le=1)

    # Additional quality signals for UI (manual-post workflow)
    ai_score: Optional[float] = Field(default=None, ge=0, le=1, description="Internal AI-likeness score")
    ai_passed: Optional[bool] = Field(default=None, description="Whether AI score passed threshold")
    safety_passed: bool = Field(default=True, description="Rule-based safety filter passed")
    safety_category: Optional[str] = Field(default=None, description="Safety category if blocked")
    safety_reason: Optional[str] = Field(default=None, description="Safety reason if blocked")


class ReplySuggestion(BaseModel):
    """A generated reply suggestion ready for human approval.

    This is what gets presented to the customer:
    - The original tweet
    - The suggested reply
    - QA results
    - Approval status
    """

    id: str = Field(..., description="Unique suggestion ID")

    # The tweet to reply to
    candidate: ReplyCandidate

    # Generated reply
    reply_text: str = Field(..., description="Suggested reply text")
    reply_generated_at: datetime = Field(default_factory=utc_now)

    # QA results
    qa_result: QAResult

    # Alternative replies if main one rejected
    alternatives: list[str] = Field(
        default_factory=list,
        description="Alternative reply options"
    )

    # Approval workflow
    status: str = Field(
        default="pending",
        description="pending | approved | rejected | posted"
    )
    approved_at: Optional[datetime] = Field(None)
    rejected_at: Optional[datetime] = Field(None)
    rejection_reason: Optional[str] = Field(None)

    # If customer edited the reply
    edited_text: Optional[str] = Field(None, description="Customer's edited version")

    # After customer posts manually
    posted_at: Optional[datetime] = Field(None)
    posted_tweet_id: Optional[str] = Field(None, description="ID of posted reply tweet")

    def approve(self):
        """Mark as approved by customer."""
        self.status = "approved"
        self.approved_at = utc_now()

    def reject(self, reason: Optional[str] = None):
        """Mark as rejected by customer."""
        self.status = "rejected"
        self.rejected_at = utc_now()
        self.rejection_reason = reason

    def mark_posted(self, tweet_id: Optional[str] = None):
        """Mark as posted by customer."""
        self.status = "posted"
        self.posted_at = utc_now()
        self.posted_tweet_id = tweet_id

    @property
    def final_text(self) -> str:
        """Get the final reply text (edited or original)."""
        return self.edited_text or self.reply_text


class MonitoringStats(BaseModel):
    """Statistics for the monitoring system."""

    vip_accounts_active: int = Field(default=0)
    tweets_checked: int = Field(default=0)
    candidates_found: int = Field(default=0)
    replies_generated: int = Field(default=0)
    replies_approved: int = Field(default=0)
    replies_rejected: int = Field(default=0)
    replies_posted: int = Field(default=0)

    last_check_at: Optional[datetime] = Field(None)
    last_error: Optional[str] = Field(None)

    # Rate limiting
    api_calls_today: int = Field(default=0)
    api_calls_limit: int = Field(default=10000)


class ReplyGuyConfig(BaseModel):
    """Configuration for the Reply Guy system."""

    # Scoring thresholds
    min_score_for_candidate: float = Field(default=40.0, description="Min score to consider")
    min_score_for_suggestion: float = Field(default=60.0, description="Min score to suggest")

    # Tweet age limits
    max_tweet_age_minutes: int = Field(default=60, description="Don't reply to old tweets")
    min_tweet_age_minutes: int = Field(default=2, description="Let engagement build first")

    # Rate limiting
    max_replies_per_hour: int = Field(default=5)
    max_replies_per_day: int = Field(default=30)
    max_replies_per_author_per_day: int = Field(default=2)

    # Content rules
    max_reply_length: int = Field(default=280)
    min_reply_length: int = Field(default=20)

    # QA strictness
    qa_relevance_threshold: float = Field(default=0.6)
    qa_naturalness_threshold: float = Field(default=0.7)
    qa_ai_detection_threshold: float = Field(default=0.5)

    # Monitoring
    check_interval_seconds: int = Field(default=60)
    vip_list_path: Optional[str] = Field(None, description="Path to VIP list JSON")
