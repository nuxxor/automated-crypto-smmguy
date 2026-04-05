"""
SQLAlchemy Models for SMM Database

Tables:
- accounts: Multi-tenant account management
- twitter_sessions: Encrypted login credentials + proxy (for write ops)
- style_profiles: Per-account style guides
- blacklists: Global + per-account content filters
- competitors: Accounts to monitor
- competitor_tweets: Collected tweets for analysis
- generated_tweets: AI-generated content + approval workflow
- generation_feedback: Human edit tracking for improvement
"""

from datetime import datetime
from typing import Any
import uuid

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, relationship


class Base(DeclarativeBase):
    """Base class for all models."""

    pass


# =============================================================================
# Account Management
# =============================================================================


class Account(Base):
    """
    Multi-tenant account management.

    Each account represents a Twitter project/brand to manage.
    """

    __tablename__ = "accounts"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    twitter_handle = Column(String(50), nullable=False)
    project_name = Column(String(100))
    project_type = Column(String(50))  # exchange, l1, defi, infrastructure
    mode = Column(String(20), default="manual")  # manual, semi_auto, full_auto
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Relationships
    twitter_session = relationship("TwitterSession", back_populates="account", uselist=False)
    style_profile = relationship("StyleProfile", back_populates="account", uselist=False)
    blacklists = relationship("Blacklist", back_populates="account")
    competitors = relationship("Competitor", back_populates="account")
    generated_tweets = relationship("GeneratedTweet", back_populates="account")


class TwitterSession(Base):
    """
    Twitter login credentials + proxy management.

    ENCRYPTED: password and totp_secret are encrypted with age/libsodium.
    Required for write operations (posting tweets).
    """

    __tablename__ = "twitter_sessions"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    account_id = Column(
        UUID(as_uuid=True), ForeignKey("accounts.id", ondelete="CASCADE"), unique=True
    )
    username = Column(String(100), nullable=False)
    email = Column(String(255), nullable=False)
    encrypted_password = Column(LargeBinary, nullable=False)  # age/libsodium encrypted
    encrypted_totp_secret = Column(LargeBinary)  # age/libsodium encrypted (optional)
    proxy_url = Column(Text, nullable=False)  # residential proxy URL
    login_cookie = Column(Text)  # cached cookie from login
    cookie_valid = Column(Boolean, default=False)
    last_login_at = Column(DateTime)
    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    account = relationship("Account", back_populates="twitter_session")


# =============================================================================
# Style & Content Configuration
# =============================================================================


class StyleProfile(Base):
    """
    Per-account style configuration.

    Stores extracted style guide, few-shot examples, and custom rules.
    """

    __tablename__ = "style_profiles"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    account_id = Column(
        UUID(as_uuid=True), ForeignKey("accounts.id", ondelete="CASCADE"), unique=True
    )
    style_guide = Column(JSONB, nullable=False, default=dict)  # StyleExtractor output
    few_shot_examples = Column(JSONB, default=list)  # Top performing tweets
    custom_rules = Column(JSONB, default=dict)  # Manual overrides
    last_updated = Column(DateTime, default=datetime.utcnow)

    # Relationships
    account = relationship("Account", back_populates="style_profile")


class Blacklist(Base):
    """
    Global and per-account content blacklists.

    account_id = NULL means global blacklist.
    """

    __tablename__ = "blacklists"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    account_id = Column(UUID(as_uuid=True), ForeignKey("accounts.id", ondelete="CASCADE"))
    type = Column(String(20), nullable=False)  # emoji, phrase, word, pattern
    value = Column(Text, nullable=False)
    reason = Column(String(200))
    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    account = relationship("Account", back_populates="blacklists")


# =============================================================================
# Competitor Monitoring
# =============================================================================


class Competitor(Base):
    """
    Competitor accounts to monitor.

    Each account can track multiple competitors for style analysis.
    """

    __tablename__ = "competitors"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    account_id = Column(UUID(as_uuid=True), ForeignKey("accounts.id", ondelete="CASCADE"))
    twitter_handle = Column(String(50), nullable=False)
    twitter_user_id = Column(String(50))
    category = Column(String(50))  # direct_competitor, industry_leader, reference
    last_fetched = Column(DateTime)
    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    account = relationship("Account", back_populates="competitors")
    tweets = relationship("CompetitorTweet", back_populates="competitor")

    __table_args__ = (UniqueConstraint("account_id", "twitter_handle"),)


class CompetitorTweet(Base):
    """
    Collected competitor tweets for analysis.

    Stores full tweet data + engagement metrics + analysis results.
    """

    __tablename__ = "competitor_tweets"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    competitor_id = Column(UUID(as_uuid=True), ForeignKey("competitors.id", ondelete="CASCADE"))
    tweet_id = Column(String(50), nullable=False)
    content = Column(Text, nullable=False)
    raw_json = Column(JSONB)  # Full API response for future use
    posted_at = Column(DateTime)
    likes = Column(Integer, default=0)
    retweets = Column(Integer, default=0)
    replies = Column(Integer, default=0)
    quotes = Column(Integer, default=0)
    impressions = Column(Integer)
    engagement_rate = Column(Float)
    analyzed = Column(Boolean, default=False)
    analysis_result = Column(JSONB)  # StyleExtractor output for this tweet
    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    competitor = relationship("Competitor", back_populates="tweets")

    __table_args__ = (
        UniqueConstraint("competitor_id", "tweet_id"),
        Index("idx_competitor_tweets_posted", "posted_at", postgresql_using="btree"),
        Index("idx_competitor_tweets_er", "engagement_rate", postgresql_using="btree"),
    )


# =============================================================================
# Content Generation
# =============================================================================


class GeneratedTweet(Base):
    """
    AI-generated tweets with approval workflow.

    Tracks generation metadata, validation scores, and publishing status.
    """

    __tablename__ = "generated_tweets"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    account_id = Column(UUID(as_uuid=True), ForeignKey("accounts.id", ondelete="CASCADE"))
    content = Column(Text, nullable=False)
    content_type = Column(String(50))  # announcement, engagement, milestone, etc
    topic = Column(String(200))

    # Generation metadata
    prompt_used = Column(Text)
    model_used = Column(String(50))
    rag_context = Column(JSONB)
    generation_attempts = Column(Integer, default=1)

    # Validation scores
    ai_detection_score = Column(Float)  # Internal classifier score (0-1)
    style_score = Column(Float)
    blacklist_hits = Column(JSONB, default=list)
    validation_passed = Column(Boolean, default=False)

    # Status workflow
    status = Column(String(20), default="draft")  # draft, pending_review, approved, posted, rejected
    scheduled_for = Column(DateTime)
    posted_at = Column(DateTime)
    twitter_tweet_id = Column(String(50))

    # Performance (filled after posting)
    likes = Column(Integer)
    retweets = Column(Integer)
    replies = Column(Integer)
    impressions = Column(Integer)
    actual_engagement_rate = Column(Float)

    # Audit
    created_at = Column(DateTime, default=datetime.utcnow)
    reviewed_by = Column(String(100))
    edited_content = Column(Text)  # If human edited before posting
    rejection_reason = Column(Text)

    # Relationships
    account = relationship("Account", back_populates="generated_tweets")
    feedback = relationship("GenerationFeedback", back_populates="tweet")

    __table_args__ = (
        Index("idx_generated_tweets_status", "status"),
        Index("idx_generated_tweets_account", "account_id", "created_at"),
    )


class GenerationFeedback(Base):
    """
    Feedback loop data for continuous improvement.

    Tracks human edits, performance data, and style drift.
    """

    __tablename__ = "generation_feedback"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    tweet_id = Column(UUID(as_uuid=True), ForeignKey("generated_tweets.id", ondelete="CASCADE"))
    feedback_type = Column(String(50))  # human_edit, performance, style_drift
    original_content = Column(Text)
    final_content = Column(Text)
    changes_made = Column(JSONB)  # Diff analysis
    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    tweet = relationship("GeneratedTweet", back_populates="feedback")


# =============================================================================
# Helper Functions
# =============================================================================


def tweet_to_competitor_tweet(
    competitor_id: uuid.UUID,
    tweet_data: dict[str, Any],
) -> CompetitorTweet:
    """
    Convert Twitter API response to CompetitorTweet model.

    Args:
        competitor_id: UUID of the Competitor record
        tweet_data: Raw tweet data from API

    Returns:
        CompetitorTweet instance (not committed)
    """
    posted_at = None
    if "createdAt" in tweet_data:
        try:
            posted_at = datetime.fromisoformat(
                tweet_data["createdAt"].replace("Z", "+00:00")
            )
        except (ValueError, TypeError):
            pass

    # Calculate engagement rate if views available
    views = tweet_data.get("viewCount", 0) or 0
    engagement_rate = None
    if views > 0:
        total_engagement = (
            (tweet_data.get("likeCount", 0) or 0)
            + (tweet_data.get("retweetCount", 0) or 0)
            + (tweet_data.get("replyCount", 0) or 0)
            + (tweet_data.get("quoteCount", 0) or 0)
        )
        engagement_rate = total_engagement / views

    return CompetitorTweet(
        competitor_id=competitor_id,
        tweet_id=tweet_data.get("id", ""),
        content=tweet_data.get("text", ""),
        raw_json=tweet_data,
        posted_at=posted_at,
        likes=tweet_data.get("likeCount", 0) or 0,
        retweets=tweet_data.get("retweetCount", 0) or 0,
        replies=tweet_data.get("replyCount", 0) or 0,
        quotes=tweet_data.get("quoteCount", 0) or 0,
        impressions=views if views > 0 else None,
        engagement_rate=engagement_rate,
    )
