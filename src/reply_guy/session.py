"""
Reply Guy Session Management

Handles session lifecycle: start, stop, state tracking.
On-demand activation - only runs when user triggers it.
"""

import asyncio
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Optional, Callable, Any

logger = logging.getLogger(__name__)


class SessionState(Enum):
    """Session states."""
    IDLE = "idle"
    STARTING = "starting"
    RUNNING = "running"
    STOPPING = "stopping"
    STOPPED = "stopped"


@dataclass
class SessionStats:
    """Statistics for current session."""
    started_at: datetime = field(default_factory=datetime.now)
    tweets_found: int = 0
    tweets_processed: int = 0
    replies_generated: int = 0
    replies_skipped: int = 0
    api_calls: int = 0

    # Best opportunity tracking
    best_tweet_score: float = 0.0
    best_tweet_author: str = ""
    best_tweet_id: str = ""

    @property
    def duration_seconds(self) -> int:
        """Session duration in seconds."""
        return int((datetime.now() - self.started_at).total_seconds())

    @property
    def duration_formatted(self) -> str:
        """Human-readable duration."""
        total = self.duration_seconds
        hours, remainder = divmod(total, 3600)
        minutes, seconds = divmod(remainder, 60)

        if hours > 0:
            return f"{hours}h {minutes}m {seconds}s"
        elif minutes > 0:
            return f"{minutes}m {seconds}s"
        else:
            return f"{seconds}s"

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "started_at": self.started_at.isoformat(),
            "duration_seconds": self.duration_seconds,
            "tweets_found": self.tweets_found,
            "tweets_processed": self.tweets_processed,
            "replies_generated": self.replies_generated,
            "replies_skipped": self.replies_skipped,
            "api_calls": self.api_calls,
            "best_tweet_score": self.best_tweet_score,
            "best_tweet_author": self.best_tweet_author,
        }


@dataclass
class SessionConfig:
    """Session configuration."""
    # Tier configuration
    tier_1_enabled: bool = True
    tier_2_enabled: bool = True
    tier_3_enabled: bool = True

    # Polling intervals (seconds)
    tier_1_interval: int = 120   # 2 minutes
    tier_2_interval: int = 300   # 5 minutes
    tier_3_interval: int = 900   # 15 minutes

    # Filtering
    keywords: list[str] = field(default_factory=list)
    min_score: float = 0.5
    max_tweet_age_minutes: int = 60

    # Limits
    max_replies_per_author_per_session: int = 2

    @classmethod
    def tier_1_only(cls) -> "SessionConfig":
        """Config for Tier 1 only (quick test mode)."""
        return cls(
            tier_1_enabled=True,
            tier_2_enabled=False,
            tier_3_enabled=False,
        )

    @classmethod
    def fast_mode(cls) -> "SessionConfig":
        """Config for faster polling (more expensive)."""
        return cls(
            tier_1_interval=60,   # 1 minute
            tier_2_interval=180,  # 3 minutes
            tier_3_interval=600,  # 10 minutes
        )


class ReplyGuySession:
    """
    Manages a Reply Guy monitoring session.

    On-demand activation - starts when user triggers, stops on command.
    """

    def __init__(
        self,
        config: Optional[SessionConfig] = None,
        vip_list_path: str = "data/vip_accounts.json",
    ):
        self.config = config or SessionConfig()
        self.vip_list_path = Path(vip_list_path)

        self.state = SessionState.IDLE
        self.stats = SessionStats()

        # VIP accounts by tier
        self.tier_1_accounts: list[dict] = []
        self.tier_2_accounts: list[dict] = []
        self.tier_3_accounts: list[dict] = []

        # Seen tweets (deduplication)
        self._seen_tweet_ids: set[str] = set()

        # Reply tracking per author
        self._replies_per_author: dict[str, int] = {}

        # Async tasks
        self._polling_tasks: list[asyncio.Task] = []
        self._stop_event = asyncio.Event()

        # Callbacks
        self._on_new_opportunity: Optional[Callable] = None
        self._on_stats_update: Optional[Callable] = None

    def set_opportunity_callback(self, callback: Callable):
        """Set callback for new opportunities."""
        self._on_new_opportunity = callback

    def set_stats_callback(self, callback: Callable):
        """Set callback for stats updates."""
        self._on_stats_update = callback

    def load_vip_list(self) -> int:
        """Load VIP accounts from JSON file."""
        if not self.vip_list_path.exists():
            logger.error(f"VIP list not found: {self.vip_list_path}")
            return 0

        with open(self.vip_list_path, "r", encoding="utf-8") as f:
            accounts = json.load(f)

        # Split by tier
        self.tier_1_accounts = [a for a in accounts if a.get("tier") == "tier_1"]
        self.tier_2_accounts = [a for a in accounts if a.get("tier") == "tier_2"]
        self.tier_3_accounts = [a for a in accounts if a.get("tier") == "tier_3"]

        total = len(self.tier_1_accounts) + len(self.tier_2_accounts) + len(self.tier_3_accounts)

        logger.info(
            f"Loaded {total} VIP accounts: "
            f"Tier1={len(self.tier_1_accounts)}, "
            f"Tier2={len(self.tier_2_accounts)}, "
            f"Tier3={len(self.tier_3_accounts)}"
        )

        return total

    def is_tweet_seen(self, tweet_id: str) -> bool:
        """Check if tweet was already processed."""
        return tweet_id in self._seen_tweet_ids

    def mark_tweet_seen(self, tweet_id: str):
        """Mark tweet as processed."""
        self._seen_tweet_ids.add(tweet_id)
        self.stats.tweets_found += 1

    def can_reply_to_author(self, username: str) -> bool:
        """Check if we can reply to this author (rate limiting)."""
        count = self._replies_per_author.get(username.lower(), 0)
        return count < self.config.max_replies_per_author_per_session

    def record_reply(self, username: str):
        """Record a reply to an author."""
        key = username.lower()
        self._replies_per_author[key] = self._replies_per_author.get(key, 0) + 1
        self.stats.replies_generated += 1

    def record_skip(self):
        """Record a skipped reply."""
        self.stats.replies_skipped += 1

    def record_api_call(self, count: int = 1):
        """Record API calls made."""
        self.stats.api_calls += count

    def update_best_tweet(self, tweet_id: str, author: str, score: float):
        """Update best tweet if this one is better."""
        if score > self.stats.best_tweet_score:
            self.stats.best_tweet_score = score
            self.stats.best_tweet_author = author
            self.stats.best_tweet_id = tweet_id

    async def start(self):
        """Start the monitoring session."""
        if self.state != SessionState.IDLE:
            logger.warning(f"Cannot start session in state: {self.state}")
            return

        self.state = SessionState.STARTING
        self.stats = SessionStats()
        self._seen_tweet_ids.clear()
        self._replies_per_author.clear()
        self._stop_event.clear()

        # Load VIP list
        total = self.load_vip_list()
        if total == 0:
            logger.error("No VIP accounts loaded, cannot start")
            self.state = SessionState.IDLE
            return

        self.state = SessionState.RUNNING
        logger.info("Reply Guy session started")

    async def stop(self):
        """Stop the monitoring session."""
        if self.state != SessionState.RUNNING:
            logger.warning(f"Cannot stop session in state: {self.state}")
            return

        self.state = SessionState.STOPPING
        self._stop_event.set()

        # Cancel polling tasks
        for task in self._polling_tasks:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

        self._polling_tasks.clear()
        self.state = SessionState.STOPPED

        logger.info(
            f"Reply Guy session stopped. "
            f"Duration: {self.stats.duration_formatted}, "
            f"Replies: {self.stats.replies_generated}"
        )

    def get_summary(self) -> dict:
        """Get session summary."""
        return {
            "state": self.state.value,
            "duration": self.stats.duration_formatted,
            "stats": self.stats.to_dict(),
            "accounts": {
                "tier_1": len(self.tier_1_accounts),
                "tier_2": len(self.tier_2_accounts),
                "tier_3": len(self.tier_3_accounts),
            }
        }

    def should_stop(self) -> bool:
        """Check if session should stop."""
        return self._stop_event.is_set()

    def get_tier_accounts(self, tier: int) -> list[dict]:
        """Get accounts for a specific tier."""
        if tier == 1:
            return self.tier_1_accounts if self.config.tier_1_enabled else []
        elif tier == 2:
            return self.tier_2_accounts if self.config.tier_2_enabled else []
        elif tier == 3:
            return self.tier_3_accounts if self.config.tier_3_enabled else []
        return []

    def get_tier_interval(self, tier: int) -> int:
        """Get polling interval for a tier (seconds)."""
        if tier == 1:
            return self.config.tier_1_interval
        elif tier == 2:
            return self.config.tier_2_interval
        elif tier == 3:
            return self.config.tier_3_interval
        return 300  # Default 5 minutes
