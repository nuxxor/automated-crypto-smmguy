"""
Reply Guy Module - Crypto Twitter Reply Suggestion System

Monitors VIP accounts, scores tweets, generates reply suggestions.
Customer manually posts the replies - no auto-posting.

Flow:
    1. Monitor VIP accounts for new tweets
    2. Score tweets (engagement velocity, author influence, freshness)
    3. Generate reply suggestion with fine-tuned Qwen 32B
    4. QA check (no emoji, no AI-tells)
    5. Present to customer for approval
    6. Customer posts manually

Usage:
    # Quick start - on-demand monitoring
    from src.reply_guy import run_reply_guy
    import asyncio

    asyncio.run(run_reply_guy())

    # Or with options
    asyncio.run(run_reply_guy(tier_1_only=True))  # Quick test mode
"""

from .models import (
    ReplyCandidate,
    ReplySuggestion,
    VIPAccount,
    VIPTier,
    TweetCategory,
    QAResult,
    ReplyGuyConfig,
    MonitoringStats,
)
from .scorer import TweetScorer
from .generator import ReplyGenerator
from .qa import ReplyQA
from .monitor import VIPMonitor
from .orchestrator import ReplyGuyPipeline, get_suggestions
from .vip_discovery import (
    VIPDiscovery,
    DiscoveredAccount,
    discover_vips,
    quick_discover,
)
from .session import (
    ReplyGuySession,
    SessionConfig,
    SessionState,
    SessionStats,
)
from .batch_poller import (
    BatchPoller,
    TieredPollerManager,
    FreshTweet,
)
from .runner import (
    ReplyGuyRunner,
    run_reply_guy,
)

__all__ = [
    # Models
    "ReplyCandidate",
    "ReplySuggestion",
    "VIPAccount",
    "VIPTier",
    "TweetCategory",
    "QAResult",
    "ReplyGuyConfig",
    "MonitoringStats",
    # Components
    "TweetScorer",
    "ReplyGenerator",
    "ReplyQA",
    "VIPMonitor",
    # Main pipeline (legacy)
    "ReplyGuyPipeline",
    "get_suggestions",
    # VIP Discovery
    "VIPDiscovery",
    "DiscoveredAccount",
    "discover_vips",
    "quick_discover",
    # On-Demand Session (NEW)
    "ReplyGuySession",
    "SessionConfig",
    "SessionState",
    "SessionStats",
    "BatchPoller",
    "TieredPollerManager",
    "FreshTweet",
    "ReplyGuyRunner",
    "run_reply_guy",
]

__version__ = "2.0.0"
