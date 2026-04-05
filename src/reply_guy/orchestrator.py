"""
Reply Guy Pipeline - Main orchestrator for the reply suggestion system.

Flow:
1. Monitor VIP accounts for new tweets
2. Score tweets for reply opportunity
3. Generate reply suggestions with fine-tuned model
4. Run QA checks
5. Present to customer for approval
6. Customer posts manually

This module does NOT auto-post. It only suggests replies for human approval.
"""

import asyncio
import logging
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

from src.api.twitter_client import TwitterAPIClient

from .models import (
    ReplyCandidate,
    ReplySuggestion,
    VIPAccount,
    ReplyGuyConfig,
    MonitoringStats,
)
from .monitor import VIPMonitor
from .scorer import TweetScorer
from .generator import ReplyGenerator
from .qa import ReplyQA

logger = logging.getLogger(__name__)


class ReplyGuyPipeline:
    """
    Main pipeline for the Reply Guy system.

    Usage:
        pipeline = ReplyGuyPipeline()
        pipeline.load_vip_list("vip_accounts.json")

        # Get suggestions (human must approve before posting)
        suggestions = await pipeline.get_suggestions(limit=5)

        for s in suggestions:
            print(f"Reply to @{s.candidate.author_username}:")
            print(f"  Tweet: {s.candidate.tweet_text[:100]}...")
            print(f"  Suggested: {s.reply_text}")

            # Customer reviews and approves
            if customer_approves:
                s.approve()
                # Customer posts manually
                s.mark_posted(tweet_id="...")
    """

    def __init__(
        self,
        config: Optional[ReplyGuyConfig] = None,
        twitter_client: Optional[TwitterAPIClient] = None,
        load_model: bool = True,
    ):
        """
        Initialize the Reply Guy pipeline.

        Args:
            config: Optional configuration
            twitter_client: Optional Twitter API client
            load_model: Whether to load the LLM model on init
        """
        self.config = config or ReplyGuyConfig()

        # Initialize components
        self.twitter_client = twitter_client
        self.scorer = TweetScorer()
        self.qa = ReplyQA(
            min_length=self.config.min_reply_length,
            max_length=self.config.max_reply_length,
            relevance_threshold=self.config.qa_relevance_threshold,
            naturalness_threshold=self.config.qa_naturalness_threshold,
            ai_detection_threshold=self.config.qa_ai_detection_threshold,
        )
        self.generator = ReplyGenerator(
            qa_checker=self.qa,
            use_local_model=load_model,
        )
        self.monitor = VIPMonitor(
            twitter_client=self.twitter_client,
            scorer=self.scorer,
            config=self.config,
        )

        # Track suggestions
        self._suggestions: dict[str, ReplySuggestion] = {}
        self._suggestion_history: list[ReplySuggestion] = []

        # Rate limiting
        self._replies_this_hour: list[datetime] = []
        self._replies_today: list[datetime] = []

    def load_vip_list(self, path: str | Path) -> int:
        """Load VIP accounts from JSON file."""
        return self.monitor.load_vip_list(path)

    def add_vip_account(self, account: VIPAccount):
        """Add a VIP account to monitor."""
        self.monitor.add_vip_account(account)

    async def get_suggestions(
        self,
        limit: int = 5,
        persona: Optional[str] = None,
        force_refresh: bool = False,
    ) -> list[ReplySuggestion]:
        """
        Get reply suggestions for the customer.

        This is the main method. It:
        1. Checks VIP accounts for new tweets
        2. Scores and filters candidates
        3. Generates reply suggestions
        4. Runs QA checks

        Args:
            limit: Maximum suggestions to return
            persona: Optional persona for reply style
            force_refresh: Force check accounts even if recently checked

        Returns:
            List of ReplySuggestion objects ready for customer review
        """
        # Check rate limits
        if not self._check_rate_limits():
            logger.warning("Rate limit reached, no new suggestions")
            return []

        # Get candidates from VIP accounts
        candidates = await self.monitor.check_all_accounts(
            max_tweets_per_account=10,
            max_concurrent=5,
        )

        if not candidates:
            logger.info("No candidates found")
            return []

        # Filter to top candidates above suggestion threshold
        top_candidates = [
            c for c in candidates
            if c.score >= self.config.min_score_for_suggestion
        ][:limit * 2]  # Get extra in case some fail QA

        if not top_candidates:
            logger.info("No candidates above suggestion threshold")
            return []

        # Generate suggestions
        suggestions = []
        for candidate in top_candidates:
            if len(suggestions) >= limit:
                break

            # Check if we already suggested for this tweet
            if any(s.candidate.tweet_id == candidate.tweet_id for s in suggestions):
                continue

            try:
                suggestion = await self._generate_suggestion(
                    candidate=candidate,
                    persona=persona,
                )
                if suggestion and suggestion.qa_result.passed:
                    suggestions.append(suggestion)
                    self._suggestions[suggestion.id] = suggestion
            except Exception as e:
                logger.error(f"Failed to generate suggestion for {candidate.tweet_id}: {e}")

        logger.info(f"Generated {len(suggestions)} suggestions")
        return suggestions

    async def _generate_suggestion(
        self,
        candidate: ReplyCandidate,
        persona: Optional[str] = None,
    ) -> Optional[ReplySuggestion]:
        """Generate a single suggestion for a candidate."""
        # Get thread context if available
        if candidate.is_thread_start:
            thread_tweets = await self.monitor.get_thread_context(candidate.tweet_id)
            candidate.thread_tweets = thread_tweets

        # Generate reply
        reply_text, qa_result, alternatives = await self.generator.generate(
            candidate=candidate,
            persona=persona,
            run_qa=True,
            auto_regenerate=True,
        )

        # Create suggestion
        suggestion = ReplySuggestion(
            id=str(uuid.uuid4()),
            candidate=candidate,
            reply_text=reply_text,
            qa_result=qa_result,
            alternatives=alternatives,
        )

        return suggestion

    async def regenerate_suggestion(
        self,
        suggestion_id: str,
        persona: Optional[str] = None,
    ) -> Optional[ReplySuggestion]:
        """
        Regenerate a suggestion that was rejected.

        Args:
            suggestion_id: ID of the suggestion to regenerate
            persona: Optional different persona

        Returns:
            New ReplySuggestion or None
        """
        old_suggestion = self._suggestions.get(suggestion_id)
        if not old_suggestion:
            logger.warning(f"Suggestion not found: {suggestion_id}")
            return None

        new_suggestion = await self._generate_suggestion(
            candidate=old_suggestion.candidate,
            persona=persona,
        )

        if new_suggestion:
            self._suggestions[new_suggestion.id] = new_suggestion
            # Keep old suggestion in history
            self._suggestion_history.append(old_suggestion)

        return new_suggestion

    def approve_suggestion(
        self,
        suggestion_id: str,
        edited_text: Optional[str] = None,
    ) -> bool:
        """
        Approve a suggestion for posting.

        Args:
            suggestion_id: ID of the suggestion
            edited_text: Optional edited reply text

        Returns:
            True if approved successfully
        """
        suggestion = self._suggestions.get(suggestion_id)
        if not suggestion:
            logger.warning(f"Suggestion not found: {suggestion_id}")
            return False

        suggestion.approve()
        if edited_text:
            suggestion.edited_text = edited_text

        # Update rate limiting
        now = datetime.utcnow()
        self._replies_this_hour.append(now)
        self._replies_today.append(now)

        # Update VIP account reply count
        vip = self.monitor.get_vip_account(suggestion.candidate.author_username)
        if vip:
            vip.reply_count_today += 1

        # Update stats
        self.monitor.stats.replies_approved += 1

        return True

    def reject_suggestion(
        self,
        suggestion_id: str,
        reason: Optional[str] = None,
    ) -> bool:
        """
        Reject a suggestion.

        Args:
            suggestion_id: ID of the suggestion
            reason: Optional rejection reason

        Returns:
            True if rejected successfully
        """
        suggestion = self._suggestions.get(suggestion_id)
        if not suggestion:
            logger.warning(f"Suggestion not found: {suggestion_id}")
            return False

        suggestion.reject(reason)
        self._suggestion_history.append(suggestion)
        self.monitor.stats.replies_rejected += 1

        return True

    def mark_posted(
        self,
        suggestion_id: str,
        tweet_id: Optional[str] = None,
    ) -> bool:
        """
        Mark a suggestion as posted by the customer.

        Args:
            suggestion_id: ID of the suggestion
            tweet_id: Optional ID of the posted tweet

        Returns:
            True if marked successfully
        """
        suggestion = self._suggestions.get(suggestion_id)
        if not suggestion:
            logger.warning(f"Suggestion not found: {suggestion_id}")
            return False

        if suggestion.status != "approved":
            logger.warning(f"Suggestion not approved: {suggestion_id}")
            return False

        suggestion.mark_posted(tweet_id)
        self._suggestion_history.append(suggestion)
        del self._suggestions[suggestion_id]

        self.monitor.stats.replies_posted += 1
        self.monitor.stats.replies_generated += 1

        return True

    def _check_rate_limits(self) -> bool:
        """Check if we're within rate limits."""
        now = datetime.utcnow()

        # Clean up old entries
        hour_ago = now.timestamp() - 3600
        day_ago = now.timestamp() - 86400

        self._replies_this_hour = [
            t for t in self._replies_this_hour
            if t.timestamp() > hour_ago
        ]
        self._replies_today = [
            t for t in self._replies_today
            if t.timestamp() > day_ago
        ]

        # Check limits
        if len(self._replies_this_hour) >= self.config.max_replies_per_hour:
            logger.warning("Hourly rate limit reached")
            return False

        if len(self._replies_today) >= self.config.max_replies_per_day:
            logger.warning("Daily rate limit reached")
            return False

        return True

    def get_pending_suggestions(self) -> list[ReplySuggestion]:
        """Get all pending suggestions."""
        return [
            s for s in self._suggestions.values()
            if s.status == "pending"
        ]

    def get_approved_suggestions(self) -> list[ReplySuggestion]:
        """Get all approved but not yet posted suggestions."""
        return [
            s for s in self._suggestions.values()
            if s.status == "approved"
        ]

    def get_suggestion(self, suggestion_id: str) -> Optional[ReplySuggestion]:
        """Get a specific suggestion by ID."""
        return self._suggestions.get(suggestion_id)

    def get_stats(self) -> MonitoringStats:
        """Get monitoring and generation stats."""
        return self.monitor.get_stats()

    def reset_daily_limits(self):
        """Reset daily limits (call at midnight)."""
        self._replies_today = []
        self.monitor.reset_daily_counts()

    async def close(self):
        """Clean up resources."""
        if self.twitter_client:
            await self.twitter_client.close()


# Convenience function for simple usage
async def get_suggestions(
    vip_list_path: str,
    limit: int = 5,
    persona: Optional[str] = None,
) -> list[ReplySuggestion]:
    """
    Convenience function to get reply suggestions.

    Args:
        vip_list_path: Path to VIP accounts JSON
        limit: Max suggestions to return
        persona: Optional persona

    Returns:
        List of ReplySuggestion objects
    """
    pipeline = ReplyGuyPipeline(load_model=True)
    pipeline.load_vip_list(vip_list_path)

    try:
        return await pipeline.get_suggestions(limit=limit, persona=persona)
    finally:
        await pipeline.close()
