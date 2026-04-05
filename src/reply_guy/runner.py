"""
Reply Guy Runner - Main orchestration for on-demand sessions.

Ties together: Session, Batch Poller, Scorer, Generator, QA, UI
"""

import asyncio
import logging
import signal
import sys
from datetime import datetime
from typing import Optional

from .session import ReplyGuySession, SessionConfig, SessionState
from .batch_poller import TieredPollerManager, FreshTweet
from .scorer import TweetScorer
from .generator import ReplyGenerator
from .qa import ReplyQA
from .cli_ui import ReplyGuyUI

logger = logging.getLogger(__name__)


class ReplyGuyRunner:
    """
    Main runner for Reply Guy sessions.

    On-demand activation: starts when user triggers, stops on Ctrl+C.
    """

    def __init__(
        self,
        config: Optional[SessionConfig] = None,
        vip_list_path: str = "data/vip_accounts.json",
    ):
        self.config = config or SessionConfig()
        self.vip_list_path = vip_list_path

        # Core components
        self.session: Optional[ReplyGuySession] = None
        self.poller_manager: Optional[TieredPollerManager] = None
        self.scorer = TweetScorer()
        self.generator = ReplyGenerator()
        self.qa = ReplyQA()
        self.ui: Optional[ReplyGuyUI] = None

        # State
        self._running = False
        self._opportunity_count = 0

        # Current reply for user action
        self._current_reply: Optional[str] = None
        self._current_tweet_url: Optional[str] = None

    async def start(self):
        """Start the Reply Guy session."""
        # Create session
        self.session = ReplyGuySession(
            config=self.config,
            vip_list_path=self.vip_list_path,
        )

        # Create UI
        self.ui = ReplyGuyUI(self.session)

        # Start session
        await self.session.start()

        if self.session.state != SessionState.RUNNING:
            self.ui.print_error("Failed to start session")
            return

        # Print header
        self.ui.print_header()

        # Print startup info
        tier_counts = {
            "tier_1": len(self.session.tier_1_accounts),
            "tier_2": len(self.session.tier_2_accounts),
            "tier_3": len(self.session.tier_3_accounts),
        }
        self.ui.print_startup(tier_counts)

        # Create poller manager
        self.poller_manager = TieredPollerManager(self.session)

        # Set up signal handlers
        self._setup_signal_handlers()

        self._running = True

        try:
            # Start polling with callback
            await self.poller_manager.start(self._on_fresh_tweet)

            # Main loop - handle user input and status updates
            await self._main_loop()

        except asyncio.CancelledError:
            pass
        finally:
            await self.stop()

    async def stop(self):
        """Stop the session."""
        self._running = False

        if self.poller_manager:
            await self.poller_manager.stop()

        if self.session:
            await self.session.stop()

            # Print summary
            if self.ui:
                self.ui.print_session_end({
                    "duration": self.session.stats.duration_formatted,
                    "tweets_found": self.session.stats.tweets_found,
                    "replies_generated": self.session.stats.replies_generated,
                    "replies_skipped": self.session.stats.replies_skipped,
                    "best_tweet_author": self.session.stats.best_tweet_author,
                    "best_tweet_score": self.session.stats.best_tweet_score,
                })

    def _setup_signal_handlers(self):
        """Set up Ctrl+C handler."""
        def signal_handler(sig, frame):
            print("\n\nStopping Reply Guy...")
            self._running = False

        signal.signal(signal.SIGINT, signal_handler)

    async def _main_loop(self):
        """Main loop for status updates and user input."""
        last_status_update = datetime.now()
        status_interval = 10  # seconds

        while self._running and not self.session.should_stop():
            try:
                # Check for user input (non-blocking)
                # Note: This is simplified - real implementation would use
                # proper async input handling

                # Update status periodically
                now = datetime.now()
                if (now - last_status_update).seconds >= status_interval:
                    self._print_status_update()
                    last_status_update = now

                await asyncio.sleep(0.5)

            except asyncio.CancelledError:
                break

    def _print_status_update(self):
        """Print periodic status update."""
        if not self.ui or not self.session:
            return

        stats = {
            "duration": self.session.stats.duration_formatted,
            "tweets_found": self.session.stats.tweets_found,
            "replies_generated": self.session.stats.replies_generated,
        }

        poll_status = self.poller_manager.get_poll_status() if self.poller_manager else {}

        self.ui.print_status_update(stats, poll_status)

    async def _on_fresh_tweet(self, fresh_tweet: FreshTweet):
        """Handle a fresh tweet from the poller."""
        tweet = fresh_tweet.tweet

        # Check if we can reply to this author
        if not self.session.can_reply_to_author(tweet.author_username):
            logger.debug(f"Skipping @{tweet.author_username} - reply limit reached")
            return

        # Score the tweet
        score = await self._score_tweet(fresh_tweet)

        if score < self.session.config.min_score:
            logger.debug(f"Skipping tweet {tweet.tweet_id} - score {score:.2f} below threshold")
            return

        # Update best tweet tracking
        self.session.update_best_tweet(
            tweet.tweet_id,
            tweet.author_username,
            score,
        )

        # Generate reply
        reply = await self._generate_reply(fresh_tweet)

        if not reply:
            logger.debug(f"Failed to generate reply for tweet {tweet.tweet_id}")
            return

        # QA check
        qa_result = self.qa.check(reply)

        if not qa_result.passed:
            logger.debug(f"Reply failed QA: {qa_result.issues}")
            # Try to fix or skip
            if qa_result.fixed_text:
                reply = qa_result.fixed_text
            else:
                return

        # Increment opportunity count
        self._opportunity_count += 1
        self.session.stats.tweets_processed += 1

        # Store current reply for copy action
        self._current_reply = reply
        self._current_tweet_url = f"https://twitter.com/{tweet.author_username}/status/{tweet.tweet_id}"

        # Show opportunity to user
        self.ui.print_opportunity(
            fresh_tweet=fresh_tweet,
            score=score,
            suggested_reply=reply,
            opportunity_num=self._opportunity_count,
        )

        # For now, auto-record (in real implementation, wait for user action)
        # self.session.record_reply(tweet.author_username)

    async def _score_tweet(self, fresh_tweet: FreshTweet) -> float:
        """Score a tweet for reply opportunity."""
        tweet = fresh_tweet.tweet

        # Base score from engagement
        engagement_score = self.scorer.calculate_engagement_score(
            likes=tweet.likes,
            retweets=tweet.retweets,
            replies=tweet.replies,
            followers=fresh_tweet.author_followers,
        )

        # Tier multiplier
        tier_multipliers = {1: 1.5, 2: 1.2, 3: 1.0}
        tier_mult = tier_multipliers.get(fresh_tweet.author_tier, 1.0)

        # Freshness bonus (newer = better)
        freshness_score = self.scorer.calculate_freshness_score(tweet.created_at)

        # Combine scores
        final_score = (
            engagement_score * 0.4 +
            freshness_score * 0.3 +
            tier_mult * 0.3
        )

        return min(1.0, final_score)

    async def _generate_reply(self, fresh_tweet: FreshTweet) -> Optional[str]:
        """Generate a reply for a tweet."""
        tweet = fresh_tweet.tweet

        try:
            reply = await self.generator.generate_simple(
                tweet_text=tweet.text,
                author_username=tweet.author_username,
                author_bio="",  # Could fetch if needed
                context={
                    "tier": fresh_tweet.author_tier,
                    "followers": fresh_tweet.author_followers,
                    "engagement": {
                        "likes": tweet.likes,
                        "retweets": tweet.retweets,
                        "replies": tweet.replies,
                    },
                },
            )
            return reply
        except Exception as e:
            logger.error(f"Error generating reply: {e}")
            return None


async def run_reply_guy(
    tier_1_only: bool = False,
    fast_mode: bool = False,
    keywords: Optional[list[str]] = None,
    vip_list_path: str = "data/vip_accounts.json",
):
    """
    Convenience function to run Reply Guy.

    Args:
        tier_1_only: Only monitor Tier 1 accounts (quick test)
        fast_mode: Use faster polling intervals
        keywords: Filter for specific keywords
        vip_list_path: Path to VIP accounts JSON
    """
    # Build config
    if tier_1_only:
        config = SessionConfig.tier_1_only()
    elif fast_mode:
        config = SessionConfig.fast_mode()
    else:
        config = SessionConfig()

    if keywords:
        config.keywords = keywords

    # Create and start runner
    runner = ReplyGuyRunner(
        config=config,
        vip_list_path=vip_list_path,
    )

    await runner.start()


# CLI entry point
def main():
    """CLI entry point."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Reply Guy - Smart Twitter reply suggestions",
    )

    parser.add_argument(
        "--tier-1-only",
        action="store_true",
        help="Only monitor Tier 1 accounts (quick test mode)",
    )

    parser.add_argument(
        "--fast",
        action="store_true",
        help="Use faster polling intervals",
    )

    parser.add_argument(
        "--keywords",
        type=str,
        help="Comma-separated keywords to filter tweets",
    )

    parser.add_argument(
        "--vip-list",
        type=str,
        default="data/vip_accounts.json",
        help="Path to VIP accounts JSON file",
    )

    args = parser.parse_args()

    keywords = None
    if args.keywords:
        keywords = [k.strip() for k in args.keywords.split(",")]

    asyncio.run(run_reply_guy(
        tier_1_only=args.tier_1_only,
        fast_mode=args.fast,
        keywords=keywords,
        vip_list_path=args.vip_list,
    ))


if __name__ == "__main__":
    main()
