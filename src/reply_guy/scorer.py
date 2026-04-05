"""
Tweet Scorer - Scoring algorithm for reply opportunities.

Scoring components:
1. Engagement Velocity (30%) - Likes/RT/replies per minute
2. Author Influence (25%) - Follower count, VIP tier
3. Freshness (20%) - Prefer tweets 5-30 min old
4. Content Type (15%) - Announcements/alpha > memes
5. VIP Bonus (10%) - Extra points for tier 1 accounts
"""

import math
from datetime import datetime
from typing import Optional

from .models import (
    ReplyCandidate,
    TweetCategory,
    VIPAccount,
    VIPTier,
)


class TweetScorer:
    """Score tweets for reply opportunity value."""

    # Weight configuration
    WEIGHTS = {
        "engagement_velocity": 0.30,
        "author_influence": 0.25,
        "freshness": 0.20,
        "content_type": 0.15,
        "vip_bonus": 0.10,
    }

    # Freshness sweet spot (minutes)
    FRESHNESS_OPTIMAL_MIN = 5
    FRESHNESS_OPTIMAL_MAX = 30
    FRESHNESS_CUTOFF = 120  # 2 hours, after this score drops fast

    # Category scores (higher = better reply opportunity)
    CATEGORY_SCORES = {
        TweetCategory.ANNOUNCEMENT: 1.0,
        TweetCategory.ALPHA: 0.95,
        TweetCategory.QUESTION: 0.90,  # Questions invite replies
        TweetCategory.THREAD: 0.85,
        TweetCategory.TECHNICAL: 0.80,
        TweetCategory.NEWS: 0.70,
        TweetCategory.ENGAGEMENT_BAIT: 0.50,  # Too obvious
        TweetCategory.MEME: 0.40,
        TweetCategory.OTHER: 0.30,
    }

    # VIP tier bonuses
    VIP_TIER_SCORES = {
        VIPTier.TIER_1: 1.0,
        VIPTier.TIER_2: 0.7,
        VIPTier.TIER_3: 0.4,
    }

    def __init__(self):
        """Initialize the scorer."""
        pass

    def score(
        self,
        candidate: ReplyCandidate,
        vip_account: Optional[VIPAccount] = None,
    ) -> float:
        """
        Score a tweet for reply opportunity.

        Args:
            candidate: The tweet candidate to score
            vip_account: VIP account info if available

        Returns:
            Score from 0-100
        """
        breakdown = {}

        # 1. Engagement velocity score (0-100)
        velocity_score = self._score_engagement_velocity(candidate)
        breakdown["engagement_velocity"] = velocity_score

        # 2. Author influence score (0-100)
        influence_score = self._score_author_influence(candidate, vip_account)
        breakdown["author_influence"] = influence_score

        # 3. Freshness score (0-100)
        freshness_score = self._score_freshness(candidate)
        breakdown["freshness"] = freshness_score

        # 4. Content type score (0-100)
        content_score = self._score_content_type(candidate)
        breakdown["content_type"] = content_score

        # 5. VIP bonus (0-100)
        vip_score = self._score_vip_bonus(candidate, vip_account)
        breakdown["vip_bonus"] = vip_score

        # Weighted sum
        total = 0.0
        for component, weight in self.WEIGHTS.items():
            total += breakdown[component] * weight

        # Store breakdown in candidate
        candidate.score_breakdown = breakdown
        candidate.score = round(total, 2)

        return candidate.score

    def _score_engagement_velocity(self, candidate: ReplyCandidate) -> float:
        """
        Score based on engagement per minute.

        High velocity = tweet is gaining traction = good time to jump in.
        """
        velocity = candidate.engagement_velocity

        # Log scale to handle viral tweets
        # velocity of 1 eng/min = 50, 10 eng/min = 75, 100 eng/min = 100
        if velocity <= 0:
            return 0.0

        # Logarithmic scaling
        score = 25 * math.log10(velocity + 1) + 50
        return min(100.0, max(0.0, score))

    def _score_author_influence(
        self,
        candidate: ReplyCandidate,
        vip_account: Optional[VIPAccount] = None,
    ) -> float:
        """
        Score based on author's follower count.

        More followers = more visibility for our reply.
        """
        follower_count = candidate.author_follower_count or 0

        if vip_account and vip_account.follower_count:
            follower_count = vip_account.follower_count

        if follower_count <= 0:
            return 20.0  # Unknown, give base score

        # Log scale: 1K = 30, 10K = 50, 100K = 70, 1M = 90, 10M = 100
        score = 20 * math.log10(follower_count + 1)
        return min(100.0, max(0.0, score))

    def _score_freshness(self, candidate: ReplyCandidate) -> float:
        """
        Score based on tweet age.

        Sweet spot: 5-30 minutes old
        - Too fresh (< 5 min): Not enough engagement data
        - Optimal (5-30 min): Perfect timing
        - Getting stale (30-60 min): Still OK
        - Old (> 60 min): Score drops
        - Very old (> 120 min): Near zero
        """
        age_minutes = candidate.age_minutes

        if age_minutes < self.FRESHNESS_OPTIMAL_MIN:
            # Too fresh, linear ramp up
            return (age_minutes / self.FRESHNESS_OPTIMAL_MIN) * 100

        elif age_minutes <= self.FRESHNESS_OPTIMAL_MAX:
            # Sweet spot
            return 100.0

        elif age_minutes <= 60:
            # Slightly stale, linear decay from 100 to 70
            progress = (age_minutes - self.FRESHNESS_OPTIMAL_MAX) / (60 - self.FRESHNESS_OPTIMAL_MAX)
            return 100 - (progress * 30)

        elif age_minutes <= self.FRESHNESS_CUTOFF:
            # Getting old, decay from 70 to 20
            progress = (age_minutes - 60) / (self.FRESHNESS_CUTOFF - 60)
            return 70 - (progress * 50)

        else:
            # Too old, exponential decay
            extra_minutes = age_minutes - self.FRESHNESS_CUTOFF
            return max(0.0, 20 * math.exp(-extra_minutes / 60))

    def _score_content_type(self, candidate: ReplyCandidate) -> float:
        """
        Score based on tweet category.

        Announcements and alpha are best for engagement.
        Memes and engagement bait are less valuable.
        """
        category = candidate.category
        base_score = self.CATEGORY_SCORES.get(category, 0.3)

        # Modifiers
        score = base_score * 100

        # Thread starts are good (ongoing discussion)
        if candidate.is_thread_start:
            score += 10

        # Questions invite replies
        if category == TweetCategory.QUESTION:
            score += 5

        # Retweets are less valuable (not original content)
        if candidate.is_retweet:
            score *= 0.5

        return min(100.0, score)

    def _score_vip_bonus(
        self,
        candidate: ReplyCandidate,
        vip_account: Optional[VIPAccount] = None,
    ) -> float:
        """
        Bonus score based on VIP tier.

        Tier 1 accounts get full bonus.
        """
        tier = candidate.author_tier
        if vip_account:
            tier = vip_account.tier

        return self.VIP_TIER_SCORES.get(tier, 0.4) * 100

    def filter_candidates(
        self,
        candidates: list[ReplyCandidate],
        min_score: float = 40.0,
        max_age_minutes: int = 120,
        skip_retweets: bool = True,
        limit: int = 10,
    ) -> list[ReplyCandidate]:
        """
        Filter and sort candidates by score.

        Args:
            candidates: List of candidates to filter
            min_score: Minimum score to include
            max_age_minutes: Maximum tweet age
            skip_retweets: Whether to skip retweets
            limit: Maximum number to return

        Returns:
            Sorted list of top candidates
        """
        filtered = []

        for c in candidates:
            # Skip old tweets
            if c.age_minutes > max_age_minutes:
                continue

            # Skip retweets if requested
            if skip_retweets and c.is_retweet:
                continue

            # Check score
            if c.score >= min_score:
                filtered.append(c)

        # Sort by score descending
        filtered.sort(key=lambda x: x.score, reverse=True)

        return filtered[:limit]

    def explain_score(self, candidate: ReplyCandidate) -> str:
        """
        Generate human-readable explanation of score.

        Returns:
            Explanation string
        """
        if not candidate.score_breakdown:
            return f"Score: {candidate.score} (no breakdown available)"

        breakdown = candidate.score_breakdown
        lines = [
            f"Total Score: {candidate.score:.1f}/100",
            "",
            "Breakdown:",
        ]

        for component, weight in self.WEIGHTS.items():
            component_score = breakdown.get(component, 0)
            weighted = component_score * weight
            lines.append(
                f"  {component.replace('_', ' ').title()}: "
                f"{component_score:.1f} x {weight:.0%} = {weighted:.1f}"
            )

        lines.extend([
            "",
            f"Tweet age: {candidate.age_minutes:.0f} min",
            f"Engagement velocity: {candidate.engagement_velocity:.1f}/min",
            f"Category: {candidate.category.value}",
        ])

        return "\n".join(lines)

    # =========================================================================
    # Standalone scoring methods (for use without ReplyCandidate)
    # =========================================================================

    def calculate_engagement_score(
        self,
        likes: int,
        retweets: int,
        replies: int,
        followers: int,
    ) -> float:
        """
        Calculate engagement score from raw metrics.

        Returns:
            Score from 0.0 to 1.0
        """
        # Total engagement
        total_engagement = likes + (retweets * 2) + (replies * 3)

        if total_engagement <= 0:
            return 0.0

        # Engagement rate (relative to followers)
        if followers > 0:
            engagement_rate = total_engagement / followers
        else:
            engagement_rate = 0.01

        # Log scale scoring
        # 100 engagements = ~0.5, 1000 = ~0.7, 10000 = ~0.9
        raw_score = math.log10(total_engagement + 1) / 5

        # Boost for high engagement rate
        if engagement_rate > 0.01:  # > 1% engagement rate
            raw_score *= 1.2

        return min(1.0, max(0.0, raw_score))

    def calculate_freshness_score(self, created_at: str) -> float:
        """
        Calculate freshness score from tweet creation time.

        Args:
            created_at: Tweet creation timestamp string

        Returns:
            Score from 0.0 to 1.0 (fresher = higher)
        """
        if not created_at:
            return 0.5  # Unknown, give middle score

        try:
            # Parse timestamp
            if "T" in created_at:
                # ISO format
                tweet_time = datetime.fromisoformat(created_at.replace("Z", "+00:00")).replace(tzinfo=None)
            else:
                # Try Twitter format
                from email.utils import parsedate_to_datetime
                tweet_time = parsedate_to_datetime(created_at).replace(tzinfo=None)

            age_minutes = (datetime.now() - tweet_time).total_seconds() / 60

        except Exception:
            return 0.5  # Parse error, give middle score

        # Scoring based on age
        if age_minutes < self.FRESHNESS_OPTIMAL_MIN:
            # Too fresh
            return 0.6 + (age_minutes / self.FRESHNESS_OPTIMAL_MIN) * 0.4

        elif age_minutes <= self.FRESHNESS_OPTIMAL_MAX:
            # Sweet spot
            return 1.0

        elif age_minutes <= 60:
            # Slightly stale
            progress = (age_minutes - self.FRESHNESS_OPTIMAL_MAX) / (60 - self.FRESHNESS_OPTIMAL_MAX)
            return 1.0 - (progress * 0.3)

        elif age_minutes <= self.FRESHNESS_CUTOFF:
            # Getting old
            progress = (age_minutes - 60) / (self.FRESHNESS_CUTOFF - 60)
            return 0.7 - (progress * 0.5)

        else:
            # Too old
            return max(0.0, 0.2 * math.exp(-(age_minutes - self.FRESHNESS_CUTOFF) / 60))
