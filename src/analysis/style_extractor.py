"""
Style Extractor

Analyzes competitor tweets to extract concrete style metrics.
Generates style guides for content generation.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any
import json
import re

import numpy as np

from src.config import get_banned_emojis, STYLE_GUIDES_DIR


# Emoji regex pattern (covers most Unicode emojis)
EMOJI_PATTERN = re.compile(
    "["
    "\U0001F600-\U0001F64F"  # emoticons
    "\U0001F300-\U0001F5FF"  # symbols & pictographs
    "\U0001F680-\U0001F6FF"  # transport & map symbols
    "\U0001F1E0-\U0001F1FF"  # flags
    "\U00002702-\U000027B0"  # dingbats
    "\U000024C2-\U0001F251"  # enclosed characters
    "\U0001F900-\U0001F9FF"  # supplemental symbols
    "\U0001FA00-\U0001FA6F"  # chess symbols
    "\U0001FA70-\U0001FAFF"  # symbols and pictographs extended-a
    "\U00002600-\U000026FF"  # misc symbols
    "]+",
    flags=re.UNICODE,
)


@dataclass
class EmojiStats:
    """Emoji usage statistics."""

    emoji_ratio: float  # Fraction of tweets with emojis
    top_emojis: list[tuple[str, int]]  # Most common emojis
    avg_emojis_per_tweet: float
    banned_emoji_usage: list[str]  # Banned emojis found


@dataclass
class LengthStats:
    """Tweet length statistics."""

    char_p25: int
    char_median: int
    char_p75: int
    word_p25: int
    word_median: int
    word_p75: int
    optimal_range: tuple[int, int]  # Recommended char range


@dataclass
class HookPatterns:
    """First line / opening patterns."""

    question: float  # Ends with ?
    introducing: float  # "Introducing X"
    announcement: float  # "announce" keyword
    is_live: float  # "is live" / "is now"
    thread: float  # "1/" or thread emoji
    engagement: float  # "Wrong answers only" etc
    stats: float  # Starts with number


@dataclass
class ContentTypePerformance:
    """Content type distribution and engagement."""

    ratio: float
    avg_er: float  # Average engagement rate


@dataclass
class TimingStats:
    """Best posting times analysis."""

    best_hours: list[int]  # Top 3 hours (UTC)
    best_days: list[int]  # Top 3 days (0=Monday)
    hour_distribution: dict[int, float]  # Hour -> median ER
    day_distribution: dict[int, float]  # Day -> median ER


@dataclass
class StyleGuide:
    """Complete style guide for a handle."""

    handle: str
    analyzed_at: str
    tweet_count: int
    emoji_stats: EmojiStats
    length_stats: LengthStats
    hook_patterns: HookPatterns
    content_performance: dict[str, ContentTypePerformance]
    timing_stats: TimingStats
    top_tweets: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        """Convert to JSON-serializable dict."""
        return {
            "handle": self.handle,
            "analyzed_at": self.analyzed_at,
            "tweet_count": self.tweet_count,
            "emoji_stats": asdict(self.emoji_stats),
            "length_stats": asdict(self.length_stats),
            "hook_patterns": asdict(self.hook_patterns),
            "content_performance": {
                k: asdict(v) for k, v in self.content_performance.items()
            },
            "timing_stats": asdict(self.timing_stats),
            "top_tweets": self.top_tweets,
        }

    def save(self, output_dir: Path | None = None) -> Path:
        """Save style guide to JSON file."""
        output_dir = output_dir or STYLE_GUIDES_DIR
        output_dir.mkdir(parents=True, exist_ok=True)
        filepath = output_dir / f"{self.handle}.json"
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
        return filepath


class StyleExtractor:
    """
    Extract style metrics from competitor tweets.

    Usage:
        extractor = StyleExtractor()
        style_guide = extractor.analyze(tweets, handle="krakenfx")
        style_guide.save()
    """

    def __init__(self):
        self.banned_emojis = get_banned_emojis()

    def analyze(
        self,
        tweets: list[dict[str, Any]],
        handle: str,
    ) -> StyleGuide:
        """
        Analyze tweets and generate style guide.

        Args:
            tweets: List of tweet dicts with content, posted_at, engagement_rate
            handle: Twitter handle for output

        Returns:
            StyleGuide object
        """
        if not tweets:
            raise ValueError("No tweets to analyze")

        return StyleGuide(
            handle=handle,
            analyzed_at=datetime.utcnow().isoformat() + "Z",
            tweet_count=len(tweets),
            emoji_stats=self._analyze_emojis(tweets),
            length_stats=self._analyze_lengths(tweets),
            hook_patterns=self._analyze_hooks(tweets),
            content_performance=self._analyze_content_types(tweets),
            timing_stats=self._analyze_timing(tweets),
            top_tweets=self._find_top_performers(tweets, top_pct=0.10),
        )

    def _extract_emojis(self, text: str) -> list[str]:
        """Extract all emojis from text."""
        return EMOJI_PATTERN.findall(text)

    def _analyze_emojis(self, tweets: list[dict]) -> EmojiStats:
        """Analyze emoji usage patterns."""
        emoji_counts: Counter[str] = Counter()
        tweets_with_emoji = 0

        for tweet in tweets:
            content = tweet.get("content", "")
            emojis = self._extract_emojis(content)
            if emojis:
                tweets_with_emoji += 1
                emoji_counts.update(emojis)

        total_tweets = len(tweets)
        total_emojis = sum(emoji_counts.values())

        # Find banned emojis in usage
        banned_found = [e for e in emoji_counts.keys() if e in self.banned_emojis]

        return EmojiStats(
            emoji_ratio=tweets_with_emoji / total_tweets if total_tweets > 0 else 0,
            top_emojis=emoji_counts.most_common(10),
            avg_emojis_per_tweet=total_emojis / total_tweets if total_tweets > 0 else 0,
            banned_emoji_usage=banned_found,
        )

    def _analyze_lengths(self, tweets: list[dict]) -> LengthStats:
        """Analyze character and word length distributions."""
        char_lengths = []
        word_lengths = []

        for tweet in tweets:
            content = tweet.get("content", "")
            char_lengths.append(len(content))
            word_lengths.append(len(content.split()))

        if not char_lengths:
            return LengthStats(0, 0, 0, 0, 0, 0, (0, 280))

        char_arr = np.array(char_lengths)
        word_arr = np.array(word_lengths)

        return LengthStats(
            char_p25=int(np.percentile(char_arr, 25)),
            char_median=int(np.median(char_arr)),
            char_p75=int(np.percentile(char_arr, 75)),
            word_p25=int(np.percentile(word_arr, 25)),
            word_median=int(np.median(word_arr)),
            word_p75=int(np.percentile(word_arr, 75)),
            optimal_range=(
                int(np.percentile(char_arr, 25)),
                int(np.percentile(char_arr, 75)),
            ),
        )

    def _analyze_hooks(self, tweets: list[dict]) -> HookPatterns:
        """Analyze first line / opening patterns."""
        hooks = {
            "question": 0,
            "introducing": 0,
            "announcement": 0,
            "is_live": 0,
            "thread": 0,
            "engagement": 0,
            "stats": 0,
        }

        for tweet in tweets:
            content = tweet.get("content", "")
            first_line = content.split("\n")[0].strip()
            first_lower = first_line.lower()

            if first_line.endswith("?"):
                hooks["question"] += 1
            if first_lower.startswith("introducing"):
                hooks["introducing"] += 1
            if "announce" in first_lower:
                hooks["announcement"] += 1
            if "is live" in first_lower or "is now" in first_lower:
                hooks["is_live"] += 1
            if first_line.startswith("1/") or "🧵" in first_line:
                hooks["thread"] += 1
            if "wrong answers" in first_lower or "genuinely curious" in first_lower:
                hooks["engagement"] += 1
            if re.match(r"^[\d$%>~≈]", first_line):
                hooks["stats"] += 1

        total = len(tweets)
        return HookPatterns(
            question=hooks["question"] / total if total > 0 else 0,
            introducing=hooks["introducing"] / total if total > 0 else 0,
            announcement=hooks["announcement"] / total if total > 0 else 0,
            is_live=hooks["is_live"] / total if total > 0 else 0,
            thread=hooks["thread"] / total if total > 0 else 0,
            engagement=hooks["engagement"] / total if total > 0 else 0,
            stats=hooks["stats"] / total if total > 0 else 0,
        )

    def _classify_content(self, text: str) -> str:
        """Rule-based content type classifier."""
        text_lower = text.lower()

        if any(
            w in text_lower
            for w in ["introducing", "announce", "is live", "partnership", "is now"]
        ):
            return "announcement"
        if any(
            w in text_lower
            for w in ["what", "how", "why", "which", "wrong answers", "genuinely curious", "?"]
        ):
            return "engagement"
        if re.search(r"\d+[BMK%]|\$\d|tvl|volume|supply|market cap", text_lower):
            return "milestone"
        if any(w in text_lower for w in ["how to", "guide", "learn", "explained", "thread"]):
            return "education"
        return "general"

    def _analyze_content_types(
        self, tweets: list[dict]
    ) -> dict[str, ContentTypePerformance]:
        """Classify content types and correlate with engagement."""
        type_stats: dict[str, dict[str, float]] = defaultdict(
            lambda: {"count": 0, "total_er": 0.0}
        )

        for tweet in tweets:
            content = tweet.get("content", "")
            content_type = self._classify_content(content)
            er = tweet.get("engagement_rate", 0) or 0

            type_stats[content_type]["count"] += 1
            type_stats[content_type]["total_er"] += er

        total = len(tweets)
        result = {}

        for ctype, stats in type_stats.items():
            count = stats["count"]
            result[ctype] = ContentTypePerformance(
                ratio=count / total if total > 0 else 0,
                avg_er=stats["total_er"] / count if count > 0 else 0,
            )

        return result

    def _analyze_timing(self, tweets: list[dict]) -> TimingStats:
        """Analyze best posting times."""
        hour_er: dict[int, list[float]] = defaultdict(list)
        day_er: dict[int, list[float]] = defaultdict(list)

        for tweet in tweets:
            posted_at = tweet.get("posted_at")
            if not posted_at:
                continue

            # Parse datetime if string
            if isinstance(posted_at, str):
                try:
                    posted_at = datetime.fromisoformat(posted_at.replace("Z", "+00:00"))
                except ValueError:
                    continue

            er = tweet.get("engagement_rate", 0) or 0
            hour_er[posted_at.hour].append(er)
            day_er[posted_at.weekday()].append(er)

        # Calculate median ER per hour/day
        hour_medians = {
            h: float(np.median(ers)) for h, ers in hour_er.items() if ers
        }
        day_medians = {
            d: float(np.median(ers)) for d, ers in day_er.items() if ers
        }

        # Find best hours/days
        best_hours = sorted(
            hour_medians.keys(), key=lambda h: hour_medians[h], reverse=True
        )[:3]
        best_days = sorted(
            day_medians.keys(), key=lambda d: day_medians[d], reverse=True
        )[:3]

        return TimingStats(
            best_hours=best_hours,
            best_days=best_days,
            hour_distribution=hour_medians,
            day_distribution=day_medians,
        )

    def _find_top_performers(
        self, tweets: list[dict], top_pct: float = 0.10
    ) -> list[dict[str, Any]]:
        """Find top performing tweets by engagement rate."""
        # Filter tweets with engagement data
        tweets_with_er = [t for t in tweets if t.get("engagement_rate", 0) > 0]

        if not tweets_with_er:
            # Fallback to likes if no ER data
            tweets_with_er = sorted(
                tweets, key=lambda t: t.get("likes", 0), reverse=True
            )
        else:
            tweets_with_er = sorted(
                tweets_with_er, key=lambda t: t["engagement_rate"], reverse=True
            )

        top_n = max(1, int(len(tweets_with_er) * top_pct))
        top_tweets = tweets_with_er[:top_n]

        # Return simplified format
        return [
            {
                "content": t.get("content", ""),
                "engagement_rate": t.get("engagement_rate"),
                "likes": t.get("likes", 0),
                "retweets": t.get("retweets", 0),
                "posted_at": (
                    t["posted_at"].isoformat()
                    if isinstance(t.get("posted_at"), datetime)
                    else t.get("posted_at")
                ),
            }
            for t in top_tweets
        ]


# =============================================================================
# CLI Entry Point
# =============================================================================


def load_style_guide(handle: str, guides_dir: Path | None = None) -> StyleGuide | None:
    """Load a saved style guide from JSON."""
    guides_dir = guides_dir or STYLE_GUIDES_DIR
    filepath = guides_dir / f"{handle}.json"

    if not filepath.exists():
        return None

    with open(filepath, encoding="utf-8") as f:
        data = json.load(f)

    return StyleGuide(
        handle=data["handle"],
        analyzed_at=data["analyzed_at"],
        tweet_count=data["tweet_count"],
        emoji_stats=EmojiStats(**data["emoji_stats"]),
        length_stats=LengthStats(**data["length_stats"]),
        hook_patterns=HookPatterns(**data["hook_patterns"]),
        content_performance={
            k: ContentTypePerformance(**v)
            for k, v in data["content_performance"].items()
        },
        timing_stats=TimingStats(**data["timing_stats"]),
        top_tweets=data["top_tweets"],
    )


if __name__ == "__main__":
    # Example usage with mock data
    mock_tweets = [
        {
            "content": "What's your favorite DeFi protocol? Wrong answers only 😅",
            "posted_at": datetime(2026, 1, 8, 14, 0),
            "engagement_rate": 0.045,
            "likes": 500,
            "retweets": 50,
        },
        {
            "content": "Introducing our new staking program. Live now on mainnet.",
            "posted_at": datetime(2026, 1, 7, 10, 30),
            "engagement_rate": 0.032,
            "likes": 300,
            "retweets": 30,
        },
        {
            "content": ">$5B TVL milestone reached 📊",
            "posted_at": datetime(2026, 1, 6, 16, 0),
            "engagement_rate": 0.038,
            "likes": 400,
            "retweets": 40,
        },
    ]

    extractor = StyleExtractor()
    guide = extractor.analyze(mock_tweets, handle="test_account")
    print(json.dumps(guide.to_dict(), indent=2))
