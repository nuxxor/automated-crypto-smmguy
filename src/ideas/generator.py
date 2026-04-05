"""
Daily Content Ideas Generator

Pipeline:
1. Collect trending crypto tweets
2. Filter for safety (LLM + rules)
3. Extract themes and topics
4. Generate content ideas
5. Save daily report

This runs daily to provide fresh content inspiration.
"""

import asyncio
import json
import logging
from datetime import datetime
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

from src.trending.collector import TrendingCollector, tweets_to_dict
from src.filters.content_filter import ContentFilter, quick_filter
from src.api.twitter_client import Tweet
from src.config import get_settings, DATA_DIR
from src.llm import ChatMessage, OpenAICompatClient

logger = logging.getLogger(__name__)

# Output directories
IDEAS_DIR = DATA_DIR / "ideas"
IDEAS_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class ContentIdea:
    """A single content idea extracted from trending tweets."""
    theme: str  # Main theme/topic
    angle: str  # Specific angle to take
    hook: str  # Suggested hook/opening
    format: str  # tweet, thread, poll, etc.
    inspiration_tweets: list[str] = field(default_factory=list)  # Tweet IDs
    tags: list[str] = field(default_factory=list)
    priority: int = 1  # 1=high, 2=medium, 3=low


@dataclass
class DailyIdeasReport:
    """Daily content ideas report."""
    date: str
    generated_at: str
    total_tweets_analyzed: int
    tweets_filtered_out: int
    ideas: list[ContentIdea]
    trending_themes: list[str]
    top_performing_formats: list[str]
    raw_trends: dict[str, list[dict]] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "date": self.date,
            "generated_at": self.generated_at,
            "stats": {
                "total_tweets_analyzed": self.total_tweets_analyzed,
                "tweets_filtered_out": self.tweets_filtered_out,
                "ideas_generated": len(self.ideas),
            },
            "trending_themes": self.trending_themes,
            "top_formats": self.top_performing_formats,
            "ideas": [asdict(idea) for idea in self.ideas],
            "raw_trends": self.raw_trends,
        }


# =============================================================================
# THEME EXTRACTION PROMPT
# =============================================================================

THEME_EXTRACTION_PROMPT = """Analyze these trending crypto tweets and extract content themes and ideas.

TWEETS:
{tweets}

Based on these tweets, provide:

1. TOP THEMES (5-7): What topics are getting the most engagement?
2. CONTENT IDEAS (5-10): Specific content ideas our account could create
3. BEST FORMATS: Which formats work best (threads, polls, hot takes, etc.)

For each content idea, include:
- Theme: The main topic
- Angle: A unique perspective or hook
- Format: Suggested content format
- Priority: 1 (trending now), 2 (evergreen), 3 (niche)

Respond in JSON:
{
    "themes": ["theme1", "theme2", ...],
    "formats": ["format1", "format2", ...],
    "ideas": [
        {
            "theme": "...",
            "angle": "...",
            "hook": "suggested opening line",
            "format": "tweet|thread|poll|hot_take",
            "priority": 1,
            "tags": ["tag1", "tag2"]
        }
    ]
}"""


class ContentIdeasGenerator:
    """
    Generates daily content ideas from trending crypto tweets.

    Pipeline:
    1. Collect trending tweets (TrendingCollector)
    2. Filter unsafe content (ContentFilter)
    3. Extract themes via LLM
    4. Generate actionable ideas
    5. Save daily report
    """

    def __init__(
        self,
        llm_base_url: str | None = None,
        llm_model: str | None = None,
    ):
        settings = get_settings()
        self.llm_base_url = llm_base_url or settings.llm_base_url
        self.llm_model = llm_model or settings.llm_model_8b
        self._llm_client: OpenAICompatClient | None = None

    async def __aenter__(self) -> "ContentIdeasGenerator":
        self._llm_client = OpenAICompatClient(base_url=self.llm_base_url, timeout=60.0)
        return self

    async def __aexit__(self, *args: Any) -> None:
        if self._llm_client:
            await self._llm_client.aclose()

    async def collect_and_filter_trends(
        self,
        max_per_category: int = 30,
        hours_back: int = 24,
    ) -> tuple[dict[str, list[Tweet]], int]:
        """
        Collect trending tweets and filter for safety.

        Returns:
            Tuple of (filtered_tweets_by_category, num_filtered_out)
        """
        filtered_out = 0

        # Collect trends
        async with TrendingCollector() as collector:
            raw_trends = await collector.collect_all_categories(
                max_per_category=max_per_category,
                hours_back=hours_back,
            )

        # Filter each category
        filtered_trends: dict[str, list[Tweet]] = {}

        async with ContentFilter(use_rules_only=True) as content_filter:
            for category, tweets in raw_trends.items():
                safe_tweets = []
                for tweet in tweets:
                    # Quick rule-based filter first
                    if not quick_filter(tweet.text):
                        filtered_out += 1
                        continue

                    # LLM filter for nuanced cases (if available)
                    result = await content_filter.check(tweet.text)
                    if result.is_safe:
                        safe_tweets.append(tweet)
                    else:
                        filtered_out += 1
                        logger.debug(f"Filtered: {result.category.value} - {tweet.text[:50]}")

                filtered_trends[category] = safe_tweets

        return filtered_trends, filtered_out

    async def extract_themes_llm(
        self,
        tweets: list[Tweet],
        max_tweets: int = 50,
    ) -> dict[str, Any]:
        """
        Use LLM to extract themes and generate ideas from tweets.

        Args:
            tweets: List of filtered tweets
            max_tweets: Max tweets to include in prompt

        Returns:
            Parsed LLM response with themes and ideas
        """
        # Prepare tweets text (limit context)
        tweets_text = ""
        for i, tweet in enumerate(tweets[:max_tweets]):
            tweets_text += f"{i+1}. @{tweet.author_username}: {tweet.text}\n"
            tweets_text += f"   (Likes: {tweet.likes}, RTs: {tweet.retweets})\n\n"

        prompt = THEME_EXTRACTION_PROMPT.format(tweets=tweets_text)

        try:
            if not self._llm_client:
                raise RuntimeError("LLM client not initialized")

            chat = await self._llm_client.chat(
                model=self.llm_model,
                messages=[ChatMessage(role="user", content=prompt)],
                temperature=0.7,
                max_tokens=2000,
            )
            content = chat.content

            # Parse JSON from response
            import re
            json_match = re.search(r'\{[\s\S]+\}', content)
            if json_match:
                return json.loads(json_match.group())

        except Exception as e:
            logger.error(f"LLM theme extraction failed: {e}")

        # Fallback: basic theme extraction
        return self._fallback_theme_extraction(tweets)

    def _fallback_theme_extraction(self, tweets: list[Tweet]) -> dict[str, Any]:
        """Fallback rule-based theme extraction when LLM fails."""
        from collections import Counter

        # Extract common words
        words = []
        for tweet in tweets:
            words.extend(tweet.text.lower().split())

        # Filter common words
        stopwords = {"the", "a", "an", "is", "are", "was", "were", "to", "for", "of", "in", "on", "and", "or"}
        words = [w for w in words if len(w) > 3 and w not in stopwords]

        common = Counter(words).most_common(10)
        themes = [word for word, count in common if count > 2]

        return {
            "themes": themes[:5] or ["crypto", "blockchain", "DeFi"],
            "formats": ["tweet", "thread"],
            "ideas": [
                {
                    "theme": themes[0] if themes else "crypto",
                    "angle": "Market analysis",
                    "hook": "Here's what's happening in crypto today:",
                    "format": "thread",
                    "priority": 2,
                    "tags": themes[:3],
                }
            ],
        }

    async def generate_daily_report(
        self,
        max_per_category: int = 30,
        skip_llm: bool = False,
    ) -> DailyIdeasReport:
        """
        Generate complete daily content ideas report.

        Args:
            max_per_category: Max tweets per category to analyze

        Returns:
            DailyIdeasReport with themes and ideas
        """
        today = datetime.utcnow().strftime("%Y-%m-%d")
        logger.info(f"Generating content ideas for {today}...")

        # Step 1: Collect and filter trends
        filtered_trends, num_filtered = await self.collect_and_filter_trends(
            max_per_category=max_per_category,
        )

        # Flatten all tweets for theme extraction
        all_tweets: list[Tweet] = []
        for tweets in filtered_trends.values():
            all_tweets.extend(tweets)

        # Sort by engagement
        all_tweets.sort(key=lambda t: t.likes + t.retweets * 2, reverse=True)

        # Step 2: Extract themes (LLM optional, fallback to rules)
        if skip_llm:
            themes_data = self._fallback_theme_extraction(all_tweets)
        else:
            try:
                themes_data = await self.extract_themes_llm(all_tweets)
            except Exception as e:
                logger.warning(f"LLM extraction failed, using fallback: {e}")
                themes_data = self._fallback_theme_extraction(all_tweets)

        # Step 3: Build content ideas
        ideas = []
        for idea_data in themes_data.get("ideas", []):
            ideas.append(ContentIdea(
                theme=idea_data.get("theme", ""),
                angle=idea_data.get("angle", ""),
                hook=idea_data.get("hook", ""),
                format=idea_data.get("format", "tweet"),
                priority=idea_data.get("priority", 2),
                tags=idea_data.get("tags", []),
            ))

        # Step 4: Build report
        report = DailyIdeasReport(
            date=today,
            generated_at=datetime.utcnow().isoformat(),
            total_tweets_analyzed=len(all_tweets) + num_filtered,
            tweets_filtered_out=num_filtered,
            ideas=ideas,
            trending_themes=themes_data.get("themes", []),
            top_performing_formats=themes_data.get("formats", []),
            raw_trends={
                cat: tweets_to_dict(tweets[:10])  # Keep top 10 per category
                for cat, tweets in filtered_trends.items()
            },
        )

        return report

    async def save_report(self, report: DailyIdeasReport) -> Path:
        """Save report to JSON file."""
        output_file = IDEAS_DIR / f"ideas_{report.date}.json"

        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(report.to_dict(), f, indent=2, ensure_ascii=False)

        logger.info(f"Saved ideas report to {output_file}")
        return output_file


async def generate_daily_ideas(
    output_dir: Path | None = None,
    max_per_category: int = 30,
    skip_llm: bool = False,
) -> DailyIdeasReport:
    """
    Main entry point for daily content ideas generation.

    Args:
        output_dir: Output directory (default: data/ideas/)
        max_per_category: Max tweets per category
        skip_llm: Skip LLM theme extraction (use rules only)

    Returns:
        Generated DailyIdeasReport
    """
    output_dir = output_dir or IDEAS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    async with ContentIdeasGenerator() as generator:
        report = await generator.generate_daily_report(
            max_per_category=max_per_category,
            skip_llm=skip_llm,
        )

        await generator.save_report(report)

    return report


# =============================================================================
# CLI Entry Point
# =============================================================================

if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO)

    async def main():
        print("Generating daily content ideas...")
        report = await generate_daily_ideas(skip_llm=True)

        print(f"\n{'='*60}")
        print(f"Daily Content Ideas Report - {report.date}")
        print(f"{'='*60}")
        print(f"Tweets analyzed: {report.total_tweets_analyzed}")
        print(f"Filtered out: {report.tweets_filtered_out}")
        print(f"Ideas generated: {len(report.ideas)}")

        print(f"\nTrending Themes:")
        for theme in report.trending_themes[:5]:
            print(f"  - {theme}")

        print(f"\nContent Ideas:")
        for i, idea in enumerate(report.ideas[:5], 1):
            print(f"  {i}. [{idea.format}] {idea.theme}")
            print(f"     Angle: {idea.angle}")
            print(f"     Hook: {idea.hook[:60]}...")

    asyncio.run(main())
