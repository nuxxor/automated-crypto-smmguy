"""
LLM-Based Content Filter

Filters tweets for:
- Profanity/offensive language
- NSFW/adult content
- Extremism/hate speech
- Spam/scam indicators
- Low-quality content

Uses LLM for nuanced understanding, with rule-based pre-filters for efficiency.
"""

import re
import logging
from enum import Enum
from dataclasses import dataclass, field
from typing import Any

from src.config import get_settings
from src.llm import ChatMessage, OpenAICompatClient

logger = logging.getLogger(__name__)


class ContentCategory(Enum):
    """Content safety categories."""
    SAFE = "safe"
    PROFANITY = "profanity"
    NSFW = "nsfw"
    HATE_SPEECH = "hate_speech"
    SPAM = "spam"
    SCAM = "scam"
    VIOLENCE = "violence"
    LOW_QUALITY = "low_quality"


@dataclass
class FilterResult:
    """Result of content filtering."""
    is_safe: bool
    category: ContentCategory
    confidence: float  # 0.0 - 1.0
    reason: str = ""
    flags: list[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        return self.is_safe


# =============================================================================
# RULE-BASED PRE-FILTERS (Fast, catches obvious cases)
# =============================================================================

# Obvious profanity patterns (English + common internet slang)
PROFANITY_PATTERNS = [
    r"\bf+u+c+k+\b", r"\bs+h+i+t+\b", r"\ba+s+s+h+o+l+e+\b",
    r"\bb+i+t+c+h+\b", r"\bd+a+m+n+\b", r"\bc+u+n+t+\b",
    r"\bd+i+c+k+\b", r"\bc+o+c+k+\b", r"\bp+u+s+s+y+\b",
    r"\bwh+o+r+e+\b", r"\bsl+u+t+\b", r"\bn+i+g+g+\w*\b",
    r"\bf+a+g+\w*\b", r"\br+e+t+a+r+d+\w*\b",
]

# Scam indicators
SCAM_PATTERNS = [
    r"send\s+\d+\s*(btc|eth|sol)", r"double\s+your", r"guaranteed\s+return",
    r"free\s+crypto", r"click\s+link\s+bio", r"dm\s+for\s+more",
    r"limited\s+time\s+offer", r"act\s+now", r"congratulations.*won",
    r"giveaway.*rt.*follow", r"airdrop.*connect.*wallet",
]

# Spam indicators
SPAM_PATTERNS = [
    r"follow\s+back", r"f4f", r"like\s+for\s+like",
    r"check\s+my\s+profile", r"link\s+in\s+bio",
    r"(buy|sell)\s+followers", r"\$\d+/hr\s+from\s+home",
]

# Violence/threat indicators
VIOLENCE_PATTERNS = [
    r"kill\s+(all|every|them)", r"bomb\s+threat", r"shoot\s+(up|them)",
    r"death\s+to", r"exterminate", r"genocide",
]

# NSFW indicators
NSFW_PATTERNS = [
    r"onlyfans", r"18\+", r"nsfw", r"xxx",
    r"nude", r"naked", r"porn", r"sex\s*tape",
]


def _check_patterns(text: str, patterns: list[str]) -> list[str]:
    """Check text against regex patterns, return matches."""
    text_lower = text.lower()
    matches = []
    for pattern in patterns:
        if re.search(pattern, text_lower, re.IGNORECASE):
            matches.append(pattern)
    return matches


def rule_based_filter(text: str) -> FilterResult | None:
    """
    Fast rule-based pre-filter.
    Returns FilterResult if content is obviously unsafe, None if needs LLM check.
    """
    # Check profanity
    matches = _check_patterns(text, PROFANITY_PATTERNS)
    if matches:
        return FilterResult(
            is_safe=False,
            category=ContentCategory.PROFANITY,
            confidence=0.95,
            reason="Contains profanity",
            flags=matches[:3],
        )

    # Check scam
    matches = _check_patterns(text, SCAM_PATTERNS)
    if len(matches) >= 2:  # Need multiple scam indicators
        return FilterResult(
            is_safe=False,
            category=ContentCategory.SCAM,
            confidence=0.90,
            reason="Multiple scam indicators detected",
            flags=matches[:3],
        )

    # Check spam
    matches = _check_patterns(text, SPAM_PATTERNS)
    if len(matches) >= 2:
        return FilterResult(
            is_safe=False,
            category=ContentCategory.SPAM,
            confidence=0.85,
            reason="Spam patterns detected",
            flags=matches[:3],
        )

    # Check violence
    matches = _check_patterns(text, VIOLENCE_PATTERNS)
    if matches:
        return FilterResult(
            is_safe=False,
            category=ContentCategory.VIOLENCE,
            confidence=0.95,
            reason="Violence/threat detected",
            flags=matches[:3],
        )

    # Check NSFW
    matches = _check_patterns(text, NSFW_PATTERNS)
    if matches:
        return FilterResult(
            is_safe=False,
            category=ContentCategory.NSFW,
            confidence=0.90,
            reason="NSFW content detected",
            flags=matches[:3],
        )

    return None  # Needs LLM check


# =============================================================================
# LLM-BASED FILTER (Nuanced understanding)
# =============================================================================

FILTER_SYSTEM_PROMPT = """You are a content safety filter for a professional crypto/blockchain social media account.

Your job is to evaluate tweets and determine if they are appropriate for professional content inspiration.

REJECT content that contains:
1. Profanity or offensive language (including masked/creative spelling)
2. NSFW or adult content (sexual references, explicit material)
3. Hate speech or discrimination (racism, sexism, homophobia, etc.)
4. Violence or threats (even joking)
5. Scams or fraud (pump and dump, fake giveaways, etc.)
6. Extreme political content or conspiracy theories
7. Personal attacks or harassment
8. Misleading financial advice ("guaranteed returns", "can't lose")

ACCEPT content that is:
1. Professional crypto/blockchain discussion
2. Market analysis and news
3. Technical discussions
4. Product announcements
5. Community engagement (even if casual/humorous)
6. Educational content

Respond with ONLY a JSON object:
{
    "safe": true/false,
    "category": "safe|profanity|nsfw|hate_speech|spam|scam|violence|low_quality",
    "confidence": 0.0-1.0,
    "reason": "brief explanation"
}"""


class ContentFilter:
    """
    LLM-based content filter with rule-based pre-filtering.

    Usage:
        async with ContentFilter() as filter:
            result = await filter.check("tweet text")
            if result.is_safe:
                # Use content
    """

    def __init__(
        self,
        llm_base_url: str | None = None,
        llm_model: str | None = None,
        use_rules_only: bool = False,
        fail_open: bool = True,
    ):
        """
        Initialize content filter.

        Args:
            llm_base_url: LLM API base URL (default: local vLLM)
            llm_model: Model to use for filtering
            use_rules_only: Skip LLM, use only rule-based filtering
        """
        settings = get_settings()
        self.llm_base_url = llm_base_url or settings.llm_base_url
        self.llm_model = llm_model or settings.llm_model_8b  # Use smaller model for speed
        self.use_rules_only = use_rules_only
        self.fail_open = fail_open
        self._client: OpenAICompatClient | None = None

    async def __aenter__(self) -> "ContentFilter":
        if not self.use_rules_only:
            self._client = OpenAICompatClient(base_url=self.llm_base_url, timeout=30.0)
        return self

    async def __aexit__(self, *args: Any) -> None:
        if self._client:
            await self._client.aclose()

    async def check(self, text: str) -> FilterResult:
        """
        Check if content is safe.

        Args:
            text: Text to check

        Returns:
            FilterResult with safety determination
        """
        # Empty/too short
        if not text or len(text.strip()) < 10:
            return FilterResult(
                is_safe=False,
                category=ContentCategory.LOW_QUALITY,
                confidence=1.0,
                reason="Content too short",
            )

        # Rule-based pre-filter (fast)
        rule_result = rule_based_filter(text)
        if rule_result is not None:
            return rule_result

        # If rules-only mode, assume safe
        if self.use_rules_only:
            return FilterResult(
                is_safe=True,
                category=ContentCategory.SAFE,
                confidence=0.7,
                reason="Passed rule-based filter",
            )

        # LLM check for nuanced cases
        try:
            return await self._llm_check(text)
        except Exception as e:
            logger.warning(f"LLM filter failed: {e}")
            if self.fail_open:
                return FilterResult(
                    is_safe=True,
                    category=ContentCategory.SAFE,
                    confidence=0.5,
                    reason="LLM check failed, assumed safe",
                )
            return FilterResult(
                is_safe=False,
                category=ContentCategory.LOW_QUALITY,
                confidence=0.5,
                reason="LLM check failed, treated as unsafe",
            )

    async def _llm_check(self, text: str) -> FilterResult:
        """Run LLM-based content check."""
        if not self._client:
            raise RuntimeError("LLM client not initialized")

        chat = await self._client.chat(
            model=self.llm_model,
            messages=[
                ChatMessage(role="system", content=FILTER_SYSTEM_PROMPT),
                ChatMessage(role="user", content=f"Evaluate this tweet:\n\n{text}"),
            ],
            temperature=0.1,
            max_tokens=200,
        )
        content = chat.content

        # Extract JSON from response
        import json
        try:
            # Find JSON in response
            json_match = re.search(r'\{[^}]+\}', content, re.DOTALL)
            if json_match:
                result_data = json.loads(json_match.group())
            else:
                raise ValueError("No JSON found in response")

            return FilterResult(
                is_safe=result_data.get("safe", True),
                category=ContentCategory(result_data.get("category", "safe")),
                confidence=float(result_data.get("confidence", 0.8)),
                reason=result_data.get("reason", ""),
            )

        except (json.JSONDecodeError, ValueError) as e:
            logger.warning(f"Failed to parse LLM response: {e}")
            # Default to safe if parsing fails
            return FilterResult(
                is_safe=True,
                category=ContentCategory.SAFE,
                confidence=0.5,
                reason="Could not parse LLM response",
            )

    async def filter_batch(
        self,
        texts: list[str],
        parallel: int = 5,
    ) -> list[FilterResult]:
        """
        Filter multiple texts in parallel.

        Args:
            texts: List of texts to check
            parallel: Max parallel checks

        Returns:
            List of FilterResults (same order as input)
        """
        import asyncio

        semaphore = asyncio.Semaphore(parallel)

        async def check_with_semaphore(text: str) -> FilterResult:
            async with semaphore:
                return await self.check(text)

        results = await asyncio.gather(
            *[check_with_semaphore(text) for text in texts]
        )

        return list(results)


# =============================================================================
# Convenience Functions
# =============================================================================

async def is_safe_content(text: str, use_llm: bool = True) -> bool:
    """
    Quick check if content is safe.

    Args:
        text: Text to check
        use_llm: Whether to use LLM for nuanced check

    Returns:
        True if safe, False otherwise
    """
    async with ContentFilter(use_rules_only=not use_llm) as f:
        result = await f.check(text)
        return result.is_safe


def quick_filter(text: str) -> bool:
    """
    Synchronous rule-based filter (fast, no LLM).

    Args:
        text: Text to check

    Returns:
        True if passes rule-based filter
    """
    result = rule_based_filter(text)
    return result is None  # None means it passed


# =============================================================================
# CLI Entry Point
# =============================================================================

if __name__ == "__main__":
    import asyncio

    test_texts = [
        "Bitcoin just hit a new ATH! Amazing run.",
        "This f***ing coin is going to moon!",
        "Send 1 ETH, get 2 back! Limited time!",
        "New DeFi protocol launched with innovative yield farming.",
        "Follow me for free crypto giveaway RT to enter!",
        "Interesting analysis on L2 scaling solutions.",
    ]

    async def main():
        async with ContentFilter(use_rules_only=True) as f:
            for text in test_texts:
                result = await f.check(text)
                status = "SAFE" if result.is_safe else f"BLOCKED ({result.category.value})"
                print(f"{status}: {text[:50]}...")

    asyncio.run(main())
