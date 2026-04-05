"""
Reply QA - Quality assurance checks for generated replies.

Checks for:
1. AI tells (gm, ser, fam, wagmi, etc.)
2. Emojis
3. Exclamation marks
4. Generic responses
5. Self-promotion
6. Length constraints
7. Relevance to original tweet
"""

import re
from typing import Optional

from .models import QAResult, ReplyCandidate
from src.analysis.ai_detector import InternalAIDetector
from src.filters.content_filter import rule_based_filter


class ReplyQA:
    """Quality assurance for generated replies."""

    # AI-tell patterns (words that scream "AI-generated")
    AI_TELLS = [
        # Crypto Twitter stereotypes
        r"\bgm\b",
        r"\bser\b",
        r"\bfam\b",
        r"\bwagmi\b",
        r"\bngmi\b",
        r"\bfren\b",
        r"\bfrens\b",
        r"\banon\b",
        r"\bhodl\b",
        r"\blfg\b",
        r"\biykyk\b",
        r"\bnfa\b",
        r"\bdyor\b",
        r"\bgn\b",

        # Generic AI phrases
        r"\bI'm glad\b",
        r"\bI'd be happy to\b",
        r"\bGreat question\b",
        r"\bGreat point\b",
        r"\bThat's a great\b",
        r"\bAbsolutely\b",
        r"\bIndeed\b",
        r"\bI couldn't agree more\b",
        r"\bWhat a\b.*\b(tweet|post|take)\b",
        r"\bThis is (huge|massive|incredible|amazing)\b",

        # Overly formal
        r"\bFurthermore\b",
        r"\bMoreover\b",
        r"\bIn conclusion\b",
        r"\bIt's worth noting\b",
    ]

    # Generic response patterns (low value-add)
    GENERIC_PATTERNS = [
        r"^(Great|Nice|Good|Awesome|Amazing|Love) (post|tweet|take|thread)\.?!?$",
        r"^This\.?$",
        r"^Facts\.?$",
        r"^100%\.?$",
        r"^So true\.?$",
        r"^Exactly\.?$",
        r"^Well said\.?$",
        r"^Couldn't agree more\.?$",
        r"^Based\.?$",
        r"^W\.?$",
        r"^Big if true\.?$",
        r"^Bullish\.?!?$",
        r"^Let's go\.?o*!*$",
    ]

    # Self-promotion patterns
    SELF_PROMO_PATTERNS = [
        r"\bcheck out\b",
        r"\bfollow me\b",
        r"\bmy project\b",
        r"\bwe're building\b",
        r"\bour (team|protocol|product)\b",
        r"\bjoin (us|our)\b",
        r"\blink in bio\b",
        r"\bDM me\b",
        r"https?://",  # Links are self-promo
    ]

    # Emoji regex
    EMOJI_PATTERN = re.compile(
        "["
        "\U0001F600-\U0001F64F"  # emoticons
        "\U0001F300-\U0001F5FF"  # symbols & pictographs
        "\U0001F680-\U0001F6FF"  # transport & map symbols
        "\U0001F700-\U0001F77F"  # alchemical symbols
        "\U0001F780-\U0001F7FF"  # Geometric Shapes Extended
        "\U0001F800-\U0001F8FF"  # Supplemental Arrows-C
        "\U0001F900-\U0001F9FF"  # Supplemental Symbols and Pictographs
        "\U0001FA00-\U0001FA6F"  # Chess Symbols
        "\U0001FA70-\U0001FAFF"  # Symbols and Pictographs Extended-A
        "\U00002702-\U000027B0"  # Dingbats
        "\U000024C2-\U0001F251"
        "]+",
        flags=re.UNICODE
    )

    def __init__(
        self,
        min_length: int = 20,
        max_length: int = 280,
        relevance_threshold: float = 0.6,
        naturalness_threshold: float = 0.7,
        ai_detection_threshold: float = 0.5,
    ):
        """
        Initialize QA checker.

        Args:
            min_length: Minimum reply length
            max_length: Maximum reply length (Twitter limit)
            relevance_threshold: Minimum relevance score to pass
            naturalness_threshold: Minimum naturalness score to pass
        """
        self.min_length = min_length
        self.max_length = max_length
        self.relevance_threshold = relevance_threshold
        self.naturalness_threshold = naturalness_threshold
        self.ai_detector = InternalAIDetector(threshold=ai_detection_threshold)

        # Compile patterns
        self._ai_tells_compiled = [
            re.compile(p, re.IGNORECASE) for p in self.AI_TELLS
        ]
        self._generic_compiled = [
            re.compile(p, re.IGNORECASE) for p in self.GENERIC_PATTERNS
        ]
        self._self_promo_compiled = [
            re.compile(p, re.IGNORECASE) for p in self.SELF_PROMO_PATTERNS
        ]

    def check(
        self,
        reply_text: str,
        candidate: Optional[ReplyCandidate] = None,
    ) -> QAResult:
        """
        Run QA checks on a generated reply.

        Args:
            reply_text: The generated reply text
            candidate: Original tweet for relevance check

        Returns:
            QAResult with all check results
        """
        issues = []
        suggestions = []

        # 1. Check for emojis
        has_emoji = bool(self.EMOJI_PATTERN.search(reply_text))
        if has_emoji:
            issues.append("Contains emoji")
            suggestions.append("Remove all emojis for a more professional tone")

        # 2. Check for AI tells
        has_ai_tells = False
        detected_tells = []
        for pattern in self._ai_tells_compiled:
            match = pattern.search(reply_text)
            if match:
                has_ai_tells = True
                detected_tells.append(match.group())

        if has_ai_tells:
            issues.append(f"AI-tell words detected: {', '.join(detected_tells)}")
            suggestions.append("Rewrite to sound more natural")

        # 3. Check for exclamation marks
        exclamation_count = reply_text.count("!")
        has_exclamation = exclamation_count > 0
        if has_exclamation:
            issues.append(f"Contains {exclamation_count} exclamation mark(s)")
            suggestions.append("Replace exclamation marks with periods for subtle tone")

        # 4. Check length
        reply_length = len(reply_text)
        is_too_long = reply_length > self.max_length
        is_too_short = reply_length < self.min_length

        if is_too_long:
            issues.append(f"Too long ({reply_length} chars, max {self.max_length})")
            suggestions.append("Shorten the reply")

        if is_too_short:
            issues.append(f"Too short ({reply_length} chars, min {self.min_length})")
            suggestions.append("Add more substance to the reply")

        # 5. Check for generic responses
        is_generic = False
        for pattern in self._generic_compiled:
            if pattern.match(reply_text.strip()):
                is_generic = True
                break

        if is_generic:
            issues.append("Response is too generic")
            suggestions.append("Add specific insight or value")

        # 6. Check for self-promotion
        has_self_promotion = False
        for pattern in self._self_promo_compiled:
            if pattern.search(reply_text):
                has_self_promotion = True
                break

        if has_self_promotion:
            issues.append("Contains self-promotion")
            suggestions.append("Remove promotional content")

        # 7. Calculate scores
        relevance_score = self._calculate_relevance(reply_text, candidate)
        naturalness_score = self._calculate_naturalness(
            reply_text, has_ai_tells, has_emoji, has_exclamation, is_generic
        )
        value_add_score = self._calculate_value_add(reply_text, is_generic)

        # 8. Rule-based safety filter (no external calls)
        safety_hit = rule_based_filter(reply_text)
        safety_passed = safety_hit is None
        safety_category = safety_hit.category.value if safety_hit is not None else None
        safety_reason = safety_hit.reason if safety_hit is not None else None
        if not safety_passed:
            issues.append(f"Unsafe content detected: {safety_category}")
            suggestions.append("Remove unsafe language; keep it professional")

        # 9. Internal AI-likeness score
        ai = self.ai_detector.detect(reply_text)
        if not ai.passed:
            issues.append(f"AI score high ({ai.score:.3f})")
            suggestions.append("Rewrite to sound more natural (vary phrasing, use contractions)")

        # Determine if passed
        passed = (
            not has_emoji
            and not has_ai_tells
            and not has_exclamation
            and not is_too_long
            and not is_too_short
            and not is_generic
            and not has_self_promotion
            and safety_passed
            and ai.passed
            and relevance_score >= self.relevance_threshold
            and naturalness_score >= self.naturalness_threshold
        )

        return QAResult(
            passed=passed,
            has_emoji=has_emoji,
            has_ai_tells=has_ai_tells,
            has_exclamation=has_exclamation,
            is_too_long=is_too_long,
            is_too_short=is_too_short,
            is_generic=is_generic,
            has_self_promotion=has_self_promotion,
            detected_issues=issues,
            suggestions=suggestions,
            relevance_score=relevance_score,
            naturalness_score=naturalness_score,
            value_add_score=value_add_score,
            ai_score=float(ai.score),
            ai_passed=bool(ai.passed),
            safety_passed=bool(safety_passed),
            safety_category=safety_category,
            safety_reason=safety_reason,
        )

    def _calculate_relevance(
        self,
        reply_text: str,
        candidate: Optional[ReplyCandidate],
    ) -> float:
        """
        Calculate how relevant the reply is to the original tweet.

        Simple keyword overlap for now. Can upgrade to embeddings later.
        """
        if not candidate:
            return 0.7  # Default if no candidate

        # Simple word overlap
        reply_words = set(reply_text.lower().split())
        tweet_words = set(candidate.tweet_text.lower().split())

        # Remove common words
        stopwords = {
            "the", "a", "an", "is", "are", "was", "were", "be", "been",
            "to", "of", "and", "or", "in", "on", "at", "for", "with",
            "this", "that", "it", "its", "i", "you", "we", "they",
        }
        reply_words -= stopwords
        tweet_words -= stopwords

        if not tweet_words:
            return 0.5

        overlap = reply_words & tweet_words
        return min(1.0, len(overlap) / min(len(tweet_words), 5))

    def _calculate_naturalness(
        self,
        reply_text: str,
        has_ai_tells: bool,
        has_emoji: bool,
        has_exclamation: bool,
        is_generic: bool,
    ) -> float:
        """Calculate how natural the reply sounds."""
        score = 1.0

        # Penalties
        if has_ai_tells:
            score -= 0.4
        if has_emoji:
            score -= 0.2
        if has_exclamation:
            score -= 0.15
        if is_generic:
            score -= 0.3

        # Check for varied sentence structure
        sentences = reply_text.split(".")
        if len(sentences) > 1:
            score += 0.1  # Multiple sentences are good

        # Check for question (shows engagement)
        if "?" in reply_text:
            score += 0.1

        return max(0.0, min(1.0, score))

    def _calculate_value_add(
        self,
        reply_text: str,
        is_generic: bool,
    ) -> float:
        """Calculate how much value the reply adds."""
        if is_generic:
            return 0.1

        score = 0.5  # Base score

        # Check for specifics (numbers, names, etc.)
        if re.search(r"\d+", reply_text):
            score += 0.15

        # Check for comparison/contrast
        if re.search(r"\b(compared to|unlike|whereas|however|but)\b", reply_text, re.I):
            score += 0.15

        # Check for unique insight indicators
        if re.search(r"\b(actually|specifically|particularly|interestingly)\b", reply_text, re.I):
            score += 0.1

        # Length bonus (longer usually = more substance)
        if len(reply_text) > 100:
            score += 0.1

        return min(1.0, score)

    def suggest_fixes(self, reply_text: str, qa_result: QAResult) -> list[str]:
        """
        Generate specific fix suggestions based on QA result.

        Returns list of actionable suggestions.
        """
        fixes = []

        if qa_result.has_emoji:
            # Find and list emojis
            emojis = self.EMOJI_PATTERN.findall(reply_text)
            fixes.append(f"Remove emojis: {''.join(emojis)}")

        if qa_result.has_exclamation:
            fixes.append("Replace '!' with '.'")

        if qa_result.has_ai_tells:
            fixes.append("Rewrite without: " + ", ".join(
                self._find_ai_tells(reply_text)
            ))

        if qa_result.is_too_long:
            over = len(reply_text) - self.max_length
            fixes.append(f"Shorten by {over} characters")

        if qa_result.is_generic:
            fixes.append("Add specific insight about the topic")

        return fixes

    def _find_ai_tells(self, text: str) -> list[str]:
        """Find all AI-tell words in text."""
        found = []
        for pattern in self._ai_tells_compiled:
            matches = pattern.findall(text)
            found.extend(matches)
        return list(set(found))

    def clean_reply(self, reply_text: str) -> str:
        """
        Auto-clean a reply by removing obvious issues.

        This is a light touch - major issues should trigger regeneration.
        """
        cleaned = reply_text

        # Remove emojis
        cleaned = self.EMOJI_PATTERN.sub("", cleaned)

        # Replace exclamation marks
        cleaned = cleaned.replace("!", ".")

        # Clean up double periods
        cleaned = re.sub(r"\.\.+", ".", cleaned)

        # Clean up extra whitespace
        cleaned = re.sub(r"\s+", " ", cleaned).strip()

        return cleaned
