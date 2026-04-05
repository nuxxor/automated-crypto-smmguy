"""
Internal AI Detection

Rule-based classifier to detect AI-generated content.
No external APIs - fully internal signals.

Signals:
1. N-gram repetition (AI tends to repeat patterns)
2. Sentence length variance (uniform = AI)
3. Contraction usage (AI often avoids contractions)
4. Banned phrase/transition hits
5. Punctuation patterns
6. Word length distribution
"""

from dataclasses import dataclass, field
import re
from typing import Any

import numpy as np

from src.config import get_banned_phrases, get_banned_slang


@dataclass
class AIDetectionResult:
    """Result from AI detection analysis."""

    score: float  # 0.0 - 1.0 (higher = more AI-like)
    passed: bool  # True if score < threshold
    signals: dict[str, float] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def human_like(self) -> bool:
        """Alias for passed."""
        return self.passed


class InternalAIDetector:
    """
    Internal AI detection classifier.

    No external API calls - uses linguistic signals to detect AI-generated text.
    Optimized for short-form content (tweets).

    Usage:
        detector = InternalAIDetector()
        result = detector.detect("This is a test tweet.")
        if result.passed:
            print("Looks human!")
        else:
            print(f"AI score: {result.score:.2f}")
    """

    def __init__(self, threshold: float = 0.5):
        """
        Initialize detector.

        Args:
            threshold: Score threshold for passing (lower = stricter)
        """
        self.threshold = threshold
        self.banned_phrases = get_banned_phrases()
        self.banned_slang = get_banned_slang()

        # Weights for each signal
        self.weights = {
            "ngram_repetition": 0.15,
            "sentence_variance": 0.20,
            "contraction_ratio": 0.15,
            "banned_hits": 0.25,
            "punctuation_variance": 0.10,
            "word_length_variance": 0.15,
        }

    def detect(self, text: str) -> AIDetectionResult:
        """
        Analyze text for AI-like patterns.

        Args:
            text: Text to analyze

        Returns:
            AIDetectionResult with score and signal breakdown
        """
        if not text or len(text.strip()) < 10:
            return AIDetectionResult(
                score=0.5,
                passed=True,
                signals={},
                details={"error": "Text too short for analysis"},
            )

        signals = {}
        details = {}

        # 1. N-gram repetition (AI tends to repeat patterns)
        signals["ngram_repetition"], details["ngram"] = self._calc_ngram_repetition(text)

        # 2. Sentence length variance (uniform = AI)
        signals["sentence_variance"], details["sentences"] = self._calc_sentence_variance(
            text
        )

        # 3. Contraction usage (AI often avoids contractions)
        signals["contraction_ratio"], details["contractions"] = self._calc_contraction_ratio(
            text
        )

        # 4. Banned phrase/transition hits
        signals["banned_hits"], details["banned"] = self._count_banned_hits(text)

        # 5. Punctuation patterns (AI: consistent, humans: varied)
        signals["punctuation_variance"], details["punctuation"] = self._calc_punct_variance(
            text
        )

        # 6. Word length distribution (AI: uniform, humans: varied)
        signals["word_length_variance"], details["word_lengths"] = self._calc_word_variance(
            text
        )

        # Calculate weighted score
        # Note: sentence_variance, contraction_ratio, punctuation_variance, word_length_variance
        # are INVERTED (higher = more human-like, so we use 1 - value for AI score)
        score = (
            signals["ngram_repetition"] * self.weights["ngram_repetition"]
            + (1 - signals["sentence_variance"]) * self.weights["sentence_variance"]
            + (1 - signals["contraction_ratio"]) * self.weights["contraction_ratio"]
            + signals["banned_hits"] * self.weights["banned_hits"]
            + (1 - signals["punctuation_variance"]) * self.weights["punctuation_variance"]
            + (1 - signals["word_length_variance"]) * self.weights["word_length_variance"]
        )

        # Clamp to [0, 1]
        score = min(1.0, max(0.0, score))

        return AIDetectionResult(
            score=score,
            passed=score < self.threshold,
            signals=signals,
            details=details,
        )

    def _calc_ngram_repetition(self, text: str, n: int = 3) -> tuple[float, dict]:
        """
        Calculate n-gram repetition score.

        Higher repetition = more AI-like.

        Returns:
            (score, details) where score is 0-1
        """
        words = text.lower().split()

        if len(words) < n:
            return 0.0, {"ngram_count": 0, "unique_ratio": 1.0}

        ngrams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
        total_ngrams = len(ngrams)
        unique_ngrams = len(set(ngrams))
        unique_ratio = unique_ngrams / total_ngrams

        # Invert: low unique ratio = high repetition = high score
        score = 1 - unique_ratio

        return score, {
            "ngram_count": total_ngrams,
            "unique_ngrams": unique_ngrams,
            "unique_ratio": unique_ratio,
        }

    def _calc_sentence_variance(self, text: str) -> tuple[float, dict]:
        """
        Calculate sentence length variance.

        Higher variance = more human-like.

        Returns:
            (score, details) where score is 0-1
        """
        # Split by sentence-ending punctuation
        sentences = re.split(r"[.!?]+", text)
        sentences = [s.strip() for s in sentences if s.strip()]

        if len(sentences) < 2:
            return 0.5, {"sentence_count": len(sentences), "std": 0}

        lengths = [len(s.split()) for s in sentences]
        std = float(np.std(lengths))

        # Normalize: std of 5+ words = high variance (human-like)
        score = min(1.0, std / 5)

        return score, {
            "sentence_count": len(sentences),
            "lengths": lengths,
            "std": std,
        }

    def _calc_contraction_ratio(self, text: str) -> tuple[float, dict]:
        """
        Calculate contraction usage ratio.

        Higher contraction usage = more human-like.

        Returns:
            (score, details) where score is 0-1
        """
        contractions = ["'s", "'t", "'re", "'ve", "'ll", "'d", "'m"]
        words = text.split()

        if not words:
            return 0.5, {"contraction_count": 0, "word_count": 0}

        contraction_count = sum(
            1 for w in words if any(c in w.lower() for c in contractions)
        )

        # Also check for expanded forms that could be contracted
        expandable = 0
        expanded_patterns = [
            (r"\bit is\b", "it's"),
            (r"\bdo not\b", "don't"),
            (r"\bdoes not\b", "doesn't"),
            (r"\bwill not\b", "won't"),
            (r"\bcannot\b", "can't"),
            (r"\bwe are\b", "we're"),
            (r"\bthey are\b", "they're"),
            (r"\bi am\b", "I'm"),
            (r"\bhe is\b", "he's"),
            (r"\bshe is\b", "she's"),
        ]

        text_lower = text.lower()
        for pattern, _ in expanded_patterns:
            if re.search(pattern, text_lower):
                expandable += 1

        # Score: contractions used / (contractions + expandable forms)
        total_potential = contraction_count + expandable
        if total_potential == 0:
            score = 0.5  # Neutral if no contractions or expandable forms
        else:
            score = contraction_count / max(1, total_potential)

        return score, {
            "contraction_count": contraction_count,
            "expandable_count": expandable,
            "word_count": len(words),
        }

    def _count_banned_hits(self, text: str) -> tuple[float, dict]:
        """
        Count banned phrase/slang hits.

        More hits = more AI-like.

        Returns:
            (score, details) where score is 0-1
        """
        text_lower = text.lower()
        hits = []

        # Check banned phrases
        for phrase in self.banned_phrases:
            if phrase in text_lower:
                hits.append(("phrase", phrase))

        # Check banned slang
        for slang in self.banned_slang:
            # Word boundary check for slang
            if re.search(rf"\b{re.escape(slang)}\b", text_lower):
                hits.append(("slang", slang))

        # Normalize: 3+ hits = max score
        score = min(1.0, len(hits) / 3)

        return score, {
            "hit_count": len(hits),
            "hits": hits,
        }

    def _calc_punct_variance(self, text: str) -> tuple[float, dict]:
        """
        Calculate punctuation pattern variance.

        Higher variance = more human-like.

        Returns:
            (score, details) where score is 0-1
        """
        # Count punctuation types
        punct_counts = {
            "period": text.count("."),
            "comma": text.count(","),
            "exclamation": text.count("!"),
            "question": text.count("?"),
            "colon": text.count(":"),
            "semicolon": text.count(";"),
            "dash": text.count("-") + text.count("—"),
            "ellipsis": text.count("..."),
        }

        values = list(punct_counts.values())
        total = sum(values)

        if total == 0:
            return 0.5, {"punct_counts": punct_counts, "variance": 0}

        # Calculate variance in punctuation distribution
        mean = total / len(values)
        variance = sum((v - mean) ** 2 for v in values) / len(values)

        # Normalize: higher variance = more varied punctuation (human-like)
        # Scale by dividing by expected variance
        score = min(1.0, variance / 5)

        return score, {
            "punct_counts": punct_counts,
            "total": total,
            "variance": variance,
        }

    def _calc_word_variance(self, text: str) -> tuple[float, dict]:
        """
        Calculate word length variance.

        Higher variance = more human-like.

        Returns:
            (score, details) where score is 0-1
        """
        # Remove punctuation for word length calculation
        words = re.findall(r"\b\w+\b", text.lower())

        if len(words) < 3:
            return 0.5, {"word_count": len(words), "std": 0}

        lengths = [len(w) for w in words]
        std = float(np.std(lengths))

        # Normalize: std of 3+ = high variance (human-like)
        score = min(1.0, std / 3)

        return score, {
            "word_count": len(words),
            "lengths": lengths[:10],  # Sample
            "std": std,
            "mean": float(np.mean(lengths)),
        }


# =============================================================================
# Convenience Functions
# =============================================================================


def check_ai_score(text: str, threshold: float = 0.5) -> tuple[float, bool]:
    """
    Quick check for AI-like text.

    Args:
        text: Text to analyze
        threshold: Score threshold

    Returns:
        (score, passed) tuple
    """
    detector = InternalAIDetector(threshold=threshold)
    result = detector.detect(text)
    return result.score, result.passed


def get_ai_feedback(text: str) -> dict[str, Any]:
    """
    Get detailed feedback on AI-like patterns.

    Args:
        text: Text to analyze

    Returns:
        Dict with score, signals, and improvement suggestions
    """
    detector = InternalAIDetector()
    result = detector.detect(text)

    suggestions = []

    if result.signals.get("ngram_repetition", 0) > 0.3:
        suggestions.append("Reduce repeated word patterns")

    if result.signals.get("sentence_variance", 1) < 0.3:
        suggestions.append("Vary sentence lengths more")

    if result.signals.get("contraction_ratio", 1) < 0.3:
        suggestions.append("Use more contractions (don't, it's, we're)")

    if result.signals.get("banned_hits", 0) > 0.2:
        hits = result.details.get("banned", {}).get("hits", [])
        suggestions.append(f"Remove flagged phrases: {[h[1] for h in hits[:3]]}")

    return {
        "score": result.score,
        "passed": result.passed,
        "signals": result.signals,
        "suggestions": suggestions,
    }


if __name__ == "__main__":
    # Test examples
    test_texts = [
        # Human-like
        "What's your favorite DeFi protocol? Wrong answers only 😅",
        # AI-like
        "We are thrilled to announce our exciting new partnership. Furthermore, this game-changing development will revolutionize the future of finance.",
        # Borderline
        "Big update: we've just crossed $1B in TVL. Thanks to everyone who made this possible.",
    ]

    detector = InternalAIDetector()

    for text in test_texts:
        result = detector.detect(text)
        print(f"\nText: {text[:60]}...")
        print(f"  Score: {result.score:.3f} ({'PASS' if result.passed else 'FAIL'})")
        print(f"  Signals: {result.signals}")
