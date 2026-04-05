"""
Analysis module - Competitor tweet collection and style extraction.
"""

from src.analysis.ai_detector import AIDetectionResult, InternalAIDetector, check_ai_score
from src.analysis.style_extractor import StyleExtractor, StyleGuide, load_style_guide

# Optional: DB-backed collection requires SQLAlchemy + DB config.
try:
    from src.analysis.collector import CompetitorCollector, run_backfill
except Exception:  # pragma: no cover
    CompetitorCollector = None  # type: ignore[assignment]
    run_backfill = None  # type: ignore[assignment]

__all__ = [
    "StyleExtractor",
    "StyleGuide",
    "load_style_guide",
    "InternalAIDetector",
    "AIDetectionResult",
    "check_ai_score",
]

if CompetitorCollector is not None:  # pragma: no cover
    __all__.extend(["CompetitorCollector", "run_backfill"])
