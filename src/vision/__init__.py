"""
Vision Analysis Module - Qwen3-VL for image/meme analysis

Uses OllamaManager for safe model switching (prevents OOM with Qwen2.5:32b).
"""

from .analyzer import VisionAnalyzer, VisionResult, analyze_image, analyze_meme

__all__ = ["VisionAnalyzer", "VisionResult", "analyze_image", "analyze_meme"]
