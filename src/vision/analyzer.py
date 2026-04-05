"""
Qwen3-VL Vision Analyzer for crypto meme analysis

Uses OllamaManager to prevent OOM when switching between large models
(Qwen2.5:32b for text + Qwen3-VL:30b for vision = 38GB, but only 32GB VRAM)

Usage:
    from src.vision import VisionAnalyzer

    analyzer = VisionAnalyzer()

    # Analyze local image
    result = analyzer.analyze("/path/to/meme.jpg", "What is this meme about?")

    # Analyze URL
    result = analyzer.analyze_url("https://pbs.twimg.com/media/...", "Describe the image")

    # Quick meme analysis
    result = analyzer.analyze_meme("/path/to/meme.jpg")
"""

import base64
import logging
import httpx
from pathlib import Path
from typing import Optional, Union
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# Import OllamaManager for safe model switching
try:
    from src.llm.ollama_manager import OllamaManager, RetryConfig
    HAS_OLLAMA_MANAGER = True
except ImportError:
    HAS_OLLAMA_MANAGER = False
    logger.warning("OllamaManager not available, running without OOM protection")


@dataclass
class VisionResult:
    """Result of vision analysis."""
    description: str
    meme_context: Optional[str] = None
    text_in_image: Optional[str] = None
    sentiment: Optional[str] = None
    crypto_relevance: Optional[str] = None
    raw_response: Optional[str] = None


class VisionAnalyzer:
    """
    Vision analysis using Qwen3-VL via Ollama.

    Specializes in crypto meme/image analysis for content generation.
    """

    def __init__(
        self,
        model: str = "qwen3-vl:30b-a3b",
        ollama_host: str = "http://localhost:11434",
    ):
        """
        Initialize vision analyzer.

        Args:
            model: Ollama model name (default: qwen3-vl:30b-a3b)
            ollama_host: Ollama server URL
        """
        self.model = model
        self.ollama_host = ollama_host
        self._client = None

    @property
    def client(self):
        """Lazy-load httpx client."""
        if self._client is None:
            self._client = httpx.Client(timeout=120.0)
        return self._client

    def _encode_image(self, image_path: Union[str, Path]) -> str:
        """Encode image to base64."""
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")

        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode()

    def _download_and_encode(self, url: str) -> str:
        """Download image from URL and encode to base64."""
        resp = self.client.get(url)
        resp.raise_for_status()
        return base64.b64encode(resp.content).decode()

    def analyze(
        self,
        image: Union[str, Path],
        prompt: str = "Describe this image in detail.",
        think: bool = True,
    ) -> str:
        """
        Analyze an image with a custom prompt.

        Uses OllamaManager to prevent OOM by:
        1. Acquiring exclusive lock
        2. Unloading other large models (e.g., Qwen2.5:32b)
        3. Running vision model
        4. Retry with exponential backoff on OOM

        Args:
            image: Path to local image or URL
            prompt: Analysis prompt
            think: Enable thinking mode for better analysis

        Returns:
            Model's response text
        """
        import ollama

        # Encode image first (before acquiring lock)
        image_str = str(image)
        if image_str.startswith("http"):
            img_data = self._download_and_encode(image_str)
        else:
            img_data = self._encode_image(image)

        # Add thinking instruction if enabled
        if think:
            prompt = f"/think {prompt}"

        def _run_inference():
            response = ollama.chat(
                model=self.model,
                messages=[{
                    'role': 'user',
                    'content': prompt,
                    'images': [img_data]
                }]
            )
            return response['message']['content']

        # Use OllamaManager for safe model switching
        if HAS_OLLAMA_MANAGER:
            retry_config = RetryConfig(
                max_retries=3,
                base_delay=3.0,
                max_delay=30.0,
            )
            try:
                return OllamaManager.run_with_retry(
                    _run_inference,
                    self.model,
                    retry_config
                )
            except Exception as e:
                logger.error(f"Vision analysis failed after retries: {e}")
                raise
        else:
            # Fallback: run without protection
            try:
                return _run_inference()
            except Exception as e:
                logger.error(f"Vision analysis failed: {e}")
                raise

    def analyze_meme(self, image: Union[str, Path]) -> VisionResult:
        """
        Analyze a crypto meme/image for content generation.

        Args:
            image: Path to local image or URL

        Returns:
            VisionResult with structured analysis
        """
        prompt = """Analyze this image for a crypto social media context:

1. **Description**: What is in the image? (people, objects, style, colors)
2. **Text/OCR**: Any text visible in the image? Quote it exactly.
3. **Meme Context**: Is this a meme? What's the joke/message?
4. **Sentiment**: Positive, negative, neutral, funny, educational?
5. **Crypto Relevance**: How does this relate to crypto/blockchain/DeFi?

Format your response as:
DESCRIPTION: [your description]
TEXT_IN_IMAGE: [any text, or "None"]
MEME_CONTEXT: [meme explanation, or "Not a meme"]
SENTIMENT: [one word]
CRYPTO_RELEVANCE: [brief explanation]"""

        raw_response = self.analyze(image, prompt, think=True)

        # Parse structured response
        result = VisionResult(
            description="",
            raw_response=raw_response
        )

        lines = raw_response.split("\n")
        current_field = None
        current_value = []

        for line in lines:
            line = line.strip()
            if line.startswith("DESCRIPTION:"):
                if current_field:
                    setattr(result, current_field, " ".join(current_value).strip())
                current_field = "description"
                current_value = [line.replace("DESCRIPTION:", "").strip()]
            elif line.startswith("TEXT_IN_IMAGE:"):
                if current_field:
                    setattr(result, current_field, " ".join(current_value).strip())
                current_field = "text_in_image"
                current_value = [line.replace("TEXT_IN_IMAGE:", "").strip()]
            elif line.startswith("MEME_CONTEXT:"):
                if current_field:
                    setattr(result, current_field, " ".join(current_value).strip())
                current_field = "meme_context"
                current_value = [line.replace("MEME_CONTEXT:", "").strip()]
            elif line.startswith("SENTIMENT:"):
                if current_field:
                    setattr(result, current_field, " ".join(current_value).strip())
                current_field = "sentiment"
                current_value = [line.replace("SENTIMENT:", "").strip()]
            elif line.startswith("CRYPTO_RELEVANCE:"):
                if current_field:
                    setattr(result, current_field, " ".join(current_value).strip())
                current_field = "crypto_relevance"
                current_value = [line.replace("CRYPTO_RELEVANCE:", "").strip()]
            elif current_field and line:
                current_value.append(line)

        # Set last field
        if current_field:
            setattr(result, current_field, " ".join(current_value).strip())

        # Fallback: if parsing failed, use raw response as description
        if not result.description:
            result.description = raw_response

        return result

    def extract_text(self, image: Union[str, Path]) -> str:
        """
        Extract text from image (OCR).

        Args:
            image: Path to local image or URL

        Returns:
            Extracted text
        """
        prompt = """Extract ALL text visible in this image.
Include everything: titles, labels, captions, watermarks, etc.
If no text is visible, respond with "NO TEXT FOUND".
Only output the extracted text, nothing else."""

        return self.analyze(image, prompt, think=False)

    def describe_style(self, image: Union[str, Path]) -> str:
        """
        Describe the visual style for content inspiration.

        Args:
            image: Path to local image or URL

        Returns:
            Style description
        """
        prompt = """Analyze the visual style of this image:
- Color palette (list main colors)
- Art style (photorealistic, cartoon, minimalist, etc.)
- Composition (centered, asymmetric, etc.)
- Mood (playful, serious, corporate, edgy, etc.)
- Would this work well for crypto social media? Why?"""

        return self.analyze(image, prompt, think=True)


# Convenience functions
def analyze_image(image: Union[str, Path], prompt: str = "Describe this image.") -> str:
    """Quick image analysis."""
    analyzer = VisionAnalyzer()
    return analyzer.analyze(image, prompt)


def analyze_meme(image: Union[str, Path]) -> VisionResult:
    """Quick meme analysis."""
    analyzer = VisionAnalyzer()
    return analyzer.analyze_meme(image)
