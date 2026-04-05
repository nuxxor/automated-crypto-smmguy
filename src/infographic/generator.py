"""
Infographic Generator - Gemini 3 Pro Image Preview

Main class for generating infographics using the complete pipeline:
1. RAG retrieval → mechanism information
2. Content building → structured template content
3. Image generation → Gemini 3 Pro Image Preview
4. QA validation → optional quality checks
"""

import base64
import os
import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
from enum import Enum

try:
    import google.generativeai as genai
    from google.generativeai.types import GenerationConfig
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False

from .styles import (
    StylePreset,
    StyleName,
    get_style,
    get_style_block,
    get_safety_instructions,
    get_default_style,
    list_styles,
)
from .templates import (
    TemplateName,
    InfographicTemplate,
    get_template,
    list_templates,
    get_template_for_use_case,
    PLATFORM_ASPECT_RATIOS,
)
from .content_builder import ContentBuilder
from .rag_bridge import RAGBridge, get_infographic_context


# =============================================================================
# CONFIGURATION
# =============================================================================

@dataclass
class GenerationConfig:
    """Configuration for infographic generation."""
    # Style
    style_name: str = "crypto_dark"

    # Image settings
    image_size: str = "2K"  # "1K", "2K", "4K" - MUST be uppercase
    aspect_ratio: Optional[str] = None  # None = use template default

    # QA settings
    enable_qa: bool = True
    max_retries: int = 3
    min_legibility_score: int = 7

    # Output
    output_dir: Optional[str] = None
    filename_prefix: str = "infographic"

    # Cost control
    use_batch: bool = False  # Batch API (cheaper, slower)


@dataclass
class GenerationResult:
    """Result of infographic generation."""
    success: bool
    image_data: Optional[bytes] = None  # Raw PNG/JPEG bytes
    image_base64: Optional[str] = None  # Base64 encoded
    output_path: Optional[str] = None
    attempts: int = 1
    qa_result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    prompt_used: Optional[str] = None
    cost_estimate: float = 0.0  # USD


# =============================================================================
# MAIN GENERATOR CLASS
# =============================================================================

class InfographicGenerator:
    """
    Generate infographics using Gemini 3 Pro Image Preview.

    Complete pipeline:
    1. Retrieve mechanism info from RAG (optional)
    2. Build structured content for template
    3. Generate image with Gemini
    4. Validate with QA checks (optional)

    Usage:
        generator = InfographicGenerator()

        # With RAG context
        result = await generator.generate_from_rag(
            project="eigenlayer",
            topic="restaking",
            template_name="horizontal_flow",
            style_name="crypto_dark"
        )

        # With manual content
        result = await generator.generate(
            template_name="horizontal_flow",
            content=HorizontalFlowContent(...),
            style_name="crypto_dark"
        )

        if result.success:
            # Save to file
            with open("infographic.png", "wb") as f:
                f.write(result.image_data)
    """

    # Model names
    IMAGE_MODEL = "gemini-3-pro-image-preview"
    TEXT_MODEL = "gemini-2.0-flash"  # For QA and content building

    # Pricing (USD)
    PRICES = {
        "1K": 0.134,
        "2K": 0.134,  # Same price as 1K!
        "4K": 0.24,
        "batch_1K": 0.067,
        "batch_2K": 0.067,
        "batch_4K": 0.12,
    }

    # API key environment variable names (for rotation on rate limit)
    API_KEY_ENV_VARS = [
        "GOOGLE_API_KEY",
        "GOOGLE_API_KEY_2",
        "GOOGLE_API_KEY_3",
        "GOOGLE_API_KEY_4",
    ]

    def __init__(
        self,
        api_key: Optional[str] = None,
        qdrant_url: str = "http://localhost:6333",
        collection_name: str = "smm_project_docs"
    ):
        """
        Initialize InfographicGenerator.

        Args:
            api_key: Google AI API key. Falls back to GOOGLE_API_KEY env vars.
            qdrant_url: Qdrant server URL for RAG
            collection_name: Collection name for project docs
        """
        if not HAS_GENAI:
            raise ImportError(
                "google-generativeai package required. "
                "pip install google-generativeai"
            )

        # Collect all available API keys for rotation
        self.api_keys = self._collect_api_keys(api_key)
        if not self.api_keys:
            raise ValueError("No GOOGLE_API_KEY found in environment")

        self.current_key_index = 0
        self._configure_with_current_key()

        # Components (will use current key)
        self.content_builder = ContentBuilder(api_key=self.api_keys[0])
        self.rag_bridge = RAGBridge(
            qdrant_url=qdrant_url,
            collection_name=collection_name,
            api_key=self.api_keys[0]
        )

        # Templates and styles registry
        self.templates = list_templates()
        self.styles = list_styles()

    def _collect_api_keys(self, provided_key: Optional[str] = None) -> List[str]:
        """Collect all available API keys from environment."""
        keys = []

        # Add provided key first
        if provided_key:
            keys.append(provided_key)

        # Add keys from environment
        for env_var in self.API_KEY_ENV_VARS:
            key = os.environ.get(env_var)
            if key and key not in keys:
                keys.append(key)

        return keys

    def _configure_with_current_key(self):
        """Configure genai with current API key and create models."""
        current_key = self.api_keys[self.current_key_index]
        genai.configure(api_key=current_key)

        # Log which key is being used (mask most of it)
        masked_key = f"{current_key[:10]}...{current_key[-4:]}"
        print(f"[InfographicGenerator] Using API key #{self.current_key_index + 1}/{len(self.api_keys)}: {masked_key}")

        # Models
        self.image_model = genai.GenerativeModel(
            model_name=self.IMAGE_MODEL,
            generation_config={
                "response_modalities": ["TEXT", "IMAGE"]  # CRITICAL!
            }
        )
        self.text_model = genai.GenerativeModel(self.TEXT_MODEL)

    def reset_api_keys(self):
        """Reset to first API key. Useful for new generation sessions."""
        self.current_key_index = 0
        self._configure_with_current_key()

    def get_remaining_keys(self) -> int:
        """Get number of remaining API keys that haven't been tried."""
        return len(self.api_keys) - self.current_key_index - 1

    def _rotate_api_key(self) -> bool:
        """
        Rotate to next API key.

        Returns:
            True if rotated successfully, False if no more keys
        """
        if self.current_key_index < len(self.api_keys) - 1:
            self.current_key_index += 1
            self._configure_with_current_key()
            print(f"[InfographicGenerator] Rotated to API key #{self.current_key_index + 1}")
            return True
        return False

    def _is_rate_limit_error(self, error: Exception) -> bool:
        """Check if error is a rate limit / quota error."""
        error_str = str(error).lower()
        return any(x in error_str for x in [
            "429", "quota", "rate limit", "resource exhausted",
            "too many requests", "limit exceeded"
        ])

    # =========================================================================
    # MAIN GENERATION METHODS
    # =========================================================================

    async def generate_from_rag(
        self,
        project: str,
        topic: str,
        template_name: str,
        config: Optional[GenerationConfig] = None,
        additional_instructions: Optional[str] = None
    ) -> GenerationResult:
        """
        Generate infographic using RAG-retrieved content.

        This is the main entry point for automated infographic generation.

        Args:
            project: Project name (e.g., "eigenlayer")
            topic: Topic/mechanism (e.g., "restaking")
            template_name: Template to use (e.g., "horizontal_flow")
            config: Generation configuration
            additional_instructions: Extra guidance for content/image

        Returns:
            GenerationResult with image data
        """
        config = config or GenerationConfig()

        # Step 1: Get RAG context
        rag_context = self.rag_bridge.get_mechanism_context(
            project=project,
            topic=topic,
            template_name=template_name,
            max_tokens=3000
        )

        if not rag_context:
            return GenerationResult(
                success=False,
                error=f"No documentation found for {project}/{topic}. "
                      f"Make sure the project is indexed."
            )

        # Step 2: Build structured content
        content = await self.content_builder.build_content(
            template_name=template_name,
            rag_context=rag_context,
            topic=topic,
            project_name=project,
            additional_instructions=additional_instructions
        )

        # Step 3: Generate image
        return await self.generate(
            template_name=template_name,
            content=content,
            config=config
        )

    async def generate(
        self,
        template_name: str,
        content: Any,
        config: Optional[GenerationConfig] = None
    ) -> GenerationResult:
        """
        Generate infographic from pre-built content.

        Args:
            template_name: Template name
            content: Content dataclass matching template
            config: Generation configuration

        Returns:
            GenerationResult with image data
        """
        config = config or GenerationConfig()

        # Get template and style
        template = get_template(template_name)
        style_block = get_style_block(config.style_name)
        safety_block = get_safety_instructions()

        # Build content prompt
        content_prompt = template.build_prompt(content)

        # Build full prompt
        aspect_ratio = config.aspect_ratio or template.aspect_ratio
        full_prompt = f"""{style_block}

{content_prompt}

{safety_block}"""

        # Generate with retries
        for attempt in range(config.max_retries):
            try:
                # Call Gemini
                response = await self._generate_image(
                    prompt=full_prompt,
                    aspect_ratio=aspect_ratio,
                    image_size=config.image_size
                )

                if not response:
                    continue

                image_data, image_base64 = response

                # QA check
                qa_result = None
                if config.enable_qa:
                    qa_result = await self._run_qa(image_base64)

                    if not self._passes_qa(qa_result, config.min_legibility_score):
                        # Retry with enhanced prompt
                        full_prompt = self._enhance_prompt_from_qa(
                            full_prompt, qa_result
                        )
                        continue

                # Save if output_dir specified
                output_path = None
                if config.output_dir:
                    output_path = self._save_image(
                        image_data,
                        config.output_dir,
                        config.filename_prefix,
                        template_name
                    )

                # Calculate cost
                cost = self.PRICES.get(config.image_size, 0.134)
                if config.use_batch:
                    cost = self.PRICES.get(f"batch_{config.image_size}", cost / 2)

                return GenerationResult(
                    success=True,
                    image_data=image_data,
                    image_base64=image_base64,
                    output_path=output_path,
                    attempts=attempt + 1,
                    qa_result=qa_result,
                    prompt_used=full_prompt,
                    cost_estimate=cost
                )

            except Exception as e:
                if attempt == config.max_retries - 1:
                    return GenerationResult(
                        success=False,
                        error=str(e),
                        attempts=attempt + 1,
                        prompt_used=full_prompt
                    )

        return GenerationResult(
            success=False,
            error="Max retries exceeded",
            attempts=config.max_retries,
            prompt_used=full_prompt
        )

    # =========================================================================
    # INTERNAL METHODS
    # =========================================================================

    async def _generate_image(
        self,
        prompt: str,
        aspect_ratio: str = "16:9",
        image_size: str = "2K"
    ) -> Optional[tuple]:
        """
        Call Gemini to generate image with API key rotation on rate limits.

        Returns:
            Tuple of (image_bytes, base64_string) or None
        """
        last_error = None

        # Try with current key, rotate on rate limit
        while True:
            try:
                response = self.image_model.generate_content(
                    contents=[{"role": "user", "parts": [{"text": prompt}]}],
                    generation_config={
                        "response_modalities": ["TEXT", "IMAGE"],
                        "image_config": {
                            "aspect_ratio": aspect_ratio,
                            "image_size": image_size  # MUST be uppercase
                        }
                    }
                )

                # Extract image from response
                for part in response.candidates[0].content.parts:
                    if hasattr(part, 'inline_data') and part.inline_data:
                        image_base64 = part.inline_data.data
                        image_bytes = base64.b64decode(image_base64)
                        return (image_bytes, image_base64)

                return None

            except Exception as e:
                last_error = e

                # Check if rate limit error
                if self._is_rate_limit_error(e):
                    # Try to rotate to next key
                    if self._rotate_api_key():
                        print(f"[InfographicGenerator] Rate limit hit, retrying with key #{self.current_key_index + 1}...")
                        continue  # Retry with new key
                    else:
                        # No more keys, raise error
                        raise RuntimeError(
                            f"All API keys exhausted due to rate limits. Last error: {e}"
                        )
                else:
                    # Not a rate limit error, raise immediately
                    raise RuntimeError(f"Image generation failed: {e}")

    async def _run_qa(self, image_base64: str) -> Dict[str, Any]:
        """
        Run QA checks on generated image with API key rotation.

        Returns:
            QA result dict with extracted texts, errors, legibility score
        """
        prompt = """Analyze this infographic image:

1. List ALL visible text exactly as written (every word/phrase)
2. Are there any spelling errors? List them.
3. Is there any unwanted text? (watermarks, style descriptions, "minimalist", "blueprint", footer captions)
4. Rate text legibility 1-10 (10 = perfectly clear)

Return ONLY valid JSON:
{"texts": [], "spellingErrors": [], "unwantedText": [], "legibility": 0}"""

        # Try with rotation on rate limit
        while True:
            try:
                response = self.text_model.generate_content(
                    contents=[{
                        "role": "user",
                        "parts": [
                            {"inline_data": {"mime_type": "image/png", "data": image_base64}},
                            {"text": prompt}
                        ]
                    }]
                )

                import json
                text = response.text.strip()

                # Parse JSON
                if text.startswith("```"):
                    text = text.split("```")[1]
                    if text.startswith("json"):
                        text = text[4:]
                text = text.strip()

                return json.loads(text)

            except Exception as e:
                # Check if rate limit error
                if self._is_rate_limit_error(e):
                    if self._rotate_api_key():
                        print(f"[InfographicGenerator QA] Rate limit hit, retrying with key #{self.current_key_index + 1}...")
                        continue
                    # All keys exhausted - return default result
                    return {
                        "texts": [],
                        "spellingErrors": [],
                        "unwantedText": [],
                        "legibility": 5,
                        "error": f"All API keys exhausted: {e}"
                    }

                # Not rate limit - return error result
                return {
                    "texts": [],
                    "spellingErrors": [],
                    "unwantedText": [],
                    "legibility": 5,
                    "error": str(e)
                }

    def _passes_qa(self, qa_result: Dict, min_legibility: int = 7) -> bool:
        """Check if QA result passes quality threshold."""
        if not qa_result:
            return True  # No QA = pass

        # Check for spelling errors
        if qa_result.get("spellingErrors", []):
            return False

        # Check for unwanted text
        if qa_result.get("unwantedText", []):
            return False

        # Check legibility
        if qa_result.get("legibility", 10) < min_legibility:
            return False

        return True

    def _enhance_prompt_from_qa(
        self,
        original_prompt: str,
        qa_result: Dict
    ) -> str:
        """Enhance prompt based on QA failures."""
        additions = []

        if qa_result.get("unwantedText"):
            unwanted = ", ".join(qa_result["unwantedText"])
            additions.append(
                f"\n\nCRITICAL: Do NOT include these texts anywhere in the image: {unwanted}"
            )

        if qa_result.get("spellingErrors"):
            errors = ", ".join(qa_result["spellingErrors"])
            additions.append(
                f"\n\nFix these spelling errors from previous attempt: {errors}"
            )

        if qa_result.get("legibility", 10) < 7:
            additions.append(
                "\n\nMake ALL text LARGER and more legible. Use high contrast. "
                "Ensure text is clearly readable."
            )

        return original_prompt + "".join(additions)

    def _save_image(
        self,
        image_data: bytes,
        output_dir: str,
        prefix: str,
        template_name: str
    ) -> str:
        """Save image to file and return path."""
        import time

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        timestamp = int(time.time())
        filename = f"{prefix}_{template_name}_{timestamp}.png"
        filepath = output_path / filename

        with open(filepath, "wb") as f:
            f.write(image_data)

        return str(filepath)

    # =========================================================================
    # UTILITY METHODS
    # =========================================================================

    def list_available_templates(self) -> Dict[str, Dict]:
        """List all available templates with info."""
        return self.templates

    def list_available_styles(self) -> Dict[str, str]:
        """List all available styles with descriptions."""
        return self.styles

    def suggest_template(self, use_case: str) -> List[str]:
        """Suggest templates for a use case description."""
        return get_template_for_use_case(use_case)

    def get_aspect_ratio_for_platform(self, platform: str) -> str:
        """Get recommended aspect ratio for a platform."""
        return PLATFORM_ASPECT_RATIOS.get(platform.lower(), "16:9")

    def estimate_cost(
        self,
        count: int = 1,
        image_size: str = "2K",
        use_batch: bool = False
    ) -> Dict[str, float]:
        """
        Estimate generation cost.

        Args:
            count: Number of images
            image_size: Image size
            use_batch: Use batch API

        Returns:
            Dict with cost breakdown
        """
        key = f"batch_{image_size}" if use_batch else image_size
        price = self.PRICES.get(key, 0.134)

        return {
            "per_image_usd": price,
            "total_usd": price * count,
            "total_tl": price * count * 35,  # Rough TL estimate
            "image_size": image_size,
            "batch": use_batch
        }


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

async def generate_infographic(
    project: str,
    topic: str,
    template_name: str = "horizontal_flow",
    style_name: str = "crypto_dark",
    output_path: Optional[str] = None
) -> GenerationResult:
    """
    Quick function to generate an infographic.

    Args:
        project: Project name
        topic: Topic/mechanism
        template_name: Template to use
        style_name: Style preset
        output_path: Optional output file path

    Returns:
        GenerationResult
    """
    generator = InfographicGenerator()

    config = GenerationConfig(
        style_name=style_name,
        output_dir=str(Path(output_path).parent) if output_path else None,
        filename_prefix=Path(output_path).stem if output_path else "infographic"
    )

    return await generator.generate_from_rag(
        project=project,
        topic=topic,
        template_name=template_name,
        config=config
    )


def generate_infographic_sync(
    project: str,
    topic: str,
    template_name: str = "horizontal_flow",
    style_name: str = "crypto_dark",
    output_path: Optional[str] = None
) -> GenerationResult:
    """
    Synchronous wrapper for generate_infographic.
    """
    return asyncio.run(generate_infographic(
        project=project,
        topic=topic,
        template_name=template_name,
        style_name=style_name,
        output_path=output_path
    ))
