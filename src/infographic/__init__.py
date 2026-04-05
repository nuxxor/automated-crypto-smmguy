"""
Infographic Generation Module

Generate professional SMM infographics using Gemini 3 Pro Image Preview.

Pipeline:
1. RAG retrieval → Project mechanism information
2. Content building → Structured template content (LLM)
3. Image generation → Gemini 3 Pro Image Preview
4. QA validation → Optional quality checks

Key Components:
- InfographicGenerator: Main class for generation
- Templates: 10 pre-defined infographic layouts
- Styles: Brand style presets (colors, typography)
- ContentBuilder: RAG → structured content conversion
- RAGBridge: Project documentation retrieval

Usage:
    from src.infographic import InfographicGenerator, GenerationConfig

    # Initialize
    generator = InfographicGenerator()

    # Generate from RAG
    result = await generator.generate_from_rag(
        project="eigenlayer",
        topic="restaking",
        template_name="horizontal_flow",
        config=GenerationConfig(
            style_name="crypto_dark",
            enable_qa=True
        )
    )

    if result.success:
        # Save image
        with open("output.png", "wb") as f:
            f.write(result.image_data)
"""

# Main generator
from .generator import (
    InfographicGenerator,
    GenerationConfig,
    GenerationResult,
    generate_infographic,
    generate_infographic_sync,
)

# Templates
from .templates import (
    # Enums
    TemplateName,
    # Content types
    HorizontalFlowContent, Stage,
    FunnelContent, FunnelLevel,
    ComparisonContent, ComparisonItem,
    CycleContent, Phase,
    TimelineContent, Milestone,
    PyramidContent, PyramidLevel,
    HubSpokeContent, HubElement,
    StepsContent, Step,
    StatsContent, Metric,
    ProsConsContent,
    # Functions
    get_template,
    list_templates,
    get_template_for_use_case,
    get_aspect_ratio_for_platform,
    PLATFORM_ASPECT_RATIOS,
)

# Styles
from .styles import (
    StyleName,
    StylePreset,
    ColorPalette,
    get_style,
    get_style_block,
    list_styles,
    get_default_style,
    get_safety_instructions,
    STYLE_PRESETS,
)

# Content building
from .content_builder import (
    ContentBuilder,
    build_content_sync,
)

# RAG integration
from .rag_bridge import (
    RAGBridge,
    get_infographic_context,
    get_infographic_context_expanded,
    suggest_topics,
    PROJECT_TOPIC_SUGGESTIONS,
)


__all__ = [
    # Main generator
    "InfographicGenerator",
    "GenerationConfig",
    "GenerationResult",
    "generate_infographic",
    "generate_infographic_sync",

    # Template enums and types
    "TemplateName",
    "HorizontalFlowContent", "Stage",
    "FunnelContent", "FunnelLevel",
    "ComparisonContent", "ComparisonItem",
    "CycleContent", "Phase",
    "TimelineContent", "Milestone",
    "PyramidContent", "PyramidLevel",
    "HubSpokeContent", "HubElement",
    "StepsContent", "Step",
    "StatsContent", "Metric",
    "ProsConsContent",
    "get_template",
    "list_templates",
    "get_template_for_use_case",
    "get_aspect_ratio_for_platform",
    "PLATFORM_ASPECT_RATIOS",

    # Style types
    "StyleName",
    "StylePreset",
    "ColorPalette",
    "get_style",
    "get_style_block",
    "list_styles",
    "get_default_style",
    "get_safety_instructions",
    "STYLE_PRESETS",

    # Content building
    "ContentBuilder",
    "build_content_sync",

    # RAG integration
    "RAGBridge",
    "get_infographic_context",
    "get_infographic_context_expanded",
    "suggest_topics",
    "PROJECT_TOPIC_SUGGESTIONS",
]


# Version
__version__ = "1.0.0"
