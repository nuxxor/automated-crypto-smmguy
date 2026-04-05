"""
Content Builder - RAG to Template Content Conversion

Uses LLM to convert RAG-retrieved mechanism information into
structured template content (stages, phases, metrics, etc.).
"""

import json
import os
from typing import Any, Dict, List, Optional, Union
from dataclasses import asdict

try:
    import google.generativeai as genai
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False

from .templates import (
    TemplateName,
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
)


class ContentBuilder:
    """
    Converts RAG-retrieved information into structured template content.

    Uses a fast/cheap LLM (Gemini Flash) to extract and structure
    information for infographic templates.
    """

    # Model for content structuring (cheap/fast)
    STRUCTURING_MODEL = "gemini-2.0-flash"

    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize ContentBuilder.

        Args:
            api_key: Google AI API key. Falls back to GOOGLE_API_KEY env var.
        """
        if not HAS_GENAI:
            raise ImportError("google-generativeai package required. pip install google-generativeai")

        self.api_key = api_key or os.environ.get("GOOGLE_API_KEY")
        if not self.api_key:
            raise ValueError("GOOGLE_API_KEY not found in environment")

        genai.configure(api_key=self.api_key)
        self.model = genai.GenerativeModel(self.STRUCTURING_MODEL)

    async def build_content(
        self,
        template_name: str,
        rag_context: str,
        topic: str,
        project_name: str,
        additional_instructions: Optional[str] = None
    ) -> Any:
        """
        Build structured content for a template from RAG context.

        Args:
            template_name: Which template to build content for
            rag_context: RAG-retrieved text about the mechanism
            topic: What aspect/topic to focus on
            project_name: Project name (e.g., "EigenLayer")
            additional_instructions: Extra guidance for structuring

        Returns:
            Appropriate content dataclass for the template
        """
        # Get the appropriate builder method
        builder_map = {
            TemplateName.HORIZONTAL_FLOW.value: self._build_horizontal_flow,
            TemplateName.FUNNEL.value: self._build_funnel,
            TemplateName.COMPARISON.value: self._build_comparison,
            TemplateName.CYCLE.value: self._build_cycle,
            TemplateName.TIMELINE.value: self._build_timeline,
            TemplateName.PYRAMID.value: self._build_pyramid,
            TemplateName.HUB_SPOKE.value: self._build_hub_spoke,
            TemplateName.STEPS.value: self._build_steps,
            TemplateName.STATS.value: self._build_stats,
            TemplateName.PROS_CONS.value: self._build_pros_cons,
        }

        if template_name not in builder_map:
            raise ValueError(f"Unknown template: {template_name}")

        return await builder_map[template_name](
            rag_context=rag_context,
            topic=topic,
            project_name=project_name,
            additional_instructions=additional_instructions
        )

    # =========================================================================
    # TEMPLATE-SPECIFIC BUILDERS
    # =========================================================================

    async def _build_horizontal_flow(
        self,
        rag_context: str,
        topic: str,
        project_name: str,
        additional_instructions: Optional[str] = None
    ) -> HorizontalFlowContent:
        """Build content for horizontal flow diagram."""

        prompt = f"""Analyze this technical documentation about {project_name}'s {topic} and extract a horizontal flow/architecture diagram structure.

DOCUMENTATION:
{rag_context}

TASK:
Create a flow diagram with 3-5 stages showing how {topic} works in {project_name}.
Each stage should have:
- A clear, concise title (2-4 words, UPPERCASE)
- A description (1-2 sentences explaining the stage)

{additional_instructions or ""}

Return ONLY valid JSON in this exact format:
{{
    "main_title": "MAIN TITLE IN UPPERCASE",
    "stages": [
        {{"title": "STAGE 1", "description": "What happens in this stage"}},
        {{"title": "STAGE 2", "description": "What happens in this stage"}},
        ...
    ]
}}"""

        response = await self._call_llm(prompt)
        data = self._parse_json(response)

        return HorizontalFlowContent(
            topic=topic,
            main_title=data.get("main_title", f"{project_name.upper()} {topic.upper()}"),
            stages=[
                Stage(title=s["title"], description=s["description"])
                for s in data.get("stages", [])
            ]
        )

    async def _build_funnel(
        self,
        rag_context: str,
        topic: str,
        project_name: str,
        additional_instructions: Optional[str] = None
    ) -> FunnelContent:
        """Build content for funnel diagram."""

        prompt = f"""Analyze this documentation about {project_name}'s {topic} and extract a funnel structure.

DOCUMENTATION:
{rag_context}

TASK:
Create a funnel diagram with 3-5 levels showing how {topic} filters/narrows in {project_name}.
Each level should have:
- A title (2-4 words)
- A metric or percentage (e.g., "100%", "1M users", "$5B")

{additional_instructions or ""}

Return ONLY valid JSON:
{{
    "main_title": "MAIN TITLE",
    "levels": [
        {{"title": "Top Level", "metric": "100%"}},
        {{"title": "Second Level", "metric": "50%"}},
        ...
    ]
}}"""

        response = await self._call_llm(prompt)
        data = self._parse_json(response)

        return FunnelContent(
            topic=topic,
            main_title=data.get("main_title", f"{project_name} {topic}"),
            levels=[
                FunnelLevel(title=l["title"], metric=l["metric"])
                for l in data.get("levels", [])
            ]
        )

    async def _build_comparison(
        self,
        rag_context: str,
        topic: str,
        project_name: str,
        additional_instructions: Optional[str] = None
    ) -> ComparisonContent:
        """Build content for comparison diagram."""

        prompt = f"""Analyze this documentation about {project_name}'s {topic} and create a comparison structure.

DOCUMENTATION:
{rag_context}

TASK:
Create a VS comparison showing {topic} in {project_name} vs an alternative approach.
Each side needs:
- A name (the approach/technology being compared)
- 4-5 features with label and value

{additional_instructions or ""}

Return ONLY valid JSON:
{{
    "item_a": {{
        "name": "{project_name} Approach",
        "features": [
            {{"label": "Feature 1", "value": "Value 1"}},
            {{"label": "Feature 2", "value": "Value 2"}}
        ]
    }},
    "item_b": {{
        "name": "Alternative Approach",
        "features": [
            {{"label": "Feature 1", "value": "Value 1"}},
            {{"label": "Feature 2", "value": "Value 2"}}
        ]
    }}
}}"""

        response = await self._call_llm(prompt)
        data = self._parse_json(response)

        return ComparisonContent(
            item_a=ComparisonItem(
                name=data["item_a"]["name"],
                features=data["item_a"]["features"]
            ),
            item_b=ComparisonItem(
                name=data["item_b"]["name"],
                features=data["item_b"]["features"]
            )
        )

    async def _build_cycle(
        self,
        rag_context: str,
        topic: str,
        project_name: str,
        additional_instructions: Optional[str] = None
    ) -> CycleContent:
        """Build content for cycle diagram."""

        prompt = f"""Analyze this documentation about {project_name}'s {topic} and extract a cyclical process.

DOCUMENTATION:
{rag_context}

TASK:
Create a cycle diagram with 3-6 phases showing how {topic} works in a loop in {project_name}.
Each phase should have:
- A title (2-3 words, action-oriented)
- A description (1 sentence)

{additional_instructions or ""}

Return ONLY valid JSON:
{{
    "main_title": "MAIN TITLE",
    "center_concept": "Core concept in center (optional)",
    "phases": [
        {{"title": "PHASE 1", "description": "What happens"}},
        {{"title": "PHASE 2", "description": "What happens"}},
        ...
    ]
}}"""

        response = await self._call_llm(prompt)
        data = self._parse_json(response)

        return CycleContent(
            topic=topic,
            main_title=data.get("main_title", f"{project_name} {topic}"),
            center_concept=data.get("center_concept"),
            phases=[
                Phase(title=p["title"], description=p["description"])
                for p in data.get("phases", [])
            ]
        )

    async def _build_timeline(
        self,
        rag_context: str,
        topic: str,
        project_name: str,
        additional_instructions: Optional[str] = None
    ) -> TimelineContent:
        """Build content for timeline diagram."""

        prompt = f"""Analyze this documentation about {project_name}'s {topic} and extract a timeline/roadmap.

DOCUMENTATION:
{rag_context}

TASK:
Create a timeline with 4-6 milestones for {topic} in {project_name}.
Each milestone should have:
- A date (e.g., "Q1 2024", "March 2024", "Phase 1")
- An event description (what happened/will happen)

{additional_instructions or ""}

Return ONLY valid JSON:
{{
    "main_title": "MAIN TITLE",
    "milestones": [
        {{"date": "Q1 2024", "event": "What happened"}},
        {{"date": "Q2 2024", "event": "What happened"}},
        ...
    ]
}}"""

        response = await self._call_llm(prompt)
        data = self._parse_json(response)

        return TimelineContent(
            topic=topic,
            main_title=data.get("main_title", f"{project_name} {topic}"),
            milestones=[
                Milestone(date=m["date"], event=m["event"])
                for m in data.get("milestones", [])
            ]
        )

    async def _build_pyramid(
        self,
        rag_context: str,
        topic: str,
        project_name: str,
        additional_instructions: Optional[str] = None
    ) -> PyramidContent:
        """Build content for pyramid diagram."""

        prompt = f"""Analyze this documentation about {project_name}'s {topic} and extract a hierarchical/layered structure.

DOCUMENTATION:
{rag_context}

TASK:
Create a pyramid with 3-5 levels for {topic} in {project_name}.
Levels go from foundation (bottom, widest) to peak (top, narrowest).
Each level should have:
- A title (2-4 words)
- A description (1 sentence)

{additional_instructions or ""}

Return ONLY valid JSON:
{{
    "main_title": "MAIN TITLE",
    "levels": [
        {{"title": "Base Layer", "description": "Foundation layer description"}},
        {{"title": "Middle Layer", "description": "Middle layer description"}},
        {{"title": "Top Layer", "description": "Peak layer description"}}
    ]
}}"""

        response = await self._call_llm(prompt)
        data = self._parse_json(response)

        return PyramidContent(
            topic=topic,
            main_title=data.get("main_title", f"{project_name} {topic}"),
            levels=[
                PyramidLevel(title=l["title"], description=l["description"])
                for l in data.get("levels", [])
            ]
        )

    async def _build_hub_spoke(
        self,
        rag_context: str,
        topic: str,
        project_name: str,
        additional_instructions: Optional[str] = None
    ) -> HubSpokeContent:
        """Build content for hub and spoke diagram."""

        prompt = f"""Analyze this documentation about {project_name}'s {topic} and extract a hub-and-spoke structure.

DOCUMENTATION:
{rag_context}

TASK:
Create a hub-and-spoke diagram for {topic} in {project_name}.
- Center concept: The main/core concept
- 4-6 connected elements around it

Each element should have:
- A title (2-3 words)
- A description (1 sentence about its relationship to center)

{additional_instructions or ""}

Return ONLY valid JSON:
{{
    "main_title": "MAIN TITLE",
    "center_concept": "Core Concept",
    "elements": [
        {{"title": "Element 1", "description": "How it connects to center"}},
        {{"title": "Element 2", "description": "How it connects to center"}},
        ...
    ]
}}"""

        response = await self._call_llm(prompt)
        data = self._parse_json(response)

        return HubSpokeContent(
            center_concept=data.get("center_concept", topic),
            main_title=data.get("main_title", f"{project_name} {topic}"),
            elements=[
                HubElement(title=e["title"], description=e["description"])
                for e in data.get("elements", [])
            ]
        )

    async def _build_steps(
        self,
        rag_context: str,
        topic: str,
        project_name: str,
        additional_instructions: Optional[str] = None
    ) -> StepsContent:
        """Build content for step-by-step guide."""

        prompt = f"""Analyze this documentation about {project_name}'s {topic} and extract a step-by-step process.

DOCUMENTATION:
{rag_context}

TASK:
Create a step-by-step guide for {topic} in {project_name}.
Extract 4-6 clear steps.

Each step should have:
- An action (verb phrase, 3-5 words)
- An explanation (1-2 sentences)

{additional_instructions or ""}

Return ONLY valid JSON:
{{
    "main_title": "Topic Name",
    "steps": [
        {{"action": "Do something", "explanation": "Why and how to do it"}},
        {{"action": "Do next thing", "explanation": "Why and how"}},
        ...
    ]
}}"""

        response = await self._call_llm(prompt)
        data = self._parse_json(response)

        return StepsContent(
            topic=topic,
            main_title=data.get("main_title", topic),
            steps=[
                Step(action=s["action"], explanation=s["explanation"])
                for s in data.get("steps", [])
            ]
        )

    async def _build_stats(
        self,
        rag_context: str,
        topic: str,
        project_name: str,
        additional_instructions: Optional[str] = None
    ) -> StatsContent:
        """Build content for statistics dashboard."""

        prompt = f"""Analyze this documentation about {project_name}'s {topic} and extract key statistics/metrics.

DOCUMENTATION:
{rag_context}

TASK:
Create a statistics dashboard for {topic} in {project_name}.
Extract 4 key metrics.

Each metric should have:
- A name (what is being measured)
- A value (the number/percentage)
- Context (what it means)

{additional_instructions or ""}

Return ONLY valid JSON:
{{
    "main_title": "MAIN TITLE",
    "metrics": [
        {{"name": "Metric Name", "value": "$1.5B", "context": "What this represents"}},
        {{"name": "Metric Name", "value": "99.9%", "context": "What this represents"}},
        ...
    ]
}}"""

        response = await self._call_llm(prompt)
        data = self._parse_json(response)

        return StatsContent(
            topic=topic,
            main_title=data.get("main_title", f"{project_name} {topic}"),
            metrics=[
                Metric(name=m["name"], value=m["value"], context=m["context"])
                for m in data.get("metrics", [])
            ]
        )

    async def _build_pros_cons(
        self,
        rag_context: str,
        topic: str,
        project_name: str,
        additional_instructions: Optional[str] = None
    ) -> ProsConsContent:
        """Build content for pros and cons diagram."""

        prompt = f"""Analyze this documentation about {project_name}'s {topic} and extract pros and cons.

DOCUMENTATION:
{rag_context}

TASK:
Create a pros and cons analysis for {topic} in {project_name}.
Extract 3-5 pros and 3-5 cons.

Each pro/con should be a concise point (5-10 words).

{additional_instructions or ""}

Return ONLY valid JSON:
{{
    "main_title": "Topic: Pros & Cons",
    "pros": [
        "First advantage",
        "Second advantage",
        ...
    ],
    "cons": [
        "First disadvantage",
        "Second disadvantage",
        ...
    ]
}}"""

        response = await self._call_llm(prompt)
        data = self._parse_json(response)

        return ProsConsContent(
            topic=topic,
            main_title=data.get("main_title"),
            pros=data.get("pros", []),
            cons=data.get("cons", [])
        )

    # =========================================================================
    # HELPERS
    # =========================================================================

    async def _call_llm(self, prompt: str) -> str:
        """Call the structuring LLM."""
        response = self.model.generate_content(prompt)
        return response.text

    def _parse_json(self, text: str) -> Dict[str, Any]:
        """Parse JSON from LLM response, handling markdown code blocks."""
        # Remove markdown code blocks if present
        text = text.strip()
        if text.startswith("```json"):
            text = text[7:]
        elif text.startswith("```"):
            text = text[3:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()

        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            # Try to find JSON object in text
            start = text.find("{")
            end = text.rfind("}") + 1
            if start >= 0 and end > start:
                try:
                    return json.loads(text[start:end])
                except json.JSONDecodeError:
                    pass
            raise ValueError(f"Failed to parse JSON from LLM response: {e}\nResponse: {text[:500]}")


# =============================================================================
# SYNC WRAPPER
# =============================================================================

def build_content_sync(
    template_name: str,
    rag_context: str,
    topic: str,
    project_name: str,
    api_key: Optional[str] = None,
    additional_instructions: Optional[str] = None
) -> Any:
    """
    Synchronous wrapper for building content.

    For use in non-async contexts.
    """
    import asyncio

    builder = ContentBuilder(api_key=api_key)

    # Handle running in existing event loop
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop:
        # Already in async context - create new event loop in thread
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor() as executor:
            future = executor.submit(
                asyncio.run,
                builder.build_content(
                    template_name=template_name,
                    rag_context=rag_context,
                    topic=topic,
                    project_name=project_name,
                    additional_instructions=additional_instructions
                )
            )
            return future.result()
    else:
        return asyncio.run(
            builder.build_content(
                template_name=template_name,
                rag_context=rag_context,
                topic=topic,
                project_name=project_name,
                additional_instructions=additional_instructions
            )
        )
