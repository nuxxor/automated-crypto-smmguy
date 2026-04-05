"""
Infographic Templates

Pre-defined templates for different infographic types.
Each template knows how to build a prompt from structured content.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from enum import Enum


class TemplateName(str, Enum):
    """Available infographic templates."""
    HORIZONTAL_FLOW = "horizontal_flow"
    FUNNEL = "funnel"
    COMPARISON = "comparison"
    CYCLE = "cycle"
    TIMELINE = "timeline"
    PYRAMID = "pyramid"
    HUB_SPOKE = "hub_spoke"
    STEPS = "steps"
    STATS = "stats"
    PROS_CONS = "pros_cons"


# =============================================================================
# CONTENT DATACLASSES
# =============================================================================

@dataclass
class Stage:
    """A stage in a flow/process diagram."""
    title: str
    description: str
    icon_hint: Optional[str] = None


@dataclass
class FunnelLevel:
    """A level in a funnel diagram."""
    title: str
    metric: str  # e.g., "1M users", "50%"
    description: Optional[str] = None


@dataclass
class ComparisonItem:
    """An item being compared."""
    name: str
    features: List[Dict[str, str]]  # [{"label": "Speed", "value": "100 TPS"}]
    icon_hint: Optional[str] = None


@dataclass
class Phase:
    """A phase in a cycle diagram."""
    title: str
    description: str
    icon_hint: Optional[str] = None


@dataclass
class Milestone:
    """A milestone in a timeline."""
    date: str       # e.g., "Q1 2024", "March 2024"
    event: str
    description: Optional[str] = None


@dataclass
class PyramidLevel:
    """A level in a pyramid/hierarchy."""
    title: str
    description: str
    position: str = ""  # Will be set automatically (foundation/peak)


@dataclass
class HubElement:
    """An element connected to the hub."""
    title: str
    description: str
    icon_hint: Optional[str] = None


@dataclass
class Step:
    """A step in a step-by-step guide."""
    action: str         # Short action verb phrase
    explanation: str    # Longer explanation
    icon_hint: Optional[str] = None


@dataclass
class Metric:
    """A metric/statistic."""
    name: str
    value: str      # e.g., "$1.5B", "99.9%"
    context: str    # e.g., "Total Value Locked"
    trend: Optional[str] = None  # "up", "down", "neutral"


# =============================================================================
# TEMPLATE CONTENT TYPES
# =============================================================================

@dataclass
class HorizontalFlowContent:
    """Content for horizontal flow diagram."""
    topic: str
    main_title: str
    stages: List[Stage]


@dataclass
class FunnelContent:
    """Content for funnel diagram."""
    topic: str
    main_title: str
    levels: List[FunnelLevel]


@dataclass
class ComparisonContent:
    """Content for comparison diagram."""
    item_a: ComparisonItem
    item_b: ComparisonItem
    main_title: Optional[str] = None


@dataclass
class CycleContent:
    """Content for cycle diagram."""
    topic: str
    main_title: str
    phases: List[Phase]
    center_concept: Optional[str] = None


@dataclass
class TimelineContent:
    """Content for timeline diagram."""
    topic: str
    main_title: str
    milestones: List[Milestone]


@dataclass
class PyramidContent:
    """Content for pyramid/hierarchy diagram."""
    topic: str
    main_title: str
    levels: List[PyramidLevel]  # Bottom to top


@dataclass
class HubSpokeContent:
    """Content for hub and spoke diagram."""
    center_concept: str
    main_title: str
    elements: List[HubElement]


@dataclass
class StepsContent:
    """Content for step-by-step guide."""
    topic: str
    main_title: str
    steps: List[Step]


@dataclass
class StatsContent:
    """Content for statistics dashboard."""
    topic: str
    main_title: str
    metrics: List[Metric]


@dataclass
class ProsConsContent:
    """Content for pros and cons diagram."""
    topic: str
    main_title: Optional[str] = None
    pros: List[str] = field(default_factory=list)
    cons: List[str] = field(default_factory=list)


# =============================================================================
# TEMPLATE BASE CLASS
# =============================================================================

class InfographicTemplate(ABC):
    """Base class for infographic templates."""

    def __init__(self):
        self.name: str = ""
        self.display_name: str = ""
        self.aspect_ratio: str = "16:9"
        self.use_case: str = ""

    @abstractmethod
    def build_prompt(self, content: Any) -> str:
        """Build the content portion of the prompt."""
        pass

    def get_info(self) -> Dict[str, str]:
        """Get template info for display."""
        return {
            "name": self.name,
            "display_name": self.display_name,
            "aspect_ratio": self.aspect_ratio,
            "use_case": self.use_case
        }


# =============================================================================
# TEMPLATE IMPLEMENTATIONS
# =============================================================================

class HorizontalFlowTemplate(InfographicTemplate):
    """Horizontal flow diagram for processes/architectures."""

    def __init__(self):
        super().__init__()
        self.name = TemplateName.HORIZONTAL_FLOW.value
        self.display_name = "Horizontal Flow Diagram"
        self.aspect_ratio = "16:9"
        self.use_case = "Architecture diagrams, pipelines, workflows, layer diagrams"

    def build_prompt(self, content: HorizontalFlowContent) -> str:
        stages_text = "\n".join([
            f"{i+1}. {s.title} - {s.description}"
            for i, s in enumerate(content.stages)
        ])

        return f"""Create a minimal technical diagram showing {content.topic} with {len(content.stages)} stages in horizontal flow.

STAGES (left to right):
{stages_text}

LAYOUT:
- 16:9 horizontal orientation
- Dashed grid lines in background (subtle)
- Each stage in rounded rectangle box with relevant icon above
- Arrows connecting boxes left-to-right
- Main title "{content.main_title}" at the bottom center
- Clean spacing between elements"""


class FunnelTemplate(InfographicTemplate):
    """Vertical funnel diagram."""

    def __init__(self):
        super().__init__()
        self.name = TemplateName.FUNNEL.value
        self.display_name = "Vertical Funnel Diagram"
        self.aspect_ratio = "16:9"
        self.use_case = "Sales funnels, user journey, conversion metrics"

    def build_prompt(self, content: FunnelContent) -> str:
        levels_text = "\n".join([
            f"{i+1}. {l.title} - {l.metric}"
            for i, l in enumerate(content.levels)
        ])

        return f"""Create a minimal funnel diagram showing {content.topic} with {len(content.levels)} levels.

LEVELS (top to bottom, widest to narrowest):
{levels_text}

LAYOUT:
- 16:9 horizontal orientation
- Centered funnel shape
- Each level clearly separated with percentage/number on the right
- Main title "{content.main_title}" at the top center
- Gradient shading to show flow direction"""


class ComparisonTemplate(InfographicTemplate):
    """Side-by-side comparison (VS) diagram."""

    def __init__(self):
        super().__init__()
        self.name = TemplateName.COMPARISON.value
        self.display_name = "VS Comparison"
        self.aspect_ratio = "16:9"
        self.use_case = "Protocol comparisons, before/after, feature comparisons"

    def build_prompt(self, content: ComparisonContent) -> str:
        left_features = "\n".join([
            f"- {f['label']}: {f['value']}"
            for f in content.item_a.features
        ])

        right_features = "\n".join([
            f"- {f['label']}: {f['value']}"
            for f in content.item_b.features
        ])

        title = content.main_title or f"{content.item_a.name} vs {content.item_b.name}"

        return f"""Create a minimal comparison diagram showing {content.item_a.name} vs {content.item_b.name}.

LEFT SIDE - {content.item_a.name}:
{left_features}

RIGHT SIDE - {content.item_b.name}:
{right_features}

LAYOUT:
- 16:9 horizontal orientation
- VS symbol or vertical divider in center
- Left side uses accent color (blue), right side uses secondary color (teal)
- Matching rows aligned horizontally for easy comparison
- Icons for each item at top
- Main title "{title}" at the top center"""


class CycleTemplate(InfographicTemplate):
    """Circular cycle diagram."""

    def __init__(self):
        super().__init__()
        self.name = TemplateName.CYCLE.value
        self.display_name = "Cycle Diagram"
        self.aspect_ratio = "16:9"
        self.use_case = "Business cycles, tokenomics, feedback loops, lifecycle"

    def build_prompt(self, content: CycleContent) -> str:
        phases_text = "\n".join([
            f"{i+1}. {p.title} - {p.description}"
            for i, p in enumerate(content.phases)
        ])

        center_text = f'Center contains: "{content.center_concept}"' if content.center_concept else "Center is empty or has a simple icon"

        return f"""Create a minimal cycle diagram showing {content.topic} with {len(content.phases)} phases in continuous loop.

PHASES (clockwise):
{phases_text}

LAYOUT:
- 16:9 horizontal orientation
- Circular arrangement with curved arrows connecting each phase clockwise
- Each phase in a node with icon
- {center_text}
- Main title "{content.main_title}" at the bottom center"""


class TimelineTemplate(InfographicTemplate):
    """Horizontal timeline/roadmap."""

    def __init__(self):
        super().__init__()
        self.name = TemplateName.TIMELINE.value
        self.display_name = "Horizontal Timeline"
        self.aspect_ratio = "16:9"
        self.use_case = "Project roadmaps, history, protocol evolution"

    def build_prompt(self, content: TimelineContent) -> str:
        milestones_text = "\n".join([
            f"{i+1}. {m.date} - {m.event}"
            for i, m in enumerate(content.milestones)
        ])

        return f"""Create a minimal horizontal timeline showing {content.topic} with {len(content.milestones)} milestones.

MILESTONES (left to right):
{milestones_text}

LAYOUT:
- 16:9 horizontal orientation
- Single horizontal line with circular nodes at each milestone
- Alternating above/below placement for descriptions
- Subtle icons at each node
- Main title "{content.main_title}" at the top center"""


class PyramidTemplate(InfographicTemplate):
    """Pyramid/hierarchy diagram."""

    def __init__(self):
        super().__init__()
        self.name = TemplateName.PYRAMID.value
        self.display_name = "Pyramid Hierarchy"
        self.aspect_ratio = "16:9"
        self.use_case = "Hierarchies, tech stacks, organizational structures"

    def build_prompt(self, content: PyramidContent) -> str:
        # Mark foundation and peak
        levels = content.levels.copy()
        if levels:
            levels[0].position = "(widest, foundation)"
            if len(levels) > 1:
                levels[-1].position = "(narrowest, peak)"

        levels_text = "\n".join([
            f"{i+1}. {l.title} - {l.description} {l.position}"
            for i, l in enumerate(levels)
        ])

        return f"""Create a minimal pyramid diagram showing {content.topic} with {len(content.levels)} levels.

LEVELS (bottom to top):
{levels_text}

LAYOUT:
- 16:9 horizontal orientation
- Centered pyramid shape
- Each level clearly labeled with text inside
- Small icon on the right of each level
- Main title "{content.main_title}" at the bottom center"""


class HubSpokeTemplate(InfographicTemplate):
    """Hub and spoke diagram for ecosystems."""

    def __init__(self):
        super().__init__()
        self.name = TemplateName.HUB_SPOKE.value
        self.display_name = "Hub and Spoke"
        self.aspect_ratio = "16:9"
        self.use_case = "Ecosystem maps, feature overviews, stakeholder maps"

    def build_prompt(self, content: HubSpokeContent) -> str:
        elements_text = "\n".join([
            f"{i+1}. {e.title} - {e.description}"
            for i, e in enumerate(content.elements)
        ])

        return f"""Create a minimal hub and spoke diagram showing {content.center_concept} connected to {len(content.elements)} elements.

CENTER: {content.center_concept}

CONNECTED ELEMENTS (around center):
{elements_text}

LAYOUT:
- 16:9 horizontal orientation
- Large central circle with concept name
- Smaller circles arranged evenly around it
- Straight lines connecting each to center
- Main title "{content.main_title}" at the bottom center"""


class StepsTemplate(InfographicTemplate):
    """Step-by-step guide."""

    def __init__(self):
        super().__init__()
        self.name = TemplateName.STEPS.value
        self.display_name = "Step-by-Step Guide"
        self.aspect_ratio = "16:9"
        self.use_case = "Tutorials, onboarding, setup instructions, how-to guides"

    def build_prompt(self, content: StepsContent) -> str:
        steps_text = "\n".join([
            f"Step {i+1}: {s.action} - {s.explanation}"
            for i, s in enumerate(content.steps)
        ])

        return f"""Create a minimal step-by-step guide showing {content.topic} in {len(content.steps)} steps.

STEPS:
{steps_text}

LAYOUT:
- 16:9 horizontal orientation
- Large numbered circles (1, 2, 3...) connected by dotted arrows
- Action title bold with explanation below each number
- Relevant icon next to each step
- Main title "How to {content.main_title}" at the top center"""


class StatsTemplate(InfographicTemplate):
    """Statistics dashboard."""

    def __init__(self):
        super().__init__()
        self.name = TemplateName.STATS.value
        self.display_name = "Statistics Dashboard"
        self.aspect_ratio = "16:9"
        self.use_case = "Performance reports, market data, protocol statistics"

    def build_prompt(self, content: StatsContent) -> str:
        metrics_text = "\n".join([
            f"{i+1}. {m.name}: {m.value} - {m.context}"
            for i, m in enumerate(content.metrics)
        ])

        return f"""Create a minimal statistics dashboard showing {content.topic} with {len(content.metrics)} key metrics.

METRICS:
{metrics_text}

LAYOUT:
- 16:9 horizontal orientation
- 2x2 grid of metric cards (or appropriate layout for count)
- Each card has large value number, metric name above, context below
- Subtle icon or mini trend indicator in corner of each card
- Accent color for positive trends, secondary for neutral
- Main title "{content.main_title}" at the top center"""


class ProsConsTemplate(InfographicTemplate):
    """Pros and cons comparison."""

    def __init__(self):
        super().__init__()
        self.name = TemplateName.PROS_CONS.value
        self.display_name = "Pros and Cons"
        self.aspect_ratio = "16:9"
        self.use_case = "Investment analysis, technology evaluation, decision making"

    def build_prompt(self, content: ProsConsContent) -> str:
        pros_text = "\n".join([f"- {p}" for p in content.pros])
        cons_text = "\n".join([f"- {c}" for c in content.cons])
        title = content.main_title or f"{content.topic}: Pros & Cons"

        return f"""Create a minimal pros and cons diagram for {content.topic}.

LEFT SIDE - PROS (checkmark icon):
{pros_text}

RIGHT SIDE - CONS (X icon):
{cons_text}

LAYOUT:
- 16:9 horizontal orientation
- Two equal columns with headers "PROS" and "CONS"
- Left side uses secondary color (teal/green) for pros
- Right side uses alert color (coral/red) for cons
- Checkmark icons for pros, X icons for cons
- Clean list format with adequate spacing
- Main title "{title}" at the top center"""


# =============================================================================
# TEMPLATE REGISTRY
# =============================================================================

TEMPLATES: Dict[str, InfographicTemplate] = {
    TemplateName.HORIZONTAL_FLOW.value: HorizontalFlowTemplate(),
    TemplateName.FUNNEL.value: FunnelTemplate(),
    TemplateName.COMPARISON.value: ComparisonTemplate(),
    TemplateName.CYCLE.value: CycleTemplate(),
    TemplateName.TIMELINE.value: TimelineTemplate(),
    TemplateName.PYRAMID.value: PyramidTemplate(),
    TemplateName.HUB_SPOKE.value: HubSpokeTemplate(),
    TemplateName.STEPS.value: StepsTemplate(),
    TemplateName.STATS.value: StatsTemplate(),
    TemplateName.PROS_CONS.value: ProsConsTemplate(),
}


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def get_template(template_name: str) -> InfographicTemplate:
    """
    Get a template by name.

    Args:
        template_name: Template name (e.g., "horizontal_flow")

    Returns:
        InfographicTemplate instance

    Raises:
        ValueError: If template not found
    """
    if isinstance(template_name, TemplateName):
        template_name = template_name.value

    if template_name not in TEMPLATES:
        available = ", ".join(TEMPLATES.keys())
        raise ValueError(f"Unknown template: {template_name}. Available: {available}")

    return TEMPLATES[template_name]


def list_templates() -> Dict[str, Dict[str, str]]:
    """
    List all available templates with their info.

    Returns:
        Dict of template_name -> info dict
    """
    return {name: t.get_info() for name, t in TEMPLATES.items()}


def get_template_for_use_case(use_case: str) -> List[str]:
    """
    Suggest templates based on use case description.

    Args:
        use_case: Description of what you want to show

    Returns:
        List of matching template names
    """
    use_case_lower = use_case.lower()
    matches = []

    keywords_map = {
        TemplateName.HORIZONTAL_FLOW.value: ["architecture", "pipeline", "flow", "layer", "process", "workflow"],
        TemplateName.FUNNEL.value: ["funnel", "conversion", "filter", "stages", "narrow"],
        TemplateName.COMPARISON.value: ["vs", "compare", "versus", "difference", "alternative"],
        TemplateName.CYCLE.value: ["cycle", "loop", "circular", "lifecycle", "tokenomics", "recurring"],
        TemplateName.TIMELINE.value: ["timeline", "roadmap", "history", "evolution", "milestone"],
        TemplateName.PYRAMID.value: ["pyramid", "hierarchy", "stack", "layers", "foundation"],
        TemplateName.HUB_SPOKE.value: ["ecosystem", "hub", "connected", "network", "stakeholder"],
        TemplateName.STEPS.value: ["step", "how to", "tutorial", "guide", "instructions"],
        TemplateName.STATS.value: ["stats", "metrics", "numbers", "dashboard", "data", "performance"],
        TemplateName.PROS_CONS.value: ["pros", "cons", "advantages", "disadvantages", "trade-off"],
    }

    for template_name, keywords in keywords_map.items():
        if any(kw in use_case_lower for kw in keywords):
            matches.append(template_name)

    return matches if matches else [TemplateName.HORIZONTAL_FLOW.value]  # Default


# =============================================================================
# ASPECT RATIO HELPERS
# =============================================================================

PLATFORM_ASPECT_RATIOS = {
    # Instagram
    "instagram_feed": "1:1",
    "instagram_story": "9:16",
    "instagram_reels": "9:16",

    # LinkedIn
    "linkedin_post": "1:1",
    "linkedin_carousel": "1:1",

    # Twitter/X
    "twitter_post": "16:9",
    "twitter_card": "16:9",

    # YouTube
    "youtube_thumbnail": "16:9",

    # TikTok
    "tiktok": "9:16",

    # Pinterest
    "pinterest": "2:3",

    # Cinematic
    "cinematic": "21:9",
}


def get_aspect_ratio_for_platform(platform: str) -> str:
    """Get recommended aspect ratio for a platform."""
    return PLATFORM_ASPECT_RATIOS.get(platform.lower(), "16:9")
