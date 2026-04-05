"""
Infographic Style Presets

Pre-defined brand styles for consistent infographic generation.
Each style includes colors, typography hints, and visual characteristics.
"""

from dataclasses import dataclass, field
from typing import Dict, Optional
from enum import Enum


class StyleName(str, Enum):
    """Available style presets."""
    CRYPTO_DARK = "crypto_dark"
    CRYPTO_NEON = "crypto_neon"
    SAAS_LIGHT = "saas_light"
    FINTECH_PREMIUM = "fintech_premium"
    DEFI_GRADIENT = "defi_gradient"
    WEB3_MINIMAL = "web3_minimal"


@dataclass
class ColorPalette:
    """Color palette for a style."""
    primary: str        # Main brand color
    accent: str         # Highlight/CTA color
    secondary: str      # Secondary accent (positive indicators)
    alert: str          # Warning/negative color
    background: str     # Background color
    text: str           # Primary text color
    text_secondary: str = "#A0AEC0"  # Secondary text color

    def to_prompt_block(self) -> str:
        """Convert to prompt-friendly format."""
        return f"""Colors:
- Background: {self.background}
- Primary: {self.primary}
- Accent: {self.accent}
- Secondary (positive): {self.secondary}
- Alert (negative): {self.alert}
- Text: {self.text}
- Text Secondary: {self.text_secondary}"""


@dataclass
class StylePreset:
    """Complete style preset for infographic generation."""
    name: str
    display_name: str
    description: str
    colors: ColorPalette
    style_keywords: str      # Visual style description
    typography: str          # Typography guidance
    icon_style: str          # Icon/illustration style
    background_style: str    # Background treatment

    def to_style_block(self) -> str:
        """Generate the [BRAND STYLE] block for prompts."""
        return f"""[BRAND STYLE - {self.display_name}]
{self.style_keywords}

{self.colors.to_prompt_block()}

Typography: {self.typography}
Icons: {self.icon_style}
Background: {self.background_style}
Format: 2K resolution, high contrast, professional quality"""


# =============================================================================
# STYLE PRESETS
# =============================================================================

STYLE_PRESETS: Dict[str, StylePreset] = {
    # -------------------------------------------------------------------------
    # CRYPTO DARK - Default for crypto/blockchain projects
    # -------------------------------------------------------------------------
    StyleName.CRYPTO_DARK: StylePreset(
        name="crypto_dark",
        display_name="Crypto Dark Mode",
        description="Dark blueprint aesthetic for blockchain/crypto content",
        colors=ColorPalette(
            primary="#0B1F3B",      # Dark navy
            accent="#2D6BFF",       # Electric blue
            secondary="#00D4AA",    # Teal (positive)
            alert="#FF6B6B",        # Coral (negative)
            background="#0B1F3B",   # Dark navy
            text="#FFFFFF",         # White
            text_secondary="#8B9DC3"
        ),
        style_keywords="Blueprint aesthetic, dark mode, tech-forward, clean vector graphics, Swiss design influence, grid-based layout",
        typography="Modern sans-serif (Inter/SF Pro style), medium weight headings, high legibility, generous letter-spacing",
        icon_style="Simple line icons, consistent 2px stroke, monochrome with accent highlights",
        background_style="Subtle dashed grid lines, dark navy base, minimal noise texture"
    ),

    # -------------------------------------------------------------------------
    # CRYPTO NEON - Vibrant/energetic crypto aesthetic
    # -------------------------------------------------------------------------
    StyleName.CRYPTO_NEON: StylePreset(
        name="crypto_neon",
        display_name="Crypto Neon",
        description="Vibrant neon aesthetic for DeFi/GameFi content",
        colors=ColorPalette(
            primary="#1A0B2E",      # Deep purple
            accent="#00F5FF",       # Cyan neon
            secondary="#39FF14",    # Neon green
            alert="#FF073A",        # Neon red
            background="#1A0B2E",   # Deep purple
            text="#FFFFFF",
            text_secondary="#B794F6"
        ),
        style_keywords="Neon glow effects, cyberpunk influence, high contrast, glowing edges, futuristic tech",
        typography="Bold geometric sans-serif, strong presence, neon glow on key text",
        icon_style="Glowing outline icons, neon stroke effects, futuristic shapes",
        background_style="Deep purple/black gradient, subtle star field or grid, neon accent lines"
    ),

    # -------------------------------------------------------------------------
    # SAAS LIGHT - Clean corporate for B2B SaaS
    # -------------------------------------------------------------------------
    StyleName.SAAS_LIGHT: StylePreset(
        name="saas_light",
        display_name="SaaS Light Mode",
        description="Clean professional aesthetic for B2B/enterprise content",
        colors=ColorPalette(
            primary="#1A1A2E",      # Near black
            accent="#4F46E5",       # Indigo
            secondary="#10B981",    # Emerald
            alert="#EF4444",        # Red
            background="#FFFFFF",   # White
            text="#1A1A2E",
            text_secondary="#6B7280"
        ),
        style_keywords="Clean corporate, light background, professional, minimal shadows, airy whitespace",
        typography="Clean sans-serif (Inter style), regular weight body, semibold headings",
        icon_style="Filled icons with rounded corners, soft colors, consistent sizing",
        background_style="Pure white or subtle gray (#F9FAFB), minimal decoration, clean edges"
    ),

    # -------------------------------------------------------------------------
    # FINTECH PREMIUM - Sophisticated financial aesthetic
    # -------------------------------------------------------------------------
    StyleName.FINTECH_PREMIUM: StylePreset(
        name="fintech_premium",
        display_name="Fintech Premium",
        description="Premium dark aesthetic for financial/trading content",
        colors=ColorPalette(
            primary="#0D1421",      # Deep dark blue
            accent="#00C9A7",       # Mint green
            secondary="#FFD700",    # Gold
            alert="#FF4757",        # Bright red
            background="#0D1421",   # Deep dark blue
            text="#FFFFFF",
            text_secondary="#8892B0"
        ),
        style_keywords="Premium dark, gold accents, sophisticated, data-driven aesthetic, trading terminal inspiration",
        typography="Elegant sans-serif, thin/light weights for data, bold for emphasis",
        icon_style="Refined line icons, gold accent strokes, financial symbols",
        background_style="Deep gradient, subtle radial glow, premium feel"
    ),

    # -------------------------------------------------------------------------
    # DEFI GRADIENT - Modern gradient aesthetic
    # -------------------------------------------------------------------------
    StyleName.DEFI_GRADIENT: StylePreset(
        name="defi_gradient",
        display_name="DeFi Gradient",
        description="Modern gradient aesthetic for DeFi protocols",
        colors=ColorPalette(
            primary="#667EEA",      # Purple-blue
            accent="#F093FB",       # Pink
            secondary="#4ECCA3",    # Mint
            alert="#FF6B6B",        # Coral
            background="#1A1A2E",   # Dark base
            text="#FFFFFF",
            text_secondary="#A0AEC0"
        ),
        style_keywords="Modern gradients, purple-to-pink flow, smooth transitions, contemporary DeFi aesthetic",
        typography="Rounded sans-serif, friendly but professional, gradient text for headings",
        icon_style="Gradient-filled icons, smooth curves, modern app-style",
        background_style="Dark base with gradient overlays, mesh gradient effects, soft glows"
    ),

    # -------------------------------------------------------------------------
    # WEB3 MINIMAL - Ultra-clean minimal
    # -------------------------------------------------------------------------
    StyleName.WEB3_MINIMAL: StylePreset(
        name="web3_minimal",
        display_name="Web3 Minimal",
        description="Ultra-minimal aesthetic for documentation/technical content",
        colors=ColorPalette(
            primary="#111827",      # Near black
            accent="#3B82F6",       # Blue
            secondary="#22C55E",    # Green
            alert="#EF4444",        # Red
            background="#FAFAFA",   # Off-white
            text="#111827",
            text_secondary="#6B7280"
        ),
        style_keywords="Ultra-minimal, documentation style, maximum clarity, technical precision, no decoration",
        typography="Monospace for code/data, clean sans for labels, high contrast",
        icon_style="Simple geometric shapes, single color, minimal stroke",
        background_style="Nearly white, very subtle grid, documentation-like"
    ),
}


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def get_style(style_name: str) -> StylePreset:
    """
    Get a style preset by name.

    Args:
        style_name: Style name (e.g., "crypto_dark")

    Returns:
        StylePreset object

    Raises:
        ValueError: If style not found
    """
    # Handle enum or string
    if isinstance(style_name, StyleName):
        style_name = style_name.value

    if style_name not in STYLE_PRESETS:
        available = ", ".join(STYLE_PRESETS.keys())
        raise ValueError(f"Unknown style: {style_name}. Available: {available}")

    return STYLE_PRESETS[style_name]


def get_style_block(style_name: str) -> str:
    """
    Get the [BRAND STYLE] prompt block for a style.

    Args:
        style_name: Style name

    Returns:
        Formatted style block string
    """
    return get_style(style_name).to_style_block()


def list_styles() -> Dict[str, str]:
    """
    List all available styles with descriptions.

    Returns:
        Dict of style_name -> description
    """
    return {
        name: preset.description
        for name, preset in STYLE_PRESETS.items()
    }


def get_default_style() -> str:
    """Get the default style name."""
    return StyleName.CRYPTO_DARK.value


# =============================================================================
# SAFETY INSTRUCTIONS (Constant)
# =============================================================================

SAFETY_INSTRUCTIONS = """
IMPORTANT OUTPUT RULES:
1. Only render the content specified above
2. Do NOT add any:
   - Watermarks or signatures
   - Footer text or captions below the design
   - Style descriptions or meta text
   - "Made with..." or tool attributions
   - Random decorative text
3. The bottom of the image must be clean
4. All text must be exactly as specified - no additions
5. Maintain high legibility - text must be readable
6. Use proper contrast between text and background
""".strip()


def get_safety_instructions() -> str:
    """Get the safety instructions block for prompts."""
    return SAFETY_INSTRUCTIONS
