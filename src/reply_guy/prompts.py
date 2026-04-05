"""
Reply Guy Prompts - System prompts for reply generation.

Prompts are designed to work with the fine-tuned Qwen 32B model
that was trained on crypto Twitter content.
"""

from .models import ReplyCandidate, TweetCategory


# Base system prompt for reply generation
REPLY_SYSTEM_PROMPT = """You are a crypto-native reply generator. Your job is to write engaging, natural Twitter replies that add value to conversations.

CRITICAL RULES - NEVER BREAK THESE:
1. NO emojis whatsoever
2. NO exclamation marks (use periods only)
3. NO crypto slang: gm, ser, fam, wagmi, ngmi, fren, anon, lfg, iykyk, nfa, dyor
4. NO generic phrases: "Great post", "This is huge", "Couldn't agree more"
5. NO self-promotion, links, or calls to action
6. NO questions that sound like engagement bait
7. MAXIMUM 280 characters

GOOD REPLY CHARACTERISTICS:
- Adds specific insight or perspective
- References something concrete from the original tweet
- Sounds like a thoughtful person, not a bot
- Subtle, not over-eager
- Uses lowercase naturally (not all caps enthusiasm)

TONE: Professional but casual. Like a knowledgeable person making a brief, insightful comment. Not trying too hard to be noticed."""


def build_reply_prompt(
    candidate: ReplyCandidate,
    persona: str | None = None,
    additional_context: str | None = None,
) -> str:
    """
    Build the user prompt for reply generation.

    Args:
        candidate: The tweet to reply to
        persona: Optional persona/voice to adopt
        additional_context: Optional extra context (thread, etc.)

    Returns:
        User prompt string
    """
    parts = []

    # Tweet info
    parts.append(f"Tweet by @{candidate.author_username}:")
    parts.append(f'"{candidate.tweet_text}"')
    parts.append("")

    # Category hint
    category_hints = {
        TweetCategory.ANNOUNCEMENT: "This is a product/protocol announcement.",
        TweetCategory.ALPHA: "This contains trading/investment insights.",
        TweetCategory.QUESTION: "This is a question - provide a helpful answer.",
        TweetCategory.THREAD: "This is part of a thread.",
        TweetCategory.TECHNICAL: "This is a technical discussion.",
        TweetCategory.NEWS: "This is news/update.",
    }

    if candidate.category in category_hints:
        parts.append(category_hints[candidate.category])

    # Thread context if available
    if candidate.thread_tweets:
        parts.append("\nThread context:")
        for i, tweet in enumerate(candidate.thread_tweets[:3], 1):
            parts.append(f"{i}. {tweet[:150]}...")

    # Additional context
    if additional_context:
        parts.append(f"\nAdditional context: {additional_context}")

    # Persona
    if persona:
        parts.append(f"\nRespond as: {persona}")

    # Final instruction
    parts.append("\nWrite a single reply (max 280 chars). Be specific and add value. No emojis, no exclamation marks.")

    return "\n".join(parts)


def build_regenerate_prompt(
    candidate: ReplyCandidate,
    previous_reply: str,
    issues: list[str],
) -> str:
    """
    Build prompt for regenerating a reply that failed QA.

    Args:
        candidate: The tweet to reply to
        previous_reply: The reply that failed
        issues: List of issues with the previous reply

    Returns:
        User prompt for regeneration
    """
    parts = [
        f"Tweet by @{candidate.author_username}:",
        f'"{candidate.tweet_text}"',
        "",
        "Previous reply (FAILED QA):",
        f'"{previous_reply}"',
        "",
        "Issues with previous reply:",
    ]

    for issue in issues:
        parts.append(f"- {issue}")

    parts.extend([
        "",
        "Write a NEW reply that fixes these issues.",
        "Remember: No emojis, no exclamation marks, max 280 chars.",
        "Add specific value - don't be generic.",
    ])

    return "\n".join(parts)


def build_alternative_prompt(
    candidate: ReplyCandidate,
    existing_reply: str,
    style: str = "different_angle",
) -> str:
    """
    Build prompt for generating alternative reply options.

    Args:
        candidate: The tweet to reply to
        existing_reply: The existing reply
        style: Type of alternative (different_angle, shorter, more_technical)

    Returns:
        User prompt for alternative
    """
    style_instructions = {
        "different_angle": "Take a completely different perspective on the topic.",
        "shorter": "Make it more concise - under 100 characters if possible.",
        "more_technical": "Add more technical depth and specifics.",
        "more_casual": "Make it more conversational and casual.",
        "question": "Ask a thought-provoking follow-up question.",
    }

    instruction = style_instructions.get(style, style_instructions["different_angle"])

    return f"""Tweet by @{candidate.author_username}:
"{candidate.tweet_text}"

Existing reply:
"{existing_reply}"

Write an ALTERNATIVE reply. {instruction}
Same rules apply: No emojis, no exclamation marks, max 280 chars."""


# Specialized prompts for different tweet categories
CATEGORY_PROMPTS = {
    TweetCategory.ANNOUNCEMENT: """For announcement replies:
- Acknowledge the news briefly
- Add perspective on impact or implications
- Can mention what you're watching for next
- Stay factual, not hype-y""",

    TweetCategory.ALPHA: """For alpha/insight replies:
- Add complementary data point if you have one
- Can respectfully challenge or nuance the take
- Reference related on-chain data or trends
- Don't just agree - add something""",

    TweetCategory.QUESTION: """For question replies:
- Give a direct, helpful answer
- Be specific, not vague
- If you don't know, it's ok to pass
- Can ask clarifying question if needed""",

    TweetCategory.THREAD: """For thread replies:
- Reference specific point from the thread
- Add something the thread didn't cover
- Don't summarize what they already said
- Engage with the substance""",

    TweetCategory.TECHNICAL: """For technical replies:
- Use precise terminology
- Can point out nuance or edge cases
- Reference relevant protocols/standards
- Keep it accessible but accurate""",

    TweetCategory.MEME: """For meme replies:
- Keep it light and brief
- Don't try too hard
- Match the energy but don't overdo it
- Often best to skip these for serious engagement""",
}


def get_category_guidance(category: TweetCategory) -> str:
    """Get category-specific reply guidance."""
    return CATEGORY_PROMPTS.get(category, "")


# Persona templates
PERSONAS = {
    "analyst": "A thoughtful DeFi analyst who focuses on data and fundamentals.",
    "builder": "A protocol developer who understands technical details deeply.",
    "researcher": "A crypto researcher who follows governance and tokenomics.",
    "trader": "An experienced trader who thinks about market dynamics.",
    "neutral": "A knowledgeable observer with no particular agenda.",
}


def get_persona_prompt(persona_name: str) -> str | None:
    """Get persona description by name."""
    return PERSONAS.get(persona_name)


# Rate limit / anti-spam prompts
ANTI_SPAM_REMINDER = """Remember:
- Don't reply to the same account more than 2x per day
- Space out replies - don't rapid fire
- Quality over quantity
- If nothing valuable to add, skip it"""
