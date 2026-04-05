#!/usr/bin/env python3
"""
Final fine-tune data preparation script.

Creates high-quality training data in multiple formats:
1. ShareGPT format (for Axolotl, LLaMA-Factory)
2. Alpaca format (for simple fine-tuning)
3. Raw conversations (for custom training)

Quality filters:
- Minimum 50 characters
- Maximum 280 characters (tweet limit)
- No URL-only tweets
- No single-word tweets
- High engagement priority
"""

import json
import random
from pathlib import Path
from collections import defaultdict
import re

# Paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw_tweets"
FINETUNE_DIR = DATA_DIR / "finetune"

FINETUNE_DIR.mkdir(parents=True, exist_ok=True)

# Categories
CATEGORIES = {
    "exchanges": ["coinbase", "binance", "krakenfx"],
    "l1_l2": ["solana", "Optimism", "arbitrum", "zksync"],
    "defi": ["Uniswap", "aave", "HyperliquidX", "ethena_labs"],
    "infrastructure": ["circle", "graphprotocol", "Dune"],
}

# System prompts for different styles
# IMPORTANT: All prompts include number guard to prevent hallucination
NUMBER_GUARD = """
CRITICAL RULE: Only include specific numbers, percentages, or metrics if they are explicitly provided in the prompt. Never invent statistics."""

SYSTEM_PROMPTS = {
    "exchanges": f"""You are a professional social media manager for a major cryptocurrency exchange. Your writing style:
- Professional and trustworthy tone
- Clear, concise announcements
- No hype or speculation
- Focus on product features and user benefits
- Occasional humor that fits brand voice
{NUMBER_GUARD}""",

    "l1_l2": f"""You are a social media manager for a blockchain protocol (L1/L2). Your writing style:
- Technical but accessible
- Developer-focused content when appropriate
- Ecosystem growth highlights
- Community-first approach
- Substance over hype
{NUMBER_GUARD}""",

    "defi": f"""You are a social media manager for a DeFi protocol. Your writing style:
- Clear explanations of complex mechanics
- Data-driven (TVL, volume, yields) - but only cite numbers given to you
- Integration announcements
- Risk-aware messaging
- No financial advice
{NUMBER_GUARD}""",

    "infrastructure": f"""You are a social media manager for crypto infrastructure/analytics company. Your writing style:
- Data and insights focused
- Industry analysis
- Platform feature highlights
- Educational content
- Professional tone
{NUMBER_GUARD}"""
}

# Content type prompts
CONTENT_TYPE_PROMPTS = {
    "announcement": "Write a tweet announcing {topic}",
    "milestone": "Write a tweet celebrating this milestone: {topic}",
    "engagement": "Write an engaging tweet that encourages community interaction about {topic}",
    "education": "Write an educational tweet explaining {topic}",
    "technical_update": "Write a tweet about this technical update: {topic}",
    "general": "Write a tweet about {topic}",
}

MENTION_RE = re.compile(r"@[A-Za-z0-9_]{1,15}")
HASHTAG_RE = re.compile(r"#[A-Za-z0-9_]{1,30}")
TOKEN_RE = re.compile(r"[#$@]?[A-Za-z0-9][A-Za-z0-9_+./-]*")

PROMO_PATTERNS = [
    re.compile(r"\b(giveaway|contest|sweepstakes|raffle|prize|prizes|winner|winners)\b", re.IGNORECASE),
    re.compile(r"\b(retweet|rt)\b.*\b(win|giveaway|contest|prize)\b", re.IGNORECASE),
    re.compile(r"\b(like|follow)\b.*\b(retweet|rt|share)\b", re.IGNORECASE),
    re.compile(r"\b(tag|mention)\b.*\b(friend|friends|win|contest)\b", re.IGNORECASE),
    # Additional promo patterns
    re.compile(r"\b(giving away|up for grabs)\b", re.IGNORECASE),
    re.compile(r"\$?\d+[KMB]?\s*(prize|reward|bonus)\b", re.IGNORECASE),
    re.compile(r"\b(enter|entries|entry)\b.*\b(win|winning)\b", re.IGNORECASE),
    re.compile(r"\b(airdrop|free\s+tokens?|claim\s+your)\b", re.IGNORECASE),
]

# Hype language patterns (crypto slang, emojis)
HYPE_PATTERNS = [
    re.compile(r"\U0001F680"),  # rocket emoji
    re.compile(r"\bba+se+d\b", re.IGNORECASE),  # "based", "baaased"
    re.compile(r"[\U0001F48E\U0001F64C]"),  # diamond, raised hands
    re.compile(r"\b(wagmi|lfg|gm|ngmi|fren|ser|hodl)\b", re.IGNORECASE),
]

# Latin alphabet ranges for non-Latin detection
LATIN_RANGES = (
    (0x0000, 0x007F),  # Basic Latin
    (0x0080, 0x00FF),  # Latin-1 Supplement
    (0x0100, 0x017F),  # Latin Extended-A
    (0x0180, 0x024F),  # Latin Extended-B
    (0x1E00, 0x1EFF),  # Latin Extended Additional
)


def is_latin_char(char: str) -> bool:
    """Check if a character is in Latin ranges."""
    cp = ord(char)
    return any(start <= cp <= end for start, end in LATIN_RANGES)


def get_non_latin_ratio(text: str) -> float:
    """Calculate ratio of non-Latin alphabetic characters."""
    if not text:
        return 0.0
    alpha_chars = [c for c in text if c.isalpha()]
    if not alpha_chars:
        return 0.0
    non_latin = sum(1 for c in alpha_chars if not is_latin_char(c))
    return non_latin / len(alpha_chars)


def has_non_latin_content(text: str, threshold: float = 0.15) -> bool:
    """Check if text has significant non-Latin content (Chinese, Arabic, etc.)."""
    return get_non_latin_ratio(text) > threshold


def has_hype_language(text: str) -> bool:
    """Check for crypto hype slang and emojis."""
    return any(p.search(text) for p in HYPE_PATTERNS)


def has_excessive_special_chars(text: str, threshold: float = 0.35) -> bool:
    """Filter ASCII art and symbol-heavy tweets."""
    if not text:
        return False
    special = sum(1 for c in text if not c.isalnum() and not c.isspace())
    return (special / len(text)) > threshold

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by",
    "for", "from", "in", "into", "is", "it", "its", "it's", "of", "on",
    "or", "our", "that", "the", "their", "these", "this", "those", "to",
    "under", "via", "was", "we", "were", "with", "you", "your",
    "today", "now", "just", "more",
}
IGNORE_KEYWORDS = {"@project", "@protocol", "@exchange"}


def clean_text(text: str) -> str:
    """Clean tweet text."""
    # Remove t.co links
    text = re.sub(r'https?://t\.co/\S+', '', text)
    # Fix HTML entities
    text = text.replace('&amp;', '&')
    text = text.replace('&lt;', '<')
    text = text.replace('&gt;', '>')
    # Normalize mentions to reduce brand memorization
    text = normalize_mentions(text)
    # Remove extra whitespace
    text = ' '.join(text.split())
    return text.strip()

def normalize_mentions(text: str, replacement: str = "@PROJECT") -> str:
    """Replace @handles with a neutral placeholder."""
    return MENTION_RE.sub(replacement, text)

def is_promotional(text: str) -> bool:
    """Filter out contest/giveaway style promos."""
    return any(pattern.search(text) for pattern in PROMO_PATTERNS)

def extract_keywords(text: str, max_keywords: int = 8) -> list[str]:
    """Extract concise keywords to strengthen prompt conditioning.

    Prioritizes:
    1. Metrics with numbers ($1B, 100M, 50%)
    2. Crypto-specific terms (TVL, APY, L2)
    3. Protocol/product names (capitalized words)
    4. Action words (launch, upgrade, partnership)
    """
    keywords: list[str] = []
    seen: set[str] = set()

    # Priority 1: Extract metrics with numbers (e.g., "$18B", "100M", "50%")
    metric_pattern = re.compile(r'[\$€]?\d+(?:\.\d+)?[KMBTkmbt%]?(?:\+)?')
    for match in metric_pattern.findall(text):
        if match and match not in seen:
            keywords.append(match)
            seen.add(match)

    # Priority 2: Crypto-specific terms
    CRYPTO_TERMS = {
        "tvl", "apy", "apr", "defi", "nft", "dao", "dex", "cex",
        "l1", "l2", "l3", "eth", "btc", "sol", "arb", "op",
        "staking", "restaking", "yield", "liquidity", "bridge",
        "mainnet", "testnet", "upgrade", "fork", "audit",
        "governance", "proposal", "vote", "snapshot",
    }
    for word in text.lower().split():
        clean_word = word.strip(".,!?:;()[]{}\"'")
        if clean_word in CRYPTO_TERMS and clean_word not in seen:
            keywords.append(clean_word.upper() if len(clean_word) <= 3 else clean_word)
            seen.add(clean_word)

    for raw in TOKEN_RE.findall(text):
        token = raw.strip(".,:;!?()[]{}\"'`")
        if not token:
            continue

        lowered = token.lower()
        if lowered in STOPWORDS or lowered in IGNORE_KEYWORDS:
            continue
        if lowered.isdigit():
            continue
        if len(token) < 3 and not any(ch.isdigit() for ch in token) and not token.isupper():
            if not token.startswith(("$", "#", "@")):
                continue
        if lowered in seen:
            continue

        keywords.append(token)
        seen.add(lowered)
        if len(keywords) >= max_keywords:
            break

    return keywords[:max_keywords]

def build_user_prompt(text: str, content_type: str) -> str:
    """Build a stronger user prompt with keywords."""
    topic = extract_topic(text)
    base = CONTENT_TYPE_PROMPTS.get(content_type, CONTENT_TYPE_PROMPTS["general"]).format(topic=topic)
    keywords = extract_keywords(text)
    if keywords:
        base = f"{base} Keywords: {', '.join(keywords)}."
    return base


def extract_topic(text: str) -> str:
    """Extract topic/theme from tweet for prompting."""
    text_lower = text.lower()

    # Try to extract what the tweet is about
    if "introducing" in text_lower:
        return "a new feature or product launch"
    if "partnership" in text_lower or "collab" in text_lower:
        return "a new partnership"
    if any(w in text_lower for w in ["tvl", "volume", "milestone", "billion", "million", "$"]):
        return "protocol metrics and growth"
    if "upgrade" in text_lower or "v2" in text_lower or "v3" in text_lower:
        return "a protocol upgrade"
    if "?" in text:
        return "engaging the community"
    if any(w in text_lower for w in ["security", "audit", "safe"]):
        return "security and trust"
    if any(w in text_lower for w in ["airdrop", "reward", "earn"]):
        return "rewards and incentives"

    return "your protocol"


def classify_content(text: str) -> str:
    """Classify content type."""
    text_lower = text.lower()

    if any(w in text_lower for w in ["introducing", "announce", "is live", "launching", "partnership"]):
        return "announcement"
    if any(w in text_lower for w in ["?", "wrong answers", "genuinely curious", "what do you"]):
        return "engagement"
    if re.search(r'\d+[BMK%]|\$\d|tvl|volume|milestone|all-time', text_lower):
        return "milestone"
    if any(w in text_lower for w in ["how to", "guide", "learn", "explained", "thread"]):
        return "education"
    if any(w in text_lower for w in ["update", "upgrade", "v2", "v3", "improvement", "fix"]):
        return "technical_update"
    return "general"


def is_high_quality(text: str, min_len: int = 50, max_len: int = 280) -> bool:
    """Check if tweet is high quality for training."""
    if not text:
        return False

    # Length checks
    if len(text) < min_len or len(text) > max_len:
        return False

    # Too few words
    words = text.split()
    if len(words) < 5:
        return False

    # Just a URL or link reference
    if text.strip().startswith("http") or text.strip().startswith("@"):
        return False

    # Just emojis or symbols
    if not any(c.isalpha() for c in text):
        return False

    # Truncated text (ends with incomplete word)
    if text.endswith("...") or text.endswith("…"):
        return False

    # Drop promo/contest style tweets
    if is_promotional(text):
        return False

    # Drop tag-spam
    if len(MENTION_RE.findall(text)) > 3:
        return False
    if len(HASHTAG_RE.findall(text)) > 3:
        return False

    # Drop hype language (wagmi, lfg, rocket emoji, etc.)
    if has_hype_language(text):
        return False

    # Drop ASCII art / symbol-heavy tweets
    if has_excessive_special_chars(text):
        return False

    # Drop non-Latin content (Chinese, Arabic, etc.)
    if has_non_latin_content(text):
        return False

    return True


def get_category(handle: str) -> str:
    """Get category for a handle."""
    for cat, handles in CATEGORIES.items():
        if handle in handles:
            return cat
    return "defi"


def load_all_tweets() -> list[dict]:
    """Load all raw tweets with metadata."""
    all_tweets = []

    for json_file in RAW_DIR.glob("*.json"):
        handle = json_file.stem
        category = get_category(handle)

        with open(json_file) as f:
            tweets = json.load(f)

        for tweet in tweets:
            text = clean_text(tweet.get("text", ""))

            # Re-check quality AFTER cleaning (length may have changed)
            if not is_high_quality(text, min_len=50, max_len=280):
                continue

            # Double-check length bounds after all processing
            if len(text) < 50 or len(text) > 280:
                continue

            # Skip retweets and replies
            if tweet.get("retweeted_tweet") or tweet.get("isReply"):
                continue

            # Get engagement
            likes = tweet.get("likeCount", 0) or 0
            views = tweet.get("viewCount", 0) or 0
            er = likes / views if views > 0 else 0

            all_tweets.append({
                "text": text,
                "handle": handle,
                "category": category,
                "content_type": classify_content(text),
                "engagement_rate": er,
                "likes": likes,
                "tweet_id": tweet.get("id"),
            })

    return all_tweets


def create_sharegpt_format(tweets: list[dict]) -> list[dict]:
    """
    Create ShareGPT format for Axolotl/LLaMA-Factory.

    Format:
    {
        "conversations": [
            {"from": "system", "value": "..."},
            {"from": "human", "value": "..."},
            {"from": "gpt", "value": "..."}
        ]
    }
    """
    examples = []

    for tweet in tweets:
        category = tweet["category"]
        content_type = tweet["content_type"]

        system_prompt = SYSTEM_PROMPTS[category]
        user_prompt = build_user_prompt(tweet["text"], content_type)

        example = {
            "conversations": [
                {"from": "system", "value": system_prompt},
                {"from": "human", "value": user_prompt},
                {"from": "gpt", "value": tweet["text"]}
            ]
        }
        examples.append(example)

    return examples


def create_alpaca_format(tweets: list[dict]) -> list[dict]:
    """
    Create Alpaca format for simple fine-tuning.

    Format:
    {
        "instruction": "...",
        "input": "",
        "output": "..."
    }
    """
    examples = []

    for tweet in tweets:
        category = tweet["category"]
        content_type = tweet["content_type"]

        system_prompt = SYSTEM_PROMPTS[category]
        user_prompt = build_user_prompt(tweet["text"], content_type)

        instruction = f"{system_prompt}\n\n{user_prompt}"

        example = {
            "instruction": instruction,
            "input": "",
            "output": tweet["text"]
        }
        examples.append(example)

    return examples


def create_completion_format(tweets: list[dict]) -> list[dict]:
    """
    Create simple completion format.

    Format:
    {
        "prompt": "...",
        "completion": "..."
    }
    """
    examples = []

    for tweet in tweets:
        category = tweet["category"]
        content_type = tweet["content_type"]

        prompt = f"""<|system|>
{SYSTEM_PROMPTS[category]}
<|user|>
{build_user_prompt(tweet["text"], content_type)}
<|assistant|>
"""

        example = {
            "prompt": prompt,
            "completion": tweet["text"]
        }
        examples.append(example)

    return examples


def main():
    print("=" * 60)
    print("Final Fine-tune Data Preparation")
    print("=" * 60)

    # Load and filter tweets
    print("\nLoading tweets...")
    tweets = load_all_tweets()
    print(f"Loaded {len(tweets)} high-quality tweets")

    # Sort by engagement and take top examples
    tweets.sort(key=lambda x: x["engagement_rate"], reverse=True)

    # Distribution check
    print("\nCategory distribution:")
    cat_counts = defaultdict(int)
    type_counts = defaultdict(int)
    for t in tweets:
        cat_counts[t["category"]] += 1
        type_counts[t["content_type"]] += 1

    for cat, count in sorted(cat_counts.items()):
        print(f"  {cat}: {count}")

    print("\nContent type distribution:")
    for ctype, count in sorted(type_counts.items(), key=lambda x: -x[1]):
        print(f"  {ctype}: {count}")

    # Shuffle and split
    random.seed(42)
    random.shuffle(tweets)

    val_size = int(len(tweets) * 0.1)
    val_tweets = tweets[:val_size]
    train_tweets = tweets[val_size:]

    print(f"\nTrain: {len(train_tweets)}, Val: {len(val_tweets)}")

    # Create different formats
    print("\nCreating ShareGPT format...")
    train_sharegpt = create_sharegpt_format(train_tweets)
    val_sharegpt = create_sharegpt_format(val_tweets)

    print("Creating Alpaca format...")
    train_alpaca = create_alpaca_format(train_tweets)
    val_alpaca = create_alpaca_format(val_tweets)

    print("Creating completion format...")
    train_completion = create_completion_format(train_tweets)
    val_completion = create_completion_format(val_tweets)

    # Save files
    print("\nSaving files...")

    # ShareGPT format (for Axolotl)
    with open(FINETUNE_DIR / "train_sharegpt.json", "w") as f:
        json.dump(train_sharegpt, f, indent=2, ensure_ascii=False)
    with open(FINETUNE_DIR / "val_sharegpt.json", "w") as f:
        json.dump(val_sharegpt, f, indent=2, ensure_ascii=False)

    # Alpaca format (JSONL for compatibility)
    with open(FINETUNE_DIR / "train_alpaca.jsonl", "w") as f:
        for ex in train_alpaca:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    with open(FINETUNE_DIR / "val_alpaca.jsonl", "w") as f:
        for ex in val_alpaca:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    # Also save as JSON array for tools that prefer it
    with open(FINETUNE_DIR / "train_alpaca.json", "w") as f:
        json.dump(train_alpaca, f, indent=2, ensure_ascii=False)
    with open(FINETUNE_DIR / "val_alpaca.json", "w") as f:
        json.dump(val_alpaca, f, indent=2, ensure_ascii=False)

    # Completion format (JSONL)
    with open(FINETUNE_DIR / "train_completion.jsonl", "w") as f:
        for ex in train_completion:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    with open(FINETUNE_DIR / "val_completion.jsonl", "w") as f:
        for ex in val_completion:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    print("\nSaved files:")
    print(f"  - train_sharegpt.json ({len(train_sharegpt)} examples)")
    print(f"  - val_sharegpt.json ({len(val_sharegpt)} examples)")
    print(f"  - train_alpaca.jsonl ({len(train_alpaca)} examples)")
    print(f"  - val_alpaca.jsonl ({len(val_alpaca)} examples)")
    print(f"  - train_alpaca.json (same data, JSON array format)")
    print(f"  - val_alpaca.json (same data, JSON array format)")
    print(f"  - train_completion.jsonl ({len(train_completion)} examples)")
    print(f"  - val_completion.jsonl ({len(val_completion)} examples)")

    # Show samples
    print("\n" + "=" * 60)
    print("SAMPLE EXAMPLES")
    print("=" * 60)

    print("\n--- ShareGPT Format (for Axolotl) ---")
    sample = train_sharegpt[0]
    print(json.dumps(sample, indent=2, ensure_ascii=False)[:800])

    print("\n--- Alpaca Format ---")
    sample = train_alpaca[0]
    print(json.dumps(sample, indent=2, ensure_ascii=False)[:800])

    print("\n" + "=" * 60)
    print("RECOMMENDED: Use train_sharegpt.json with Axolotl or LLaMA-Factory")
    print("=" * 60)


if __name__ == "__main__":
    main()
