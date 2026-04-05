"""
SMM Configuration Module

Central configuration for all settings, constants, and environment variables.
"""

from pathlib import Path
from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
BLACKLISTS_DIR = DATA_DIR / "blacklists"
STYLE_GUIDES_DIR = DATA_DIR / "style_guides"


class Settings(BaseSettings):
    """Application settings from environment variables."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Twitter API (twitterapi.io)
    twitter_api_key: str = Field(default="", description="twitterapi.io API key")
    twitter_api_base_url: str = Field(
        default="https://api.twitterapi.io", description="twitterapi.io base URL"
    )

    # Database
    database_url: str = Field(
        default="postgresql+asyncpg://user:pass@localhost:5432/smm",
        description="PostgreSQL connection string",
    )

    # Vector DB
    qdrant_url: str = Field(default="http://localhost:6333", description="Qdrant URL")
    qdrant_collection: str = Field(default="smm_knowledge", description="Qdrant collection name")

    # LLM (local vLLM)
    llm_base_url: str = Field(default="http://localhost:8000/v1", description="vLLM base URL")
    llm_model_70b: str = Field(
        default="meta-llama/Meta-Llama-3-70B-Instruct", description="70B model for polish"
    )
    llm_model_8b: str = Field(
        default="meta-llama/Meta-Llama-3-8B-Instruct", description="8B model for drafts"
    )

    # Embedding
    embedding_model: str = Field(
        default="BAAI/bge-large-en-v1.5", description="Sentence transformer model"
    )
    embedding_device: str = Field(default="cuda", description="cuda or cpu")

    # Security
    encryption_key: str = Field(default="", description="Age/libsodium encryption key")

    # Logging
    log_level: str = Field(default="INFO", description="Log level")

    # Web Search (Brave)
    brave_api_key: str = Field(default="", description="Brave Search API key")

    # Data APIs
    dune_api_key: str = Field(default="", description="Dune Analytics API key")
    cmc_api_key: str = Field(default="", description="CoinMarketCap API key")


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()


# =============================================================================
# BLACKLISTS - AI Detection & Content Filtering
# =============================================================================

def _load_blacklist(filename: str) -> set[str]:
    """Load blacklist from file, ignoring comments and empty lines."""
    filepath = BLACKLISTS_DIR / filename
    if not filepath.exists():
        return set()
    items = set()
    for line in filepath.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            items.add(line.lower())
    return items


# Lazy load blacklists
_banned_emojis: set[str] | None = None
_banned_slang: set[str] | None = None
_banned_phrases: set[str] | None = None


def get_banned_emojis() -> set[str]:
    """Get banned emojis set (2021 crypto bro emojis)."""
    global _banned_emojis
    if _banned_emojis is None:
        _banned_emojis = _load_blacklist("emojis.txt")
    return _banned_emojis


def get_banned_slang() -> set[str]:
    """Get banned slang set (dead crypto slang)."""
    global _banned_slang
    if _banned_slang is None:
        _banned_slang = _load_blacklist("slang.txt")
    return _banned_slang


def get_banned_phrases() -> set[str]:
    """Get banned phrases set (generic AI hype phrases)."""
    global _banned_phrases
    if _banned_phrases is None:
        _banned_phrases = _load_blacklist("phrases.txt")
    return _banned_phrases


# =============================================================================
# EMBEDDING CONFIGURATION
# =============================================================================

EMBEDDING_CONFIG = {
    "model": "BAAI/bge-large-en-v1.5",
    "dimensions": 1024,
    "max_tokens": 512,
    "normalize": True,
}

# =============================================================================
# QDRANT COLLECTION SCHEMA
# =============================================================================

QDRANT_COLLECTION_CONFIG = {
    "name": "smm_knowledge",
    "vectors": {
        "size": 1024,  # BGE-large-en-v1.5
        "distance": "Cosine",
    },
    "payload_schema": {
        "text": "string",
        "source_type": "string",  # docs, tweets, news
        "source_name": "string",
        "project_id": "string",
        "created_at": "datetime",
        "metadata": "json",
    },
}

# =============================================================================
# LLM CONFIGURATION
# =============================================================================

LLM_CONFIG = {
    "primary": {
        "model": "meta-llama/Meta-Llama-3-70B-Instruct",
        "quantization": "4-bit NF4 / Q4_K_M / exl2 3.5bpw",
        "vram_usage": "~26-28 GB",
        "use_for": ["final polish", "important tweets"],
    },
    "draft": {
        "model": "meta-llama/Meta-Llama-3-8B-Instruct",
        "quantization": "4-bit",
        "vram_usage": "~6-8 GB",
        "use_for": ["bulk drafts", "A/B testing"],
    },
}

# =============================================================================
# SAFETY LIMITS
# =============================================================================

SAFETY_LIMITS = {
    "max_tweets_per_hour": 5,
    "max_tweets_per_day": 15,
    "min_interval_seconds": 300,  # 5 min between tweets
    "duplicate_check_window_days": 7,
    "max_generation_attempts": 3,
}

# =============================================================================
# 2026 STYLE RULES
# =============================================================================

APPROVED_EMOJIS = {"🧡", "📊", "🤔", "😅", "🎉", "🧵", "🔹", "👻"}

APPROVED_HOOKS = [
    "Wrong answers only",
    "What's your",
    "Genuinely curious",
    "is live",
    "is now",
    "Introducing",
]

# =============================================================================
# REFERENCE ACCOUNTS (Competitors to Monitor)
# =============================================================================

REFERENCE_ACCOUNTS = {
    # Major Exchanges
    "exchanges": [
        "coinbase", "binance", "krakenfx", "OKX", "BybitOfficial",
        "HTX_Global", "bitget_global", "gemini", "Bitstamp",
    ],
    # L1/L2 Protocols
    "l1_l2": [
        "solana", "Optimism", "arbitrum", "zksync", "base",
        "Starknet", "avaborchq", "NEARProtocol", "SuiNetwork",
        "cosmaborceostelegram", "injective", "SEINetwork", "monad_xyz",
    ],
    # DeFi Protocols
    "defi": [
        "Uniswap", "aave", "HyperliquidX", "ethena_labs", "MakerDAO",
        "CurveFinance", "LidoFinance", "pendle_fi", "GMX_IO",
        "1inch", "SynthetixIO", "dYdX", "RocketPool_net",
    ],
    # Infrastructure & Tools
    "infrastructure": [
        "circle", "graphprotocol", "Dune", "chainalysis",
        "naborceenLabs", "Alchemy", "Zkcity", "LayerZero_Core",
        "wormhole", "eigenlayer", "PythNetwork",
    ],
    # AI + Crypto
    "ai_crypto": [
        "rendernetwork", "FetchAI", "oceanprotocol", "virtuals_io",
        "ai16zdao", "truth_terminal",
    ],
    # News & Research
    "news_research": [
        "theaborcelock__", "TheDefiant_", "MessariCrypto", "glassnode",
        "intotheaborcelock", "santaborceimentfeed", "CoinMetrics",
    ],
}

# Flatten for easy iteration
ALL_REFERENCE_ACCOUNTS = [
    handle for handles in REFERENCE_ACCOUNTS.values() for handle in handles
]

# =============================================================================
# TWITTER API ENDPOINTS
# =============================================================================

TWITTER_API_ENDPOINTS = {
    "user_info": "/twitter/user/info",
    "user_tweets": "/twitter/user/last_tweets",
    "advanced_search": "/twitter/tweet/advanced_search",
    "tweet_replies": "/twitter/tweet/replies",
    "thread_context": "/twitter/tweet/thread_context",
    "user_login": "/twitter/user_login_v3",
    "send_tweet": "/twitter/send_tweet_v3",
    "user_stream": "/oapi/x_user_stream/",
    # VIP Discovery endpoints
    "user_followings": "/twitter/user/followings",
    "user_followers": "/twitter/user/followers",
    "verified_followers": "/twitter/user/verifiedFollowers",
    "list_members": "/twitter/list/members",
    "trends": "/twitter/trends",
}

# API costs per 1000 requests
TWITTER_API_COSTS = {
    "user_info": 0.18,
    "user_tweets": 0.15,
    "advanced_search": 0.15,
    "tweet_replies": 0.15,
    "thread_context": 0.15,
    "user_followings": 0.18,
    "user_followers": 0.18,
    "verified_followers": 0.30,
    "list_members": 0.15,
    "trends": 0.15,
}
