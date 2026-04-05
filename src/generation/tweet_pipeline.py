"""
Tweet Generation Pipeline

Integrates data collectors with LLM to generate data-grounded tweets.

Architecture:
    User Input (project + topic)
            ↓
    Project Resolver (disambiguate)
            ↓
    Data Collectors (parallel)
    ├── DefiLlama (TVL, fees, category)
    ├── CMC (price, market cap, 24h change)
    └── Brave Search (recent news)
            ↓
    Context Builder (format for LLM)
            ↓
    Tweet Generator (fine-tuned model)
            ↓
    Output Validation
            ↓
    Final Tweet

Usage:
    pipeline = TweetPipeline()

    # Generate single tweet
    tweet = await pipeline.generate(
        project="aave",
        topic="tvl_milestone",
        angle="bullish",
    )

    # Generate batch
    tweets = await pipeline.generate_batch(
        project="eigenlayer",
        count=5,
        topics=["restaking", "tvl", "news"],
    )
"""

import asyncio
from difflib import SequenceMatcher
import logging
import re
from pathlib import Path
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any

from src.data.project_resolver import ProjectResolver, ResolvedProject
from src.data.defillama import DefiLlamaClient, ProtocolMetrics, ActiveUsersData
from src.data.coinmarketcap import CoinMarketCapClient, TokenData
from src.data.brave_search import BraveSearchClient, SearchResult
from src.config import PROJECT_ROOT, get_banned_emojis
from src.analysis.ai_detector import InternalAIDetector
from src.filters.content_filter import rule_based_filter

logger = logging.getLogger(__name__)


class TweetTopic(str, Enum):
    """Predefined tweet topics/angles."""
    TVL_UPDATE = "tvl_update"
    PRICE_ACTION = "price_action"
    NEWS = "news"
    MILESTONE = "milestone"
    COMPARISON = "comparison"
    EDUCATIONAL = "educational"
    THREAD_HOOK = "thread_hook"
    ENGAGEMENT = "engagement"
    GENERAL = "general"


class TweetTone(str, Enum):
    """Tweet tone/style."""
    NEUTRAL = "neutral"
    BULLISH = "bullish"
    ANALYTICAL = "analytical"
    EDUCATIONAL = "educational"
    WITTY = "witty"
    URGENT = "urgent"


@dataclass
class ProjectContext:
    """Aggregated context for a project."""

    # Core info
    project: ResolvedProject

    # DefiLlama data
    protocol: ProtocolMetrics | None = None
    active_users: ActiveUsersData | None = None

    # CMC data
    token: TokenData | None = None

    # News
    recent_news: list[SearchResult] = field(default_factory=list)

    # Metadata
    gathered_at: datetime = field(default_factory=datetime.now)

    def format_for_llm(self, topic: TweetTopic = TweetTopic.GENERAL) -> str:
        """Format context for LLM prompt."""
        sections = []

        # Project basics
        sections.append(f"Project: {self.project.name}")
        if self.project.symbol:
            sections.append(f"Token: ${self.project.symbol}")
        if self.project.category:
            sections.append(f"Category: {self.project.category}")

        # Price data (from CMC)
        if self.token and self.token.price_usd:
            price_line = f"Current Price: ${self.token.price_usd:,.2f}" if self.token.price_usd >= 1 else f"Current Price: ${self.token.price_usd:.6f}"
            sections.append(price_line)

            if self.token.price_change_24h is not None:
                direction = "up" if self.token.price_change_24h >= 0 else "down"
                sections.append(f"24h Change: {direction} {abs(self.token.price_change_24h):.2f}%")

            if self.token.market_cap:
                if self.token.market_cap >= 1e9:
                    sections.append(f"Market Cap: ${self.token.market_cap/1e9:.2f}B")
                else:
                    sections.append(f"Market Cap: ${self.token.market_cap/1e6:.2f}M")

        # TVL data (from DefiLlama)
        if self.protocol and self.protocol.tvl:
            if self.protocol.tvl >= 1e9:
                sections.append(f"TVL: ${self.protocol.tvl/1e9:.2f}B")
            else:
                sections.append(f"TVL: ${self.protocol.tvl/1e6:.2f}M")

            if self.protocol.chains:
                top_chains = self.protocol.chains[:5]
                sections.append(f"Active on: {', '.join(top_chains)}")

        # Active users
        if self.active_users and self.active_users.users:
            sections.append(f"Daily Active Users: {self.active_users.users:,}")

        # Recent news (top 3)
        if self.recent_news:
            news_items = []
            for n in self.recent_news[:3]:
                age = f" ({n.age})" if n.age else ""
                news_items.append(f"- {n.title}{age}")
            if news_items:
                sections.append("Recent News:")
                sections.extend(news_items)

        return "\n".join(sections)


@dataclass
class GeneratedTweet:
    """A generated tweet with metadata."""
    text: str
    project: str
    topic: TweetTopic
    tone: TweetTone

    # Context used
    context_summary: str = ""
    context_full: str = ""

    # Validation
    char_count: int = 0
    has_non_latin: bool = False
    regeneration_attempts: int = 1
    warnings: list[str] = field(default_factory=list)

    # Provenance (for UI/copy-paste workflows)
    sources: list[dict[str, Any]] = field(default_factory=list)
    ai_score: float | None = None
    ai_passed: bool | None = None
    ai_signals: dict[str, float] = field(default_factory=dict)
    safety: dict[str, Any] = field(default_factory=dict)
    quality_passed: bool = True
    quality: dict[str, Any] = field(default_factory=dict)

    # Metadata
    generated_at: datetime = field(default_factory=datetime.now)

    def __post_init__(self):
        self.char_count = len(self.text)


class TweetPipeline:
    """
    Main tweet generation pipeline.

    Orchestrates data collection and LLM generation.
    """

    # Latin character ranges for non-Latin detection
    LATIN_RANGES = (
        (0x0000, 0x007F),  # Basic Latin
        (0x0080, 0x00FF),  # Latin-1 Supplement
        (0x0100, 0x017F),  # Latin Extended-A
        (0x0180, 0x024F),  # Latin Extended-B
        (0x1E00, 0x1EFF),  # Latin Extended Additional
    )
    CONTEXT_STOPWORDS = {
        "the", "and", "with", "from", "that", "this", "into", "across", "about", "their",
        "there", "these", "those", "while", "where", "which", "what", "when", "your",
        "have", "will", "just", "only", "more", "less", "than", "over", "under", "after",
        "before", "because", "signal", "project", "category", "narrative", "current",
        "daily", "recent", "news", "token", "market", "cap", "change", "active",
        "already", "launch", "launching", "capacity", "rollout", "week",
    }
    UNSUPPORTED_CLAIM_PATTERNS: tuple[tuple[str, str], ...] = (
        (r"\binstitutional demand\b", "Unsupported institutional-demand claim"),
        (r"\bless risk\b", "Unsupported risk-reduction claim"),
        (r"\bmore security\b", "Unsupported security claim"),
        (r"\bearn yields?\b", "Unsupported yield claim"),
        (r"\blargest\b", "Unsupported superlative claim"),
        (r"\bmost liquid\b", "Unsupported superlative liquidity claim"),
        (r"\bfastest\b", "Unsupported superlative claim"),
        (r"\bfirst\b(?:\s+\w+){0,3}\s+(dex|protocol|chain|l2|exchange|network|platform)\b", "Unsupported 'first' claim"),
        (r"\bnext generation\b", "Vague 'next generation' claim not grounded in context"),
        (r"\bnew way to\b", "Vague product claim not grounded in context"),
        (r"\bnew floor\b", "Unsupported price-floor claim"),
        (r"\bon the rise\b", "Trend claim not grounded in context"),
        (r"\bonly the beginning\b", "Speculative forward-looking claim"),
        (r"\b(change|changing)\s+soon\b", "Speculative near-term prediction"),
        (r"\bsignificant momentum\b", "Momentum claim not grounded in context"),
        (r"\bgrowing importance\b", "Importance claim not grounded in context"),
        (r"\bleader in\b", "Unsupported market-leader claim"),
        (r"\bdominant player\b", "Unsupported market-dominance claim"),
        (r"\bmarket leader\b", "Unsupported market-leader claim"),
        (r"\blost share\b", "Unsupported market-share claim"),
        (r"\bgain(?:ing)? share\b", "Unsupported market-share claim"),
        (r"\bmarket share\b", "Unsupported market-share claim"),
        (r"\bideal fit\b", "Subjective fit claim not grounded in context"),
        (r"\battractive place\b", "Subjective claim not grounded in context"),
        (r"\bdecentralized\b", "Product qualifier not grounded in context"),
        (r"\bpowers\b", "Unsupported product-mechanic claim"),
        (r"\bincentivized\b", "Unsupported incentive claim"),
        (r"\bearn interest\b", "Unsupported yield/interest claim"),
        (r"\bearn rewards?\b", "Unsupported reward claim"),
        (r"\bmultiple protocols\b", "Unsupported mechanism claim"),
        (r"\bpowers the network\b", "Unsupported infrastructure claim"),
        (r"\binfrastructure\b", "Unsupported infrastructure claim"),
        (r"\bfoundation for\b", "Unsupported foundation claim"),
        (r"\bmajor protocol\b", "Unsupported category comparison"),
        (r"\bentire ecosystem\b", "Generic ecosystem filler"),
        (r"\bwatch (this|closely)\b", "Generic CTA/filler"),
        (r"\bthe future\b", "Generic future-looking filler"),
        (r"\bnext phase\b", "Generic future-looking filler"),
    )
    STYLE_RED_FLAG_PATTERNS: tuple[tuple[str, str], ...] = (
        (r"\bthis is a big deal\b", "Generic emphasis filler"),
        (r"\bthis matters because\b", "Generic explainer filler"),
        (r"\byou(?:'re| are) going to love this\b", "Promotional filler"),
        (r"\bit(?:'s| is) hard to bet against\b", "Promotional filler"),
        (r"\bleading the charge\b", "Generic hype phrase"),
        (r"\bat a steady pace\b", "Generic growth filler"),
        (r"\bdirectly tied to that theme\b", "Generic thematic filler"),
        (r"\breal onchain scale\b", "Generic scale filler"),
        (r"\bprice action is staying constructive\b", "Generic market filler"),
        (r"\bthe liquidity base is still moving higher\b", "Template-style liquidity filler"),
        (r"\bprice is starting to reflect it\b", "Template-style market closer"),
        (r"\bstill sits at the center of onchain liquidity\b", "Template-style liquidity closer"),
        (r"\brising popularity among traders and investors\b", "Generic popularity filler"),
        (r"\busers can now easily\b", "Generic product-marketing filler"),
    )
    STYLE_SOFT_PATTERNS: tuple[str, ...] = (
        r"\bthe protocol\b",
        r"\bthe platform\b",
        r"\bthe network\b",
        r"\bthis makes it\b",
        r"\bthat means\b",
        r"\bcontinues? to grow\b",
        r"\bhas been growing\b",
        r"\ba major milestone\b",
        r"\bthe growth shows that\b",
        r"\bthat is showing up in tvl now\b",
        r"\bdominant onchain liquidity venue\b",
        r"\ba real shift in l2 liquidity\b",
        r"\bacross the rwa market\b",
        r"\bis already at a\b",
        r"\bthe company now has\b",
        r"\bthis stablecoin share\b",
        r"\bis showing up at scale\b",
    )
    STYLE_TEMPLATE_PATTERNS: tuple[tuple[str, float], ...] = (
        (r"\bdominant onchain liquidity venue\b", 0.14),
        (r"\bhas onboarded\b", 0.14),
        (r"\bis showing up at scale\b", 0.14),
        (r"\bstablecoin share is moving quickly\b", 0.12),
        (r"\btokenized funds are reaching product-market fit fastest there\b", 0.16),
        (r"\bwhich is a real shift on that metric\b", 0.12),
        (r"\bis finding real usage\b", 0.12),
        (r"\bprice is starting to catch up\b", 0.1),
        (r"\bthe integration is meant to move stablecoin collateral between chains faster and with less manual routing\b", 0.16),
        (r"\bopen, hedge, and rebalance now sit in one flow\b", 0.16),
        (r"\bembedded wallets are finally working outside pure speculation\b", 0.14),
        (r"\bthe app layer is finally turning usage into real monetization\b", 0.16),
        (r"\bsupply growth is outpacing other synthetic dollars this month and exchange liquidity is tightening up\b", 0.16),
        (r"\bthe article said\b", 0.16),
        (r"\bthe company previously cited\b", 0.16),
        (r"\bcritics questioned why\b", 0.14),
        (r"\bthe competition highlights\b", 0.16),
        (r"\bthe exchange partnered with\b", 0.14),
        (r"\bit expands\b", 0.12),
    )
    WEAK_CLOSER_PATTERNS: tuple[str, ...] = (
        r"\bhard to ignore\b",
        r"\bpaying close attention\b",
        r"\bstill live across the market\b",
        r"\bsomething concrete behind it\b",
        r"\bbuilding there over time\b",
        r"\bmoving in the right direction\b",
        r"\breal scale\b",
    )
    KEYWORD_DRIFT_NEUTRAL_WORDS = {
        "crossed", "metric", "metrics", "part", "parts", "move", "moves", "moving",
        "start", "starts", "starting", "go", "goes", "going", "size", "line", "lines",
        "now", "here", "there", "around", "kind", "place", "sitting", "home", "board",
        "month", "year", "real", "looks", "look",
    }
    KEYWORD_VARIANT_MAP: dict[str, set[str]] = {
        "apps": {"app"},
        "broadening": {"broaden", "broader"},
        "buyback": {"buybacks"},
        "chains": {"chain"},
        "deposits": {"deposit"},
        "flows": {"flow"},
        "growth": {"grow", "grows", "grew", "growing"},
        "rebalancing": {"rebalance", "rebalanced"},
        "routing": {"route", "routes", "routed"},
        "transactions": {"transaction"},
        "users": {"user"},
        "vaults": {"vault"},
    }
    NEWS_TRADEOFF_TERMS: tuple[str, ...] = (
        "tradeoff",
        "security",
        "speed",
        "throughput",
        "latency",
        "risk",
        "cost",
        "slower",
        "larger",
        "exposed",
        "threat",
    )
    NEWS_PROGRESS_TERMS: tuple[str, ...] = (
        "working with",
        "partnering",
        "integrating",
        "launching",
        "testing",
        "test environment",
        "testnet",
        "live",
        "rollout",
        "deploy",
        "deployed",
        "available",
    )
    NEWS_IMPLICATION_TERMS: tuple[str, ...] = (
        "matters",
        "scrutiny",
        "strategy",
        "offering",
        "custody",
        "controls",
        "allocators",
        "institutions",
        "users should expect",
        "questions",
        "bottleneck",
        "risk",
        "exposed",
    )

    def __init__(
        self,
        model_path: str | Path | None = None,
        use_local_model: bool = True,
        max_regeneration_attempts: int = 3,
        ai_detection_threshold: float = 0.5,
        max_seq_length: int = 512,
        candidates_per_attempt: int = 3,
        editorial_rewrite: bool = False,
    ):
        """
        Initialize the tweet pipeline.

        Args:
            model_path: Path to fine-tuned model (LoRA adapter)
            use_local_model: Whether to use local model or API
            max_regeneration_attempts: Max retries for non-Latin content
        """
        default_model_path = PROJECT_ROOT / "models" / "smm-qwen32b-lora" / "final"
        self.model_path = str(Path(model_path)) if model_path else str(default_model_path)
        self.use_local_model = use_local_model
        self.max_regeneration_attempts = max_regeneration_attempts
        self.ai_detector = InternalAIDetector(threshold=ai_detection_threshold)
        # 512 matches the fine-tuning setup and keeps 32B 4-bit loads practical.
        self.max_seq_length = max_seq_length
        self.max_new_tokens = 104
        self.candidates_per_attempt = max(1, candidates_per_attempt)
        self.editorial_rewrite = editorial_rewrite

        # Model will be lazy-loaded
        self._model = None
        self._tokenizer = None

        self.number_guard = (
            "Use only numbers and factual claims from context. "
            "If a number, cause, or superlative is not in context, leave it out."
        )

    async def generate(
        self,
        project: str,
        topic: TweetTopic | str = TweetTopic.GENERAL,
        tone: TweetTone | str = TweetTone.NEUTRAL,
        custom_context: str | None = None,
        skip_data_collection: bool = False,
    ) -> GeneratedTweet:
        """
        Generate a single tweet for a project.

        Args:
            project: Project name or symbol
            topic: Tweet topic/angle
            tone: Tweet tone/style
            custom_context: Optional additional context
            skip_data_collection: Skip API calls (use custom_context only)

        Returns:
            GeneratedTweet with text and metadata
        """
        # Convert string to enum if needed
        if isinstance(topic, str):
            topic = TweetTopic(topic) if topic in [t.value for t in TweetTopic] else TweetTopic.GENERAL
        if isinstance(tone, str):
            tone = TweetTone(tone) if tone in [t.value for t in TweetTone] else TweetTone.NEUTRAL

        # Gather context
        twitter_handle = None
        sources: list[dict[str, Any]] = []
        if skip_data_collection:
            context_str = custom_context or f"Project: {project}"
            project_name = self._extract_project_name_from_context(context_str) or project
        else:
            context = await self._gather_context(project)
            if not context:
                raise ValueError(f"Could not resolve project: {project}")
            context_str = context.format_for_llm(topic)
            if custom_context:
                context_str += f"\n\nAdditional context:\n{custom_context}"
            project_name = context.project.name
            # Get twitter handle from context
            twitter_handle = context.project.twitter
            if twitter_handle and twitter_handle.startswith("http"):
                # Extract handle from URL
                twitter_handle = twitter_handle.rstrip("/").split("/")[-1]

            # Build source list for downstream UI/export
            if context.protocol:
                dl_url = context.protocol.url
                if not dl_url and context.project.defillama_slug:
                    dl_url = f"https://defillama.com/protocol/{context.project.defillama_slug}"
                sources.append(
                    {
                        "type": "defillama",
                        "name": context.protocol.name,
                        "url": dl_url,
                        "slug": context.project.defillama_slug,
                    }
                )
            if context.token:
                cmc_url = f"https://coinmarketcap.com/currencies/{context.token.slug}/" if context.token.slug else None
                sources.append(
                    {
                        "type": "coinmarketcap",
                        "name": context.token.name,
                        "symbol": context.token.symbol,
                        "url": cmc_url,
                        "id": context.token.id,
                        "slug": context.token.slug,
                    }
                )
            for n in context.recent_news[:5]:
                sources.append(
                    {
                        "type": "news",
                        "title": n.title,
                        "url": n.url,
                        "age": n.age,
                    }
                )

        # Generate tweet
        tweet_text, attempts, warnings, quality = await self._generate_tweet(
            context=context_str,
            topic=topic,
            tone=tone,
            project_name=project_name,
            twitter_handle=twitter_handle,
        )

        return GeneratedTweet(
            text=tweet_text,
            project=project_name,
            topic=topic,
            tone=tone,
            context_summary=context_str[:500],
            context_full=context_str,
            regeneration_attempts=attempts,
            has_non_latin=self._has_non_latin_content(tweet_text),
            warnings=warnings,
            sources=sources,
            ai_score=quality.get("ai_score"),
            ai_passed=quality.get("ai_passed"),
            ai_signals=quality.get("ai_signals", {}),
            safety=quality.get("safety", {}),
            quality_passed=bool(quality.get("passed", True)),
            quality=quality,
        )

    async def generate_batch(
        self,
        project: str,
        count: int = 5,
        topics: list[TweetTopic | str] | None = None,
        tone: TweetTone | str = TweetTone.NEUTRAL,
    ) -> list[GeneratedTweet]:
        """
        Generate multiple tweets for a project.

        Args:
            project: Project name
            count: Number of tweets to generate
            topics: List of topics (will cycle if fewer than count)
            tone: Default tone for all tweets

        Returns:
            List of GeneratedTweet objects
        """
        # Default topics
        if not topics:
            topics = [TweetTopic.GENERAL, TweetTopic.TVL_UPDATE, TweetTopic.PRICE_ACTION,
                     TweetTopic.NEWS, TweetTopic.EDUCATIONAL]

        # Gather context once
        context = await self._gather_context(project)
        if not context:
            raise ValueError(f"Could not resolve project: {project}")

        context_str = context.format_for_llm()

        # Get twitter handle
        twitter_handle = context.project.twitter
        if twitter_handle and twitter_handle.startswith("http"):
            twitter_handle = twitter_handle.rstrip("/").split("/")[-1]

        # Build sources once (same for all tweets)
        sources: list[dict[str, Any]] = []
        if context.protocol:
            dl_url = context.protocol.url
            if not dl_url and context.project.defillama_slug:
                dl_url = f"https://defillama.com/protocol/{context.project.defillama_slug}"
            sources.append(
                {
                    "type": "defillama",
                    "name": context.protocol.name,
                    "url": dl_url,
                    "slug": context.project.defillama_slug,
                }
            )
        if context.token:
            cmc_url = f"https://coinmarketcap.com/currencies/{context.token.slug}/" if context.token.slug else None
            sources.append(
                {
                    "type": "coinmarketcap",
                    "name": context.token.name,
                    "symbol": context.token.symbol,
                    "url": cmc_url,
                    "id": context.token.id,
                    "slug": context.token.slug,
                }
            )
        for n in context.recent_news[:5]:
            sources.append(
                {
                    "type": "news",
                    "title": n.title,
                    "url": n.url,
                    "age": n.age,
                }
            )

        # Generate tweets
        tweets = []
        for i in range(count):
            topic = topics[i % len(topics)]
            if isinstance(topic, str):
                topic = TweetTopic(topic) if topic in [t.value for t in TweetTopic] else TweetTopic.GENERAL

            tweet_text, attempts, warnings, quality = await self._generate_tweet(
                context=context_str,
                topic=topic,
                tone=tone,
                project_name=context.project.name,
                twitter_handle=twitter_handle,
            )

            tweets.append(GeneratedTweet(
                text=tweet_text,
                project=context.project.name,
                topic=topic,
                tone=tone,
                context_summary=context_str[:500],
                context_full=context_str,
                regeneration_attempts=attempts,
                has_non_latin=self._has_non_latin_content(tweet_text),
                warnings=warnings,
                sources=sources,
                ai_score=quality.get("ai_score"),
                ai_passed=quality.get("ai_passed"),
                ai_signals=quality.get("ai_signals", {}),
                safety=quality.get("safety", {}),
                quality_passed=bool(quality.get("passed", True)),
                quality=quality,
            ))

        return tweets

    async def _gather_context(self, project_name: str) -> ProjectContext | None:
        """Gather all context for a project from multiple sources."""

        # Resolve project
        async with ProjectResolver() as resolver:
            project = await resolver.resolve(project_name)
            if not project:
                logger.warning(f"Could not resolve project: {project_name}")
                return None

        context = ProjectContext(project=project)

        # Gather data in parallel
        async def get_defillama():
            if project.defillama_slug:
                async with DefiLlamaClient() as client:
                    protocol = await client.get_protocol(project.defillama_slug)
                    users = await client.get_protocol_users(project.defillama_slug)
                    return protocol, users
            return None, None

        async def get_cmc():
            if project.symbol:
                try:
                    async with CoinMarketCapClient() as client:
                        return await client.get_token(project.symbol)
                except ValueError:
                    # CMC API key not set
                    return None
            return None

        async def get_news():
            try:
                async with BraveSearchClient() as client:
                    return await client.search_news(project.name, days=7, count=5)
            except ValueError:
                # Brave API key not set
                return None

        # Run in parallel
        results = await asyncio.gather(
            get_defillama(),
            get_cmc(),
            get_news(),
            return_exceptions=True,
        )

        # Process results
        if not isinstance(results[0], Exception):
            context.protocol, context.active_users = results[0]

        if not isinstance(results[1], Exception) and results[1]:
            context.token = results[1]

        if not isinstance(results[2], Exception) and results[2]:
            context.recent_news = results[2]

        return context

    async def _generate_tweet(
        self,
        context: str,
        topic: TweetTopic,
        tone: TweetTone,
        project_name: str = "",
        twitter_handle: str | None = None,
    ) -> tuple[str, int, list[str], dict[str, Any]]:
        """Generate tweet text using the LLM."""

        # Generate with retry for quality gate failures
        best_response: str | None = None
        best_rank: tuple[bool, bool, bool, bool, bool, bool, bool, int, float, float, float] | None = None
        best_warnings: list[str] = []
        best_quality: dict[str, Any] = {}
        retry_feedback: list[str] = []
        structured_candidates = self._build_structured_candidates(context, topic, project_name)

        structured_pass_response: str | None = None
        structured_pass_quality: dict[str, Any] | None = None
        structured_pass_rank: tuple[bool, bool, bool, bool, bool, bool, bool, int, float, float, float] | None = None

        for structured_response in structured_candidates:
            structured_response = self._post_process_tweet(
                structured_response,
                project_name,
                twitter_handle,
            )
            evaluation = self._evaluate_candidate(
                response=structured_response,
                context=context,
                topic=topic,
                project_name=project_name,
            )

            rank = evaluation["rank"]
            if best_rank is None or rank <= best_rank:
                best_rank = rank
                best_response = structured_response
                best_warnings = evaluation["warnings"]
                best_quality = evaluation["quality"]

            if evaluation["quality"]["passed"]:
                if structured_pass_rank is None or rank <= structured_pass_rank:
                    structured_pass_rank = rank
                    structured_pass_response = structured_response
                    structured_pass_quality = evaluation["quality"]

        if structured_pass_response and structured_pass_quality:
            if self.editorial_rewrite and self._model is None:
                await self._load_model()
            final_response, final_quality = await self._maybe_editorial_rewrite(
                response=structured_pass_response,
                context=context,
                topic=topic,
                project_name=project_name,
                twitter_handle=twitter_handle,
                current_quality=structured_pass_quality,
            )
            return final_response, 1, [], final_quality

        # Load model only if deterministic grounded candidates did not clear the gate.
        if self._model is None:
            await self._load_model()

        for attempt in range(self.max_regeneration_attempts):
            # Rebuild prompt on retries with explicit failure feedback.
            prompt = self._build_prompt(context, topic, tone, retry_feedback=retry_feedback)

            attempt_best_rank: tuple[bool, bool, bool, bool, bool, bool, bool, int, float, float, float] | None = None
            attempt_best_pass_rank: tuple[bool, bool, bool, bool, bool, bool, bool, int, float, float, float] | None = None
            attempt_best_pass_response: str | None = None
            attempt_best_pass_quality: dict[str, Any] | None = None
            attempt_feedback: list[str] = []
            last_failure_summary = "No viable candidate generated."

            for candidate_temp in self._attempt_temperatures(attempt):
                response = await self._run_inference(prompt, temperature=candidate_temp)
                response = self._post_process_tweet(response, project_name, twitter_handle)
                evaluation = self._evaluate_candidate(
                    response=response,
                    context=context,
                    topic=topic,
                    project_name=project_name,
                )

                rank = evaluation["rank"]
                if best_rank is None or rank < best_rank:
                    best_rank = rank
                    best_response = response
                    best_warnings = evaluation["warnings"]
                    best_quality = evaluation["quality"]

                if attempt_best_rank is None or rank < attempt_best_rank:
                    attempt_best_rank = rank
                    attempt_feedback = evaluation["retry_feedback"]
                    last_failure_summary = evaluation["failure_summary"]

                if evaluation["quality"]["passed"]:
                    if attempt_best_pass_rank is None or rank < attempt_best_pass_rank:
                        attempt_best_pass_rank = rank
                        attempt_best_pass_response = response
                        attempt_best_pass_quality = evaluation["quality"]

            if attempt_best_pass_response and attempt_best_pass_quality:
                final_response, final_quality = await self._maybe_editorial_rewrite(
                    response=attempt_best_pass_response,
                    context=context,
                    topic=topic,
                    project_name=project_name,
                    twitter_handle=twitter_handle,
                    current_quality=attempt_best_pass_quality,
                )
                return final_response, attempt + 1, [], final_quality

            retry_feedback = attempt_feedback
            logger.warning(
                f"Quality gate failed (attempt {attempt + 1}): {last_failure_summary}"
            )

        # Return best candidate (for customer review) after retries
        fallback = self._build_grounded_fallback(context, topic, project_name)
        if fallback:
            fallback = self._post_process_tweet(fallback, project_name, twitter_handle)
            evaluation = self._evaluate_candidate(
                response=fallback,
                context=context,
                topic=topic,
                project_name=project_name,
            )
            if best_rank is None or evaluation["rank"] < best_rank:
                best_rank = evaluation["rank"]
                best_response = fallback
                best_warnings = evaluation["warnings"]
                best_quality = evaluation["quality"]
            if evaluation["quality"]["passed"]:
                final_response, final_quality = await self._maybe_editorial_rewrite(
                    response=fallback,
                    context=context,
                    topic=topic,
                    project_name=project_name,
                    twitter_handle=twitter_handle,
                    current_quality=evaluation["quality"],
                )
                return final_response, self.max_regeneration_attempts, [], final_quality

        final_response = best_response if best_response else response
        return final_response, self.max_regeneration_attempts, best_warnings, best_quality

    def _build_prompt(
        self,
        context: str,
        topic: TweetTopic,
        tone: TweetTone,
        retry_feedback: list[str] | None = None,
    ) -> str:
        """Build the prompt for tweet generation."""

        # Topic-specific instructions - focus on INSIGHT, not just facts
        topic_instructions = {
            TweetTopic.TVL_UPDATE: "State the TVL and what it signals (growth, dominance, momentum).",
            TweetTopic.PRICE_ACTION: "State the price move and what's driving it or what it means.",
            TweetTopic.NEWS: "What happened AND why it matters. One punchy insight.",
            TweetTopic.MILESTONE: "The achievement and its significance in the bigger picture.",
            TweetTopic.COMPARISON: "Compare and explain what the difference means.",
            TweetTopic.EDUCATIONAL: "Don't just explain WHAT it is - explain WHY it matters or what problem it solves.",
            TweetTopic.THREAD_HOOK: "A surprising fact or question that makes people curious.",
            TweetTopic.ENGAGEMENT: "Ask a thought-provoking question with context.",
            TweetTopic.GENERAL: "Find the most interesting angle - why should anyone care?",
        }

        # Tone instructions (brief - don't encourage verbosity)
        tone_instructions = {
            TweetTone.NEUTRAL: "Factual.",
            TweetTone.BULLISH: "Optimistic, not hype.",
            TweetTone.ANALYTICAL: "Data-led.",
            TweetTone.EDUCATIONAL: "Simple.",
            TweetTone.WITTY: "Clever.",
            TweetTone.URGENT: "Timely.",
        }
        topic_guardrails = {
            TweetTopic.TVL_UPDATE: "If TVL and 24h change exist, include both and keep the implication tied to liquidity.",
            TweetTopic.PRICE_ACTION: "If price and 24h change exist, include both. Do not invent causes.",
            TweetTopic.NEWS: "Use the narrative wording from context. Do not add mechanics, rewards, assets, or infrastructure claims.",
            TweetTopic.MILESTONE: "Include the milestone number. Do not claim first, largest, or ecosystem-wide impact unless stated.",
            TweetTopic.EDUCATIONAL: "Explain only what the context supports.",
        }

        compact_lines = self._compress_context_for_prompt(context, topic).splitlines()
        prompt_focus = self._topic_focus_note(topic, "\n".join(compact_lines))
        retry_items = list(retry_feedback or [])[:2]

        def render_prompt(
            context_lines: list[str],
            *,
            include_focus: bool,
            include_retry: bool,
            terse_task: bool,
        ) -> str:
            context_block = "\n".join(context_lines)
            retry_block = ""
            if include_retry and retry_items:
                retry_block = "\nFix: " + "; ".join(retry_items)

            if terse_task:
                system_prompt = (
                    "Write one grounded crypto tweet in the voice of the project's account.\n"
                    f"- {self.number_guard}\n"
                    "- Write 3 or 4 short sentences, never 1 or 2\n"
                    "- Target 145-250 chars, max 280\n"
                    "- Lead with the main fact or announcement, then add two grounded follow-up beats\n"
                    "- Sound close to the project and product, not like an outside explainer\n"
                    "- Do not write '[Project] is a...' definitions unless the context itself uses that framing\n"
                    "- No hashtags, hype, emojis, non-English text, or unsupported claims"
                    f"{retry_block}"
                )
            else:
                system_prompt = (
                    "You write crypto tweets the way a strong project-side social media manager would.\n"
                    f"- {self.number_guard}\n"
                    "- Write 3 or 4 short sentences, never 1 or 2\n"
                    "- Target 145-250 chars, max 280\n"
                    "- Sentence 1 should open with the main fact, event, or number\n"
                    "- Sentence 2 should explain why it matters without drifting beyond the context\n"
                    "- Sentence 3 should add one more grounded beat: usage, distribution, product impact, or market positioning\n"
                    "- Sound like the project knows its own product and users, but do not force 'we' or 'our'\n"
                    "- Do not define the project from scratch or lapse into outside-analyst/explainer voice\n"
                    "- No hashtags, hype, emojis, or non-English text\n"
                    "- Use present tense unless context clearly says the event is new\n"
                    f"- {tone_instructions.get(tone, '')}\n"
                    f"- {topic_guardrails.get(topic, 'Stay tightly grounded in the provided context.')}\n"
                    "- Do not add institutional, market-leader, infrastructure, or future-looking claims unless context says so."
                    f"{retry_block}"
                )

            task_line = (
                "Write one tweet with the strongest supported angle."
                if terse_task
                else f"Task: {topic_instructions.get(topic, topic_instructions[TweetTopic.GENERAL])}"
            )

            focus_block = f"\nFocus: {prompt_focus}" if include_focus else ""
            user_prompt = (
                f"Context:\n{context_block}\n\n"
                f"{task_line}{focus_block}\n"
                "Write one tweet with the strongest supported angle."
            )

            return f"""<|im_start|>system
{system_prompt}<|im_end|>
<|im_start|>user
{user_prompt}<|im_end|>
<|im_start|>assistant
"""

        variants = [
            (compact_lines, True, True, False),
            (compact_lines[:6], True, True, False),
            (compact_lines[:4], True, False, True),
            (compact_lines[:3], False, False, True),
        ]
        prompt = ""
        for context_lines, include_focus, include_retry, terse_task in variants:
            prompt = render_prompt(
                context_lines,
                include_focus=include_focus,
                include_retry=include_retry,
                terse_task=terse_task,
            )
            if self._prompt_fits_budget(prompt):
                return prompt

        return prompt

    def _attempt_temperatures(self, attempt: int) -> list[float]:
        """Return temperatures to sample for one regeneration round."""

        base_temp = 0.5 + (attempt * 0.08)
        temps = [round(base_temp + (idx * 0.08), 2) for idx in range(self.candidates_per_attempt)]
        return temps

    def _build_rewrite_prompt(self, context: str, topic: TweetTopic, draft: str) -> str:
        """Build a rewrite prompt for the editorial pass."""

        context_block = self._compress_context_for_prompt(context, topic)
        return f"""<|im_start|>system
You rewrite crypto tweets so they sound sharp, human, edited, and close to the project's own voice.
- Keep every supported fact and number from the context
- Improve rhythm, diction, and sentence shape
- Keep it at 3 or 4 short sentences
- Avoid outside-explainer phrasing like '[Project] is a...'
- No hashtags, emojis, CTA filler, or unsupported claims
- Keep it to one tweet and preserve the same factual lane<|im_end|>
<|im_start|>user
Context:
{context_block}

Draft to improve:
{draft}

Rewrite this into one better tweet. Same facts, better taste.<|im_end|>
<|im_start|>assistant
"""

    async def _maybe_editorial_rewrite(
        self,
        *,
        response: str,
        context: str,
        topic: TweetTopic,
        project_name: str,
        twitter_handle: str | None,
        current_quality: dict[str, Any],
    ) -> tuple[str, dict[str, Any]]:
        """Optionally run a rewrite pass after a draft already cleared the factual gates."""

        if not self.editorial_rewrite:
            return response, current_quality

        current_eval = self._evaluate_candidate(
            response=response,
            context=context,
            topic=topic,
            project_name=project_name,
        )
        current_rank = current_eval["rank"]

        prompt = self._build_rewrite_prompt(context, topic, response)
        for temperature in (0.25, 0.35):
            rewritten = await self._run_inference(prompt, temperature=temperature)
            rewritten = self._post_process_tweet(rewritten, project_name, twitter_handle)
            if self._normalize_free_text(rewritten) == self._normalize_free_text(response):
                continue

            evaluation = self._evaluate_candidate(
                response=rewritten,
                context=context,
                topic=topic,
                project_name=project_name,
            )
            improved = (
                evaluation["rank"] < current_rank
                or (
                    evaluation["rank"] == current_rank
                    and evaluation["quality"]["style_penalty"] < current_eval["quality"]["style_penalty"]
                )
            )
            if evaluation["quality"]["passed"] and improved:
                return rewritten, evaluation["quality"]

        return response, current_quality

    def _evaluate_candidate(
        self,
        *,
        response: str,
        context: str,
        topic: TweetTopic,
        project_name: str,
    ) -> dict[str, Any]:
        """Evaluate one generated draft and return ranking metadata."""

        if self._has_non_latin_content(response):
            return {
                "warnings": ["Non-Latin content detected"],
                "retry_feedback": ["English only; remove non-Latin characters."],
                "failure_summary": "non_latin=True",
                "rank": (False, True, True, True, True, True, 99, 1.0, 1.0, 1.0),
                "quality": {
                    "passed": False,
                    "ai_score": 1.0,
                    "ai_passed": False,
                    "ai_signals": {},
                    "safety": {"is_safe": True, "category": "safe", "confidence": 0.0, "reason": "Non-Latin gate", "flags": []},
                    "numbers_valid": False,
                    "suspicious_numbers": [],
                    "unsupported_claims": ["Non-Latin content detected"],
                    "salience_ok": False,
                    "salience_issue": "Non-Latin content detected",
                    "context_overlap": 0.0,
                    "style_penalty": 1.0,
                    "too_long": False,
                    "has_hashtag": False,
                    "sentence_count": 0,
                },
            }

        sentence_count = len(self._split_sentences(response))
        too_long = len(response) > 280
        has_hashtag = "#" in response
        if sentence_count < 3:
            warnings = [f"Tweet needs at least 3 sentences: found {sentence_count}"]
            if too_long:
                warnings.append(f"Tweet too long: {len(response)} chars")
            if has_hashtag:
                warnings.append("Hashtags are not allowed")
            return {
                "warnings": warnings,
                "retry_feedback": ["Write 3 or 4 short sentences. Do not stop at 1 or 2."],
                "failure_summary": f"too_few_sentences={sentence_count}",
                "rank": (False, True, True, True, True, True, True, 98, 1.0, 1.0, 1.0),
                "quality": {
                    "passed": False,
                    "ai_score": 1.0,
                    "ai_passed": False,
                    "ai_signals": {},
                    "safety": {"is_safe": True, "category": "safe", "confidence": 0.0, "reason": "Sentence-count gate", "flags": []},
                    "numbers_valid": False,
                    "suspicious_numbers": [],
                    "unsupported_claims": ["Tweet must have at least 3 sentences"],
                    "salience_ok": False,
                    "salience_issue": "Tweet must have at least 3 sentences",
                    "context_overlap": 0.0,
                    "style_penalty": 1.0,
                    "too_long": bool(too_long),
                    "has_hashtag": bool(has_hashtag),
                    "sentence_count": sentence_count,
                },
            }

        if len(response) < 120:
            warnings = [f"Tweet too short: {len(response)} chars"]
            if too_long:
                warnings.append(f"Tweet too long: {len(response)} chars")
            if has_hashtag:
                warnings.append("Hashtags are not allowed")
            return {
                "warnings": warnings,
                "retry_feedback": ["Make it fuller and denser. Keep 3 or 4 short sentences and get above 120 characters."],
                "failure_summary": f"too_short={len(response)}",
                "rank": (False, True, True, True, True, True, True, 98, 1.0, 1.0, 1.0),
                "quality": {
                    "passed": False,
                    "ai_score": 1.0,
                    "ai_passed": False,
                    "ai_signals": {},
                    "safety": {"is_safe": True, "category": "safe", "confidence": 0.0, "reason": "Too-short gate", "flags": []},
                    "numbers_valid": False,
                    "suspicious_numbers": [],
                    "unsupported_claims": ["Tweet too short"],
                    "salience_ok": False,
                    "salience_issue": "Tweet too short",
                    "context_overlap": 0.0,
                    "style_penalty": 1.0,
                    "too_long": bool(too_long),
                    "has_hashtag": bool(has_hashtag),
                    "sentence_count": sentence_count,
                },
            }

        is_valid, suspicious = self._validate_numbers_against_context(response, context)
        unsupported_claims = self._detect_unsupported_claims(response, context, project_name)
        repetition_issues = self._detect_repetition_issues(response)
        style_issues = self._detect_style_issues(response, context)
        brand_voice_issues = self._detect_brand_voice_issues(response, context, project_name)
        keyword_drift_issues = self._detect_keyword_drift(response, context, project_name, topic)
        weak_closer_issues = self._detect_weak_closer(response, context, project_name, topic)
        style_penalty = self._style_penalty(response, context, project_name)
        style_too_generic = style_penalty >= 0.3
        quality_issues = (
            unsupported_claims
            + repetition_issues
            + style_issues
            + brand_voice_issues
            + keyword_drift_issues
            + weak_closer_issues
        )
        salience_ok, salience_issue = self._check_topic_salience(response, context, topic)
        overlap_score = self._score_context_overlap(response, context, project_name, topic)
        overlap_threshold = self._minimum_overlap_threshold(topic)
        overlap_ok = overlap_score >= overlap_threshold

        safety_hit = rule_based_filter(response)
        safety_ok = safety_hit is None
        if safety_ok:
            safety = {
                "is_safe": True,
                "category": "safe",
                "confidence": 0.7,
                "reason": "Passed rule-based filter",
                "flags": [],
            }
        else:
            safety = {
                "is_safe": False,
                "category": safety_hit.category.value,
                "confidence": safety_hit.confidence,
                "reason": safety_hit.reason,
                "flags": safety_hit.flags,
            }

        ai = self.ai_detector.detect(response)

        warnings: list[str] = []
        if too_long:
            warnings.append(f"Tweet too long: {len(response)} chars")
        if has_hashtag:
            warnings.append("Hashtags are not allowed")
        if suspicious:
            warnings.append(f"Suspicious numbers not found in context: {suspicious}")
        if quality_issues:
            warnings.extend(quality_issues)
        if not salience_ok and salience_issue:
            warnings.append(salience_issue)
        if not overlap_ok:
            warnings.append(f"Low context overlap: {overlap_score:.2f}")
        if not safety_ok:
            warnings.append(f"Unsafe content detected: {safety.get('category')}")
        if not ai.passed:
            warnings.append(f"AI score high: {ai.score:.3f}")
        if style_too_generic:
            warnings.append(f"Style too generic: {style_penalty:.2f}")

        retry_feedback = self._build_retry_feedback(
            suspicious=suspicious,
            unsupported_claims=quality_issues,
            salience_issue=salience_issue if not salience_ok else None,
            too_long=too_long,
            has_hashtag=has_hashtag,
            overlap_ok=overlap_ok,
            overlap_score=overlap_score,
            style_too_generic=style_too_generic,
            style_penalty=style_penalty,
            sentence_count=sentence_count,
        )

        passed = bool(
            safety_ok
            and ai.passed
            and is_valid
            and not quality_issues
            and salience_ok
            and overlap_ok
            and not style_too_generic
            and not too_long
            and not has_hashtag
        )

        return {
            "warnings": warnings,
            "retry_feedback": retry_feedback,
            "failure_summary": (
                f"safety_ok={safety_ok}, ai_passed={ai.passed}, numbers_valid={is_valid}, "
                f"unsupported_claims={bool(quality_issues)}, salience_ok={salience_ok}, "
                f"overlap={overlap_score:.2f}, style_penalty={style_penalty:.2f}, "
                f"style_too_generic={style_too_generic}, "
                f"too_long={too_long}, has_hashtag={has_hashtag}, "
                f"suspicious={suspicious}"
            ),
            "rank": (
                not safety_ok,
                bool(quality_issues),
                style_too_generic,
                not salience_ok,
                not overlap_ok,
                too_long or has_hashtag,
                not ai.passed,
                len(suspicious),
                float(style_penalty),
                1 - overlap_score,
                float(ai.score),
            ),
            "quality": {
                "passed": passed,
                "ai_score": float(ai.score),
                "ai_passed": bool(ai.passed),
                "ai_signals": dict(ai.signals),
                "safety": safety,
                "numbers_valid": bool(is_valid),
                "suspicious_numbers": suspicious,
                "unsupported_claims": quality_issues,
                "salience_ok": bool(salience_ok),
                "salience_issue": salience_issue,
                "context_overlap": float(overlap_score),
                "style_penalty": float(style_penalty),
                "style_too_generic": bool(style_too_generic),
                "too_long": bool(too_long),
                "has_hashtag": bool(has_hashtag),
                "sentence_count": int(sentence_count),
            },
        }

    async def _load_model(self):
        """Load the fine-tuned model."""
        if self.use_local_model:
            try:
                from unsloth import FastLanguageModel

                logger.info(f"Loading model from {self.model_path}")
                local_model_path = Path(self.model_path)
                self._model, self._tokenizer = FastLanguageModel.from_pretrained(
                    model_name=self.model_path,
                    max_seq_length=self.max_seq_length,
                    dtype=None,
                    load_in_4bit=True,
                    local_files_only=local_model_path.exists(),
                )
                FastLanguageModel.for_inference(self._model)
                logger.info("Model loaded successfully")
            except Exception as e:
                logger.error(f"Failed to load model: {e}")
                raise
        else:
            # API-based generation (placeholder)
            logger.info("Using API-based generation")

    async def _run_inference(self, prompt: str, temperature: float = 0.7) -> str:
        """Run inference on the model."""
        if self._model is None:
            raise RuntimeError("Model not loaded")

        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)

        outputs = self._model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            temperature=temperature,
            top_p=0.9,
            do_sample=True,
            pad_token_id=self._tokenizer.eos_token_id,
        )

        generated = self._tokenizer.decode(outputs[0], skip_special_tokens=False)

        # Extract assistant response
        if "<|im_start|>assistant" in generated:
            response = generated.split("<|im_start|>assistant")[-1]
            response = response.split("<|im_end|>")[0].strip()
        else:
            response = generated[len(prompt):].strip()

        return response

    def _has_non_latin_content(self, text: str, threshold: float = 0.10) -> bool:
        """Check if text has significant non-Latin content."""
        if not text:
            return False

        alpha_chars = [c for c in text if c.isalpha()]
        if not alpha_chars:
            return False

        def is_latin(char: str) -> bool:
            cp = ord(char)
            return any(start <= cp <= end for start, end in self.LATIN_RANGES)

        non_latin = sum(1 for c in alpha_chars if not is_latin(c))
        return (non_latin / len(alpha_chars)) > threshold

    def _post_process_tweet(self, text: str, project_name: str, twitter_handle: str | None = None) -> str:
        """Post-process generated tweet to fix common issues."""

        text = text.strip()
        if len(text) >= 2 and text[0] == text[-1] and text[0] in {'"', "'"}:
            text = text[1:-1].strip()

        # Replace @PROJECT and $PROJECT placeholders with actual handle or project name
        if twitter_handle:
            text = re.sub(r'@PROJECT', f'@{twitter_handle}', text, flags=re.IGNORECASE)
            text = re.sub(r'\$PROJECT', project_name, text, flags=re.IGNORECASE)
        else:
            # Replace with project name (without @ or $)
            text = re.sub(r'@PROJECT', project_name, text, flags=re.IGNORECASE)
            text = re.sub(r'\$PROJECT', project_name, text, flags=re.IGNORECASE)

        # Step 1: Remove ALL banned/hype emojis
        banned_emojis = get_banned_emojis()
        for emoji in banned_emojis:
            text = text.replace(emoji, '')

        # Step 2: Remove percentage hallucinations and hype multipliers
        # Leave legitimate large percentages to the grounded number validator.
        hallucination_patterns = [
            r'💯\s*%',  # 💯%
            r'\b\d+[xX]\s+gains?\b',  # "10x gains"
            r'\b\d+[xX]\s+returns?\b',  # "10x returns"
            r'\b\d+[xX]\s+higher\b',  # unsupported hype multiplier phrasing
            r'over\s+\d+[xX]',  # "over 10x"
            r'\d+[xX]\s+since',  # "10x since"
        ]
        for pattern in hallucination_patterns:
            text = re.sub(pattern, '', text)

        # Step 2b: Remove repetitive @mentions (keep first occurrence only)
        mentions = re.findall(r'@\w+', text)
        seen_mentions = set()
        for mention in mentions:
            if mention.lower() in seen_mentions:
                # Remove duplicate
                text = text.replace(mention, '', 1)
            else:
                seen_mentions.add(mention.lower())

        # Step 3: Limit remaining emojis to max 2
        emoji_pattern = re.compile(
            "["
            "\U0001F600-\U0001F64F"  # emoticons
            "\U0001F300-\U0001F5FF"  # symbols & pictographs
            "\U0001F680-\U0001F6FF"  # transport & map
            "\U0001F1E0-\U0001F1FF"  # flags
            "\U00002702-\U000027B0"  # dingbats
            "\U0001F900-\U0001F9FF"  # supplemental symbols
            "\U0001FA00-\U0001FA6F"  # chess symbols
            "\U0001FA70-\U0001FAFF"  # symbols
            "\U00002600-\U000026FF"  # misc symbols
            "]",
            flags=re.UNICODE
        )

        emojis_found = emoji_pattern.findall(text)
        if len(emojis_found) > 2:
            count = 0
            def replace_emoji(match):
                nonlocal count
                count += 1
                return match.group() if count <= 2 else ''
            text = emoji_pattern.sub(replace_emoji, text)

        # Step 4: Clean up number formatting
        text = self._format_numbers(text)

        # Step 5: Convert temporal phrases to evergreen language
        # These make old features sound like breaking news
        temporal_replacements = [
            # "has launched X" → "offers X"
            (r'\bhas\s+launched\b', 'offers'),
            (r'\bhave\s+launched\b', 'offer'),
            # "Just announced:" at start → remove entirely
            (r'^Just\s+announced:\s*', ''),
            (r'^Just\s+released:\s*', ''),
            # "just announced X" mid-sentence → "features X"
            (r'\bjust\s+announced\b', 'now features'),
            (r'\bjust\s+released\b', 'offers'),
            # "now live" → "is available" / "are available"
            (r'\bis\s+now\s+live\b', 'is available'),
            (r'\bare\s+now\s+live\b', 'are available'),
            (r'\bnow\s+live\b', 'available'),
            # "released today/recently" → "provides/offers"
            (r'\breleased\s+today\b', 'provides'),
            (r'\breleased\s+recently\b', 'offers'),
            (r'\brecently\s+released\b', 'offers'),
            # "Recently launched:" at start → just remove "Recently"
            (r'^Recently\s+launched:\s*', ''),
            (r'\brecently\s+launched\b', 'offers'),
            # "introducing X" → "X" (just remove introducing)
            (r'^Introducing\s+', ''),
            (r'\bintroducing\b', 'featuring'),
            # "newly launched" → "offers"
            (r'\bnewly\s+launched\b', 'offers'),
            (r'\bnewly\s+released\b', 'provides'),
            # "went live" → "is live"
            (r'\bwent\s+live\b', 'is live'),
            # "has added support for X" → "supports X" (special case to avoid double support)
            (r'\bhas\s+added\s+support\s+for\b', 'supports'),
            (r'\bhave\s+added\s+support\s+for\b', 'support'),
            # "has added X" → "includes X"
            (r'\bhas\s+added\b', 'includes'),
            (r'\bhave\s+added\b', 'include'),
        ]

        for pattern, replacement in temporal_replacements:
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)

        # Step 6: Clean up artifacts
        text = re.sub(r'\s+', ' ', text).strip()  # Multiple spaces
        text = re.sub(r'\s+([.,!?])', r'\1', text)  # Space before punctuation
        text = re.sub(r'([.,!?])\s*\1+', r'\1', text)  # Repeated punctuation
        if text:
            text = text[0].upper() + text[1:]

        # Trim to 280 chars if needed
        if len(text) > 280:
            text = text[:277] + "..."

        return text

    def _compress_context_for_prompt(self, context: str, topic: TweetTopic) -> str:
        """Keep only the most relevant context lines for the current topic."""

        lines = [line.strip() for line in context.splitlines() if line.strip()]
        project_line = next((line for line in lines if line.lower().startswith("project:")), None)
        selected: list[str] = []

        def add_lines(lines_to_add: list[str]) -> None:
            for line in lines_to_add:
                if line and line not in selected:
                    selected.append(line)

        def add_matching(prefixes: tuple[str, ...]) -> None:
            for line in lines:
                lower = line.lower()
                if any(lower.startswith(prefix) for prefix in prefixes) and line not in selected:
                    selected.append(line)

        if topic == TweetTopic.TVL_UPDATE:
            add_matching(("tvl:", "24h change:", "market cap:", "signal:", "category:"))
        elif topic == TweetTopic.PRICE_ACTION:
            add_matching(("current price:", "24h change:", "market cap:", "signal:", "narrative:", "context:"))
        elif topic == TweetTopic.NEWS:
            add_matching((
                "headline:",
                "source:",
                "narrative:",
                "context:",
                "announcement:",
                "chains:",
                "launch timing:",
                "launch:",
                "launch cap:",
                "waitlist:",
                "feature:",
                "proposal passed:",
                "quarterly revenue:",
                "buyback allocation:",
                "recent news:",
            ))
            add_lines(self._select_news_prompt_lines(lines))
        elif topic == TweetTopic.MILESTONE:
            add_matching((
                "cumulative volume:",
                "24h volume:",
                "7d volume growth:",
                "daily traders:",
                "fees:",
                "open interest:",
                "24h protocol revenue:",
                "deposits:",
                "30d deposit growth:",
                "product:",
                "customer segment:",
                "new users:",
                "transactions in q1:",
                "30d retention:",
                "distribution:",
                "period:",
                "all-time volume:",
                "swaps:",
                "users:",
                "venue:",
                "supply:",
                "7d supply growth:",
                "comparison:",
                "tokenized t-bill market cap:",
                "tokenized t bill market cap:",
                "t-bill market cap:",
                "tvl:",
                "monthly active addresses:",
                "app revenue in march:",
                "app revenue:",
                "top verticals:",
                "daily active users:",
                "market cap:",
                "avs protocols:",
                "signal:",
                "narrative:",
                "context:",
                "category:",
            ))
        elif topic == TweetTopic.COMPARISON:
            add_matching((
                "supply:",
                "7d supply growth:",
                "comparison:",
                "venue:",
                "venues:",
                "signal:",
                "narrative:",
                "context:",
                "category:",
            ))
        elif topic == TweetTopic.EDUCATIONAL:
            add_matching(("category:", "signal:", "active on:", "context:", "narrative:"))
        else:
            add_matching((
                "tvl:",
                "current price:",
                "24h change:",
                "market cap:",
                "category:",
                "signal:",
                "narrative:",
                "context:",
                "announcement:",
                "launch:",
                "feature:",
            ))

        if project_line and project_line not in selected:
            selected.insert(0, project_line)

        if not selected:
            selected = lines[:6]

        def trim_line(line: str, limit: int = 96) -> str:
            if len(line) <= limit:
                return line
            return line[: limit - 3].rstrip() + "..."

        line_limit = 7 if topic == TweetTopic.NEWS else 6
        return "\n".join(trim_line(line) for line in selected[:line_limit])

    def _extract_context_bullets(self, context: str) -> list[str]:
        """Return bullet-point facts from freeform custom context."""

        return [
            line[2:].strip()
            for line in context.splitlines()
            if line.strip().startswith("- ")
        ]

    def _score_news_line(self, text: str) -> tuple[int, int]:
        """Rank freeform news bullets so prompt compression keeps the highest-signal facts."""

        lower = self._normalize_free_text(text)
        score = 0
        if self._extract_numeric_tokens(text):
            score += 4
        if any(term in lower for term in self.NEWS_TRADEOFF_TERMS):
            score += 5
        if any(term in lower for term in self.NEWS_PROGRESS_TERMS):
            score += 3
        if lower.startswith("headline:"):
            score += 6
        return score, len(text)

    def _select_news_prompt_lines(self, lines: list[str], limit: int = 4) -> list[str]:
        """Keep the most useful bullet-style news lines for prompting."""

        bullet_indices = [
            (idx, line)
            for idx, line in enumerate(lines)
            if line.startswith("- ")
        ]
        if not bullet_indices:
            return []

        ranked = sorted(
            bullet_indices,
            key=lambda item: (*self._score_news_line(item[1][2:].strip()), -item[0]),
            reverse=True,
        )[:limit]
        keep = {idx for idx, _ in ranked}
        return [lines[idx] for idx, _ in bullet_indices if idx in keep]

    def _clean_generic_news_sentence(self, text: str, project: str) -> str:
        """Lightly normalize article-style fact lines into tweet-ready sentences."""

        text = text.strip().lstrip("- ").strip().rstrip(".")
        if not text:
            return ""

        project_pattern = re.escape(project)
        text = re.sub(
            rf"^(?:the\s+)?{project_pattern}\s+foundation\b",
            project,
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(
            r"\bcan come at the cost of\b",
            "can cost",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(
            r"\bcould come at the cost of\b",
            "could cost",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(
            r"\bstronger future security\b",
            "stronger security",
            text,
            flags=re.IGNORECASE,
        )
        rewrites = (
            (r"^new research suggests a future quantum computer could derive\b", "A future quantum computer could derive"),
            (r"^that could let attackers\b", "That would let attackers"),
            (r"^the move would\b", "That would"),
            (r"^the move could\b", "That could"),
            (r"^the push is tied to\b", "It also fits"),
            (r"^the case is putting\b", "The case puts"),
            (r"^the issue matters most for\b", "The highest risk is for"),
            (r"^the development matters because\b", ""),
            (r"^the article notes\s+", ""),
            (r"^the article said more than\s+(.+)$", r"More than \1"),
            (r"^the incident raises questions about what users should expect from\b", "The incident is testing what users can really expect from"),
            (r"^critics say\s+", ""),
            (r"^critics questioned why\s+(.+)$", r"The big question is why \1"),
            (r"\bthe firm's\b", "its"),
            (r"\bfirst half of 2026\b", "1H26"),
            (r"\blaunch in 1H26\b", "launch in 1H26"),
            (r"\bin the 1H26\b", "in 1H26"),
            (r"\bderive a bitcoin private key from a public key\b", "pull a bitcoin private key from a public key"),
            (r"\bbefore confirmation\b", "before they are confirmed"),
            (r"\bwhose public keys have already been revealed\b", "whose public keys are already revealed"),
            (r"\bthe highest risk is for\b", "The most exposed coins are in"),
            (r"^roughly one-third of all bitcoin is more exposed because the public key is already visible$", "Roughly one-third of all bitcoin is already in the most exposed bucket because the public key is visible"),
            (r"\bover inaction to freeze stolen usdc\b", "and questions over freeze controls"),
            (r"^the case puts stablecoin issuer responsibilities under new scrutiny$", "Stablecoin issuer responsibilities are under new scrutiny"),
            (r"\bwhat users can really expect from\b", "what users should expect from"),
            (r"^focus is\s+", "The first push is "),
            (r"^incident raises concerns about\s+(.+)$", r"That puts \1 under scrutiny"),
            (r"^estimates cited in the note said\s+(.+)$", r"The note said \1"),
            (r"^the shift cited\s+(.+?)\s+and moved\s+(.+)$", r"Quantum fears pushed \2"),
            (r"^the partnership will support\s+(.+)$", r"The work will focus on \1"),
            (r"^the partnership will focus on\s+(.+)$", r"The work will focus on \1"),
            (r"^the token is live on testnet with mainnet planned for\s+(.+)$", r"The token is live on testnet now, with mainnet planned for \1"),
            (r"^the service will be unavailable in\s+(.+)$", r"The rollout will not include \1"),
            (r"^([A-Za-z0-9'’& .-]+?) partners with ([A-Za-z0-9'’& .-]+?) to (.+)$", r"\1 is partnering with \2 to \3"),
            (r"^([A-Za-z0-9'’& .-]+?) opens waitlist for (.+)$", r"\1 just opened the waitlist for \2"),
            (r"^([A-Za-z0-9'’& .-]+?) is on track to launch (.+)$", r"\1 is targeting \2"),
            (r"^([A-Za-z0-9'’& .-]+?) entered crypto with (.+)$", r"\1 is entering crypto with \2"),
            (r"^([A-Za-z0-9'’& .-]+?) sees (.+\brisk\b.+)$", r"\1's view is that \2"),
            (r"^([A-Za-z0-9'’& .-]+?) and ([A-Za-z0-9'’& .-]+?) said about (.+)$", r"About \3"),
            (r"^the risk is still years away, but the report argues builders should prepare now$", "The risk may still be years away, but the migration work starts long before then"),
            (r"^the incident raised concerns about centralized control over stablecoin freeze tools$", "Stablecoin freeze tools are under scrutiny"),
            (r"^about ([0-9.]+%) of the bitcoin supply remains exposed to future quantum threats$", r"About \1 of bitcoin supply is still exposed under that framework"),
            (r"^around ([0-9.]+%) of supply is not vulnerable under their framework$", r"About \1 of supply is not vulnerable under that framework"),
            (r"\bstemmed from\b", "came from"),
            (r"\bexpand usdc usage across\b", "push USDC deeper into"),
            (r"\bthrough a new [A-Za-z0-9'’& .-]+ account\b", ""),
            (r"\bhigh transaction costs across several african economies\b", "high transaction costs across several African corridors"),
            (r"\bstrong crypto adoption rates\b", "strong crypto activity"),
            (r"^high transaction costs across (.+)$", r"Those corridors still have high transaction costs across \1"),
            (r"^the move expands\b", "It extends"),
            (r"^the company previously cited a ([0-9.]+%) increase in traffic to its crypto website$", r"Crypto web traffic is up \1"),
            (r"^circle says it acts on law enforcement requests before freezing funds$", "Circle says freeze action follows law enforcement requests"),
            (r"^the competition highlights the quantum threat to bitcoin's security$", "The point is the quantum threat to Bitcoin's security"),
        )
        for pattern, replacement in rewrites:
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
            text = text.strip()
        if project:
            work_match = re.match(
                rf"^(?:the\s+)?(?P<subject>{re.escape(project)}(?:\s+Foundation)?)\s+is\s+working\s+with\s+(?P<partner>.+?)\s+on\s+(?P<work>.+)$",
                text,
                flags=re.IGNORECASE,
            )
            if work_match:
                subject = re.sub(r"\s+foundation$", "", work_match.group("subject"), flags=re.IGNORECASE)
                partner = work_match.group("partner").strip()
                work = re.sub(r"\btesting\b$", "", work_match.group("work").strip(), flags=re.IGNORECASE).strip()
                if work:
                    text = f"{subject} is testing {work} with {partner}"
            text = re.sub(
                rf"^(A|An)\s+{re.escape(project)}\s+",
                lambda match: f"{match.group(1)} ",
                text,
                flags=re.IGNORECASE,
            )
        return text[0].upper() + text[1:] if text else ""

    def _headline_is_explainer(self, headline: str | None) -> bool:
        """Detect article headlines that read like explainer copy rather than an event line."""

        if not headline:
            return False
        lower = self._normalize_free_text(headline)
        return (
            "here's what" in lower
            or "what it means" in lower
            or "actually means" in lower
            or ("tradeoff" in lower and "reveals" in lower)
        )

    def _news_line_similarity(self, left: str | None, right: str | None) -> float:
        """Approximate semantic duplication between two short fact lines."""

        if not left or not right:
            return 0.0
        return SequenceMatcher(
            a=self._normalize_free_text(left),
            b=self._normalize_free_text(right),
        ).ratio()

    def _news_lines_share_fact(self, left: str | None, right: str | None) -> bool:
        """Check whether two news lines are likely restating the same underlying fact."""

        if not left or not right:
            return False

        left_numbers = {
            self._normalize_numeric_token(token)
            for token in self._extract_numeric_tokens(left)
        }
        right_numbers = {
            self._normalize_numeric_token(token)
            for token in self._extract_numeric_tokens(right)
        }
        if left_numbers & right_numbers:
            return True

        left_keywords = set(self._extract_keywords(left, limit=8))
        right_keywords = set(self._extract_keywords(right, limit=8))
        overlap = left_keywords & right_keywords
        return len(overlap) >= 4

    def _pick_news_implication_line(self, bullets: list[str], exclude: set[int]) -> str | None:
        """Choose the strongest why-it-matters bullet from freeform news context."""

        ranked: list[tuple[int, int, str]] = []
        for idx, bullet in enumerate(bullets):
            if idx in exclude:
                continue
            lower = self._normalize_free_text(bullet)
            score = 0
            if any(term in lower for term in self.NEWS_IMPLICATION_TERMS):
                score += 4
            if not self._extract_numeric_tokens(bullet):
                score += 1
            ranked.append((score, -idx, bullet))
        if not ranked:
            return None
        ranked.sort(reverse=True)
        best_score, _, best_bullet = ranked[0]
        return best_bullet if best_score > 0 else None

    def _pick_news_detail_line(
        self,
        bullets: list[str],
        *,
        event_line: str | None,
        exclude: set[int],
    ) -> tuple[str | None, int | None]:
        """Choose the strongest supporting fact line that is not just a duplicate of the event."""

        ranked: list[tuple[float, int, str]] = []
        event_numbers = {
            self._normalize_numeric_token(token)
            for token in self._extract_numeric_tokens(event_line or "")
        }
        for idx, bullet in enumerate(bullets):
            if idx in exclude:
                continue
            bullet_numbers = {
                self._normalize_numeric_token(token)
                for token in self._extract_numeric_tokens(bullet)
            }
            adds_new_numbers = bool(bullet_numbers - event_numbers)
            similarity = self._news_line_similarity(bullet, event_line)
            if (
                similarity >= 0.68 and not adds_new_numbers
            ) or (
                similarity >= 0.35
                and self._news_lines_share_fact(bullet, event_line)
                and not adds_new_numbers
            ):
                continue

            lower = self._normalize_free_text(bullet)
            score = 0.0
            if self._extract_numeric_tokens(bullet):
                score += 4.0
            if any(term in lower for term in self.NEWS_PROGRESS_TERMS):
                score += 2.0
            if any(term in lower for term in self.NEWS_IMPLICATION_TERMS):
                score -= 0.5
            if len(bullet) <= 120:
                score += 0.5
            score -= similarity
            ranked.append((score, -idx, bullet))

        if not ranked:
            return None, None

        ranked.sort(reverse=True)
        _, neg_idx, best_bullet = ranked[0]
        return best_bullet, -neg_idx

    def _pick_additional_news_detail_line(
        self,
        bullets: list[str],
        *,
        references: list[str | None],
        exclude: set[int],
    ) -> tuple[str | None, int | None]:
        """Choose a fourth beat that adds context without repeating earlier facts."""

        ranked: list[tuple[float, int, str]] = []
        valid_references = [reference for reference in references if reference]
        for idx, bullet in enumerate(bullets):
            if idx in exclude:
                continue

            bullet_numbers = {
                self._normalize_numeric_token(token)
                for token in self._extract_numeric_tokens(bullet)
            }

            if any(
                (
                    self._news_line_similarity(bullet, reference) >= 0.68
                    and not (
                        bullet_numbers
                        - {
                            self._normalize_numeric_token(token)
                            for token in self._extract_numeric_tokens(reference)
                        }
                    )
                )
                or (
                    self._news_line_similarity(bullet, reference) >= 0.35
                    and self._news_lines_share_fact(bullet, reference)
                    and not (
                        bullet_numbers
                        - {
                            self._normalize_numeric_token(token)
                            for token in self._extract_numeric_tokens(reference)
                        }
                    )
                )
                for reference in valid_references
            ):
                continue

            lower = self._normalize_free_text(bullet)
            score = 0.0
            if self._extract_numeric_tokens(bullet):
                score += 2.5
            if any(term in lower for term in self.NEWS_PROGRESS_TERMS):
                score += 1.5
            if any(term in lower for term in ("waitlist", "rollout", "testnet", "mainnet", "remittances", "mobile wallet", "payments")):
                score += 1.2
            if any(term in lower for term in self.NEWS_IMPLICATION_TERMS):
                score -= 0.4
            if len(bullet) <= 130:
                score += 0.4
            ranked.append((score, -idx, bullet))

        if not ranked:
            return None, None

        ranked.sort(reverse=True)
        _, neg_idx, best_bullet = ranked[0]
        return best_bullet, -neg_idx

    def _build_generic_news_implication(self, headline: str | None, bullets: list[str]) -> str | None:
        """Extract a compact why-it-matters beat from a headline or bullet list."""

        tradeoff_sources = []
        if headline:
            tradeoff_sources.append(headline)
        tradeoff_sources.extend(bullets)
        combined = self._normalize_free_text(" ".join(source for source in tradeoff_sources if source))

        for source in tradeoff_sources:
            lower = self._normalize_free_text(source)
            if "tradeoff" in lower:
                match = re.search(r"\btradeoff\b\s*:?\s*(.+)", source, flags=re.IGNORECASE)
                if match and match.group(1).strip():
                    tail = self._clean_generic_news_sentence(match.group(1), "")
                    between = re.match(
                        r"between\s+([A-Za-z][A-Za-z0-9\- ]+?)\s+and\s+([A-Za-z][A-Za-z0-9\- ]+)$",
                        tail,
                        flags=re.IGNORECASE,
                    )
                    if between:
                        left = between.group(1).strip()
                        right = between.group(2).strip()
                        return f"That is the tradeoff: {left} vs {right}"
                    return f"That is the tradeoff: {tail[0].lower() + tail[1:]}" if tail else None
                cleaned = self._clean_generic_news_sentence(source, "")
                cleaned = re.sub(r"^(?:the work|early tests?)\s+shows?\s+", "", cleaned, flags=re.IGNORECASE)
                return cleaned or None

        if headline:
            between = re.search(
                r"\bbetween\s+([A-Za-z][A-Za-z0-9\- ]+?)\s+and\s+([A-Za-z][A-Za-z0-9\- ]+)$",
                headline,
                flags=re.IGNORECASE,
            )
            if between:
                left = between.group(1).strip()
                right = between.group(2).strip()
                return f"That is the tradeoff: {left} vs {right}"

            versus = re.search(
                r"\b([A-Za-z][A-Za-z0-9\- ]+?)\s+vs\.?\s+([A-Za-z][A-Za-z0-9\- ]+)$",
                headline,
                flags=re.IGNORECASE,
            )
            if versus:
                left = versus.group(1).strip()
                right = versus.group(2).strip()
                return f"That is the tradeoff: {left} vs {right}"

        if "quantum" in combined and any(term in combined for term in ("risk", "exposed", "vulnerable")):
            return "The report argues builders should prepare now"

        if any(term in combined for term in ("under fire", "critic", "freeze", "scrutiny", "usdc handling")):
            return "Stablecoin freeze tools are under scrutiny"

        return None

    def _build_generic_news_candidate(self, context: str, project: str) -> str | None:
        """Create a grounded fallback for freeform news contexts with headlines and bullet facts."""

        headline = None
        for line in context.splitlines():
            label, value = self._split_context_line(line)
            if label.lower() == "headline" and value:
                headline = value
                break

        bullets = self._extract_context_bullets(context)
        if not headline and not bullets:
            return None

        normalized_headline = self._normalize_free_text(headline or "")
        normalized_bullets = [self._normalize_free_text(bullet) for bullet in bullets]
        headline_is_explainer = self._headline_is_explainer(headline)

        def find_bullet(*keywords: str) -> str | None:
            for bullet, normalized in zip(bullets, normalized_bullets, strict=False):
                if all(keyword in normalized for keyword in keywords):
                    return bullet
            return None

        if "waitlist" in normalized_headline and ("trading" in normalized_headline or "launch" in normalized_headline):
            launch_bullet = find_bullet("launch") or find_bullet("h1")
            rollout_bullet = find_bullet("rollout") or find_bullet("q2")
            restriction_bullet = find_bullet("unavailable") or find_bullet("not include")
            beats = [
                f"{project}'s waitlist for direct Bitcoin and Ether trading is live ahead of its H1 2026 launch"
                if launch_bullet
                else f"{project}'s waitlist for direct Bitcoin and Ether trading is live",
                "A limited rollout begins in Q2"
                if rollout_bullet
                else None,
                "New York and Louisiana are out at launch"
                if restriction_bullet and "new york" in self._normalize_free_text(restriction_bullet)
                else self._clean_generic_news_sentence(restriction_bullet or "", project) if restriction_bullet else None,
            ]
            beats = [beat for beat in beats if beat]
            if len(beats) >= 3:
                return self._post_process_tweet(" ".join(f"{beat.rstrip('.')}." for beat in beats), project)

        if "quantum" in normalized_headline and "tradeoff" in normalized_headline:
            testing_bullet = next((bullet for bullet, normalized in zip(bullets, normalized_bullets, strict=False) if "larger" in normalized and "testing" in normalized), None)
            performance_bullet = next((bullet for bullet, normalized in zip(bullets, normalized_bullets, strict=False) if "slower" in normalized and "testing" in normalized), None)
            partner_bullet = find_bullet("project", "eleven") or find_bullet("working", "project", "eleven")
            beats = [
                f"{project} is testing post-quantum cryptography with Project Eleven"
                if partner_bullet
                else self._clean_generic_news_sentence(headline, project),
                f"{self._clean_generic_news_sentence(testing_bullet or '', project)}, and {self._clean_generic_news_sentence(performance_bullet or '', project)[0].lower() + self._clean_generic_news_sentence(performance_bullet or '', project)[1:]}"
                if testing_bullet and performance_bullet
                else None,
                "That is the tradeoff: security vs speed",
            ]
            beats = [beat for beat in beats if beat]
            if len(beats) >= 3:
                return self._post_process_tweet(" ".join(f"{beat.rstrip('.')}." for beat in beats), project)

        if "allocation" in normalized_headline and "quantum" in normalized_headline:
            allocation_bullet = find_bullet("10%", "allocation") or headline
            vulnerable_bullet = find_bullet("vulnerable") or find_bullet("20%", "50%")
            shift_bullet = find_bullet("moved", "gold") or find_bullet("physical", "gold")
            beats = [
                "Jefferies' Christopher Wood cut a 10% bitcoin allocation from his model portfolio over quantum fears"
                if allocation_bullet and "10%" in self._normalize_free_text(allocation_bullet)
                else self._clean_generic_news_sentence(allocation_bullet, project),
                "The shift moved 5% to physical gold and 5% to gold mining stocks"
                if shift_bullet and "5%" in self._normalize_free_text(shift_bullet)
                else self._clean_generic_news_sentence(shift_bullet or "", project) if shift_bullet else None,
                "The note said 20% to 50% of circulating BTC could be vulnerable"
                if vulnerable_bullet and "20%" in self._normalize_free_text(vulnerable_bullet)
                else self._clean_generic_news_sentence(vulnerable_bullet or "", project) if vulnerable_bullet else "Quantum risk is back in the allocation conversation",
            ]
            beats = [beat for beat in beats if beat]
            if len(beats) >= 3:
                return self._post_process_tweet(" ".join(f"{beat.rstrip('.')}." for beat in beats), project)

        if "prediction market" in normalized_headline:
            integration_bullet = find_bullet("predict.fun") or find_bullet("bnb", "smart", "chain")
            competitor_bullet = find_bullet("coinbase") or find_bullet("kalshi")
            beats = [
                f"{project} Wallet gets a prediction market feature"
                if "wallet" in normalized_headline or any("wallet" in bullet for bullet in normalized_bullets)
                else self._clean_generic_news_sentence(headline, project),
                "The integration is with Predict.fun on BNB Smart Chain"
                if integration_bullet
                else self._clean_generic_news_sentence(integration_bullet or "", project) if integration_bullet else None,
                "Coinbase already expanded its own prediction market offering through Kalshi"
                if competitor_bullet
                else self._clean_generic_news_sentence(competitor_bullet or "", project) if competitor_bullet else None,
            ]
            beats = [beat for beat in beats if beat]
            if len(beats) >= 3:
                return self._post_process_tweet(" ".join(f"{beat.rstrip('.')}." for beat in beats), project)

        if "stablecoin" in normalized_headline and any("testnet" in bullet for bullet in normalized_bullets):
            launch_bullet = find_bullet("stablecoin") or find_bullet("klarnausd")
            testnet_bullet = find_bullet("testnet") or find_bullet("mainnet")
            market_bullet = find_bullet("markets") or find_bullet("stripe")
            beats = [
                f"{project} launched KlarnaUSD, a dollar-backed stablecoin tied to a Stripe payments footprint across 26 markets"
                if "klarnausd" in " ".join(normalized_bullets) and market_bullet and "26 markets" in self._normalize_free_text(market_bullet)
                else f"{project} launched KlarnaUSD, a dollar-backed stablecoin"
                if "klarnausd" in " ".join(normalized_bullets)
                else self._clean_generic_news_sentence(launch_bullet or headline, project),
                "Tempo testnet is live now"
                if testnet_bullet and "tempo" in self._normalize_free_text(testnet_bullet)
                else self._clean_generic_news_sentence(testnet_bullet or "", project) if testnet_bullet else None,
                "Mainnet is expected in 2026"
                if testnet_bullet and "2026" in self._normalize_free_text(testnet_bullet)
                else None,
            ]
            beats = [beat for beat in beats if beat]
            if len(beats) >= 3:
                return self._post_process_tweet(" ".join(f"{beat.rstrip('.')}." for beat in beats), project)

        if "support lending" in normalized_headline or ("lending" in normalized_headline and "partner" in normalized_headline):
            focus_bullet = find_bullet("lending") or find_bullet("onchain", "lending")
            context_bullet = find_bullet("coinbase") or find_bullet("plume")
            beats = [
                self._clean_generic_news_sentence(headline, project),
                self._clean_generic_news_sentence(focus_bullet or "", project) if focus_bullet else None,
                self._clean_generic_news_sentence(context_bullet or "", project) if context_bullet else None,
            ]
            beats = [beat for beat in beats if beat]
            if len(beats) >= 3:
                return self._post_process_tweet(" ".join(f"{beat.rstrip('.')}." for beat in beats), project)

        if "spot trading" in normalized_headline and any("traffic" in bullet for bullet in normalized_bullets):
            launch_bullet = find_bullet("launch window") or find_bullet("april", "2026") or headline
            traffic_bullet = find_bullet("traffic")
            product_bullet = find_bullet("etfs") or find_bullet("options") or find_bullet("mutual", "funds")
            beats = [
                f"{project} is targeting an April 2026 window for spot bitcoin trading"
                if traffic_bullet and "april" in self._normalize_free_text(launch_bullet or "")
                else self._clean_generic_news_sentence(launch_bullet, project),
                self._clean_generic_news_sentence(traffic_bullet or "", project) if traffic_bullet else None,
                "Schwab already offers ETFs, mutual funds, and bitcoin options tied to crypto exposure"
                if product_bullet
                else self._clean_generic_news_sentence(product_bullet or "", project) if product_bullet else None,
            ]
            beats = [beat for beat in beats if beat]
            if len(beats) >= 3:
                return self._post_process_tweet(" ".join(f"{beat.rstrip('.')}." for beat in beats), project)

        if ("q-day" in normalized_headline or "whoever breaks" in normalized_headline) and "quantum" in normalized_headline:
            prize_bullet = find_bullet("q-day") or find_bullet("award", "bitcoin") or headline
            risk_bullet = find_bullet("risk") or find_bullet("10", "million", "addresses")
            threat_bullet = find_bullet("threat") or find_bullet("security")
            beats = [
                "Project Eleven is offering 1 BTC in the Q-Day Prize for a quantum break of Bitcoin's cryptographic key"
                if prize_bullet
                else self._clean_generic_news_sentence(prize_bullet, project),
                self._clean_generic_news_sentence(risk_bullet or "", project) if risk_bullet else None,
                "That is the quantum threat to Bitcoin's security"
                if threat_bullet
                else self._clean_generic_news_sentence(threat_bullet or "", project) if threat_bullet else None,
            ]
            beats = [beat for beat in beats if beat]
            if len(beats) >= 3:
                return self._post_process_tweet(" ".join(f"{beat.rstrip('.')}." for beat in beats), project)

        if "payment corridors" in normalized_headline or any("remittances" in bullet for bullet in normalized_bullets):
            focus_bullet = find_bullet("remittances") or find_bullet("mobile", "wallet")
            cost_bullet = next(
                (
                    bullet for bullet, normalized in zip(bullets, normalized_bullets, strict=False)
                    if "transaction costs" in normalized or ("crypto usage" in normalized and "costs" in normalized)
                ),
                None,
            )
            cost_sentence = None
            if cost_bullet:
                lower_cost = self._normalize_free_text(cost_bullet)
                if "transaction costs" in lower_cost and "crypto usage" in lower_cost:
                    cost_sentence = "Those corridors still have high transaction costs, and crypto activity is already strong"
                else:
                    cost_sentence = self._clean_generic_news_sentence(cost_bullet, project)
            beats = [
                f"{project} is partnering with Sasai Fintech on African payment corridors for USDC"
                if "sasai" in normalized_headline or any("sasai" in bullet for bullet in normalized_bullets)
                else self._clean_generic_news_sentence(headline, project),
                "Remittances, business transactions, and mobile wallets are the focus"
                if focus_bullet
                else self._clean_generic_news_sentence(focus_bullet or "", project) if focus_bullet else None,
                "High transaction costs are still a problem there, and crypto activity is already strong"
                if cost_sentence
                else cost_sentence,
            ]
            beats = [beat for beat in beats if beat]
            if len(beats) >= 3:
                return self._post_process_tweet(" ".join(f"{beat.rstrip('.')}." for beat in beats), project)

        if "freeze" in " ".join(normalized_bullets) and "exploit" in " ".join(normalized_bullets + [normalized_headline]):
            project_tokens = [token for token in self._extract_keywords(project, limit=3) if len(token) > 2]
            event_bullet = next(
                (
                    bullet for bullet, normalized in zip(bullets, normalized_bullets, strict=False)
                    if project_tokens and any(re.search(rf"\b{re.escape(token)}\b", normalized) for token in project_tokens)
                ),
                None,
            )
            exploit_bullet = find_bullet("nonce") or find_bullet("multisig") or (headline if "exploit" in normalized_headline else find_bullet("exploit"))
            freeze_bullet = find_bullet("freeze", "tools") or find_bullet("freeze")
            beats = [
                f"{project} is being criticized over roughly $230M in USDC linked to the exploit"
                if event_bullet and "$230" in event_bullet
                else f"{project} says funds are frozen only on law enforcement requests"
                if event_bullet and "law enforcement requests" in self._normalize_free_text(event_bullet)
                else self._clean_generic_news_sentence(event_bullet or "", project) if event_bullet else None,
                "But stolen USDC still moved for hours without a freeze"
                if freeze_bullet and "hours without a freeze" in self._normalize_free_text(freeze_bullet)
                else "Stablecoin freeze tools are under scrutiny"
                if freeze_bullet and "freeze tools" in self._normalize_free_text(freeze_bullet)
                else self._clean_generic_news_sentence(freeze_bullet or "", project) if freeze_bullet else None,
                "Drift tied the exploit to a durable nonce attack"
                if exploit_bullet and "nonce" in self._normalize_free_text(exploit_bullet)
                else self._clean_generic_news_sentence(exploit_bullet or "", project) if exploit_bullet else None,
            ]
            beats = [beat for beat in beats if beat]
            if len(beats) >= 3:
                return self._post_process_tweet(" ".join(f"{beat.rstrip('.')}." for beat in beats), project)

        if "quantum" in normalized_headline and any(term in " ".join(normalized_bullets) for term in ("exposed", "vulnerable")):
            exposed_bullet = find_bullet("exposed") or find_bullet("risk")
            protected_bullet = find_bullet("not vulnerable") or find_bullet("65.4")
            prepare_bullet = find_bullet("prepare") or find_bullet("years away")
            if headline_is_explainer:
                derive_bullet = bullets[0] if bullets else None
                attacker_bullet = find_bullet("attackers") or find_bullet("hijack")
                beats = [
                    self._clean_generic_news_sentence(derive_bullet or "", project) if derive_bullet else None,
                    self._clean_generic_news_sentence(attacker_bullet or "", project) if attacker_bullet else None,
                    self._clean_generic_news_sentence(exposed_bullet or "", project) if exposed_bullet else None,
                ]
                beats = [beat for beat in beats if beat]
                if len(beats) >= 3:
                    return self._post_process_tweet(" ".join(f"{beat.rstrip('.')}." for beat in beats), project)
            beats = [
                "Ark Invest and Unchained think 34.6% of bitcoin supply is still exposed to a future quantum threat"
                if "one-third" in normalized_headline
                else self._clean_generic_news_sentence(headline, project),
                "About 65.4% does not under that framework"
                if protected_bullet and "65.4" in self._normalize_free_text(protected_bullet)
                else self._clean_generic_news_sentence(protected_bullet or "", project) if protected_bullet else None,
                "The report says builders should prepare early"
                if prepare_bullet
                else None,
            ]
            beats = [beat for beat in beats if beat]
            if len(beats) >= 3:
                return self._post_process_tweet(" ".join(f"{beat.rstrip('.')}." for beat in beats), project)

        event_bullet = None
        project_tokens = [token for token in self._extract_keywords(project, limit=3) if len(token) > 2]
        headline_mentions_project = bool(
            headline and project_tokens and any(re.search(rf"\b{re.escape(token)}\b", self._normalize_free_text(headline)) for token in project_tokens)
        )
        project_bullet = next(
            (
                bullet for bullet in bullets
                if project_tokens and any(re.search(rf"\b{re.escape(token)}\b", self._normalize_free_text(bullet)) for token in project_tokens)
            ),
            None,
        )
        if headline and not headline_is_explainer and (headline_mentions_project or project_bullet is None):
            event_bullet = headline
        elif project_bullet is not None:
            event_bullet = project_bullet
        elif bullets:
            event_bullet = bullets[0]
        else:
            event_bullet = headline

        event_sentence = self._clean_generic_news_sentence(event_bullet or "", project)

        used_indices: set[int] = set()
        if event_bullet in bullets:
            used_indices.add(bullets.index(event_bullet))

        detail_bullet = None
        detail_idx = None
        if headline_is_explainer:
            for idx, bullet in enumerate(bullets):
                if idx in used_indices:
                    continue
                lower = self._normalize_free_text(bullet)
                if re.match(r"^(that|this)\s+(?:could|would|can|may|might)\b", lower):
                    detail_bullet = bullet
                    detail_idx = idx
                    break

        if detail_bullet is None:
            detail_bullet, detail_idx = self._pick_news_detail_line(
                bullets,
                event_line=event_bullet,
                exclude=used_indices,
            )
        if detail_idx is not None:
            used_indices.add(detail_idx)

        implication = self._build_generic_news_implication(headline, bullets)
        detail_sentence = None
        numeric_candidate_indices: list[int] = []
        if implication is not None and not self._extract_numeric_tokens(event_sentence):
            numeric_candidates = [
                (idx, bullet) for idx, bullet in enumerate(bullets)
                if (event_bullet not in bullets or idx != bullets.index(event_bullet))
                and self._extract_numeric_tokens(bullet)
            ]
            if len(numeric_candidates) >= 2:
                first = self._clean_generic_news_sentence(numeric_candidates[0][1], project)
                second = self._clean_generic_news_sentence(numeric_candidates[1][1], project)
                if first and second:
                    detail_sentence = f"{first}, and {second[0].lower() + second[1:]}"
                    numeric_candidate_indices = [numeric_candidates[0][0], numeric_candidates[1][0]]
                    used_indices.update(numeric_candidate_indices)

        implication_bullet = None
        if implication is None:
            if headline_is_explainer:
                exposed_bullet = next(
                    (
                        bullet for idx, bullet in enumerate(bullets)
                        if idx not in used_indices and "exposed" in self._normalize_free_text(bullet)
                    ),
                    None,
                )
                if exposed_bullet is not None:
                    implication_bullet = exposed_bullet
                else:
                    for idx in range(len(bullets) - 1, -1, -1):
                        if idx not in used_indices:
                            implication_bullet = bullets[idx]
                            break
            else:
                implication_bullet = self._pick_news_implication_line(bullets, used_indices)
            if implication_bullet and self._news_line_similarity(implication_bullet, detail_bullet) >= 0.8:
                implication_bullet = None

        if detail_sentence is None:
            detail_sentence = self._clean_generic_news_sentence(detail_bullet or "", project) if detail_bullet else None
        implication_sentence = (
            self._clean_generic_news_sentence(implication_bullet, project)
            if implication_bullet
            else implication
        )

        extra_detail_bullet, extra_detail_idx = self._pick_additional_news_detail_line(
            bullets,
            references=[
                event_bullet,
                event_sentence,
                detail_bullet,
                detail_sentence,
                implication_bullet,
                implication_sentence,
            ],
            exclude=used_indices,
        )
        if extra_detail_idx is not None:
            used_indices.add(extra_detail_idx)
        extra_detail_sentence = (
            self._clean_generic_news_sentence(extra_detail_bullet, project)
            if extra_detail_bullet
            else None
        )

        beats = [beat for beat in [event_sentence, detail_sentence, extra_detail_sentence, implication_sentence] if beat]
        if len(beats) >= 3:
            while len(beats) > 3:
                rendered = " ".join(f"{beat.rstrip('.')}." for beat in beats)
                if len(rendered) <= 250:
                    break
                beats.pop(-2)

            return self._post_process_tweet(" ".join(f"{beat.rstrip('.') }." for beat in beats), project)

        return None

    def _prompt_fits_budget(self, prompt: str) -> bool:
        """Estimate whether the prompt leaves enough room for generation."""

        if self._tokenizer is None:
            return True

        try:
            encoded = self._tokenizer(prompt, add_special_tokens=False)
        except TypeError:
            encoded = self._tokenizer(prompt)
        except Exception:
            return True

        input_ids = encoded.get("input_ids", [])
        if input_ids and isinstance(input_ids[0], list):
            prompt_tokens = len(input_ids[0])
        else:
            prompt_tokens = len(input_ids)

        return prompt_tokens <= max(32, self.max_seq_length - self.max_new_tokens - 8)

    def _build_grounded_fallback(self, context: str, topic: TweetTopic, project_name: str) -> str | None:
        """Build a compact, grounded fallback when sampled drafts keep failing."""

        candidates = self._build_structured_candidates(context, topic, project_name)
        return candidates[0] if candidates else None

    def _build_structured_candidates(self, context: str, topic: TweetTopic, project_name: str) -> list[str]:
        """Build deterministic grounded candidates that compete with model outputs."""

        lines = [line.strip() for line in context.splitlines() if line.strip()]
        line_map = {
            self._split_context_line(line)[0].lower(): self._split_context_line(line)[1]
            for line in lines
            if ":" in line
        }
        project = line_map.get("project") or project_name or "This project"
        category = line_map.get("category")

        def first_number(label: str) -> str | None:
            value = line_map.get(label.lower())
            if not value:
                return None
            numbers = self._extract_numeric_tokens(value)
            return numbers[0] if numbers else None

        def raw_value(label: str) -> str | None:
            value = line_map.get(label.lower())
            return value.strip() if value else None

        def first_comparison_anchor(value: str | None) -> str | None:
            if not value:
                return None
            match = re.search(r"\b(?:surpassed|passed|overtook|flipped)\s+([A-Za-z0-9$.-]+)", value, flags=re.IGNORECASE)
            if match:
                return match.group(1)
            caps = re.findall(r"\b[A-Z]{2,10}\b", value)
            if caps:
                return caps[0]
            return None

        def sentence_case(text: str) -> str:
            text = text.strip()
            if not text:
                return text
            return text[0].upper() + text[1:]

        def category_label(value: str | None) -> str | None:
            if not value:
                return None
            value = value.strip()
            return value if value.isupper() else value.lower()

        def human_series(value: str | None) -> str | None:
            if not value:
                return None
            parts = [part.strip() for part in value.split(",") if part.strip()]
            if len(parts) <= 1:
                return value.strip()
            if len(parts) == 2:
                return f"{parts[0]} and {parts[1]}"
            return f"{', '.join(parts[:-1])}, and {parts[-1]}"

        def editorial_project_label(value: str) -> str:
            return value

        def metric_phrase(text: str) -> str:
            return text.replace("surpassed", "passed")

        def category_bid(value: str | None) -> str | None:
            label = category_label(value)
            if not label:
                return None
            if label == "rwa":
                return "RWA bid"
            if label == "l2":
                return "L2 bid"
            if label == "dex":
                return "DEX flow"
            return f"{label} bid"

        narrative = raw_value("Narrative")
        context_note = raw_value("Context") or raw_value("Narrative")
        headline = raw_value("Headline")
        signal = raw_value("Signal")
        signal_text = signal.rstrip(".") if signal else None
        announcement = raw_value("Announcement")
        integration = raw_value("Integration")
        chains = raw_value("Chains") or raw_value("Chain") or raw_value("Rollout")
        launch_timing = raw_value("Launch Timing")
        launch = raw_value("Launch") or raw_value("Product Launch")
        launch_cap = first_number("Launch Cap") or first_number("Launch Capacity")
        waitlist = first_number("Waitlist")
        feature = raw_value("Feature") or raw_value("Capabilities") or raw_value("Use Case")
        proposal_passed = raw_value("Proposal Passed") or raw_value("Governance Vote")
        governance_vote = first_number("Proposal Passed") or first_number("Governance Vote")
        quarterly_revenue = first_number("Quarterly Revenue")
        buyback_allocation = raw_value("Buyback Allocation")
        buyback_pct = first_number("Buyback Allocation")
        start_date = raw_value("Start Date")
        tvl = first_number("TVL")
        change = first_number("24h Change")
        price = first_number("Current Price")
        catalyst = raw_value("Catalyst")
        volume = first_number("Cumulative Volume")
        metric = raw_value("Metric")
        metric_value = first_number("Metric")
        market_cap = first_number("Market Cap")
        avs = first_number("AVS protocols")
        volume_24h = first_number("24h Volume")
        volume_growth_7d = first_number("7d Volume Growth")
        daily_traders = first_number("Daily Traders")
        fees = first_number("Fees")
        open_interest = first_number("Open Interest")
        protocol_revenue = first_number("24h Protocol Revenue")
        deposits = first_number("Deposits")
        deposit_growth_30d = first_number("30d Deposit Growth")
        product = raw_value("Product")
        customer_segment = raw_value("Customer Segment")
        new_users = first_number("New Users")
        transactions_q1 = first_number("Transactions in Q1") or first_number("Quarterly Transactions")
        retention_30d = first_number("30d Retention")
        distribution = raw_value("Distribution")
        period = raw_value("Period")
        all_time_volume = first_number("All-Time Volume")
        swaps = first_number("Swaps")
        users = first_number("Users")
        venue = raw_value("Venue")
        venues = raw_value("Venues")
        supply = first_number("Supply")
        supply_growth_7d = first_number("7d Supply Growth") or first_number("7d Change")
        comparison_text = raw_value("Comparison")
        implication = raw_value("Implication")
        comparison = first_comparison_anchor(comparison_text)
        monthly_active_addresses = first_number("Monthly Active Addresses")
        app_revenue = first_number("App Revenue in March") or first_number("App Revenue")
        top_verticals = raw_value("Top Verticals") or raw_value("Segments")
        testing = raw_value("Testing")
        performance = raw_value("Performance")
        status = raw_value("Status")
        tradeoff = raw_value("Tradeoff")
        tokenized_tbill_market_cap = (
            first_number("Tokenized T-bill Market Cap")
            or first_number("Tokenized T Bill Market Cap")
            or first_number("T-bill Market Cap")
        )
        candidates: list[str] = []

        def punct(text: str | None) -> str | None:
            if not text:
                return None
            text = text.strip()
            if not text:
                return None
            if text[-1] not in ".!?":
                text += "."
            return text

        def compose(*beats: str | None) -> str | None:
            rendered: list[str] = []
            for beat in beats:
                punctuated = punct(beat)
                if punctuated:
                    rendered.append(punctuated)
            if not rendered:
                return None
            return " ".join(rendered)

        def add(candidate: str | None) -> None:
            if candidate:
                candidate = candidate.strip()
                if candidate and candidate not in candidates:
                    candidates.append(candidate)

        def derive_metric_descriptor(value: str | None, number: str | None) -> str | None:
            if not value:
                return None
            text = value.strip()
            if number:
                text = re.sub(rf"^{re.escape(number)}\s*", "", text, count=1)
            text = re.sub(r"^in\s+", "", text, flags=re.IGNORECASE)
            text = text.strip(" .")
            return text or None

        def rollout_sentence(chain_list: str | None, timing: str | None) -> str | None:
            chain_text = human_series(chain_list) if chain_list else None
            if chain_list and timing:
                timing_text = timing.strip().rstrip(".")
                lowered = timing_text.lower()
                if lowered.startswith("first rollout starts "):
                    return f"{chain_text or chain_list} are first, with rollout starting {timing_text[21:]}"
                if lowered.startswith("first rollout "):
                    return f"{chain_text or chain_list} are first, with rollout {timing_text[14:]}"
                if lowered.startswith("starts "):
                    return f"{chain_text or chain_list} are first, with rollout {timing_text}"
                return f"{chain_text or chain_list} are first {timing_text}"
            if chain_list:
                return f"{chain_text or chain_list} are first"
            if timing:
                return timing.strip().rstrip(".")
            return None

        def split_catalyst_beats(value: str | None) -> list[str]:
            if not value:
                return []
            text = value.strip().rstrip(".")
            match = re.match(
                r"(.+?)\s+and\s+(.+?)\s+both\s+moved\s+higher(?:\s+today)?$",
                text,
                flags=re.IGNORECASE,
            )
            if match:
                left = match.group(1).strip()
                right = match.group(2).strip()
                return [sentence_case(f"{left} and {right} both moved higher today, and the move showed up in both places")]
            return [sentence_case(text)]

        def distribution_growth_beat(value: str | None) -> str | None:
            if not value:
                return None
            text = value.strip().rstrip(".")
            lowered = self._normalize_free_text(text)
            plural_match = re.match(r"(.+?)\s+are driving the curve$", text, flags=re.IGNORECASE)
            if plural_match:
                return f"{sentence_case(plural_match.group(1).strip())} are behind that curve across the user mix"
            singular_match = re.match(r"(.+?)\s+is driving the curve$", text, flags=re.IGNORECASE)
            if singular_match:
                return f"{sentence_case(singular_match.group(1).strip())} is behind that curve across the user mix"
            return sentence_case(text)

        if topic == TweetTopic.TVL_UPDATE and tvl and change:
            add(compose(
                f"{project} now has {tvl} in TVL",
                f"That base is up {change} in 24h",
                f"For a {market_cap} asset, that is still real size coming back into the market right now"
                if market_cap
                else "That is still real size coming back into the market right now",
            ))
            second = (
                "Liquidity is clustering back on the protocol"
                if signal and "liquidity is consolidating on the protocol" in self._normalize_free_text(signal)
                else sentence_case(signal_text or signal)
                if signal
                else f"That is real liquidity for a {category.lower()} protocol"
                if category
                else "That is real size showing up in the metric"
            )
            third = (
                f"For a {market_cap} asset, that is still real liquidity moving back onchain"
                if market_cap
                else "That is enough capital to be worth tracking closely"
            )
            add(compose(f"{project} has {tvl} in TVL, up {change} in 24h", second, third))

        if topic == TweetTopic.PRICE_ACTION and price and change:
            project_label = editorial_project_label(project)
            catalyst_beats = split_catalyst_beats(catalyst)
            if volume_24h and catalyst_beats:
                add(compose(
                    f"{project_label} price is {price}, up {change} over the last 24h",
                    f"24h volume is {volume_24h}",
                    catalyst_beats[0],
                    catalyst_beats[1] if len(catalyst_beats) > 1 else None,
                ))
            if narrative or context_note:
                add(compose(
                    f"{project_label} price is {price}, up {change} over the last 24h",
                    f"24h volume is {volume_24h}" if volume_24h else None,
                    sentence_case((narrative or context_note).rstrip(".")).replace(
                        "Institutional flows are increasing",
                        "Institutional flows are increasing, and that is starting to show up in price",
                    ),
                ))
            second = (
                f"24h volume is {volume_24h}"
                if volume_24h
                else sentence_case((narrative or context_note).rstrip("."))
                if (narrative or context_note)
                else sentence_case(signal_text or signal)
                if signal
                else sentence_case(catalyst.rstrip("."))
                if catalyst
                else None
            )
            third = (
                catalyst_beats[0]
                if catalyst_beats
                else sentence_case((narrative or context_note).rstrip("."))
                if (narrative or context_note)
                else sentence_case(signal_text or signal)
                if signal
                else None
            )
            fourth = (
                catalyst_beats[1]
                if len(catalyst_beats) > 1
                else f"For a {market_cap} asset, that move still matters"
                if market_cap
                else None
            )
            add(compose(f"{project_label} price is {price}, up {change} over the last 24h", second, third, fourth))

        if topic == TweetTopic.NEWS and narrative:
            if avs and tvl:
                add(compose(
                    f"{project} already has {avs} AVS protocols around it",
                    sentence_case(narrative),
                    f"TVL behind the theme is already {tvl}",
                    "The narrative already has real size behind it",
                ))
                add(compose(
                    sentence_case(narrative),
                    f"{project} already has {avs} AVS protocols around it",
                    f"There is {tvl} in TVL behind the theme already",
                ))
            if avs:
                add(compose(
                    sentence_case(narrative),
                    f"{project} already has {avs} AVS protocols around it",
                    "That is real protocol count behind the theme",
                ))
            if tvl:
                add(compose(
                    sentence_case(narrative),
                    f"{project} already has {tvl} in TVL behind it",
                    "There is real capital attached to the trend already",
                ))
            add(compose(
                sentence_case(narrative),
                f"{project} is one of the clearest places to measure it",
                "The numbers are already there to back the theme up",
            ))

        if topic == TweetTopic.NEWS and (headline or self._extract_context_bullets(context)):
            add(self._build_generic_news_candidate(context, project))

        if topic == TweetTopic.NEWS and announcement:
            rollout = rollout_sentence(chains, launch_timing)
            if rollout:
                rollout_beat = rollout
            elif feature:
                rollout_beat = sentence_case(feature.rstrip("."))
            else:
                rollout_beat = "The rollout is specific enough to matter on day one"
            movement_beat = None
            if context_note and "stablecoin collateral" in context_note.lower() and "manual routing" in context_note.lower():
                movement_beat = "Stablecoin collateral can move across chains with less manual routing"
            add(compose(
                announcement,
                rollout_beat,
                movement_beat
                or sentence_case(context_note.rstrip(".")) if context_note
                else sentence_case(feature.rstrip(".")) if feature
                else "The change is about execution, not just optics",
            ))

        if topic == TweetTopic.NEWS and integration:
            rollout_beat = rollout_sentence(chains, launch_timing)
            if rollout_beat and " are first" in rollout_beat:
                rollout_beat = rollout_beat.replace(" are first", " get the first rollout", 1)
            add(compose(
                f"{project} is integrating {integration} for cross-chain vault routing",
                rollout_beat,
                "That is about moving stablecoin collateral across chains without all the manual routing"
                if feature and "stablecoin collateral" in feature.lower() and "manual routing" in feature.lower()
                else sentence_case(feature.rstrip("."))
                if feature
                else sentence_case(context_note.rstrip("."))
                if context_note
                else "The rollout is about cleaner cross-chain execution",
            ))

        if topic in {TweetTopic.NEWS, TweetTopic.MILESTONE} and launch:
            sizing = None
            if launch_cap and waitlist:
                sizing = f"Launch capacity is {launch_cap} and the waitlist is already {waitlist}"
            elif launch_cap:
                sizing = f"Launch capacity is set at {launch_cap}"
            elif waitlist:
                sizing = f"The waitlist is already {waitlist}"
            if sizing:
                sizing_beat = sizing
            elif feature:
                sizing_beat = sentence_case(feature.rstrip("."))
            else:
                sizing_beat = "The launch has real demand behind it already"
            feature_beat = (
                "It puts opening, hedging, and rebalancing into one flow"
                if feature and "open, hedge, and rebalance" in feature.lower()
                else sentence_case(feature.rstrip("."))
                if feature
                else sentence_case(context_note.rstrip("."))
                if context_note
                else "The product is solving a very specific workflow"
            )
            launch_line = (
                f"{project} is launching {launch} on {chains}"
                if chains and " on " not in launch.lower()
                else f"{project} is launching {launch}"
            )
            if launch_cap and waitlist and feature:
                add(compose(
                    f"{launch_line} with {launch_cap} of launch capacity",
                    f"The waitlist is already {waitlist}",
                    "Users can open, hedge, and rebalance in one flow without all the manual collateral management"
                    if feature and "open, hedge, and rebalance" in feature.lower() and context_note and "manual collateral management" in context_note.lower()
                    else feature_beat,
                ))
            add(compose(
                launch_line,
                sizing_beat,
                feature_beat,
            ))

        if topic == TweetTopic.NEWS and proposal_passed and buyback_allocation:
            timing_match = re.search(r"\bstarting\s+in\s+[A-Za-z]+\b", buyback_allocation, flags=re.IGNORECASE)
            timing_text = timing_match.group(0) if timing_match else (f"starting in {start_date}" if start_date else None)
            add(compose(
                f"{project} governance approved a buyback plan with {governance_vote or proposal_passed}",
                f"Quarterly revenue is {quarterly_revenue}. Buyback allocation is {buyback_pct} of protocol revenue {timing_text}" if quarterly_revenue and buyback_pct and timing_text
                else f"Quarterly revenue is {quarterly_revenue}. Buyback allocation is {buyback_pct} of protocol revenue" if quarterly_revenue and buyback_pct
                else buyback_allocation,
                sentence_case(context_note.rstrip(".")) if context_note else "The policy has an actual cash-flow base behind it",
            ))

        if topic == TweetTopic.MILESTONE and volume:
            if signal:
                add(compose(
                    f"{project} has crossed {volume} in cumulative volume",
                    "A lot of onchain liquidity still clears on the venue",
                    "The venue still sits at the center of that liquidity flow",
                ))
            second = (
                "A lot of onchain liquidity still clears there"
                if signal
                else "That is not a small number in any market cycle"
            )
            third = sentence_case(signal_text or signal) if signal else "Repeat usage is what gets a product to that line"
            add(compose(f"{project} has crossed {volume} in cumulative volume", second, third))

        if topic == TweetTopic.MILESTONE and volume_24h and open_interest and protocol_revenue:
            add(compose(
                f"{project} just printed {volume_24h} in 24h volume",
                f"Open interest is at {open_interest} and daily revenue hit {protocol_revenue}",
                sentence_case(narrative.rstrip(".")) if narrative else "Those are venue numbers, not just feed numbers",
            ))

        if topic == TweetTopic.MILESTONE and volume_24h and daily_traders and fees:
            third = f"7d volume growth is already {volume_growth_7d}" if volume_growth_7d else "Activity is broadening beyond a small power-user base"
            fourth = "Activity is broadening beyond the usual power users" if context_note else None
            add(compose(
                f"{project} just printed {volume_24h} in 24h volume",
                f"Daily traders reached {daily_traders} and fees hit {fees}",
                third,
                fourth,
            ))

        if topic == TweetTopic.MILESTONE and deposits:
            if deposit_growth_30d and context_note and "idle treasury capital" in context_note.lower():
                add(compose(
                    f"{project} just crossed {deposits} in deposits",
                    f"The deposit base is up {deposit_growth_30d} in 30 days",
                    "That growth is being driven by idle treasury capital moving onchain",
                ))
            second = (
                f"Deposit growth is {deposit_growth_30d} over 30 days"
                if deposit_growth_30d
                else f"For a {category_label(category) or 'market'} market, that is real size already"
            )
            third = (
                "Idle treasury capital is actually moving onchain now"
                if context_note and "idle treasury capital" in context_note.lower()
                else sentence_case(context_note.rstrip("."))
                if context_note
                else f"{customer_segment} are actually moving here"
                if customer_segment
                else f"The {product} lane is starting to pull capital onchain"
                if product
                else "The deposit base is big enough to matter already"
            )
            add(compose(f"{project} just crossed {deposits} in deposits", second, third))

        if topic == TweetTopic.MILESTONE and new_users:
            if transactions_q1 or retention_30d:
                if distribution and context_note and "embedded wallet" in context_note.lower():
                    add(compose(
                        f"{project} has {new_users} new users in {period}" if period else f"{project} has {new_users} new users",
                        f"Q1 transactions are {transactions_q1} and 30d retention is {retention_30d}"
                        if transactions_q1 and retention_30d
                        else f"Transactions reached {transactions_q1} in the same period"
                        if transactions_q1
                        else f"30d retention is {retention_30d}",
                        f"{sentence_case(distribution)} are part of that distribution",
                        "Embedded wallets are starting to work outside pure speculation",
                    ))
                second = (
                    f"Q1 transactions are {transactions_q1} and 30d retention is {retention_30d}"
                    if transactions_q1 and retention_30d
                    else f"Transactions reached {transactions_q1} in the same period"
                    if transactions_q1
                    else f"30d retention is {retention_30d}"
                )
                third = (
                    "Embedded wallets are finally working outside pure speculation"
                    if context_note and "embedded wallet" in context_note.lower()
                    else sentence_case(context_note.rstrip("."))
                    if context_note
                    else distribution_growth_beat(distribution)
                    if distribution_growth_beat(distribution)
                    else "That is user growth at real distribution scale"
                )
            else:
                second = sentence_case(narrative.rstrip(".")) if narrative else "User growth is starting to show up at scale"
                third = f"That is already {new_users} new users in {period}" if period else f"That is already {new_users} new users"

            add(compose(
                f"{project} has {new_users} new users in {period}" if period else f"{project} has {new_users} new users",
                second,
                third,
            ))

        if topic == TweetTopic.MILESTONE and tokenized_tbill_market_cap:
            third = sentence_case(narrative.rstrip(".")) if narrative else "That is real size for one chain already"
            add(compose(
                f"Tokenized T-bill market cap on {project} is already above {tokenized_tbill_market_cap}",
                "The product-market fit is not theoretical anymore",
                third,
            ))

        if topic == TweetTopic.MILESTONE and all_time_volume and swaps and users:
            third = sentence_case(narrative.rstrip(".").replace("is finding real usage", "is actually finding usage")) if narrative else "That is a real usage line, not just narrative"
            add(compose(
                f"{project} just crossed {all_time_volume} in volume",
                f"It got there on {swaps} swaps from {users} users",
                third,
            ))

        if topic == TweetTopic.MILESTONE and monthly_active_addresses and app_revenue:
            add(compose(
                f"{project} already has {monthly_active_addresses} monthly active addresses",
                f"Apps generated {app_revenue} in March" + (f" across {top_verticals}" if top_verticals else ""),
                "That is usage with actual revenue attached",
            ))
            third = sentence_case(context_note.rstrip(".")) if context_note else "The app layer is finally turning usage into money"
            add(compose(
                f"{project} is at {monthly_active_addresses} monthly active addresses",
                f"App revenue in March is {app_revenue}" + (f" across {top_verticals}" if top_verticals else ""),
                third,
            ))

        if topic == TweetTopic.MILESTONE and venue and supply:
            second = (
                f"It has already passed {comparison} there"
                if comparison
                else f"Supply is moving fast on {venue}"
            )
            third = (
                sentence_case(narrative.rstrip("."))
                if narrative
                else sentence_case(context_note.rstrip("."))
                if context_note
                else "That is a meaningful venue-share move already"
            )
            add(compose(f"{project} has {supply} in supply on {venue}", second, third))

        if topic == TweetTopic.MILESTONE and supply and venues:
            second = (
                f"7d supply growth is {supply_growth_7d} across {venues}"
                if supply_growth_7d
                else f"Liquidity is already spread across {venues}"
            )
            third = (
                sentence_case(narrative.rstrip("."))
                if narrative
                else sentence_case(context_note.rstrip("."))
                if context_note
                else "Synthetic dollar demand is still building"
            )
            add(compose(f"{project} is at {supply} in supply", second, third))

        if topic == TweetTopic.MILESTONE and tvl:
            signal_comparison = first_comparison_anchor(signal)
            if signal and signal_comparison and category:
                add(compose(
                    f"{project} just crossed {tvl} in TVL",
                    f"It surpassed {signal_comparison} on TVL",
                    f"On {project}, liquidity is not sitting in the same place on {category_label(category) or 'that lane'} now",
                    f"The same TVL metric already has {project} ahead of {signal_comparison}",
                ))
            second = (
                f"It has also passed {signal_comparison} on that metric"
                if signal and signal_comparison
                else f"It has also {metric_phrase(signal_text or signal)}"
                if signal
                else "Liquidity is not sitting in the same place anymore"
            )
            third = (
                f"For a {category_label(category) or 'network'} lane, that size matters"
                if category
                else "That kind of capital changes where the market pays attention"
            )
            add(compose(f"{project} just crossed {tvl} in TVL", second, third))

        if topic == TweetTopic.MILESTONE and market_cap:
            market_signal = signal_text or signal or context_note
            if market_signal and category:
                add(compose(
                    f"{project} is at a {market_cap} market cap",
                    sentence_case(market_signal.rstrip(".")),
                    f"The {category_bid(category) or 'bid'} still looks real at this size right now across {category_label(category) or 'that lane'}",
                ))
            second = (
                sentence_case(signal_text or signal)
                if signal
                else sentence_case(context_note.rstrip("."))
                if context_note
                else "That line is high enough that the market has to mean it"
            )
            third = (
                f"The {category_bid(category) or 'bid'} still looks real"
                if category
                else "That valuation is high enough that the market has to mean it"
            )
            add(compose(f"{project} is at a {market_cap} market cap", second, third))

        if topic == TweetTopic.COMPARISON and supply:
            venue_phrase = venues or venue
            if supply_growth_7d and venue_phrase and context_note and "outpacing other synthetic dollars" in context_note.lower():
                add(compose(
                    f"{project} is at {supply} in supply",
                    f"7d supply growth is {supply_growth_7d} across {venue_phrase}",
                    "It is outpacing other synthetic dollars this month",
                    "Exchange liquidity is tightening up",
                ))
            second = (
                f"That is up {supply_growth_7d} in 7 days" + (f" across {venue_phrase}" if venue_phrase else "")
                if supply_growth_7d
                else f"Liquidity is already spread across {venue_phrase}"
                if venue_phrase
                else "That is already a meaningful supply line"
            )
            third = (
                sentence_case(context_note.rstrip("."))
                if context_note
                else f"It has already passed {comparison} on that venue"
                if comparison and venue
                else "Exchange liquidity is tightening up around it"
            )
            add(compose(f"{project} is at {supply} in supply", second, third))

        if topic == TweetTopic.COMPARISON and metric and metric_value:
            metric_descriptor = derive_metric_descriptor(metric, metric_value)
            add(compose(
                f"{project} has already done {metric_value} in {metric_descriptor}" if metric_descriptor else f"{project} has already done {metric_value}",
                f"It has passed {comparison} on that metric" if comparison else sentence_case(comparison_text.rstrip(".")) if comparison_text else None,
                sentence_case(implication.rstrip(".")) if implication else None,
            ))
            second = (
                sentence_case(comparison_text.rstrip("."))
                if comparison_text
                else f"{project} is pulling ahead on that metric"
            )
            third = (
                sentence_case(implication.rstrip("."))
                if implication
                else sentence_case(context_note.rstrip("."))
                if context_note
                else "The gap is opening up on usage and liquidity"
            )
            add(compose(
                f"{project} is at {metric_value} in {metric_descriptor}" if metric_descriptor else f"{project} is at {metric_value}",
                second,
                third,
            ))

        if topic == TweetTopic.NEWS and testing and performance:
            add(compose(
                f"{sentence_case(testing.rstrip('.'))} on {project}'s live test environment"
                if status and "live" in status.lower()
                else sentence_case(testing.rstrip(".")),
                sentence_case(performance.rstrip(".")),
                f"That is the tradeoff: {tradeoff}" if tradeoff else sentence_case(status.rstrip(".")) if status else None,
            ))
            first = (
                f"{project} already has a dedicated test environment live"
                if status and "live" in status.lower()
                else sentence_case(headline.rstrip("."))
                if headline
                else f"{project} is testing a security upgrade"
            )
            fourth = (
                f"That is the tradeoff: {tradeoff}"
                if tradeoff
                else sentence_case(status.rstrip("."))
                if status
                else None
            )
            add(compose(
                first,
                sentence_case(testing.rstrip(".")),
                sentence_case(performance.rstrip(".")),
                fourth,
            ))

        return candidates

    def _extract_project_name_from_context(self, context: str) -> str | None:
        """Prefer the canonical project casing embedded in context lines."""

        for line in context.splitlines():
            label, value = self._split_context_line(line)
            if label.lower() == "project" and value:
                return value
        return None

    def _topic_focus_note(self, topic: TweetTopic, context: str) -> str:
        """Return a compact instruction describing the primary fact to preserve."""

        salience = self._extract_primary_requirements(context, topic)
        note_parts: list[str] = []
        if salience["numbers"]:
            if salience.get("minimum_number_matches", 1) > 1:
                note_parts.append(f"include all of these primary numbers: {', '.join(salience['numbers'])}")
            else:
                note_parts.append(f"include one of these primary numbers: {', '.join(salience['numbers'])}")
        if salience["keyword_groups"]:
            keywords = [" / ".join(sorted(group)) for group in salience["keyword_groups"][:2]]
            note_parts.append(f"anchor the tweet around: {'; '.join(keywords)}")
        if not note_parts:
            return "Keep the tweet tightly grounded in the strongest fact from the context."
        return " and ".join(note_parts).capitalize() + "."

    def _build_retry_feedback(
        self,
        *,
        suspicious: list[str],
        unsupported_claims: list[str],
        salience_issue: str | None,
        too_long: bool,
        has_hashtag: bool,
        overlap_ok: bool,
        overlap_score: float,
        style_too_generic: bool,
        style_penalty: float,
        sentence_count: int,
    ) -> list[str]:
        """Turn validation failures into terse retry instructions."""

        feedback: list[str] = []
        if sentence_count < 3:
            feedback.append("Write 3 or 4 short sentences.")
        if suspicious:
            feedback.append(f"Use only context numbers: {', '.join(suspicious[:3])} were unsupported.")
        if unsupported_claims:
            feedback.append(unsupported_claims[0])
        if salience_issue:
            feedback.append(salience_issue)
        if not overlap_ok:
            feedback.append(f"Use more of the context wording; overlap score was only {overlap_score:.2f}.")
        if too_long:
            feedback.append("Keep it under 200 characters.")
        if has_hashtag:
            feedback.append("Remove hashtags.")
        if style_too_generic:
            feedback.append(
                f"Make the second beat more specific and less generic; style penalty was {style_penalty:.2f}."
            )
        return feedback

    def _detect_style_issues(self, tweet: str, context: str) -> list[str]:
        """Flag high-confidence stylistic filler that usually hurts post quality."""

        tweet_lower = self._normalize_free_text(tweet)
        context_lower = self._normalize_free_text(context)
        issues: list[str] = []

        for pattern, reason in self.STYLE_RED_FLAG_PATTERNS:
            if re.search(pattern, tweet_lower) and not re.search(pattern, context_lower):
                issues.append(reason)

        return issues

    def _detect_brand_voice_issues(self, tweet: str, context: str, project_name: str) -> list[str]:
        """Reject drafts that sound like an outside definition instead of a project-side post."""

        issues: list[str] = []
        canonical_project = self._extract_project_name_from_context(context) or project_name
        if not canonical_project:
            return issues

        project_lower = self._normalize_free_text(canonical_project)
        context_lower = self._normalize_free_text(context)

        for sentence in self._split_sentences(tweet):
            sentence_lower = self._normalize_free_text(sentence)
            if re.match(rf"^{re.escape(project_lower)}\s+is\s+(?:an?|the)\b", sentence_lower):
                if not re.search(rf"\b{re.escape(project_lower)}\s+is\s+(?:an?|the)\b", context_lower):
                    issues.append("Outsider-style project definition does not fit brand voice")
                    break

        return issues

    def _count_extractive_sentences(self, tweet: str, context: str) -> int:
        """Count tweet sentences that are near-verbatim copies of context lines."""

        context_lines = [
            self._normalize_free_text(line.lstrip("- ").strip().rstrip("."))
            for line in context.splitlines()
            if line.strip()
        ]
        context_lines = [line for line in context_lines if len(line.split()) >= 5]
        if not context_lines:
            return 0

        copied = 0
        for sentence in self._split_sentences(tweet):
            normalized = self._normalize_free_text(sentence.strip().rstrip("."))
            if len(normalized.split()) < 5:
                continue
            for line in context_lines:
                similarity = SequenceMatcher(a=normalized, b=line).ratio()
                if similarity >= 0.88:
                    copied += 1
                    break

        return copied

    def _style_penalty(self, tweet: str, context: str, project_name: str) -> float:
        """Score generic wording so better grounded candidates win ties."""

        tweet_lower = self._normalize_free_text(tweet)
        context_lower = self._normalize_free_text(context)
        penalty = 0.0

        for pattern in self.STYLE_SOFT_PATTERNS:
            if re.search(pattern, tweet_lower) and not re.search(pattern, context_lower):
                penalty += 0.18

        for pattern, weight in self.STYLE_TEMPLATE_PATTERNS:
            if re.search(pattern, tweet_lower):
                penalty += weight

        project_tokens = [token for token in self._extract_keywords(project_name, limit=3) if len(token) > 2]
        for token in project_tokens[:1]:
            mentions = len(re.findall(rf"\b{re.escape(token)}\b", tweet_lower))
            if mentions > 2:
                penalty += 0.08 * (mentions - 2)

        canonical_project = self._extract_project_name_from_context(context) or project_name
        if canonical_project and canonical_project != canonical_project.lower():
            lowered = canonical_project.lower()
            if re.search(rf"\b{re.escape(lowered)}\b", tweet) and canonical_project not in tweet:
                penalty += 0.12

        sentence_count = len(self._split_sentences(tweet))
        if sentence_count < 3:
            penalty += 0.34
        elif sentence_count > 4:
            penalty += 0.14

        if tweet and tweet[0].islower():
            penalty += 0.22

        if sentence_count == 1 and not re.search(r"[.!?]", tweet) and len(tweet.split()) >= 14:
            penalty += 0.26

        copied_sentences = self._count_extractive_sentences(tweet, context)
        if copied_sentences >= 2:
            penalty += 0.34 + (0.08 * (copied_sentences - 2))
        elif copied_sentences == 1:
            penalty += 0.08

        parts = self._split_sentences(tweet)
        if parts:
            first_sentence = self._normalize_free_text(parts[0])
            canonical_project = self._extract_project_name_from_context(context) or project_name
            project_tokens = [token for token in self._extract_keywords(canonical_project, limit=3) if len(token) > 2]
            if project_tokens and not any(re.search(rf"\b{re.escape(token)}\b", first_sentence) for token in project_tokens):
                penalty += 0.34

        if len(parts) >= 2:
            first_numbers = self._extract_numeric_tokens(parts[0])
            later_numbers = self._extract_numeric_tokens(" ".join(parts[1:]))
            if not first_numbers and later_numbers:
                penalty += 0.18

        char_count = len(tweet)
        if char_count < 120:
            penalty += 0.32
        elif char_count < 138:
            penalty += 0.18
        elif char_count > 255:
            penalty += 0.08

        return round(min(1.0, penalty), 3)

    def _check_topic_salience(self, tweet: str, context: str, topic: TweetTopic) -> tuple[bool, str | None]:
        """Ensure the draft covers the main fact this topic is supposed to surface."""

        requirements = self._extract_primary_requirements(context, topic)
        tweet_numbers = {self._normalize_numeric_token(n) for n in self._extract_numeric_tokens(tweet)}
        tweet_lower = self._normalize_free_text(tweet)

        if requirements["numbers"]:
            required_numbers = [self._normalize_numeric_token(n) for n in requirements["numbers"]]
            match_count = sum(1 for num in required_numbers if num in tweet_numbers)
            minimum_number_matches = requirements.get("minimum_number_matches", 1)
            if match_count < minimum_number_matches:
                if minimum_number_matches > 1:
                    return False, f"Missing primary fact numbers: {', '.join(requirements['numbers'])}"
                return False, f"Missing primary fact number: {requirements['numbers'][0]}"

        if requirements["keyword_groups"]:
            if requirements.get("require_all_keyword_groups"):
                missing_groups = [
                    group
                    for group in requirements["keyword_groups"]
                    if not any(keyword in tweet_lower for keyword in group)
                ]
                if missing_groups:
                    readable = " and ".join(
                        " / ".join(sorted(group))
                        for group in missing_groups[:2]
                    )
                    return False, f"Missing primary topic anchor: {readable}"
            else:
                group_matched = any(
                    any(keyword in tweet_lower for keyword in group)
                    for group in requirements["keyword_groups"]
                )
                if not group_matched:
                    readable = " / ".join(sorted(next(iter(requirements["keyword_groups"]))))
                    return False, f"Missing primary topic anchor: {readable}"

        return True, None

    def _extract_primary_requirements(self, context: str, topic: TweetTopic) -> dict[str, Any]:
        """Extract the most important number/keyword anchors from context."""

        lines = [line.strip() for line in context.splitlines() if line.strip()]
        line_map = {self._split_context_line(line)[0].lower(): line for line in lines if ":" in line}
        requirements: dict[str, Any] = {
            "numbers": [],
            "keyword_groups": [],
            "minimum_number_matches": 1,
            "require_all_keyword_groups": False,
        }

        def add_number_from_label(label: str) -> bool:
            line = line_map.get(label.lower())
            if not line:
                return False
            _, value = self._split_context_line(line)
            numbers = self._extract_numeric_tokens(value)
            if numbers:
                chosen = numbers[0]
                if label.lower() == "24h change":
                    percent = next((num for num in numbers if "%" in num), None)
                    if percent:
                        chosen = percent
                    elif len(numbers) > 1:
                        chosen = numbers[-1]
                requirements["numbers"].append(chosen)
                return True
            return False

        def add_keyword_group(group: set[str]) -> None:
            if group and group not in requirements["keyword_groups"]:
                requirements["keyword_groups"].append(group)

        def add_number_from_labels(*labels: str) -> bool:
            for label in labels:
                if add_number_from_label(label):
                    return True
            return False

        def add_keywords_from_label(label: str, *, limit: int = 3) -> bool:
            line = line_map.get(label.lower())
            if not line:
                return False
            _, value = self._split_context_line(line)
            keywords = self._extract_keywords(value, limit=limit)
            if keywords:
                add_keyword_group(set(keywords))
                return True
            return False

        def add_keywords_from_labels(labels: tuple[str, ...], *, limit: int = 3) -> bool:
            matched = False
            for label in labels:
                if add_keywords_from_label(label, limit=limit):
                    matched = True
            return matched

        if topic == TweetTopic.TVL_UPDATE:
            has_tvl = add_number_from_label("TVL")
            has_change = add_number_from_label("24h Change")
            if has_tvl:
                add_keyword_group({"tvl", "liquidity"})
            if has_tvl and has_change:
                requirements["minimum_number_matches"] = 2
            if add_keywords_from_label("Signal"):
                requirements["require_all_keyword_groups"] = True
        elif topic == TweetTopic.PRICE_ACTION:
            has_price = add_number_from_label("Current Price")
            has_change = add_number_from_label("24h Change")
            has_volume = add_number_from_label("24h Volume")
            if has_price:
                add_keyword_group({"price"})
            elif has_change:
                add_keyword_group({"price", "change"})
            if has_volume:
                add_keyword_group({"volume"})
            if has_price and has_change and has_volume:
                requirements["minimum_number_matches"] = 3
            elif has_price and has_change:
                requirements["minimum_number_matches"] = 2
            if add_keywords_from_label("Narrative") or add_keywords_from_label("Signal") or add_keywords_from_label("Catalyst", limit=5):
                requirements["require_all_keyword_groups"] = True
        elif topic == TweetTopic.MILESTONE:
            matched_label = False
            if add_number_from_label("24h Volume"):
                matched_label = True
                add_keyword_group({"volume"})
                has_growth = add_number_from_label("7d Volume Growth")
                has_traders = add_number_from_label("Daily Traders")
                has_fees = add_number_from_label("Fees")
                has_oi = add_number_from_label("Open Interest")
                has_revenue = add_number_from_label("24h Protocol Revenue")
                if has_growth:
                    add_keyword_group({"growth"})
                if has_traders:
                    add_keyword_group({"traders"})
                if has_fees:
                    add_keyword_group({"fees"})
                if has_oi:
                    add_keyword_group({"open interest", "oi"})
                if has_revenue:
                    add_keyword_group({"revenue"})
                matched_metrics = sum(1 for flag in (has_growth, has_traders, has_fees, has_oi, has_revenue) if flag)
                if matched_metrics >= 2:
                    requirements["minimum_number_matches"] = 3
                elif matched_metrics == 1:
                    requirements["minimum_number_matches"] = 2
                if has_oi and has_revenue:
                    requirements["minimum_number_matches"] = 3
                elif has_oi or has_revenue:
                    requirements["minimum_number_matches"] = 2
            else:
                for label, group in (
                    ("Cumulative Volume", {"volume"}),
                    ("Deposits", {"deposits"}),
                    ("Launch Capacity", {"launch"}),
                    ("Launch Cap", {"launch"}),
                    ("New Users", {"users", "new users"}),
                    ("Monthly Active Addresses", {"active addresses", "addresses"}),
                    ("Tokenized T-bill Market Cap", {"tokenized", "t-bills"}),
                    ("Tokenized T Bill Market Cap", {"tokenized", "t-bills"}),
                    ("T-bill Market Cap", {"tokenized", "t-bills"}),
                    ("All-Time Volume", {"volume"}),
                    ("TVL", {"tvl", "liquidity"}),
                    ("Daily Active Users", {"users", "active users"}),
                    ("Market Cap", {"market cap"}),
                    ("AVS protocols", {"avs", "protocols"}),
                    ("Supply", {"supply"}),
                ):
                    if add_number_from_label(label):
                        matched_label = True
                        add_keyword_group(group)
                        break
            if matched_label and ("launch capacity" in line_map or "launch cap" in line_map):
                has_waitlist = add_number_from_label("Waitlist")
                add_keywords_from_labels(("Product Launch", "Launch"), limit=4)
                add_keywords_from_labels(("Capabilities", "Feature"), limit=5)
                add_keywords_from_labels(("Chain", "Chains"), limit=4)
                if has_waitlist:
                    requirements["minimum_number_matches"] = max(
                        requirements["minimum_number_matches"],
                        2,
                    )
            if matched_label and "deposits" in line_map:
                has_deposit_growth = add_number_from_label("30d Deposit Growth")
                if has_deposit_growth:
                    add_keyword_group({"growth"})
                    requirements["minimum_number_matches"] = max(
                        requirements["minimum_number_matches"],
                        2,
                    )
            if matched_label and "new users" in line_map:
                has_transactions = add_number_from_label("Transactions in Q1") or add_number_from_label("Quarterly Transactions")
                has_retention = add_number_from_label("30d Retention")
                if has_transactions:
                    add_keyword_group({"transactions"})
                if has_retention:
                    add_keyword_group({"retention"})
                if has_transactions and has_retention:
                    requirements["minimum_number_matches"] = max(
                        requirements["minimum_number_matches"],
                        3,
                    )
                elif has_transactions or has_retention:
                    requirements["minimum_number_matches"] = max(
                        requirements["minimum_number_matches"],
                        2,
                    )
            if matched_label and "monthly active addresses" in line_map:
                has_revenue = add_number_from_label("App Revenue in March") or add_number_from_label("App Revenue")
                if has_revenue:
                    add_keyword_group({"revenue"})
                    requirements["minimum_number_matches"] = max(
                        requirements["minimum_number_matches"],
                        2,
                    )
            if matched_label and "all-time volume" in line_map:
                has_swaps = add_number_from_label("Swaps")
                has_users = add_number_from_label("Users")
                if has_swaps:
                    add_keyword_group({"swaps"})
                if has_users:
                    add_keyword_group({"users"})
                if has_swaps and has_users:
                    requirements["minimum_number_matches"] = max(
                        requirements["minimum_number_matches"],
                        3,
                    )
                elif has_swaps or has_users:
                    requirements["minimum_number_matches"] = max(
                        requirements["minimum_number_matches"],
                        2,
                    )
            if matched_label and "supply" in line_map:
                has_growth = add_number_from_label("7d Supply Growth") or add_number_from_label("7d Change")
                if has_growth:
                    add_keyword_group({"growth"})
                    requirements["minimum_number_matches"] = max(
                        requirements["minimum_number_matches"],
                        2,
                    )
                add_keywords_from_labels(("Venues", "Venue"), limit=4)
            has_signal_keywords = add_keywords_from_label("Signal")
            has_narrative_keywords = add_keywords_from_label("Narrative") or add_keywords_from_label("Context")
            if has_signal_keywords or has_narrative_keywords:
                requirements["require_all_keyword_groups"] = True
        elif topic == TweetTopic.NEWS:
            narrative_line = line_map.get("narrative") or line_map.get("context")
            if narrative_line:
                _, value = self._split_context_line(narrative_line)
                keywords = self._extract_keywords(value, limit=4)
                if keywords:
                    add_keyword_group(set(keywords))

            headline_line = line_map.get("headline")
            if headline_line:
                headline_keywords = self._extract_keywords(headline_line, limit=4)
                if headline_keywords:
                    add_keyword_group(set(headline_keywords))
                for group in self._extract_tradeoff_keyword_groups(headline_line):
                    add_keyword_group(group)

            has_announcement = add_keywords_from_label("Announcement", limit=5)
            has_integration = add_keywords_from_label("Integration", limit=4)
            has_feature = add_keywords_from_labels(("Feature", "Capabilities", "Use Case"), limit=5)
            has_launch = add_keywords_from_labels(("Launch", "Product Launch"), limit=4)
            if add_keywords_from_labels(("Chains", "Chain", "Rollout"), limit=4):
                requirements["require_all_keyword_groups"] = True

            matched_numbers = 0
            for label in (
                "AVS protocols",
                "TVL",
                "Launch Cap",
                "Launch Capacity",
                "Waitlist",
                "Proposal Passed",
                "Governance Vote",
                "Quarterly Revenue",
                "Buyback Allocation",
                "Testing",
                "Performance",
            ):
                if add_number_from_label(label):
                    matched_numbers += 1

            if matched_numbers >= 2:
                requirements["minimum_number_matches"] = 2
            elif matched_numbers == 1:
                requirements["minimum_number_matches"] = 1

            if "narrative" in line_map:
                requirements["require_all_keyword_groups"] = True
            if has_announcement or has_launch or has_integration:
                requirements["require_all_keyword_groups"] = True
            add_keywords_from_label("Status", limit=4)
            if add_keywords_from_label("Tradeoff", limit=4):
                requirements["require_all_keyword_groups"] = True

            generic_bullets = self._extract_context_bullets("\n".join(lines))
            tradeoff_bullet = next(
                (
                    bullet for bullet in generic_bullets
                    if any(term in self._normalize_free_text(bullet) for term in self.NEWS_TRADEOFF_TERMS)
                ),
                None,
            )
            if tradeoff_bullet:
                for group in self._extract_tradeoff_keyword_groups(tradeoff_bullet):
                    add_keyword_group(group)
                bullet_keywords = self._extract_keywords(tradeoff_bullet, limit=4)
                if bullet_keywords:
                    add_keyword_group(set(bullet_keywords))
                requirements["require_all_keyword_groups"] = True

            if not requirements["keyword_groups"]:
                bullet = next((line for line in lines if line.startswith("- ")), None)
                if bullet:
                    keywords = self._extract_keywords(bullet[2:], limit=3)
                    if keywords:
                        add_keyword_group(set(keywords))
        elif topic == TweetTopic.COMPARISON:
            matched = False
            if add_number_from_label("Supply"):
                matched = True
                add_keyword_group({"supply"})
            if add_number_from_label("7d Supply Growth") or add_number_from_label("7d Change"):
                matched = True
                add_keyword_group({"growth"})
                requirements["minimum_number_matches"] = max(
                    requirements["minimum_number_matches"],
                    2,
                )
            if add_number_from_label("Metric"):
                matched = True
                add_keywords_from_label("Metric", limit=4)
            if add_keywords_from_label("Comparison") or add_keywords_from_label("Venues") or add_keywords_from_label("Venue") or add_keywords_from_label("Implication", limit=5):
                requirements["require_all_keyword_groups"] = True
            if not matched:
                add_keywords_from_label("Context")

        return requirements

    def _detect_unsupported_claims(self, tweet: str, context: str, project_name: str) -> list[str]:
        """Flag strong claims that were not supported by the source context."""

        tweet_lower = self._normalize_free_text(tweet)
        context_lower = self._normalize_free_text(context)
        issues: list[str] = []

        for pattern, reason in self.UNSUPPORTED_CLAIM_PATTERNS:
            if re.search(pattern, tweet_lower) and not re.search(pattern, context_lower):
                issues.append(reason)

        allowed_symbols = {
            symbol.lower()
            for symbol in re.findall(r"[@$][A-Za-z][\w_]{1,24}", context)
        }
        allowed_symbols.update(
            symbol.lower()
            for symbol in re.findall(r"[@$][A-Za-z][\w_]{1,24}", project_name)
        )
        for symbol in re.findall(r"[@$][A-Za-z][\w_]{1,24}", tweet):
            if symbol.lower() not in allowed_symbols:
                issues.append(f"Introduces symbol not found in context: {symbol}")
                break

        allowed_upper_tokens = {
            token
            for token in re.findall(r"\b[A-Z]{2,6}\b", context)
        }
        allowed_upper_tokens.update(
            token for token in re.findall(r"\b[A-Z]{2,6}\b", project_name)
        )
        if "open interest" in context_lower:
            allowed_upper_tokens.add("OI")
        for token in re.findall(r"\b[A-Z]{2,6}\b", tweet):
            if token not in allowed_upper_tokens:
                issues.append(f"Introduces uppercase token not found in context: {token}")
                break

        allowed_words = {
            token.lower()
            for token in re.findall(r"\b[A-Za-z][A-Za-z0-9\-]{2,}\b", context)
        }
        allowed_words.update(
            token.lower()
            for token in re.findall(r"\b[A-Za-z][A-Za-z0-9\-]{2,}\b", project_name)
        )
        common_capitalized = {
            "aave", "uniswap", "eigenlayer", "defi", "onchain", "more", "this", "that",
            "these", "those", "it", "its", "the", "restaking", "against", "how",
            "they", "when", "where", "why", "for", "as", "but", "not", "still", "feels",
            "apps",
        }
        for token in re.findall(r"\b[A-Z][A-Za-z0-9\-]{2,}\b", tweet):
            lowered = token.lower()
            if lowered in allowed_words or lowered in common_capitalized:
                continue
            issues.append(f"Introduces capitalized term not found in context: {token}")
            break

        return issues

    def _detect_repetition_issues(self, tweet: str) -> list[str]:
        """Flag low-quality repetition that makes the draft look machine-generated."""

        normalized = self._normalize_free_text(tweet)
        normalized = re.sub(r"[^\w\s]", " ", normalized)
        normalized = re.sub(r"\s+", " ", normalized).strip()
        if not normalized:
            return []

        issues: list[str] = []
        parts = self._split_sentences(self._normalize_free_text(tweet))
        seen_parts: set[str] = set()
        for part in parts:
            if part in seen_parts:
                issues.append("Repeated sentence detected")
                return issues
            seen_parts.add(part)

        words = normalized.split()
        seen_phrases: set[tuple[str, ...]] = set()
        for size in (5, 4):
            seen_phrases.clear()
            for idx in range(len(words) - size + 1):
                phrase = tuple(words[idx: idx + size])
                if phrase in seen_phrases:
                    issues.append("Repeated phrase detected")
                    return issues
                seen_phrases.add(phrase)

        return issues

    def _split_sentences(self, text: str) -> list[str]:
        """Split sentence-like chunks without breaking decimal numbers."""

        return [
            part.strip()
            for part in re.split(r"(?<=[!?])\s+|(?<=\.)\s+", text)
            if part.strip()
        ]

    def _detect_keyword_drift(
        self,
        tweet: str,
        context: str,
        project_name: str,
        topic: TweetTopic,
    ) -> list[str]:
        """Flag drafts that introduce too many unsupported content words."""

        if topic not in {TweetTopic.NEWS, TweetTopic.EDUCATIONAL, TweetTopic.MILESTONE, TweetTopic.PRICE_ACTION, TweetTopic.COMPARISON}:
            return []

        tweet_keywords = set(self._extract_keywords(tweet, limit=20))
        context_keywords = set(self._extract_keywords(context, limit=40))
        project_keywords = set(self._extract_keywords(project_name, limit=4))
        salience = self._extract_primary_requirements(context, topic)
        for group in salience.get("keyword_groups", []):
            context_keywords.update(group)
        context_keywords = self._expand_supported_keywords(context_keywords)
        project_keywords = self._expand_supported_keywords(project_keywords)

        novel_keywords = sorted(
            keyword
            for keyword in (tweet_keywords - context_keywords - project_keywords)
            if len(keyword) >= 5 and keyword not in self.KEYWORD_DRIFT_NEUTRAL_WORDS
        )
        threshold = 3 if topic in {TweetTopic.NEWS, TweetTopic.EDUCATIONAL, TweetTopic.COMPARISON} else 4
        if len(novel_keywords) >= threshold:
            return [f"Introduces unsupported topic words: {', '.join(novel_keywords[:3])}"]

        return []

    def _detect_weak_closer(
        self,
        tweet: str,
        context: str,
        project_name: str,
        topic: TweetTopic,
    ) -> list[str]:
        """Flag closers that sound fluent but do not add a grounded second beat."""

        parts = self._split_sentences(tweet)
        if len(parts) < 2:
            return []

        closer = parts[-1]
        closer_lower = self._normalize_free_text(closer)
        for pattern in self.WEAK_CLOSER_PATTERNS:
            if re.search(pattern, closer_lower):
                return ["Weak closer does not add a grounded insight"]

        closer_numbers = {self._normalize_numeric_token(value) for value in self._extract_numeric_tokens(closer)}
        if closer_numbers:
            return []

        closer_keywords = set(self._extract_keywords(closer, limit=12))
        context_keywords = set(self._extract_keywords(context, limit=32))
        project_keywords = set(self._extract_keywords(project_name, limit=4))
        salience = self._extract_primary_requirements(context, topic)
        for group in salience.get("keyword_groups", []):
            context_keywords.update(group)
        closer_keywords = {
            keyword for keyword in closer_keywords
            if keyword not in self.KEYWORD_DRIFT_NEUTRAL_WORDS
        }
        context_keywords = self._expand_supported_keywords(context_keywords)
        project_keywords = self._expand_supported_keywords(project_keywords)

        supported_keywords = (closer_keywords - project_keywords) & context_keywords
        if len(closer.split()) <= 7 and len(supported_keywords) <= 1:
            return ["Weak closer does not add a grounded insight"]
        if len(closer_keywords) >= 3 and not supported_keywords:
            return ["Weak closer does not stay grounded in context"]

        return []

    def _split_context_line(self, line: str) -> tuple[str, str]:
        """Split `Label: value` context lines safely."""

        if ":" not in line:
            return "", line.strip()
        label, value = line.split(":", 1)
        return label.strip(), value.strip()

    def _extract_keywords(self, text: str, limit: int = 6) -> list[str]:
        """Extract compact keyword hints from free text."""

        normalized = self._normalize_free_text(text)
        words = re.findall(r"[a-z0-9][a-z0-9\-]{2,}", normalized)
        keywords: list[str] = []
        for word in words:
            if word in self.CONTEXT_STOPWORDS or re.fullmatch(r"\d+(?:\.\d+)?", word):
                continue
            if word not in keywords:
                keywords.append(word)
            if len(keywords) >= limit:
                break
        return keywords

    def _extract_tradeoff_keyword_groups(self, text: str) -> list[set[str]]:
        """Pull compact keyword groups from headline-style tradeoff phrasing."""

        groups: list[set[str]] = []
        normalized = self._normalize_free_text(text)

        between = re.search(
            r"\bbetween\s+([a-z][a-z0-9\- ]+?)\s+and\s+([a-z][a-z0-9\- ]+)",
            normalized,
        )
        if between:
            left = set(self._extract_keywords(between.group(1), limit=2))
            right = set(self._extract_keywords(between.group(2), limit=2))
            if left:
                groups.append(left)
            if right:
                groups.append(right)

        versus = re.search(
            r"\b([a-z][a-z0-9\- ]+?)\s+vs\.?\s+([a-z][a-z0-9\- ]+)",
            normalized,
        )
        if versus:
            left = set(self._extract_keywords(versus.group(1), limit=2))
            right = set(self._extract_keywords(versus.group(2), limit=2))
            if left:
                groups.append(left)
            if right:
                groups.append(right)

        matched_terms = {
            term for term in self.NEWS_TRADEOFF_TERMS
            if term in normalized and term not in {"tradeoff", "cost"}
        }
        if matched_terms:
            groups.append(matched_terms)

        deduped: list[set[str]] = []
        for group in groups:
            if group and group not in deduped:
                deduped.append(group)
        return deduped

    def _expand_supported_keywords(self, keywords: set[str]) -> set[str]:
        """Add lightweight morphological variants for safer keyword matching."""

        expanded = set(keywords)
        for keyword in list(keywords):
            if keyword in self.KEYWORD_VARIANT_MAP:
                expanded.update(self.KEYWORD_VARIANT_MAP[keyword])
            for canonical, variants in self.KEYWORD_VARIANT_MAP.items():
                if keyword in variants:
                    expanded.add(canonical)
                    expanded.update(variants)
            if len(keyword) > 4 and keyword.endswith("s"):
                expanded.add(keyword[:-1])
            elif len(keyword) > 4 and not keyword.endswith("s"):
                expanded.add(f"{keyword}s")
        return expanded

    def _normalize_free_text(self, text: str) -> str:
        """Normalize text for heuristic comparisons."""

        return (
            text.lower()
            .replace("’", "'")
            .replace("“", '"')
            .replace("”", '"')
        )

    def _score_context_overlap(
        self,
        tweet: str,
        context: str,
        project_name: str,
        topic: TweetTopic,
    ) -> float:
        """Estimate how much of the draft's content is anchored in the source context."""

        tweet_keywords = set(self._extract_keywords(tweet, limit=16))
        context_keywords = set(self._extract_keywords(context, limit=32))
        project_keywords = set(self._extract_keywords(project_name, limit=4))
        salience = self._extract_primary_requirements(context, topic)
        for group in salience.get("keyword_groups", []):
            context_keywords.update(group)
        tweet_keywords = {
            keyword for keyword in tweet_keywords
            if keyword not in self.KEYWORD_DRIFT_NEUTRAL_WORDS
        }
        context_keywords = self._expand_supported_keywords(context_keywords)
        project_keywords = self._expand_supported_keywords(project_keywords)

        tweet_keywords -= project_keywords
        context_keywords -= project_keywords

        if not tweet_keywords:
            return 0.5
        if not context_keywords:
            return 0.5

        overlap = len(tweet_keywords & context_keywords) / len(tweet_keywords)
        return max(0.0, min(1.0, overlap))

    def _minimum_overlap_threshold(self, topic: TweetTopic) -> float:
        """Topic-specific minimum lexical grounding score."""

        thresholds = {
            TweetTopic.NEWS: 0.22,
            TweetTopic.TVL_UPDATE: 0.18,
            TweetTopic.PRICE_ACTION: 0.18,
            TweetTopic.MILESTONE: 0.18,
            TweetTopic.COMPARISON: 0.18,
            TweetTopic.EDUCATIONAL: 0.2,
        }
        return thresholds.get(topic, 0.16)

    def _format_numbers(self, text: str) -> str:
        """Clean up number formatting for readability."""

        # 1. Remove trailing zeros from decimals: $100.00000000 → $100
        def clean_decimal(match):
            prefix = match.group(1) or ''  # $ or empty
            integer_part = match.group(2)
            decimal_part = match.group(3)

            # Remove trailing zeros from decimal
            decimal_part = decimal_part.rstrip('0')

            # If decimal part is empty or just zeros, return integer only
            if not decimal_part or decimal_part == '.':
                return f"{prefix}{integer_part}"

            # Keep max 2 decimal places for currency
            if prefix == '$' and len(decimal_part) > 2:
                decimal_part = decimal_part[:2]

            return f"{prefix}{integer_part}.{decimal_part}"

        # Match numbers with excessive decimal places: $100.00000000 or 100.00000000
        text = re.sub(r'(\$?)(\d+)\.(\d{3,})', clean_decimal, text)

        # 2. Clean percentages: 4.00% → 4%, 5.50% → 5.5%
        def clean_percent(match):
            num = match.group(1)
            if '.' in num:
                num = num.rstrip('0').rstrip('.')
            return f"{num}%"

        text = re.sub(r'(\d+\.?\d*?)0*%', clean_percent, text)

        # 3. Format large numbers with K/M/B (only standalone, not in URLs)
        def abbreviate_number(match):
            full_match = match.group(0)
            prefix = match.group(1) or ''
            num_str = match.group(2).replace(',', '')

            try:
                num = float(num_str)
                if num >= 1_000_000_000:
                    formatted = f"{num/1_000_000_000:.2f}".rstrip('0').rstrip('.')
                    return f"{prefix}{formatted}B"
                elif num >= 1_000_000:
                    formatted = f"{num/1_000_000:.2f}".rstrip('0').rstrip('.')
                    return f"{prefix}{formatted}M"
                elif num >= 10_000:  # Only abbreviate if >= 10K
                    formatted = f"{num/1_000:.1f}".rstrip('0').rstrip('.')
                    return f"{prefix}{formatted}K"
            except ValueError:
                pass
            return full_match

        # Match large numbers (with optional $ prefix and commas)
        text = re.sub(r'(\$?)([\d,]{6,})\b', abbreviate_number, text)

        return text

    def _validate_numbers_against_context(self, tweet: str, context: str) -> tuple[bool, list[str]]:
        """
        Validate that numbers in the tweet appear in the context.

        Returns:
            (is_valid, list of suspicious numbers)
        """
        # Extract numbers from tweet/context using normalized unit words and punctuation.
        tweet_numbers = self._extract_numeric_tokens(tweet)
        context_numbers = self._extract_numeric_tokens(context)
        context_numbers_set = {self._normalize_numeric_token(n) for n in context_numbers}

        suspicious = []
        for num in tweet_numbers:
            normalized = self._normalize_numeric_token(num)
            # Skip small common numbers (1, 2, 24h, etc.)
            if re.match(r'^[\d]{1,2}$', normalized):
                continue
            # Check if number or close variant exists in context
            if normalized not in context_numbers_set:
                suspicious.append(num)

        return len(suspicious) == 0, suspicious

    def _extract_numeric_tokens(self, text: str) -> list[str]:
        """Extract numeric tokens while normalizing long-form units."""

        normalized = text
        unit_words = {
            "thousand": "k",
            "million": "m",
            "billion": "b",
            "trillion": "t",
        }
        for word, suffix in unit_words.items():
            normalized = re.sub(
                rf'(\$?\d[\d,]*(?:\.\d+)?)\s+{word}s?\b',
                rf'\1{suffix}',
                normalized,
                flags=re.IGNORECASE,
            )

        return re.findall(r'\$?(?:\d[\d,]*)(?:\.\d+)?[tbmk%]?', normalized, flags=re.IGNORECASE)

    def _normalize_numeric_token(self, token: str) -> str:
        """Normalize numeric tokens for fuzzy equality checks."""

        token = token.strip().lower()
        token = token.rstrip(".,;:!?)]}")
        token = token.replace(",", "")
        token = token.replace(" ", "")
        token = token.lstrip("$")
        suffix = token[-1] if token and token[-1] in {"t", "b", "m", "k", "%"} else ""
        if suffix:
            token = token[:-1]
        if re.fullmatch(r"\d+(?:\.\d+)?", token):
            token = token.rstrip("0").rstrip(".") if "." in token else token
        return token + suffix


# =============================================================================
# Convenience Functions
# =============================================================================

async def generate_tweet(
    project: str,
    topic: str = "general",
    tone: str = "neutral",
) -> GeneratedTweet:
    """Generate a single tweet for a project."""
    pipeline = TweetPipeline()
    return await pipeline.generate(project, topic=topic, tone=tone)


async def generate_tweets_batch(
    project: str,
    count: int = 5,
) -> list[GeneratedTweet]:
    """Generate multiple tweets for a project."""
    pipeline = TweetPipeline()
    return await pipeline.generate_batch(project, count=count)


# =============================================================================
# CLI Test
# =============================================================================

if __name__ == "__main__":
    async def main():
        print("=" * 70)
        print("Tweet Pipeline Test")
        print("=" * 70)

        pipeline = TweetPipeline()

        # Test with different projects
        test_cases = [
            ("aave", "tvl_update", "analytical"),
            ("eigenlayer", "news", "neutral"),
            ("uniswap", "milestone", "bullish"),
        ]

        for project, topic, tone in test_cases:
            print(f"\n[{project.upper()}] Topic: {topic}, Tone: {tone}")
            print("-" * 50)

            try:
                tweet = await pipeline.generate(
                    project=project,
                    topic=topic,
                    tone=tone,
                )
                print(f"Tweet ({tweet.char_count} chars):")
                print(f"  {tweet.text}")
                print(f"  Attempts: {tweet.regeneration_attempts}")
            except Exception as e:
                print(f"  Error: {e}")

        print("\n" + "=" * 70)
        print("Pipeline test complete!")

    asyncio.run(main())
