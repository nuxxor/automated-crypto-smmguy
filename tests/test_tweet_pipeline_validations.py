import pytest

from src.config import get_banned_emojis
from src.generation.tweet_pipeline import TweetPipeline, TweetTone, TweetTopic


def test_validate_numbers_against_context_accepts_present_numbers() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    context = "TVL: $1.23B\n24h Change: up 2.50%\nMarket Cap: $10.5B"
    ok, suspicious = pipeline._validate_numbers_against_context("TVL is $1.23B.", context)
    assert ok
    assert suspicious == []


def test_validate_numbers_against_context_flags_unknown_numbers() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    context = "TVL: $1.23B\n24h Change: up 2.50%"
    ok, suspicious = pipeline._validate_numbers_against_context("TVL is $2B.", context)
    assert not ok
    assert "$2B" in suspicious


def test_validate_numbers_against_context_ignores_plain_commas() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    context = "Aave v4 launching with cross-chain liquidity"
    ok, suspicious = pipeline._validate_numbers_against_context(
        "Aave, with cross-chain liquidity, expands across L2s.",
        context,
    )
    assert ok
    assert suspicious == []


def test_validate_numbers_against_context_accepts_long_form_units() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    context = "Arbitrum STIP 2.0 passed, 100M ARB allocated"
    ok, suspicious = pipeline._validate_numbers_against_context(
        "Arbitrum allocated $100 million in ARB incentives.",
        context,
    )
    assert ok
    assert suspicious == []


def test_validate_numbers_against_context_accepts_trimmed_percent_format() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    context = "Current Price: $12.50\n24h Change: up 9.0%\n24h Volume: $140M"
    ok, suspicious = pipeline._validate_numbers_against_context(
        "Price is $12.50, up 9% in 24h. Volume is $140M.",
        context,
    )

    assert ok
    assert suspicious == []


def test_detect_unsupported_claims_flags_invented_institutional_demand() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    context = "Project: Aave\nTVL: $1.23B\n24h Change: up 2.5%\nMarket Cap: $10.5B"
    issues = pipeline._detect_unsupported_claims(
        "Aave’s TVL is up 2.5% to $1.23B. Institutional demand for Ethereum is on the rise.",
        context,
        "Aave",
    )

    assert any("institutional-demand" in issue.lower() for issue in issues)


def test_detect_unsupported_claims_flags_largest_and_infrastructure() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    context = "Project: Uniswap\nCumulative Volume: $2T\nSignal: dominant onchain liquidity venue"
    issues = pipeline._detect_unsupported_claims(
        "Uniswap is the largest onchain liquidity venue and the leader in DeFi liquidity infrastructure.",
        context,
        "Uniswap",
    )

    assert any("superlative" in issue.lower() for issue in issues)
    assert any("market-leader" in issue.lower() for issue in issues)
    assert any("infrastructure" in issue.lower() or "foundation" in issue.lower() for issue in issues)


def test_detect_unsupported_claims_flags_capitalized_term_drift() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    context = "Project: EigenLayer\nNarrative: restaking is heating up"
    issues = pipeline._detect_unsupported_claims(
        "Restaking is heating up. EigenLayer is available on Arbitrum.",
        context,
        "EigenLayer",
    )

    assert any("capitalized term" in issue.lower() for issue in issues)


def test_detect_unsupported_claims_flags_first_network_and_market_share() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    context = "Project: EigenLayer\nNarrative: restaking is heating up\nTVL: $18B"
    issues = pipeline._detect_unsupported_claims(
        "EigenLayer is building the first decentralized restaking network and gaining share.",
        context,
        "EigenLayer",
    )

    assert any("'first'" in issue.lower() for issue in issues)
    assert any("market-share" in issue.lower() for issue in issues)
    assert any("product qualifier" in issue.lower() for issue in issues)


def test_detect_unsupported_claims_flags_mechanic_hallucinations() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    context = "Project: EigenLayer\nNarrative: restaking is heating up\nAVS protocols: 31"
    issues = pipeline._detect_unsupported_claims(
        "EigenLayer powers incentivized restaking, letting users earn rewards across multiple protocols.",
        context,
        "EigenLayer",
    )

    assert any("product-mechanic" in issue.lower() for issue in issues)
    assert any("reward" in issue.lower() for issue in issues)
    assert any("mechanism" in issue.lower() or "incentive" in issue.lower() for issue in issues)


def test_detect_style_issues_flags_generic_hype() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    issues = pipeline._detect_style_issues(
        "Aave is up today. This is a big deal and you're going to love this.",
        "Project: Aave\nNarrative: TVL is up",
    )

    assert any("generic emphasis filler" in issue.lower() for issue in issues)
    assert any("promotional filler" in issue.lower() for issue in issues)


def test_detect_brand_voice_issues_flags_outsider_definition() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    issues = pipeline._detect_brand_voice_issues(
        "Flux is a protocol for launching tokenized assets on Solana. Demand is building. The launch is getting attention.",
        "Project: Flux\nLaunch: one-click looping vaults on Solana\nWaitlist: 14K\nContext: the product removes a lot of manual collateral management",
        "Flux",
    )

    assert issues == ["Outsider-style project definition does not fit brand voice"]


def test_style_penalty_prefers_specific_wording() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    context = "Project: Aave\nTVL: $1.23B\n24h Change: up 2.5%\nSignal: sticky liquidity onchain"
    generic = "Aave's TVL is $1.23B, up 2.5%. The protocol continues to grow at a steady pace."
    specific = "Aave's TVL is $1.23B, up 2.5%. Sticky liquidity is still showing up onchain."

    assert pipeline._style_penalty(generic, context, "Aave") > pipeline._style_penalty(specific, context, "Aave")


def test_style_penalty_flags_template_phrases_even_when_grounded() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    context = "Project: Uniswap\nCumulative Volume: $2T\nSignal: dominant onchain liquidity venue"
    template = "Uniswap has $2T in cumulative volume. It's the dominant onchain liquidity venue."
    sharper = "Uniswap has crossed $2T in cumulative volume. At this point it's just where a lot of onchain liquidity clears."

    assert pipeline._style_penalty(template, context, "Uniswap") > pipeline._style_penalty(sharper, context, "Uniswap")


def test_style_penalty_flags_long_unpunctuated_single_sentence() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    context = "Project: Arbitrum\nTokenized T-bill Market Cap: $270M\nNarrative: tokenized funds are reaching product-market fit fastest there"
    messy = "Tokenized funds are reaching product-market fit fastest there Arbitrum's tokenized T-bill market cap has reached $270M"
    clean = "Tokenized T-bills on Arbitrum are already above $270M in market cap. That's what RWA product-market fit looks like."

    assert pipeline._style_penalty(messy, context, "Arbitrum") > pipeline._style_penalty(clean, context, "Arbitrum")


def test_style_penalty_flags_metric_when_buried_in_second_sentence() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    context = "Project: Arbitrum\nTokenized T-bill Market Cap: $270M\nNarrative: tokenized funds are reaching product-market fit fastest there"
    buried = "Arbitrum tokenized funds are reaching product-market fit fastest there. The tokenized T-bill market cap is $270M."
    metric_first = "Tokenized T-bill market cap on Arbitrum is already above $270M. That's what product-market fit looks like."

    assert pipeline._style_penalty(buried, context, "Arbitrum") > pipeline._style_penalty(metric_first, context, "Arbitrum")


def test_style_penalty_prefers_project_anchor_in_first_sentence() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    context = "Project: Harbor\nDeposits: $620M\n30d Deposit Growth: 27%\nContext: deposit growth is being driven by idle treasury capital moving onchain"
    unanchored = "$620M in deposits. 30d deposit growth is 27%. Idle treasury capital is moving onchain."
    anchored = "Harbor just crossed $620M in deposits. That base is up 27% in 30 days. Idle treasury capital is actually moving onchain now."

    assert pipeline._style_penalty(unanchored, context, "Harbor") > pipeline._style_penalty(anchored, context, "Harbor")


def test_split_sentences_does_not_break_decimals() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    parts = pipeline._split_sentences("Ethereum price is $4,000, up 4.2% on the day. Institutional flows are increasing.")

    assert parts == [
        "Ethereum price is $4,000, up 4.2% on the day.",
        "Institutional flows are increasing.",
    ]


def test_detect_repetition_issues_flags_repeated_phrase() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    issues = pipeline._detect_repetition_issues(
        "restaking is heating up EigenLayer is available on Arbitrum EigenLayer is available on Arbitrum"
    )

    assert issues == ["Repeated phrase detected"]


def test_detect_keyword_drift_flags_news_mechanic_invention() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    issues = pipeline._detect_keyword_drift(
        "Restaking is heating up as EigenLayer enables developers to create custom staking products.",
        "Project: EigenLayer\nTVL: $18B\nAVS protocols: 31\nNarrative: restaking is heating up",
        "EigenLayer",
        TweetTopic.NEWS,
    )

    assert issues == ["Introduces unsupported topic words: create, custom, developers"]


def test_detect_keyword_drift_flags_milestone_feature_invention() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    issues = pipeline._detect_keyword_drift(
        "Base has surpassed Optimism on TVL, with $10B in liquidity. Base growth is driven by gaming, social, and media apps.",
        "Project: Base\nTVL: $10B\nSignal: surpassed Optimism on TVL\nCategory: L2",
        "Base",
        TweetTopic.MILESTONE,
    )

    assert len(issues) == 1
    assert "unsupported topic words" in issues[0].lower()
    assert "driven" in issues[0]
    assert "gaming" in issues[0]


def test_detect_weak_closer_flags_generic_second_sentence() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    issues = pipeline._detect_weak_closer(
        "Uniswap has crossed $2T in cumulative volume. That level of usage is hard to ignore.",
        "Project: Uniswap\nCumulative Volume: $2T\nSignal: dominant onchain liquidity venue",
        "Uniswap",
        TweetTopic.MILESTONE,
    )

    assert issues == ["Weak closer does not add a grounded insight"]


def test_build_grounded_fallback_for_news_uses_narrative_and_avs() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    fallback = pipeline._build_grounded_fallback(
        "Project: EigenLayer\nTVL: $18B\nAVS protocols: 31\nNarrative: restaking is heating up",
        TweetTopic.NEWS,
        "EigenLayer",
    )

    assert fallback == "EigenLayer already has 31 AVS protocols around it. Restaking is heating up. TVL behind the theme is already $18B. The narrative already has real size behind it."


def test_build_grounded_fallback_for_milestone_uses_tvl_when_volume_missing() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    fallback = pipeline._build_grounded_fallback(
        "Project: Base\nTVL: $10B\nSignal: surpassed Optimism on TVL",
        TweetTopic.MILESTONE,
        "Base",
    )

    assert fallback == "Base just crossed $10B in TVL. It has also passed Optimism on that metric. That kind of capital changes where the market pays attention."


def test_build_grounded_fallback_for_milestone_uses_volume_oi_and_revenue() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    fallback = pipeline._build_grounded_fallback(
        "Project: Hyperliquid\n24h Volume: $21B\nOpen Interest: $4.7B\n24h Protocol Revenue: $9.5M\nNarrative: new all-time highs across the board",
        TweetTopic.MILESTONE,
        "Hyperliquid",
    )

    assert fallback == "Hyperliquid just printed $21B in 24h volume. Open interest is at $4.7B and daily revenue hit $9.5M. New all-time highs across the board."


def test_build_grounded_fallback_for_milestone_uses_deposits() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    fallback = pipeline._build_grounded_fallback(
        "Project: Horizon\nDeposits: $200M\nCategory: RWA\nSignal: largest and fastest-growing RWA market",
        TweetTopic.MILESTONE,
        "Horizon",
    )

    assert fallback == "Horizon just crossed $200M in deposits. For a RWA market, that is real size already. The deposit base is big enough to matter already."


def test_build_grounded_fallback_for_milestone_uses_new_users_and_period() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    fallback = pipeline._build_grounded_fallback(
        "Project: Celo\nNew Users: 5.2M\nPeriod: 2025\nNarrative: mobile-first onchain usage is showing up at scale\nCategory: L2",
        TweetTopic.MILESTONE,
        "Celo",
    )

    assert fallback == "Celo has 5.2M new users in 2025. Mobile-first onchain usage is showing up at scale. That is already 5.2M new users in 2025."


def test_build_grounded_fallback_for_milestone_uses_tokenized_tbill_market_cap() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    fallback = pipeline._build_grounded_fallback(
        "Project: Arbitrum\nTokenized T-bill Market Cap: $270M\nNarrative: tokenized funds are reaching product-market fit fastest there\nCategory: L2",
        TweetTopic.MILESTONE,
        "Arbitrum",
    )

    assert fallback == "Tokenized T-bill market cap on Arbitrum is already above $270M. The product-market fit is not theoretical anymore. Tokenized funds are reaching product-market fit fastest there."


def test_build_grounded_fallback_for_milestone_uses_volume_swaps_and_users() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    fallback = pipeline._build_grounded_fallback(
        "Project: NEAR Intents\nAll-Time Volume: $3B\nSwaps: 6.4M\nUsers: 475K\nNarrative: intent-driven DeFi is finding real usage",
        TweetTopic.MILESTONE,
        "NEAR Intents",
    )

    assert fallback == "NEAR Intents just crossed $3B in volume. It got there on 6.4M swaps from 475K users. Intent-driven DeFi is actually finding usage."


def test_build_grounded_fallback_for_milestone_uses_venue_supply_and_comparison() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    fallback = pipeline._build_grounded_fallback(
        "Project: USDe\nVenue: Bybit\nSupply: $400M\nComparison: surpassed USDC on the venue\nNarrative: stablecoin share is moving quickly",
        TweetTopic.MILESTONE,
        "USDe",
    )

    assert fallback == "USDe has $400M in supply on Bybit. It has already passed USDC there. Stablecoin share is moving quickly."


def test_build_grounded_fallback_for_news_uses_announcement_context() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    fallback = pipeline._build_grounded_fallback(
        "Project: Lumen\nAnnouncement: Lumen is integrating Chainlink CCIP for cross-chain vault rebalancing\nChains: Ethereum, Base, Arbitrum\nLaunch Timing: next week\nContext: the integration is meant to move stablecoin collateral between chains faster and with less manual routing",
        TweetTopic.NEWS,
        "Lumen",
    )

    assert fallback == "Lumen is integrating Chainlink CCIP for cross-chain vault rebalancing. Ethereum, Base, and Arbitrum are first next week. Stablecoin collateral can move across chains with less manual routing."


def test_build_grounded_fallback_for_news_uses_launch_waitlist_and_feature() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    fallback = pipeline._build_grounded_fallback(
        "Project: Flux\nLaunch: one-click looping vaults on Solana\nLaunch Cap: $25M\nWaitlist: 14K users\nFeature: users can open, hedge, and rebalance in one flow\nContext: the product removes a lot of manual collateral management",
        TweetTopic.NEWS,
        "Flux",
    )

    assert fallback == "Flux is launching one-click looping vaults on Solana with $25M of launch capacity. The waitlist is already 14K. Users can open, hedge, and rebalance in one flow without all the manual collateral management."


def test_build_grounded_fallback_for_news_uses_buyback_policy_context() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    fallback = pipeline._build_grounded_fallback(
        "Project: Meridian\nProposal Passed: 91% yes\nQuarterly Revenue: $18.4M\nBuyback Allocation: 25% of protocol revenue starting in May\nContext: governance approved a revenue-backed buyback plan after treasury growth accelerated",
        TweetTopic.NEWS,
        "Meridian",
    )

    assert fallback == "Meridian governance approved a buyback plan with 91%. Quarterly revenue is $18.4M. Buyback allocation is 25% of protocol revenue starting in May. Governance approved a revenue-backed buyback plan after treasury growth accelerated."


def test_build_grounded_fallback_for_news_uses_generic_headline_and_bullets() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    fallback = pipeline._build_grounded_fallback(
        "Project: Solana\nHeadline: Solana's post-quantum push reveals a harsh tradeoff between security and speed.\n- Solana Foundation is working with Project Eleven on post-quantum cryptography testing.\n- A test environment with post-quantum signatures is already live.\n- Quantum-safe signatures were roughly 20x to 40x larger in testing.\n- A Solana version using the new cryptography ran about 90% slower in testing.\n- The work shows a harsh tradeoff: stronger future security can come at the cost of throughput and low latency.",
        TweetTopic.NEWS,
        "Solana",
    )

    assert fallback == "Solana is testing post-quantum cryptography with Project Eleven. Quantum-safe signatures were roughly 20x to 40x larger in testing, and a version using the new cryptography ran about 90% slower in testing. That is the tradeoff: security vs speed."


def test_build_grounded_fallback_for_explainer_news_uses_distinct_beats() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    context = (
        "Project: Bitcoin\n"
        "Headline: Here's what 'cracking' bitcoin in 9 minutes by quantum computers actually means.\n"
        "- New research suggests a future quantum computer could derive a bitcoin private key from a public key in about 9 minutes.\n"
        "- That could let attackers hijack transactions before they are confirmed.\n"
        "- Roughly one-third of all bitcoin is more exposed because the public key is already visible.\n"
        "- The issue matters most for coins held in addresses whose public keys have already been revealed."
    )

    fallback = pipeline._build_grounded_fallback(context, TweetTopic.NEWS, "Bitcoin")
    quality = pipeline._evaluate_candidate(
        response=fallback,
        context=context,
        topic=TweetTopic.NEWS,
        project_name="Bitcoin",
    )["quality"]

    assert quality["passed"] is True
    assert "9 minutes" in fallback
    assert "one-third" in fallback or "one third" in fallback


def test_build_grounded_fallback_for_launch_news_avoids_extractive_copy() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    context = (
        "Project: Schwab\n"
        "Headline: Schwab plans spot bitcoin and ether trading launch in the first half of 2026.\n"
        "- Schwab plans to launch spot bitcoin and ether trading in the first half of 2026.\n"
        "- The move would expand the firm's direct crypto trading offering.\n"
        "- The push is tied to a broader custody and platform strategy."
    )

    fallback = pipeline._build_grounded_fallback(context, TweetTopic.NEWS, "Schwab")
    quality = pipeline._evaluate_candidate(
        response=fallback,
        context=context,
        topic=TweetTopic.NEWS,
        project_name="Schwab",
    )["quality"]

    assert quality["passed"] is True
    assert "1H26" in fallback
    assert "custody" in fallback.lower()


def test_build_grounded_fallback_for_reputational_news_avoids_duplicate_hack_line() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    context = (
        "Project: Circle\n"
        "Headline: Circle is under fire after a $285M Drift hack over inaction to freeze stolen USDC.\n"
        "- Critics say Circle did not move fast enough to freeze stolen USDC after the $285M Drift hack.\n"
        "- The case is putting stablecoin issuer responsibilities under new scrutiny.\n"
        "- The incident raises questions about what users should expect from centralized freeze controls."
    )

    fallback = pipeline._build_grounded_fallback(context, TweetTopic.NEWS, "Circle")
    quality = pipeline._evaluate_candidate(
        response=fallback,
        context=context,
        topic=TweetTopic.NEWS,
        project_name="Circle",
    )["quality"]

    assert quality["passed"] is True
    assert "under scrutiny" in fallback.lower() or "expect" in fallback.lower()


def test_build_grounded_fallback_for_milestone_uses_new_users_transactions_and_retention() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    fallback = pipeline._build_grounded_fallback(
        "Project: Nova Wallet\nNew Users: 1.1M\nTransactions in Q1: 12.6M\n30d Retention: 41%\nDistribution: gaming and social mini apps\nContext: embedded wallets are starting to work outside pure speculation",
        TweetTopic.MILESTONE,
        "Nova Wallet",
    )

    assert fallback == "Nova Wallet has 1.1M new users. Q1 transactions are 12.6M and 30d retention is 41%. Gaming and social mini apps are part of that distribution. Embedded wallets are starting to work outside pure speculation."


def test_build_grounded_fallback_for_milestone_rewrites_distribution_curve_cleanly() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    fallback = pipeline._build_grounded_fallback(
        "Project: Harbor\nNew Users: 0.81M\nQuarterly Transactions: 5.1M\n30d Retention: 35%\nDistribution: gaming and social mini apps are driving the curve",
        TweetTopic.MILESTONE,
        "Harbor",
    )

    assert "driving the curve are doing more than just drive signups" not in fallback
    assert "Gaming and social mini apps are behind that curve across the user mix" in fallback


def test_build_grounded_fallback_for_milestone_uses_monthly_active_addresses_and_revenue() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    fallback = pipeline._build_grounded_fallback(
        "Project: Quanta\nMonthly Active Addresses: 2.4M\nApp Revenue in March: $8.2M\nTop Verticals: perps, gaming, payments\nContext: the app layer is finally turning usage into real monetization",
        TweetTopic.MILESTONE,
        "Quanta",
    )

    assert fallback == "Quanta already has 2.4M monthly active addresses. Apps generated $8.2M in March across perps, gaming, payments. That is usage with actual revenue attached."


def test_build_grounded_fallback_for_comparison_uses_supply_growth_and_venues() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    fallback = pipeline._build_grounded_fallback(
        "Project: Zephyr USD\nSupply: $540M\n7d Supply Growth: 19%\nVenues: Kraken, Bybit, Aerodrome\nContext: supply growth is outpacing other synthetic dollars this month and exchange liquidity is tightening up",
        TweetTopic.COMPARISON,
        "Zephyr USD",
    )

    assert fallback == "Zephyr USD is at $540M in supply. 7d supply growth is 19% across Kraken, Bybit, Aerodrome. It is outpacing other synthetic dollars this month. Exchange liquidity is tightening up."


def test_build_grounded_fallback_handles_synthetic_partnership_context() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    context = (
        "Project: Aster\n"
        "Headline: Aster integrates Helio for cross-chain vault routing\n"
        "Integration: Helio\n"
        "Rollout: Ethereum, Base, Arbitrum\n"
        "Use Case: move stablecoin collateral between chains with less manual routing\n"
        "Launch Timing: first rollout starts next week"
    )

    fallback = pipeline._build_grounded_fallback(context, TweetTopic.NEWS, "Aster")
    quality = pipeline._evaluate_candidate(
        response=fallback,
        context=context,
        topic=TweetTopic.NEWS,
        project_name="Aster",
    )["quality"]

    assert quality["passed"] is True
    assert "integrating Helio" in fallback
    assert "Ethereum, Base, and Arbitrum" in fallback
    assert "manual routing" in fallback


def test_build_grounded_fallback_handles_synthetic_launch_context_as_milestone() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    context = (
        "Project: Aster\n"
        "Product Launch: one-click looping vaults\n"
        "Launch Capacity: $18M\n"
        "Waitlist: 8.0K users\n"
        "Capabilities: open, hedge, rebalance in one flow\n"
        "Chain: Solana"
    )

    fallback = pipeline._build_grounded_fallback(context, TweetTopic.MILESTONE, "Aster")
    quality = pipeline._evaluate_candidate(
        response=fallback,
        context=context,
        topic=TweetTopic.MILESTONE,
        project_name="Aster",
    )["quality"]

    assert quality["passed"] is True
    assert "launching one-click looping vaults on Solana" in fallback
    assert "$18M of launch capacity" in fallback
    assert "waitlist" in fallback.lower()


def test_build_grounded_fallback_handles_synthetic_governance_context() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    context = (
        "Project: Aster\n"
        "Governance Vote: buyback plan passed with 82% yes\n"
        "Quarterly Revenue: $10M\n"
        "Buyback Allocation: 15% of protocol revenue\n"
        "Start Date: May 2026\n"
        "Context: treasury growth accelerated over the last quarter"
    )

    fallback = pipeline._build_grounded_fallback(context, TweetTopic.NEWS, "Aster")
    quality = pipeline._evaluate_candidate(
        response=fallback,
        context=context,
        topic=TweetTopic.NEWS,
        project_name="Aster",
    )["quality"]

    assert quality["passed"] is True
    assert "82%" in fallback
    assert "$10M" in fallback
    assert "May 2026" in fallback


def test_build_grounded_fallback_handles_synthetic_stablecoin_context() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    context = (
        "Project: Aster USD\n"
        "Supply: $260M\n"
        "7d Change: up 7.0%\n"
        "Venues: Kraken, Bybit, Aerodrome\n"
        "Narrative: exchange liquidity and synthetic dollar demand are both rising"
    )

    fallback = pipeline._build_grounded_fallback(context, TweetTopic.MILESTONE, "Aster USD")
    quality = pipeline._evaluate_candidate(
        response=fallback,
        context=context,
        topic=TweetTopic.MILESTONE,
        project_name="Aster USD",
    )["quality"]

    assert quality["passed"] is True
    assert "$260M" in fallback
    assert "7d supply growth is 7.0%" in fallback
    assert "synthetic dollar demand" in fallback.lower()


def test_build_grounded_fallback_handles_synthetic_comparison_metric_context() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    context = (
        "Project: Aster\n"
        "Metric: $2.20B in cumulative settlement volume\n"
        "Comparison: Aster has passed Summit on this metric\n"
        "Category: payments infrastructure\n"
        "Implication: liquidity and user activity are consolidating faster on the venue"
    )

    fallback = pipeline._build_grounded_fallback(context, TweetTopic.COMPARISON, "Aster")
    quality = pipeline._evaluate_candidate(
        response=fallback,
        context=context,
        topic=TweetTopic.COMPARISON,
        project_name="Aster",
    )["quality"]

    assert quality["passed"] is True
    assert "$2.20B in cumulative settlement volume" in fallback
    assert "passed Summit" in fallback
    assert "consolidating faster" in fallback


def test_build_grounded_fallback_handles_synthetic_research_context() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    context = (
        "Project: Aster\n"
        "Headline: Aster research shows security upgrade comes with a speed tradeoff\n"
        "Testing: quantum-safe signatures were 12x larger in testing\n"
        "Performance: throughput ran about 55% slower in testing\n"
        "Status: a dedicated test environment is already live\n"
        "Tradeoff: security vs speed"
    )

    fallback = pipeline._build_grounded_fallback(context, TweetTopic.NEWS, "Aster")
    quality = pipeline._evaluate_candidate(
        response=fallback,
        context=context,
        topic=TweetTopic.NEWS,
        project_name="Aster",
    )["quality"]

    assert quality["passed"] is True
    assert "12x" in fallback
    assert "55%" in fallback
    assert "security vs speed" in fallback


def test_build_grounded_fallback_handles_synthetic_price_context() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    context = (
        "Project: Aster\n"
        "Current Price: $12.50\n"
        "24h Change: up 2.4%\n"
        "24h Volume: $140M\n"
        "Catalyst: open interest and spot demand both moved higher today"
    )

    fallback = pipeline._build_grounded_fallback(context, TweetTopic.PRICE_ACTION, "Aster")
    quality = pipeline._evaluate_candidate(
        response=fallback,
        context=context,
        topic=TweetTopic.PRICE_ACTION,
        project_name="Aster",
    )["quality"]

    assert quality["passed"] is True
    assert "price is $12.50" in fallback
    assert "24h volume is $140M" in fallback
    assert "Open interest and spot demand both moved higher today" in fallback


def test_topic_salience_requires_primary_news_anchor() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    context = "Project: EigenLayer\nTVL: $18B\nAVS protocols: 31\nNarrative: restaking is heating up"
    ok, issue = pipeline._check_topic_salience(
        "EigenLayer’s 31 AVS protocols are the next generation of Ethereum’s infrastructure.",
        context,
        topic=TweetTopic.NEWS,
    )

    assert not ok
    assert issue is not None
    assert issue == "Missing primary fact numbers: 31, $18B"


def test_topic_salience_requires_news_support_number_when_present() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    context = "Project: EigenLayer\nTVL: $18B\nAVS protocols: 31\nNarrative: restaking is heating up"
    ok, issue = pipeline._check_topic_salience(
        "Restaking is heating up again, and EigenLayer is still central to the narrative.",
        context,
        topic=TweetTopic.NEWS,
    )

    assert not ok
    assert issue == "Missing primary fact numbers: 31, $18B"


def test_topic_salience_requires_tradeoff_anchor_for_generic_news_context() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    context = (
        "Project: Solana\n"
        "Headline: Solana's post-quantum push reveals a harsh tradeoff between security and speed.\n"
        "- Solana Foundation is working with Project Eleven on post-quantum cryptography testing.\n"
        "- A test environment with post-quantum signatures is already live.\n"
        "- Quantum-safe signatures were roughly 20x to 40x larger in testing.\n"
        "- A Solana version using the new cryptography ran about 90% slower in testing.\n"
        "- The work shows a harsh tradeoff: stronger future security can come at the cost of throughput and low latency."
    )
    ok, issue = pipeline._check_topic_salience(
        "Solana is working with Project Eleven on post-quantum cryptography testing. A test environment with post-quantum signatures is already live. Quantum-safe signatures were roughly 20x to 40x larger in testing.",
        context,
        topic=TweetTopic.NEWS,
    )

    assert not ok
    assert issue is not None
    assert "security" in issue.lower() or "speed" in issue.lower() or "throughput" in issue.lower()


def test_style_penalty_flags_extractive_news_summary() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    context = (
        "Project: Solana\n"
        "Headline: Solana's post-quantum push reveals a harsh tradeoff between security and speed.\n"
        "- Solana Foundation is working with Project Eleven on post-quantum cryptography testing.\n"
        "- A test environment with post-quantum signatures is already live.\n"
        "- Quantum-safe signatures were roughly 20x to 40x larger in testing.\n"
        "- A Solana version using the new cryptography ran about 90% slower in testing.\n"
        "- The work shows a harsh tradeoff: stronger future security can come at the cost of throughput and low latency."
    )
    extractive = "The Solana Foundation is working with Project Eleven on post-quantum cryptography testing. A test environment with post-quantum signatures is already live. Quantum-safe signatures were roughly 20x to 40x larger in testing."
    sharper = "Solana is testing post-quantum cryptography with Project Eleven. Quantum-safe signatures were roughly 20x to 40x larger in testing, and a version using the new cryptography ran about 90% slower in testing. That is the tradeoff: security vs speed."

    assert pipeline._style_penalty(extractive, context, "Solana") > pipeline._style_penalty(sharper, context, "Solana")


def test_build_grounded_fallback_handles_schwab_waitlist_news() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    context = (
        "Project: Charles Schwab\n"
        "Headline: Charles Schwab opens waitlist for direct Bitcoin and Ether trading\n"
        "Source: The Block\n"
        "- Schwab is on track to launch spot bitcoin and ether trading in H1 2026 through a new Schwab Crypto account.\n"
        "- A limited rollout begins in Q2 and a waitlist is live now.\n"
        "- The service will be unavailable in New York and Louisiana at launch.\n"
        "- Fee structure and custody arrangements remain undisclosed."
    )

    fallback = pipeline._build_grounded_fallback(context, TweetTopic.NEWS, "Charles Schwab")

    assert fallback is not None
    assert "waitlist" in fallback.lower()
    assert "q2" in fallback.lower() or "1h26" in fallback.lower()
    assert "new york" in fallback.lower() or "louisiana" in fallback.lower()
    assert len(pipeline._split_sentences(fallback)) >= 3


def test_build_grounded_fallback_handles_payment_corridor_partnership_news() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    context = (
        "Project: Circle\n"
        "Headline: Circle partners with Sasai to expand USDC usage across African payment corridors\n"
        "Source: Cointelegraph\n"
        "- Circle is partnering with Sasai Fintech to expand USDC usage across African payment corridors.\n"
        "- The focus is remittances, business transactions, and mobile wallet services.\n"
        "- The article notes high transaction costs across several African economies and strong crypto adoption rates."
    )

    fallback = pipeline._build_grounded_fallback(context, TweetTopic.NEWS, "Circle")

    assert fallback is not None
    assert "payment corridors" in fallback.lower()
    assert "remittances" in fallback.lower()
    assert "usdc" in fallback.lower()
    assert len(pipeline._split_sentences(fallback)) >= 3
    assert "Afric." not in fallback


def test_build_grounded_fallback_handles_freeze_control_scrutiny_news() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    context = (
        "Project: Circle\n"
        "Headline: Drift says $280M exploit stemmed from attackers obtaining multisig approvals in advance\n"
        "Source: The Block\n"
        "- ZachXBT criticized Circle for failing to freeze roughly $230M in USDC linked to the exploit.\n"
        "- The incident raised concerns about centralized control over stablecoin freeze tools."
    )

    fallback = pipeline._build_grounded_fallback(context, TweetTopic.NEWS, "Circle")

    assert fallback is not None
    assert "$230m" in fallback.lower()
    assert "freeze" in fallback.lower()
    assert "scrutiny" in fallback.lower() or "focus" in fallback.lower()
    assert len(pipeline._split_sentences(fallback)) >= 3
    assert (
        "multisig approvals in advance" in fallback.lower()
        or "freeze action follows law enforcement requests" in fallback.lower()
        or "funds are frozen only on law enforcement requests" in fallback.lower()
    )


def test_build_grounded_fallback_handles_quantum_risk_report_news() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    context = (
        "Project: Bitcoin\n"
        "Headline: Ark Invest sees one-third of Bitcoin supply at risk from quantum threat\n"
        "Source: Cointelegraph\n"
        "- Ark Invest and Unchained said about 34.6% of the bitcoin supply remains exposed to future quantum threats.\n"
        "- Around 65.4% of supply is not vulnerable under their framework.\n"
        "- The risk is still years away, but the report argues builders should prepare now."
    )

    fallback = pipeline._build_grounded_fallback(context, TweetTopic.NEWS, "Bitcoin")

    assert fallback is not None
    assert "34.6%" in fallback
    assert "65.4%" in fallback
    assert "prepare" in fallback.lower()
    assert len(pipeline._split_sentences(fallback)) >= 3


def test_build_grounded_fallback_handles_allocation_shift_quantum_news() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    context = (
        "Project: Bitcoin\n"
        "Headline: Jefferies' Wood drops 10% bitcoin allocation over quantum computing fears\n"
        "Source: The Block\n"
        "- Christopher Wood removed a 10% bitcoin allocation from his model portfolio.\n"
        "- The shift cited quantum computing fears and moved 5% to physical gold and 5% to gold mining stocks.\n"
        "- Estimates cited in the note said 20% to 50% of circulating BTC could be vulnerable."
    )

    fallback = pipeline._build_grounded_fallback(context, TweetTopic.NEWS, "Bitcoin")
    quality = pipeline._evaluate_candidate(
        response=fallback,
        context=context,
        topic=TweetTopic.NEWS,
        project_name="Bitcoin",
    )["quality"]

    assert quality["passed"] is True
    assert "10%" in fallback
    assert "5% to physical gold" in fallback
    assert "20% to 50%" in fallback
    assert "reallocation" not in fallback.lower()
    assert "estimated" not in fallback.lower()


def test_build_grounded_fallback_handles_prediction_market_news() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    context = (
        "Project: Binance\n"
        "Headline: Binance to launch prediction market feature within its wallet app via Predict.Fun\n"
        "Source: The Block\n"
        "- Binance plans to aggregate a prediction market feature inside Binance Wallet.\n"
        "- The exchange partnered with Predict.fun on BNB Smart Chain for the integration.\n"
        "- Coinbase expanded its own prediction market offering earlier in the year through Kalshi."
    )

    fallback = pipeline._build_grounded_fallback(context, TweetTopic.NEWS, "Binance")
    quality = pipeline._evaluate_candidate(
        response=fallback,
        context=context,
        topic=TweetTopic.NEWS,
        project_name="Binance",
    )["quality"]

    assert quality["passed"] is True
    assert "Predict.fun" in fallback
    assert "Kalshi" in fallback
    assert "The exchange partnered" not in fallback


def test_build_grounded_fallback_handles_stablecoin_testnet_news() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    context = (
        "Project: Klarna\n"
        "Headline: Klarna enters crypto with new USD stablecoin built on Stripe's Tempo chain\n"
        "Source: Cointelegraph\n"
        "- Klarna launched a dollar-backed stablecoin called KlarnaUSD.\n"
        "- The token is live on Tempo testnet with mainnet expected in 2026.\n"
        "- The move expands Klarna's payments partnership with Stripe across 26 markets."
    )

    fallback = pipeline._build_grounded_fallback(context, TweetTopic.NEWS, "Klarna")
    quality = pipeline._evaluate_candidate(
        response=fallback,
        context=context,
        topic=TweetTopic.NEWS,
        project_name="Klarna",
    )["quality"]

    assert quality["passed"] is True
    assert "KlarnaUSD" in fallback
    assert "Tempo testnet" in fallback
    assert "26 markets" in fallback
    assert "It expands" not in fallback


def test_build_grounded_fallback_handles_spot_trading_launch_with_demand_stat() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    context = (
        "Project: Charles Schwab\n"
        "Headline: Charles Schwab plans to launch Bitcoin and Ether spot trading, CEO says\n"
        "Source: Cointelegraph\n"
        "- Schwab expects an April 2026 launch window for spot bitcoin trading services.\n"
        "- The company previously cited a 400% increase in traffic to its crypto website.\n"
        "- Schwab already offers ETFs, mutual funds, and bitcoin options tied to crypto exposure."
    )

    fallback = pipeline._build_grounded_fallback(context, TweetTopic.NEWS, "Charles Schwab")
    quality = pipeline._evaluate_candidate(
        response=fallback,
        context=context,
        topic=TweetTopic.NEWS,
        project_name="Charles Schwab",
    )["quality"]

    assert quality["passed"] is True
    assert "400%" in fallback
    assert "ETFs" in fallback
    assert "The company" not in fallback


def test_build_grounded_fallback_handles_qday_prize_news() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    context = (
        "Project: Bitcoin\n"
        "Headline: Project Eleven offers 1 BTC to whoever breaks Bitcoin's cryptographic key with quantum computing\n"
        "Source: CoinDesk\n"
        "- Project Eleven launched the Q-Day Prize and will award 1 bitcoin to the first team that breaks an elliptic curve key with a quantum computer.\n"
        "- The competition highlights the quantum threat to Bitcoin's security.\n"
        "- The article said more than 10 million addresses could be at risk under that scenario."
    )

    fallback = pipeline._build_grounded_fallback(context, TweetTopic.NEWS, "Bitcoin")
    quality = pipeline._evaluate_candidate(
        response=fallback,
        context=context,
        topic=TweetTopic.NEWS,
        project_name="Bitcoin",
    )["quality"]

    assert quality["passed"] is True
    assert "Q-Day Prize" in fallback
    assert "10 million" in fallback
    assert "quantum threat" in fallback.lower()
    assert "The article said" not in fallback


def test_topic_salience_requires_primary_milestone_number() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    context = "Project: Uniswap\nCumulative Volume: $2T\nCategory: DEX\nSignal: dominant onchain liquidity venue"
    ok, issue = pipeline._check_topic_salience(
        "Uniswap is the dominant onchain liquidity venue, but this is only the beginning.",
        context,
        topic=TweetTopic.MILESTONE,
    )

    assert not ok
    assert issue == "Missing primary fact number: $2T"


def test_topic_salience_requires_signal_anchor_for_milestone() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    context = "Project: Uniswap\nCumulative Volume: $2T\nCategory: DEX\nSignal: dominant onchain liquidity venue"
    ok, issue = pipeline._check_topic_salience(
        "Uniswap has crossed $2T in cumulative volume.",
        context,
        topic=TweetTopic.MILESTONE,
    )

    assert not ok
    assert issue is not None
    assert "dominant" in issue
    assert "liquidity" in issue


def test_topic_salience_requires_tvl_and_change_for_tvl_updates() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    context = "Project: Aave\nTVL: $1.23B\n24h Change: up 2.5%\nMarket Cap: $10.5B"
    ok, issue = pipeline._check_topic_salience(
        "Aave is liquidity. $1.23B is the new floor for onchain markets.",
        context,
        topic=TweetTopic.TVL_UPDATE,
    )

    assert not ok
    assert issue == "Missing primary fact numbers: $1.23B, 2.5%"


def test_post_process_replaces_placeholders_and_removes_banned_emojis() -> None:
    pipeline = TweetPipeline(use_local_model=False)

    banned = get_banned_emojis()
    banned_emoji = next(iter(banned)) if banned else "🚀"

    text = f"@PROJECT hit a milestone {banned_emoji} $PROJECT"
    processed = pipeline._post_process_tweet(text, project_name="Aave", twitter_handle="aave")

    assert "@aave" in processed
    assert "Aave" in processed
    assert banned_emoji not in processed


def test_post_process_trims_overlong_outputs_to_twitter_limit() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    processed = pipeline._post_process_tweet("A" * 400, project_name="Aave", twitter_handle="aave")

    assert len(processed) == 280
    assert processed.endswith("...")


def test_post_process_capitalizes_first_letter() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    processed = pipeline._post_process_tweet("tokenized t-bills are above $270M", project_name="Arbitrum")

    assert processed == "Tokenized t-bills are above $270M"


def test_post_process_preserves_grounded_multiplier_ranges() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    processed = pipeline._post_process_tweet(
        "Quantum-safe signatures were roughly 20x to 40x larger in testing.",
        project_name="Solana",
    )

    assert "20x" in processed
    assert "40x" in processed


def test_post_process_preserves_grounded_large_percentages() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    processed = pipeline._post_process_tweet(
        "Traffic to the crypto website is up 400%.",
        project_name="Charles Schwab",
    )

    assert "400%" in processed


def test_evaluate_candidate_rejects_two_sentence_drafts() -> None:
    pipeline = TweetPipeline(use_local_model=False)
    evaluation = pipeline._evaluate_candidate(
        response="Aave has $1.23B in TVL, up 2.5% in 24h. For a $10.5B asset, the move is big enough to matter.",
        context="Project: Aave\nTVL: $1.23B\n24h Change: up 2.5%\nMarket Cap: $10.5B",
        topic=TweetTopic.TVL_UPDATE,
        project_name="Aave",
    )

    assert evaluation["quality"]["passed"] is False
    assert evaluation["quality"]["sentence_count"] == 2
    assert "at least 3 sentences" in evaluation["quality"]["salience_issue"].lower()


@pytest.mark.asyncio
async def test_generate_marks_overlong_hashtag_output_as_failed(monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline = TweetPipeline(use_local_model=False)

    async def fake_load_model() -> None:
        pipeline._model = object()

    async def fake_run_inference(prompt: str, temperature: float = 0.7) -> str:
        return "#" + ("A" * 320)

    monkeypatch.setattr(pipeline, "_load_model", fake_load_model)
    monkeypatch.setattr(pipeline, "_run_inference", fake_run_inference)

    tweet = await pipeline.generate(
        project="aave",
        topic="general",
        tone="neutral",
        custom_context="Project: Aave",
        skip_data_collection=True,
    )

    assert tweet.quality_passed is False
    assert "Hashtags are not allowed" in tweet.warnings
    assert any("at least 3 sentences" in warning.lower() for warning in tweet.warnings)


@pytest.mark.asyncio
async def test_generate_uses_structured_news_candidate_without_loading_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pipeline = TweetPipeline(use_local_model=False)

    async def fail_load_model() -> None:
        raise AssertionError("model load should not happen when structured fallback passes")

    monkeypatch.setattr(pipeline, "_load_model", fail_load_model)

    tweet = await pipeline.generate(
        project="solana",
        topic="news",
        tone="analytical",
        custom_context=(
            "Project: Solana\n"
            "Headline: Solana's post-quantum push reveals a harsh tradeoff between security and speed.\n"
            "- Solana Foundation is working with Project Eleven on post-quantum cryptography testing.\n"
            "- A test environment with post-quantum signatures is already live.\n"
            "- Quantum-safe signatures were roughly 20x to 40x larger in testing.\n"
            "- A Solana version using the new cryptography ran about 90% slower in testing.\n"
            "- The work shows a harsh tradeoff: stronger future security can come at the cost of throughput and low latency."
        ),
        skip_data_collection=True,
    )

    assert tweet.quality_passed is True
    assert "20x" in tweet.text
    assert "90%" in tweet.text


@pytest.mark.asyncio
async def test_generate_retries_when_first_draft_adds_unsupported_claim(monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline = TweetPipeline(use_local_model=False, max_regeneration_attempts=2, candidates_per_attempt=1)
    outputs = iter(
        [
            "Aave’s TVL is up 2.5% to $1.23B. Institutional demand for Ethereum is on the rise. For a $10.5B asset, that is still real depth coming back.",
            "Aave’s TVL is up 2.5% to $1.23B. The move is big enough to matter for the asset. For a $10.5B asset, that is still real liquidity depth.",
        ]
    )

    async def fake_load_model() -> None:
        pipeline._model = object()

    async def fake_run_inference(prompt: str, temperature: float = 0.7) -> str:
        return next(outputs)

    monkeypatch.setattr(pipeline, "_load_model", fake_load_model)
    monkeypatch.setattr(pipeline, "_run_inference", fake_run_inference)
    monkeypatch.setattr(pipeline, "_build_structured_candidates", lambda *args, **kwargs: [])

    tweet = await pipeline.generate(
        project="aave",
        topic="tvl_update",
        tone="analytical",
        custom_context="Project: Aave\nTVL: $1.23B\n24h Change: up 2.5%\nMarket Cap: $10.5B",
        skip_data_collection=True,
    )

    assert tweet.quality_passed is True
    assert tweet.text == "Aave’s TVL is up 2.5% to $1.23B. The move is big enough to matter for the asset. For a $10.5B asset, that is still real liquidity depth."


@pytest.mark.asyncio
async def test_generate_prefers_project_name_from_context_casing(monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline = TweetPipeline(use_local_model=False, max_regeneration_attempts=1)

    async def fake_load_model() -> None:
        pipeline._model = object()

    async def fake_run_inference(prompt: str, temperature: float = 0.7) -> str:
        return "Restaking is heating up, and eigenlayer already has 31 AVS protocols around it."

    monkeypatch.setattr(pipeline, "_load_model", fake_load_model)
    monkeypatch.setattr(pipeline, "_run_inference", fake_run_inference)

    tweet = await pipeline.generate(
        project="eigenlayer",
        topic="news",
        tone="neutral",
        custom_context="Project: EigenLayer\nAVS protocols: 31\nNarrative: restaking is heating up",
        skip_data_collection=True,
    )

    assert tweet.project == "EigenLayer"


@pytest.mark.asyncio
async def test_generate_uses_editorial_rewrite_when_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline = TweetPipeline(
        use_local_model=False,
        max_regeneration_attempts=1,
        candidates_per_attempt=1,
        editorial_rewrite=True,
    )
    outputs = iter(
        [
            "$1.23B TVL on Aave, up 2.5% in 24h. Sticky liquidity is still showing up onchain. For a $10.5B asset, that size still matters.",
            "$1.23B TVL on Aave, up 2.5% in 24h. Sticky liquidity is still showing up onchain. For a $10.5B asset, that size still matters.",
            "$1.23B TVL on Aave, up 2.5% in 24h. Sticky liquidity is still showing up in the numbers. For a $10.5B asset, that size still matters.",
        ]
    )

    async def fake_load_model() -> None:
        pipeline._model = object()

    async def fake_run_inference(prompt: str, temperature: float = 0.7) -> str:
        return next(outputs)

    monkeypatch.setattr(pipeline, "_load_model", fake_load_model)
    monkeypatch.setattr(pipeline, "_run_inference", fake_run_inference)
    monkeypatch.setattr(pipeline, "_build_structured_candidates", lambda *args, **kwargs: [])

    tweet = await pipeline.generate(
        project="aave",
        topic="tvl_update",
        tone="analytical",
        custom_context="Project: Aave\nTVL: $1.23B\n24h Change: up 2.5%\nMarket Cap: $10.5B\nSignal: sticky liquidity onchain",
        skip_data_collection=True,
    )

    assert tweet.quality_passed is True
    assert tweet.text == "$1.23B TVL on Aave, up 2.5% in 24h. Sticky liquidity is still showing up onchain. For a $10.5B asset, that size still matters."


def test_build_prompt_uses_token_budget_and_limits_retry_feedback() -> None:
    pipeline = TweetPipeline(use_local_model=False, max_seq_length=160)
    pipeline.max_new_tokens = 8
    pipeline._tokenizer = lambda prompt, add_special_tokens=False: {"input_ids": prompt.split()}

    context = (
        "Project: Aave\n"
        "TVL: $1.23B\n"
        "24h Change: up 2.5%\n"
        "Market Cap: $10.5B\n"
        "Signal: sticky liquidity onchain\n"
        "Category: Lending\n"
        "Extra: very long explanatory line that should be dropped by the prompt fitter"
    )
    prompt = pipeline._build_prompt(
        context,
        TweetTopic.TVL_UPDATE,
        TweetTone.ANALYTICAL,
        retry_feedback=["first issue", "second issue", "third issue"],
    )

    assert "third issue" not in prompt
    assert "Extra: very long explanatory line" not in prompt
    assert len(prompt.split()) <= pipeline.max_seq_length - pipeline.max_new_tokens - 8
