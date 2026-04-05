#!/usr/bin/env python3
"""
Run a large stress-quality benchmark across synthetic and real-news contexts.

Usage:
    python scripts/run_stress_quality_eval.py
    python scripts/run_stress_quality_eval.py --limit 60
    python scripts/run_stress_quality_eval.py --output data/evals/stress_quality_eval.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "evals" / "stress_quality_eval.json"
DEFAULT_MODEL = PROJECT_ROOT / "models" / "smm-qwen32b-editorial-lora" / "final"

sys.path.insert(0, str(PROJECT_ROOT))

from src.generation.tweet_pipeline import TweetPipeline, TweetTopic


PROJECT_NAMES = [
    "Aster",
    "Lumen",
    "Harbor",
    "Flux",
    "Meridian",
    "Nova Wallet",
    "Quanta",
    "Helio",
    "Atlas",
    "Cinder",
    "Orbit",
    "Summit",
    "Tidal",
    "Prism",
    "Beacon",
    "Axiom",
    "Driftline",
    "Mosaic",
    "Pillar",
    "Relay",
    "Horizon",
    "Cedar",
    "Signal",
    "Forge",
    "Cascade",
    "Vector",
    "Cobalt",
    "Aurora",
    "Juniper",
    "Slate",
]


def _money_billions(value: float) -> str:
    return f"${value:.2f}B"


def _money_millions(value: float) -> str:
    return f"${value:.0f}M"


def _tone_for(index: int) -> str:
    return ("analytical", "neutral", "bullish")[index % 3]


def build_real_news_cases() -> list[dict[str, Any]]:
    return [
        {
            "id": "real_coindesk_solana_quantum",
            "bucket": "real_news",
            "source_type": "real_news",
            "source": "CoinDesk",
            "source_url": "https://www.coindesk.com/tech/2026/04/04/solanas-quantum-threat-readiness-reveals-harsh-tradeoff-security-vs-speed/",
            "project": "Solana",
            "topic": "news",
            "tone": "analytical",
            "context": (
                "Headline: Solana's quantum-threat readiness reveals harsh tradeoff: security vs speed\n"
                "Source: CoinDesk\n"
                "- The Solana Foundation is working with Project Eleven to test quantum-resistant cryptography.\n"
                "- A test environment with post-quantum signatures is live.\n"
                "- Quantum-safe signatures were roughly 20x to 40x larger in testing.\n"
                "- A version using the new cryptography ran about 90% slower in testing.\n"
                "- The tradeoff is security vs speed."
            ),
        },
        {
            "id": "real_theblock_schwab_waitlist",
            "bucket": "real_news",
            "source_type": "real_news",
            "source": "The Block",
            "source_url": "https://www.theblock.co/post/396358/charles-schwab-opens-waitlist-for-direct-bitcoin-and-ether-trading-targeting-q2-limited-launch",
            "project": "Charles Schwab",
            "topic": "news",
            "tone": "analytical",
            "context": (
                "Headline: Charles Schwab opens waitlist for direct bitcoin and ether trading, targeting Q2 limited launch\n"
                "Source: The Block\n"
                "- Schwab is on track to launch spot bitcoin and ether trading in H1 2026 through a new Schwab Crypto account.\n"
                "- A limited rollout begins in Q2 and a waitlist is live now.\n"
                "- The service will be unavailable in New York and Louisiana at launch.\n"
                "- Fee structure and custody arrangements remain undisclosed."
            ),
        },
        {
            "id": "real_theblock_drift_circle",
            "bucket": "real_news",
            "source_type": "real_news",
            "source": "The Block",
            "source_url": "https://www.theblock.co/amp/post/396183/drift-280m-exploit-zachxbt-circle",
            "project": "Circle",
            "topic": "news",
            "tone": "analytical",
            "context": (
                "Headline: Drift says $280M exploit tied to sophisticated admin takeover; ZachXBT criticizes Circle over USDC handling\n"
                "Source: The Block\n"
                "- Drift said the $280 million exploit stemmed from attackers obtaining multisig transaction approvals in advance.\n"
                "- ZachXBT criticized Circle for failing to freeze roughly $230 million in USDC linked to the exploit.\n"
                "- The incident raised concerns about centralized control over stablecoin freeze tools."
            ),
        },
        {
            "id": "real_theblock_jefferies_quantum",
            "bucket": "real_news",
            "source_type": "real_news",
            "source": "The Block",
            "source_url": "https://www.theblock.co/post/385951/jefferies-wood-drops-bitcoin-allocation-over-quantum-computing-fears/",
            "project": "Bitcoin",
            "topic": "news",
            "tone": "analytical",
            "context": (
                "Headline: Jefferies' Wood drops 10% bitcoin allocation over quantum computing fears\n"
                "Source: The Block\n"
                "- Christopher Wood removed a 10% bitcoin allocation from his model portfolio.\n"
                "- The shift cited quantum computing fears and moved 5% to physical gold and 5% to gold mining stocks.\n"
                "- Estimates cited in the note said 20% to 50% of circulating BTC could be vulnerable."
            ),
        },
        {
            "id": "real_theblock_binance_prediction",
            "bucket": "real_news",
            "source_type": "real_news",
            "source": "The Block",
            "source_url": "https://www.theblock.co/post/395817/binance-tests-prediction-market-feature",
            "project": "Binance",
            "topic": "news",
            "tone": "neutral",
            "context": (
                "Headline: Binance to launch prediction market feature within its wallet app via Predict.Fun\n"
                "Source: The Block\n"
                "- Binance plans to aggregate a prediction market feature inside Binance Wallet.\n"
                "- The exchange partnered with Predict.fun on BNB Smart Chain for the integration.\n"
                "- Coinbase expanded its own prediction market offering earlier in the year through Kalshi."
            ),
        },
        {
            "id": "real_cointelegraph_ark_quantum",
            "bucket": "real_news",
            "source_type": "real_news",
            "source": "Cointelegraph",
            "source_url": "https://cointelegraph.com/news/ark-bitcoin-quantum-risk-supply-bip-360",
            "project": "Bitcoin",
            "topic": "news",
            "tone": "analytical",
            "context": (
                "Headline: Ark Invest sees one-third of Bitcoin supply at risk from quantum threat\n"
                "Source: Cointelegraph\n"
                "- Ark Invest and Unchained said about 34.6% of the bitcoin supply remains exposed to future quantum threats.\n"
                "- Around 65.4% of supply is not vulnerable under their framework.\n"
                "- The risk is still years away, but the report argues builders should prepare now."
            ),
        },
        {
            "id": "real_cointelegraph_circle_sasai",
            "bucket": "real_news",
            "source_type": "real_news",
            "source": "Cointelegraph",
            "source_url": "https://cointelegraph.com/news/circle-taps-african-fintech-sasai-to-expand-usdc-adoption-in-cross-border-payments/",
            "project": "Circle",
            "topic": "news",
            "tone": "neutral",
            "context": (
                "Headline: Circle partners with Sasai to expand USDC adoption in Africa\n"
                "Source: Cointelegraph\n"
                "- Circle is partnering with Sasai Fintech to expand USDC usage across African payment corridors.\n"
                "- The focus is remittances, business transactions, and mobile wallet services.\n"
                "- The article notes high transaction costs across several African economies and strong crypto activity in Nigeria, South Africa, Kenya, Ethiopia, and Ghana."
            ),
        },
        {
            "id": "real_cointelegraph_apollo_morpho",
            "bucket": "real_news",
            "source_type": "real_news",
            "source": "Cointelegraph",
            "source_url": "https://cointelegraph.com/news/apollo-deepens-blockchain-play-enters-crypto-lending-via-morpho-partnership/",
            "project": "Morpho",
            "topic": "news",
            "tone": "analytical",
            "context": (
                "Headline: Apollo partners with Morpho to support lending infrastructure\n"
                "Source: Cointelegraph\n"
                "- Apollo Global Management signed a partnership agreement with Morpho.\n"
                "- The partnership will support onchain lending markets on Morpho.\n"
                "- Cointelegraph noted Apollo previously worked with Coinbase on stablecoin credit strategies and invested in Plume."
            ),
        },
        {
            "id": "real_cointelegraph_klarna_tempo",
            "bucket": "real_news",
            "source_type": "real_news",
            "source": "Cointelegraph",
            "source_url": "https://cointelegraph.com/news/klarna-klarnausd-stablecoin-stripe-tempo-blockchain/",
            "project": "Klarna",
            "topic": "news",
            "tone": "neutral",
            "context": (
                "Headline: Klarna enters crypto with new USD stablecoin built on Stripe's Tempo chain\n"
                "Source: Cointelegraph\n"
                "- Klarna launched a dollar-backed stablecoin called KlarnaUSD.\n"
                "- The token is live on Tempo testnet with mainnet expected in 2026.\n"
                "- The move expands Klarna's payments partnership with Stripe across 26 markets."
            ),
        },
        {
            "id": "real_cointelegraph_drift_circle",
            "bucket": "real_news",
            "source_type": "real_news",
            "source": "Cointelegraph",
            "source_url": "https://cointelegraph.com/news/drift-280-million-hack-questions-circle-response/",
            "project": "Circle",
            "topic": "news",
            "tone": "analytical",
            "context": (
                "Headline: Drift explains $280M exploit as critics question Circle over USDC freeze\n"
                "Source: Cointelegraph\n"
                "- Drift said a durable nonce attack helped drive the exploit.\n"
                "- Critics questioned why stolen USDC moved for hours without a freeze.\n"
                "- Circle says it acts on law enforcement requests before freezing funds."
            ),
        },
        {
            "id": "real_cointelegraph_schwab_launch",
            "bucket": "real_news",
            "source_type": "real_news",
            "source": "Cointelegraph",
            "source_url": "https://cointelegraph.com/news/charles-schwab-launches-bitcoin-ether-spot-trading",
            "project": "Charles Schwab",
            "topic": "news",
            "tone": "neutral",
            "context": (
                "Headline: Charles Schwab plans to launch Bitcoin and Ether spot trading, CEO says\n"
                "Source: Cointelegraph\n"
                "- Schwab expects an April 2026 launch window for spot bitcoin trading services.\n"
                "- The company previously cited a 400% increase in traffic to its crypto website.\n"
                "- Schwab already offers ETFs, mutual funds, and bitcoin options tied to crypto exposure."
            ),
        },
        {
            "id": "real_coindesk_qday_prize",
            "bucket": "real_news",
            "source_type": "real_news",
            "source": "CoinDesk",
            "source_url": "https://www.coindesk.com/tech/2025/04/17/quantum-computing-group-offers-1-btc-to-whoever-breaks-bitcoin-s-cryptographic-key",
            "project": "Bitcoin",
            "topic": "news",
            "tone": "analytical",
            "context": (
                "Headline: Project Eleven offers 1 BTC to whoever breaks Bitcoin's cryptographic key with quantum computing\n"
                "Source: CoinDesk\n"
                "- Project Eleven launched the Q-Day Prize and will award 1 bitcoin to the first team that breaks an elliptic curve key with a quantum computer.\n"
                "- The competition highlights the quantum threat to Bitcoin's security.\n"
                "- The article said more than 10 million addresses could be at risk under that scenario."
            ),
        },
    ]


def build_synthetic_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []

    for index, project in enumerate(PROJECT_NAMES):
        tvl = 0.55 + (index * 0.17)
        change = 1.8 + ((index * 3) % 11) * 0.6
        market_cap = max(tvl * 6.2, 3.4)
        cases.append(
            {
                "id": f"syn_tvl_{index:02d}",
                "bucket": "synthetic_tvl",
                "source_type": "synthetic",
                "project": project,
                "topic": "tvl_update",
                "tone": _tone_for(index),
                "context": (
                    f"Project: {project}\n"
                    f"TVL: {_money_billions(tvl)}\n"
                    f"24h Change: up {change:.1f}%\n"
                    f"Market Cap: {_money_billions(market_cap)}\n"
                    f"Chains: Ethereum, Base, Arbitrum\n"
                    "Signal: liquidity is consolidating on the protocol"
                ),
            }
        )

        price = 0.72 + index * 0.39 if index % 2 else 12.5 + index * 1.7
        price_change = 2.4 + (index % 7) * 1.1
        volume = 140 + index * 18
        cases.append(
            {
                "id": f"syn_price_{index:02d}",
                "bucket": "synthetic_price",
                "source_type": "synthetic",
                "project": project,
                "topic": "price_action",
                "tone": _tone_for(index + 1),
                "context": (
                    f"Project: {project}\n"
                    f"Current Price: ${price:,.2f}\n"
                    f"24h Change: up {price_change:.1f}%\n"
                    f"24h Volume: {_money_millions(volume)}\n"
                    "Catalyst: open interest and spot demand both moved higher today"
                ),
            }
        )

        partner = PROJECT_NAMES[(index + 7) % len(PROJECT_NAMES)]
        rollout = ("Ethereum, Base, Arbitrum", "Solana, Ethereum", "Base, Arbitrum")[index % 3]
        cases.append(
            {
                "id": f"syn_partnership_{index:02d}",
                "bucket": "synthetic_partnership",
                "source_type": "synthetic",
                "project": project,
                "topic": "news",
                "tone": _tone_for(index + 2),
                "context": (
                    f"Project: {project}\n"
                    f"Headline: {project} integrates {partner} for cross-chain vault routing\n"
                    f"Integration: {partner}\n"
                    f"Rollout: {rollout}\n"
                    "Use Case: move stablecoin collateral between chains with less manual routing\n"
                    "Launch Timing: first rollout starts next week"
                ),
            }
        )

        waitlist = 8 + index * 0.9
        launch_cap = 18 + index * 1.6
        cases.append(
            {
                "id": f"syn_launch_{index:02d}",
                "bucket": "synthetic_launch",
                "source_type": "synthetic",
                "project": project,
                "topic": "milestone",
                "tone": _tone_for(index),
                "context": (
                    f"Project: {project}\n"
                    "Product Launch: one-click looping vaults\n"
                    f"Launch Capacity: {_money_millions(launch_cap)}\n"
                    f"Waitlist: {waitlist:.1f}K users\n"
                    "Capabilities: open, hedge, rebalance in one flow\n"
                    "Chain: Solana"
                ),
            }
        )

        yes_vote = 82 + (index % 9)
        revenue = 9.8 + index * 0.7
        buyback = 15 + (index % 5) * 5
        cases.append(
            {
                "id": f"syn_governance_{index:02d}",
                "bucket": "synthetic_governance",
                "source_type": "synthetic",
                "project": project,
                "topic": "news",
                "tone": _tone_for(index + 1),
                "context": (
                    f"Project: {project}\n"
                    f"Governance Vote: buyback plan passed with {yes_vote}% yes\n"
                    f"Quarterly Revenue: {_money_millions(revenue)}\n"
                    f"Buyback Allocation: {buyback}% of protocol revenue\n"
                    "Start Date: May 2026\n"
                    "Context: treasury growth accelerated over the last quarter"
                ),
            }
        )

        supply = 260 + index * 22
        week_growth = 7 + (index % 8) * 1.7
        exchanges = ("Kraken, Bybit, Aerodrome", "Binance, Base, Optimism", "Coinbase, Arbitrum, Hyperliquid")[index % 3]
        stablecoin_name = f"{project.split()[0]} USD"
        cases.append(
            {
                "id": f"syn_stablecoin_{index:02d}",
                "bucket": "synthetic_stablecoin",
                "source_type": "synthetic",
                "project": stablecoin_name,
                "topic": "milestone",
                "tone": _tone_for(index + 2),
                "context": (
                    f"Project: {stablecoin_name}\n"
                    f"Supply: {_money_millions(supply)}\n"
                    f"7d Change: up {week_growth:.1f}%\n"
                    f"Venues: {exchanges}\n"
                    "Narrative: exchange liquidity and synthetic dollar demand are both rising"
                ),
            }
        )

        new_users = 0.65 + index * 0.08
        txs = 4.2 + index * 0.45
        retention = 31 + (index % 7) * 2
        cases.append(
            {
                "id": f"syn_users_{index:02d}",
                "bucket": "synthetic_users",
                "source_type": "synthetic",
                "project": project,
                "topic": "milestone",
                "tone": _tone_for(index),
                "context": (
                    f"Project: {project}\n"
                    f"New Users: {new_users:.2f}M\n"
                    f"Quarterly Transactions: {txs:.1f}M\n"
                    f"30d Retention: {retention}%\n"
                    "Distribution: gaming and social mini apps are driving the curve"
                ),
            }
        )

        monthly_addresses = 1.4 + index * 0.16
        app_revenue = 3.2 + index * 0.42
        cases.append(
            {
                "id": f"syn_revenue_{index:02d}",
                "bucket": "synthetic_revenue",
                "source_type": "synthetic",
                "project": project,
                "topic": "milestone",
                "tone": _tone_for(index + 1),
                "context": (
                    f"Project: {project}\n"
                    f"Monthly Active Addresses: {monthly_addresses:.2f}M\n"
                    f"App Revenue: {_money_millions(app_revenue)} in March\n"
                    "Segments: perps, payments, gaming\n"
                    "Narrative: usage is translating into real monetization"
                ),
            }
        )

        base_metric = 2.2 + index * 0.31
        rival = PROJECT_NAMES[(index + 11) % len(PROJECT_NAMES)]
        cases.append(
            {
                "id": f"syn_comparison_{index:02d}",
                "bucket": "synthetic_comparison",
                "source_type": "synthetic",
                "project": project,
                "topic": "comparison",
                "tone": _tone_for(index + 2),
                "context": (
                    f"Project: {project}\n"
                    f"Metric: {_money_billions(base_metric)} in cumulative settlement volume\n"
                    f"Comparison: {project} has passed {rival} on this metric\n"
                    "Category: payments infrastructure\n"
                    "Implication: liquidity and user activity are consolidating faster on the venue"
                ),
            }
        )

        sig_size = 12 + index
        slowdown = 55 + index
        cases.append(
            {
                "id": f"syn_research_{index:02d}",
                "bucket": "synthetic_research",
                "source_type": "synthetic",
                "project": project,
                "topic": "news",
                "tone": _tone_for(index),
                "context": (
                    f"Project: {project}\n"
                    f"Headline: {project} research shows security upgrade comes with a speed tradeoff\n"
                    f"Testing: quantum-safe signatures were {sig_size}x larger in testing\n"
                    f"Performance: throughput ran about {slowdown}% slower in testing\n"
                    "Status: a dedicated test environment is already live\n"
                    "Tradeoff: security vs speed"
                ),
            }
        )

    return cases


def build_cases() -> list[dict[str, Any]]:
    real = build_real_news_cases()
    synthetic = build_synthetic_cases()
    return real + synthetic


def quality_proxy_score(result: dict[str, Any]) -> float:
    score = 100.0
    if not result["quality_passed"]:
        score -= 35.0
    if not result["salience_ok"]:
        score -= 12.0
    if result["unsupported_claims"]:
        score -= min(18.0, 8.0 * len(result["unsupported_claims"]))
    if result["warnings"]:
        score -= min(12.0, 4.0 * len(result["warnings"]))
    if result["ai_score"] is not None:
        score -= max(0.0, result["ai_score"] - 0.2) * 28.0
    score -= result["style_penalty"] * 55.0

    char_count = result["char_count"]
    if char_count < 95:
        score -= min(18.0, (95 - char_count) * 0.45)
    elif char_count > 250:
        score -= min(12.0, (char_count - 250) * 0.2)

    sentence_count = result["sentence_count"]
    if sentence_count < 3:
        score -= 18.0
    elif sentence_count > 4:
        score -= min(8.0, (sentence_count - 4) * 2.0)

    if result["regeneration_attempts"] > 1:
        score -= min(6.0, (result["regeneration_attempts"] - 1) * 2.0)

    if result["context_overlap"] < result["overlap_threshold"]:
        score -= 10.0

    return round(max(0.0, min(100.0, score)), 2)


def strict_quality_pass(result: dict[str, Any]) -> bool:
    return bool(
        result["quality_passed"]
        and result["salience_ok"]
        and not result["unsupported_claims"]
        and not result["warnings"]
        and result["sentence_count"] >= 3
        and 95 <= result["char_count"] <= 250
        and result["style_penalty"] <= 0.18
        and (result["ai_score"] is None or result["ai_score"] <= 0.35)
        and result["context_overlap"] >= result["overlap_threshold"]
    )


async def run_case(pipeline: TweetPipeline, case: dict[str, Any]) -> dict[str, Any]:
    topic = TweetTopic(case["topic"])
    tweet = await pipeline.generate(
        project=case["project"],
        topic=case["topic"],
        tone=case["tone"],
        custom_context=case["context"],
        skip_data_collection=True,
    )
    quality = tweet.quality
    salience_ok, salience_issue = pipeline._check_topic_salience(tweet.text, case["context"], topic)
    unsupported_claims = pipeline._detect_unsupported_claims(tweet.text, case["context"], case["project"])
    overlap_score = pipeline._score_context_overlap(tweet.text, case["context"], case["project"], topic)
    overlap_threshold = pipeline._minimum_overlap_threshold(topic)
    sentence_count = int(quality.get("sentence_count") or len(pipeline._split_sentences(tweet.text)))
    style_penalty = float(quality.get("style_penalty") or 0.0)

    result = {
        "id": case["id"],
        "bucket": case["bucket"],
        "source_type": case["source_type"],
        "source": case.get("source"),
        "source_url": case.get("source_url"),
        "project": case["project"],
        "topic": case["topic"],
        "tone": case["tone"],
        "context": case["context"],
        "text": tweet.text,
        "char_count": tweet.char_count,
        "sentence_count": sentence_count,
        "quality_passed": bool(tweet.quality_passed),
        "ai_score": tweet.ai_score,
        "warnings": tweet.warnings,
        "unsupported_claims": unsupported_claims,
        "salience_ok": salience_ok,
        "salience_issue": salience_issue,
        "style_penalty": style_penalty,
        "context_overlap": round(overlap_score, 4),
        "overlap_threshold": overlap_threshold,
        "regeneration_attempts": tweet.regeneration_attempts,
        "quality": quality,
    }
    result["strict_pass"] = strict_quality_pass(result)
    result["proxy_score"] = quality_proxy_score(result)
    return result


def run_structured_only_case(pipeline: TweetPipeline, case: dict[str, Any]) -> dict[str, Any]:
    topic = TweetTopic(case["topic"])
    project = case["project"]
    context = case["context"]
    best_candidate = None
    best_quality: dict[str, Any] | None = None
    best_rank = None
    best_warnings: list[str] = []

    for candidate in pipeline._build_structured_candidates(context, topic, project):
        candidate = pipeline._post_process_tweet(candidate, project)
        evaluation = pipeline._evaluate_candidate(
            response=candidate,
            context=context,
            topic=topic,
            project_name=project,
        )
        if best_rank is None or evaluation["rank"] < best_rank:
            best_rank = evaluation["rank"]
            best_candidate = candidate
            best_quality = evaluation["quality"]
            best_warnings = evaluation["warnings"]

    if best_candidate is None:
        best_candidate = ""
        best_quality = {
            "passed": False,
            "ai_score": None,
            "style_penalty": 1.0,
            "context_overlap": 0.0,
            "sentence_count": 0,
        }
        best_warnings = ["No structured candidate produced"]

    salience_ok, salience_issue = pipeline._check_topic_salience(best_candidate, context, topic)
    unsupported_claims = pipeline._detect_unsupported_claims(best_candidate, context, project)
    overlap_score = pipeline._score_context_overlap(best_candidate, context, project, topic)
    overlap_threshold = pipeline._minimum_overlap_threshold(topic)
    sentence_count = int(best_quality.get("sentence_count") or len(pipeline._split_sentences(best_candidate)))
    style_penalty = float(best_quality.get("style_penalty") or 0.0)

    result = {
        "id": case["id"],
        "bucket": case["bucket"],
        "source_type": case["source_type"],
        "source": case.get("source"),
        "source_url": case.get("source_url"),
        "project": project,
        "topic": case["topic"],
        "tone": case["tone"],
        "context": context,
        "text": best_candidate,
        "char_count": len(best_candidate),
        "sentence_count": sentence_count,
        "quality_passed": bool(best_quality.get("passed")),
        "ai_score": best_quality.get("ai_score"),
        "warnings": best_warnings,
        "unsupported_claims": unsupported_claims,
        "salience_ok": salience_ok,
        "salience_issue": salience_issue,
        "style_penalty": style_penalty,
        "context_overlap": round(overlap_score, 4),
        "overlap_threshold": overlap_threshold,
        "regeneration_attempts": 1,
        "quality": best_quality,
    }
    result["strict_pass"] = strict_quality_pass(result)
    result["proxy_score"] = quality_proxy_score(result)
    return result


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(results)
    quality_passed = sum(1 for result in results if result["quality_passed"])
    strict_passed = sum(1 for result in results if result["strict_pass"])
    proxy_90 = sum(1 for result in results if result["proxy_score"] >= 90)
    proxy_95 = sum(1 for result in results if result["proxy_score"] >= 95)
    by_bucket: dict[str, dict[str, Any]] = {}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for result in results:
        grouped[result["bucket"]].append(result)

    for bucket, bucket_results in sorted(grouped.items()):
        count = len(bucket_results)
        by_bucket[bucket] = {
            "count": count,
            "quality_pass_rate": round(sum(1 for item in bucket_results if item["quality_passed"]) / count, 4),
            "strict_pass_rate": round(sum(1 for item in bucket_results if item["strict_pass"]) / count, 4),
            "proxy_90_rate": round(sum(1 for item in bucket_results if item["proxy_score"] >= 90) / count, 4),
            "avg_proxy_score": round(sum(item["proxy_score"] for item in bucket_results) / count, 2),
        }

    avg_ai = [
        result["ai_score"]
        for result in results
        if result["ai_score"] is not None
    ]
    avg_style = [result["style_penalty"] for result in results]
    avg_chars = [result["char_count"] for result in results]
    avg_sentences = [result["sentence_count"] for result in results]

    warning_counts = Counter()
    unsupported_counts = Counter()
    for result in results:
        for warning in result["warnings"]:
            warning_counts[warning] += 1
        for claim in result["unsupported_claims"]:
            unsupported_counts[claim] += 1

    worst = sorted(results, key=lambda item: (item["proxy_score"], item["style_penalty"], item["char_count"]))[:20]
    best = sorted(results, key=lambda item: (-item["proxy_score"], item["style_penalty"], -item["char_count"]))[:20]

    return {
        "total": total,
        "quality_passed": quality_passed,
        "quality_pass_rate": round(quality_passed / total, 4) if total else 0.0,
        "strict_passed": strict_passed,
        "strict_pass_rate": round(strict_passed / total, 4) if total else 0.0,
        "proxy_90_passed": proxy_90,
        "proxy_90_rate": round(proxy_90 / total, 4) if total else 0.0,
        "proxy_95_passed": proxy_95,
        "proxy_95_rate": round(proxy_95 / total, 4) if total else 0.0,
        "avg_proxy_score": round(sum(result["proxy_score"] for result in results) / total, 2) if total else 0.0,
        "avg_ai_score": round(sum(avg_ai) / len(avg_ai), 4) if avg_ai else None,
        "avg_style_penalty": round(sum(avg_style) / len(avg_style), 4) if avg_style else None,
        "avg_char_count": round(sum(avg_chars) / len(avg_chars), 2) if avg_chars else None,
        "avg_sentence_count": round(sum(avg_sentences) / len(avg_sentences), 2) if avg_sentences else None,
        "by_bucket": by_bucket,
        "top_warnings": warning_counts.most_common(10),
        "top_unsupported_claims": unsupported_counts.most_common(10),
        "worst_cases": worst,
        "best_cases": best,
    }


async def run_eval(
    *,
    limit: int = 0,
    output: Path = DEFAULT_OUTPUT,
    model_path: Path = DEFAULT_MODEL,
    editorial_rewrite: bool = True,
    structured_only: bool = False,
) -> dict[str, Any]:
    cases = build_cases()
    if limit > 0:
        cases = cases[:limit]

    pipeline = TweetPipeline(
        model_path=str(model_path),
        editorial_rewrite=editorial_rewrite,
        use_local_model=not structured_only,
    )

    results: list[dict[str, Any]] = []
    for index, case in enumerate(cases, start=1):
        result = (
            run_structured_only_case(pipeline, case)
            if structured_only
            else await run_case(pipeline, case)
        )
        results.append(result)
        if index % 10 == 0:
            output.write_text(
                json.dumps(
                    {
                        "summary": summarize(results),
                        "results": results,
                    },
                    ensure_ascii=False,
                    indent=2,
                ) + "\n"
            )

    summary = summarize(results)
    payload = {
        "summary": summary,
        "results": results,
    }
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    return payload


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="Run only the first N cases")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--no-editorial-rewrite", action="store_true")
    parser.add_argument("--structured-only", action="store_true", help="Evaluate only deterministic structured candidates")
    args = parser.parse_args()

    payload = await run_eval(
        limit=args.limit,
        output=args.output,
        model_path=args.model_path,
        editorial_rewrite=not args.no_editorial_rewrite,
        structured_only=args.structured_only,
    )
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
