#!/usr/bin/env python3
"""
Collect tweets from reference accounts and prepare for LLM fine-tuning.

Usage:
    python scripts/collect_and_prepare_finetune.py

Optional: set FINETUNE_X_PROVIDER=blipbird and BLIPBIRD_API_KEY for paid
timeline reads. Pages are billed before the 400-post limit and quality filters.

Output:
    - data/raw_tweets/{handle}.json - Raw tweet data
    - data/finetune/train.jsonl - Training data in chat format
    - data/finetune/val.jsonl - Validation data
"""

import asyncio
import json
import os
import random
from datetime import datetime
from pathlib import Path
from typing import Any
import httpx
import re

# Paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_TWEETS_DIR = DATA_DIR / "raw_tweets"
FINETUNE_DIR = DATA_DIR / "finetune"

# Reference accounts
REFERENCE_ACCOUNTS = {
    "exchanges": ["coinbase", "binance", "krakenfx"],
    "l1_l2": ["solana", "Optimism", "arbitrum", "zksync"],
    "defi": ["Uniswap", "aave", "HyperliquidX", "ethena_labs"],
    "infrastructure": ["circle", "graphprotocol", "Dune"],
}

ALL_ACCOUNTS = [h for handles in REFERENCE_ACCOUNTS.values() for h in handles]

# Blacklists for filtering
BANNED_EMOJIS = {"🚀", "🔥", "💎", "🙌", "💪", "⚡", "🌙", "📈", "💰", "🤑", "👀"}
BANNED_SLANG = {
    "gm", "gn", "wagmi", "ngmi", "lfg", "fren", "frens",
    "ser", "anon", "based", "bullish af", "to the moon", "hodl"
}
BANNED_PHRASES = {
    "exciting announcement", "big news", "stay tuned",
    "we're thrilled", "game-changing", "revolutionary",
    "groundbreaking", "the future of", "proud to announce"
}


async def fetch_user_tweets(
    client: httpx.AsyncClient,
    username: str,
    max_tweets: int = 400,
) -> list[dict]:
    """Fetch tweets from a user with pagination."""
    blipbird = os.getenv("FINETUNE_X_PROVIDER") == "blipbird"
    if blipbird:
        base_url = "https://api.blipbird.com"
        key = os.getenv("BLIPBIRD_API_KEY", "").strip()
        if not key:
            raise ValueError("FINETUNE_X_PROVIDER=blipbird requires BLIPBIRD_API_KEY")
    else:
        base_url = "https://api.twitterapi.io"
        key = os.getenv("TWITTER_API_KEY") or os.getenv("TWITTERAPI_KEY")
        if not key:
            raise ValueError("Set TWITTER_API_KEY (legacy: TWITTERAPI_KEY)")

    seen_cursors = set()
    all_tweets = []
    cursor = None

    print(f"  Fetching tweets from @{username}...")

    while len(all_tweets) < max_tweets:
        params = {"userName": username}
        if not blipbird:
            params["count"] = 40
        if cursor:
            params["cursor"] = cursor

        # A failed page is not an empty timeline. Stop before publishing a partial split.
        response = await client.get(
            f"{base_url}/twitter/user/last_tweets",
            params=params,
            headers={"X-API-Key": key},
            follow_redirects=False,
        )
        response.raise_for_status()
        data = response.json()
        timeline = data.get("data")
        if data.get("status") == "error" or not isinstance(timeline, dict):
            raise ValueError(f"Timeline unavailable for @{username}")
        tweets = timeline.get("tweets")
        if not isinstance(tweets, list):
            raise ValueError(f"Invalid timeline for @{username}")
        if not tweets:
            break
        all_tweets.extend(tweets)
        print(f"    Fetched {len(all_tweets)} tweets...")
        if len(all_tweets) >= max_tweets or not data.get("has_next_page"):
            break
        cursor = data.get("next_cursor")
        if not cursor or cursor in seen_cursors:
            raise ValueError(f"Invalid timeline cursor for @{username}")
        seen_cursors.add(cursor)
        await asyncio.sleep(0.3)

    return all_tweets[:max_tweets]


def is_quality_tweet(tweet: dict) -> bool:
    """Filter for high-quality, original tweets suitable for training."""
    text = tweet.get("text", "")

    # Skip retweets
    if tweet.get("retweeted_tweet"):
        return False

    # Skip replies (we want original content)
    if tweet.get("isReply"):
        return False

    # Skip very short tweets
    if len(text) < 30:
        return False

    # Skip tweets that are just links
    if text.strip().startswith("http"):
        return False

    # Skip tweets with banned emojis
    for emoji in BANNED_EMOJIS:
        if emoji in text:
            return False

    # Skip tweets with banned slang
    text_lower = text.lower()
    for slang in BANNED_SLANG:
        if re.search(rf'\b{re.escape(slang)}\b', text_lower):
            return False

    # Skip tweets with banned phrases
    for phrase in BANNED_PHRASES:
        if phrase in text_lower:
            return False

    return True


def extract_content_type(text: str) -> str:
    """Classify tweet content type."""
    text_lower = text.lower()

    if any(w in text_lower for w in ["introducing", "announce", "is live", "partnership", "is now", "launching"]):
        return "announcement"
    if any(w in text_lower for w in ["?", "wrong answers", "genuinely curious", "what do you", "how do you"]):
        return "engagement"
    if re.search(r'\d+[BMK%]|\$\d|tvl|volume|supply|market cap|milestone', text_lower):
        return "milestone"
    if any(w in text_lower for w in ["how to", "guide", "learn", "explained", "thread", "1/"]):
        return "education"
    if any(w in text_lower for w in ["update", "upgrade", "v2", "v3", "new feature", "improvement"]):
        return "technical_update"
    return "general"


def clean_tweet_text(text: str) -> str:
    """Clean tweet text for training."""
    # Remove t.co links but keep the text around them
    text = re.sub(r'https?://t\.co/\S+', '', text)
    # Remove extra whitespace
    text = ' '.join(text.split())
    return text.strip()


def create_finetune_example(tweet: dict, handle: str, category: str) -> dict | None:
    """Create a fine-tuning example in chat format."""
    text = tweet.get("text", "")
    if not text:
        return None

    cleaned_text = clean_tweet_text(text)
    if len(cleaned_text) < 20:
        return None

    content_type = extract_content_type(text)

    # Get engagement metrics
    likes = tweet.get("likeCount", 0) or 0
    retweets = tweet.get("retweetCount", 0) or 0
    views = tweet.get("viewCount", 0) or 0
    er = (likes + retweets) / views if views > 0 else 0

    # Create system prompt based on account category
    system_prompts = {
        "exchanges": "You are a social media manager for a cryptocurrency exchange. Write professional, trustworthy tweets that inform users about services, updates, and market insights. Avoid hype and maintain credibility.",
        "l1_l2": "You are a social media manager for a blockchain/L2 protocol. Write technical but accessible tweets about network updates, ecosystem growth, and developer resources. Focus on substance over hype.",
        "defi": "You are a social media manager for a DeFi protocol. Write clear tweets about protocol mechanics, TVL milestones, and integrations. Be precise with numbers and avoid speculative language.",
        "infrastructure": "You are a social media manager for crypto infrastructure/analytics. Write informative tweets about data insights, platform features, and industry analysis. Prioritize accuracy and value.",
    }

    system_prompt = system_prompts.get(category, system_prompts["defi"])

    # Create user prompt (what triggers this kind of tweet)
    user_prompts_by_type = {
        "announcement": f"Write a tweet announcing a new feature or partnership for our {category} project.",
        "engagement": f"Write an engaging tweet that encourages community interaction for our {category} project.",
        "milestone": f"Write a tweet celebrating a metrics milestone for our {category} project.",
        "education": f"Write an educational tweet explaining something about our {category} project.",
        "technical_update": f"Write a tweet about a technical update or improvement for our {category} project.",
        "general": f"Write a general update tweet for our {category} project.",
    }

    user_prompt = user_prompts_by_type.get(content_type, user_prompts_by_type["general"])

    # Chat format for fine-tuning
    return {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": cleaned_text}
        ],
        "metadata": {
            "source_handle": handle,
            "category": category,
            "content_type": content_type,
            "engagement_rate": er,
            "likes": likes,
            "original_tweet_id": tweet.get("id"),
        }
    }


async def main():
    RAW_TWEETS_DIR.mkdir(parents=True, exist_ok=True)
    FINETUNE_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 60)
    print("Tweet Collection & Fine-tune Data Preparation")
    print("=" * 60)

    all_raw_tweets = {}
    all_finetune_examples = []

    async with httpx.AsyncClient(timeout=60.0) as client:
        for category, handles in REFERENCE_ACCOUNTS.items():
            print(f"\n[{category.upper()}]")

            for handle in handles:
                # Fetch tweets
                tweets = await fetch_user_tweets(client, handle, max_tweets=400)

                if not tweets:
                    print(f"  WARNING: No tweets fetched for @{handle}")
                    continue

                # Save raw tweets
                raw_path = RAW_TWEETS_DIR / f"{handle}.json"
                with open(raw_path, "w", encoding="utf-8") as f:
                    json.dump(tweets, f, indent=2, ensure_ascii=False)
                print(f"  Saved {len(tweets)} raw tweets to {raw_path.name}")

                all_raw_tweets[handle] = tweets

                # Filter quality tweets
                quality_tweets = [t for t in tweets if is_quality_tweet(t)]
                print(f"  Quality tweets after filtering: {len(quality_tweets)}/{len(tweets)}")

                # Create fine-tune examples
                for tweet in quality_tweets:
                    example = create_finetune_example(tweet, handle, category)
                    if example:
                        all_finetune_examples.append(example)

                # Rate limiting between accounts
                await asyncio.sleep(1.0)

    print(f"\n{'=' * 60}")
    print("PROCESSING COMPLETE")
    print(f"{'=' * 60}")

    print(f"\nTotal raw tweets collected: {sum(len(t) for t in all_raw_tweets.values())}")
    print(f"Total fine-tune examples: {len(all_finetune_examples)}")

    if not all_finetune_examples:
        raise RuntimeError("No training examples collected; existing splits left intact")

    # Shuffle and split into train/val
    random.shuffle(all_finetune_examples)

    val_size = int(len(all_finetune_examples) * 0.1)  # 10% validation
    val_examples = all_finetune_examples[:val_size]
    train_examples = all_finetune_examples[val_size:]

    print(f"\nTrain examples: {len(train_examples)}")
    print(f"Validation examples: {len(val_examples)}")

    # Save fine-tune data in JSONL format (standard for fine-tuning)
    train_path = FINETUNE_DIR / "train.jsonl"
    val_path = FINETUNE_DIR / "val.jsonl"

    with open(train_path, "w", encoding="utf-8") as f:
        for example in train_examples:
            f.write(json.dumps(example, ensure_ascii=False) + "\n")

    with open(val_path, "w", encoding="utf-8") as f:
        for example in val_examples:
            f.write(json.dumps(example, ensure_ascii=False) + "\n")

    print(f"\nSaved training data to: {train_path}")
    print(f"Saved validation data to: {val_path}")

    # Also save a combined dataset without metadata for simpler fine-tuning
    simple_train_path = FINETUNE_DIR / "train_simple.jsonl"
    with open(simple_train_path, "w", encoding="utf-8") as f:
        for example in train_examples:
            simple = {"messages": example["messages"]}
            f.write(json.dumps(simple, ensure_ascii=False) + "\n")

    print(f"Saved simple format to: {simple_train_path}")

    # Print category distribution
    print(f"\n{'=' * 60}")
    print("CATEGORY DISTRIBUTION")
    print(f"{'=' * 60}")

    from collections import Counter
    type_counts = Counter(e["metadata"]["content_type"] for e in all_finetune_examples)
    for ctype, count in type_counts.most_common():
        print(f"  {ctype}: {count} ({count/len(all_finetune_examples)*100:.1f}%)")

    source_counts = Counter(e["metadata"]["source_handle"] for e in all_finetune_examples)
    print(f"\nSOURCE DISTRIBUTION")
    for handle, count in source_counts.most_common():
        print(f"  @{handle}: {count}")

    # Show sample
    print(f"\n{'=' * 60}")
    print("SAMPLE FINE-TUNE EXAMPLE")
    print(f"{'=' * 60}")
    sample = train_examples[0] if train_examples else None
    if sample:
        print(json.dumps(sample, indent=2, ensure_ascii=False)[:1500])


if __name__ == "__main__":
    asyncio.run(main())
