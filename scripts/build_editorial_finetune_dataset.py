#!/usr/bin/env python3
"""
Build an editorial fine-tune dataset for sharper, more human-sounding tweets.

This builder does two things:
1. Curates a strict subset of the existing organic tweet corpus.
2. Mixes in hand-written "gold" seed examples that match the desired voice.

The output format matches the existing ShareGPT / Alpaca / completion files so the
training script can consume it directly.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIR = PROJECT_ROOT / "data" / "finetune"
SEED_PATH = PROJECT_ROOT / "data" / "editorial_seed_examples.json"
OUTPUT_DIR = PROJECT_ROOT / "data" / "finetune_editorial"

EDITORIAL_SYSTEM_PROMPT = """You write sharp, human-sounding crypto tweets from context.

Voice rules:
- Sound like an informed operator or analyst, not a brand intern.
- Lead with the fact, then add one grounded implication.
- Keep the writing clean, specific, and edited.
- Use only claims and numbers supported by the context.
- No hashtags, emojis, CTA filler, thread language, or slogan-y closers.
- Avoid sterile phrasing like "this shows growth", "this is a big deal", or "the trend is strong".
- Target roughly 90-160 characters unless the facts clearly need a little more room."""

GENERATE_PROMPT_VARIANTS = (
    "Context:\n{context}\n\nWrite one tweet. Fact first, then one grounded implication.",
    "Context:\n{context}\n\nWrite one sharp tweet from this context. Keep it human, tight, and fully grounded.",
    "Context:\n{context}\n\nWrite the kind of tweet a sharp human editor would keep. Same facts, better taste, no filler.",
)

REWRITE_PROMPT_VARIANTS = (
    "Context:\n{context}\n\nDraft:\n{draft}\n\nRewrite this so it sounds sharper and more human. Keep every supported fact.",
    "Context:\n{context}\n\nWeak draft:\n{draft}\n\nRewrite it into one clean tweet. Same facts, better taste, no hype.",
    "Context:\n{context}\n\nDraft to improve:\n{draft}\n\nKeep the facts, lose the AI tone, and rewrite this into one edited tweet.",
)

PROJECT_NAME_MAP = {
    "aave": "Aave",
    "arbitrum": "Arbitrum",
    "binance": "Binance",
    "circle": "Circle",
    "coinbase": "Coinbase",
    "Dune": "Dune",
    "ethena_labs": "Ethena",
    "graphprotocol": "The Graph",
    "HyperliquidX": "Hyperliquid",
    "krakenfx": "Kraken",
    "Optimism": "Optimism",
    "solana": "Solana",
    "Uniswap": "Uniswap",
    "zksync": "ZKsync",
}

ANALYTICAL_TERMS = {
    "tvl",
    "volume",
    "market cap",
    "open interest",
    "oi",
    "revenue",
    "liquidity",
    "flows",
    "deposits",
    "users",
    "rwa",
    "treasuries",
    "restaking",
    "yield",
    "funding",
    "perps",
    "swaps",
    "stablecoin",
}

EDITORIAL_BLOCKLIST_PATTERNS = (
    r"\bintroducing\b",
    r"\bjoin us\b",
    r"\bregister\b",
    r"\brsvp\b",
    r"\btune in\b",
    r"\bwatch\b",
    r"\bcoming soon\b",
    r"\bthread\b",
    r"\bgiveaway\b",
    r"\bairdrop\b",
    r"\bwin\b",
    r"\bhappy points day\b",
    r"\bfinal reminder\b",
    r"\breminder:\b",
    r"\bby community request\b",
    r"\bby popular request\b",
    r"\byou can now\b",
    r"\busers can now\b",
    r"\blearn more\b",
    r"\bdetails below\b",
    r"\bwe're just getting started\b",
    r"\bwe are proud\b",
    r"\bearn up to\b",
    r"\bmember week\b",
    r"\bour time to shine\b",
    r"\bdear community\b",
)
ORGANIC_WORD_BLOCKLIST = {
    "another day",
    "coverage",
    "evolution",
    "exciting",
    "going live",
    "love you",
    "next evolution",
    "plans",
    "weekend",
    "official",
    "launch",
    "mainnet",
    "pink",
    "worthless",
    "retardio",
    "save the date",
    "summer of truth",
    "support",
    "thank you",
    "members",
    "rewarded",
    "rewards",
    "breakpoint",
    "remilio",
    "today",
    "tomorrow",
}

EMOJI_RE = re.compile("[\U0001F300-\U0001FAFF]")
HASHTAG_RE = re.compile(r"#[A-Za-z0-9_]{1,40}")
MENTION_RE = re.compile(r"@[A-Za-z0-9_]{1,20}")
URL_RE = re.compile(r"https?://\S+|t\.co/\S+")
NUMBER_RE = re.compile(r"[$€]?\d+(?:\.\d+)?(?:[KMBTkmbt]|%)?")


def normalize_text(text: str) -> str:
    """Collapse whitespace and strip links."""

    text = URL_RE.sub("", text)
    text = text.replace("&amp;", "&").replace("&gt;", ">").replace("&lt;", "<")
    text = " ".join(text.split())
    return text.strip()


def split_sentences(text: str) -> list[str]:
    """Split rough sentence boundaries without overfitting."""

    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()]


def has_emoji(text: str) -> bool:
    return bool(EMOJI_RE.search(text))


def mentions_count(text: str) -> int:
    return len(MENTION_RE.findall(text))


def contains_analytical_signal(text: str) -> bool:
    lowered = text.lower()
    return any(term in lowered for term in ANALYTICAL_TERMS)


def organic_score(text: str, content_type: str) -> int:
    """Rank organic tweets so the cleaner analytical examples win."""

    lowered = text.lower()
    score = 0

    if 95 <= len(text) <= 150:
        score += 3
    elif 85 <= len(text) <= 170:
        score += 2

    if content_type == "milestone":
        score += 3
    elif content_type == "technical_update":
        score += 2
    elif content_type == "general":
        score += 1

    if contains_analytical_signal(text):
        score += 3
    if len(split_sentences(text)) == 2:
        score += 1
    if mentions_count(text) == 0:
        score += 1
    if re.search(r"\d", text):
        score += 1
    if ":" not in text and "+" not in text:
        score += 1
    if not re.search(r"\b(today|tomorrow|tonight)\b", lowered):
        score += 1

    return score


def is_editorial_candidate(text: str, content_type: str) -> bool:
    """Strict editorial filter for organic examples."""

    lowered = text.lower()
    sentences = split_sentences(text)

    if not (85 <= len(text) <= 170):
        return False
    if len(sentences) > 2:
        return False
    if has_emoji(text):
        return False
    if HASHTAG_RE.search(text):
        return False
    if URL_RE.search(text):
        return False
    if any(symbol in text for symbol in ("*", "~", "⌛", "✨", "✅", "⚠️", "🏆", "⬇", "↓")):
        return False
    if "@PROJECT" in text or "$PROJECT" in text:
        return False
    if "👇" in text or "⬇️" in text or "→" in text:
        return False
    if "?" in text:
        return False
    if mentions_count(text) > 0:
        return False
    if content_type != "milestone":
        return False
    if not re.search(r"\d", text):
        return False
    if not contains_analytical_signal(text):
        return False
    if re.search(r"\b(we|our|you|your|us)\b", lowered):
        return False
    if any(word in lowered for word in ORGANIC_WORD_BLOCKLIST):
        return False
    if any(re.search(pattern, lowered) for pattern in EDITORIAL_BLOCKLIST_PATTERNS):
        return False
    if text.count(".") == 0 and text.count(",") == 0:
        return False
    if ":" in text and ("+" in text or re.search(r"\binclude[s]?\b", lowered)):
        return False
    if text.endswith(":"):
        return False
    return True


def bland_tail(text: str) -> str:
    """Return a deliberately generic closer for rewrite tasks."""

    lowered = text.lower()
    if any(term in lowered for term in ("tvl", "deposits", "liquidity")):
        return "This reflects continued liquidity growth."
    if any(term in lowered for term in ("price", "funding", "open interest", "oi")):
        return "This reflects continued market momentum."
    if any(term in lowered for term in ("market cap", "treasuries", "rwa")):
        return "This shows continued growth in the market."
    if any(term in lowered for term in ("users", "swaps", "volume", "revenue")):
        return "This shows the product is continuing to grow."
    return "This is a notable development for the project."


def make_generic_draft(text: str) -> str:
    """Turn a decent organic tweet into a noticeably blander rewrite input."""

    draft = normalize_text(text)
    replacements = (
        (r"\bjust crossed\b", "has reached"),
        (r"\bcrossed\b", "has reached"),
        (r"\bpasses\b", "has moved past"),
        (r"\bpassed\b", "has moved past"),
        (r"\bprinted\b", "recorded"),
        (r"\balready\b", ""),
        (r"\bstill looks real\b", "shows continued growth"),
        (r"\bstands out\b", "is notable"),
        (r"\bthat kind of pace\b", "that trend"),
        (r"\bfeels like\b", "this suggests"),
        (r"\bstarting to print in price\b", "showing up in price action"),
        (r"\bnot noise anymore\b", "a notable milestone"),
        (r"\bjust where a lot of onchain liquidity clears\b", "an important venue for onchain liquidity"),
        (r"\bproduct-market fit\b", "growth"),
        (r"\bthe rwa bid still looks real\b", "this shows continued growth in the RWA market"),
        (r"\bserious venue now\b", "strong growth for the platform"),
    )
    for pattern, replacement in replacements:
        draft = re.sub(pattern, replacement, draft, flags=re.IGNORECASE)

    draft = re.sub(r"\s+", " ", draft).strip(" .")

    sentences = split_sentences(draft)
    if not sentences:
        sentences = [draft]

    if len(sentences) == 1:
        draft = f"{sentences[0]}. {bland_tail(draft)}"
    else:
        draft = f"{sentences[0]} {bland_tail(draft)}"

    draft = re.sub(r"\s+", " ", draft).strip()
    if draft == normalize_text(text):
        draft = f"{draft} {bland_tail(draft)}"
    return draft


def sharegpt_example(system_prompt: str, user_prompt: str, assistant_text: str, metadata: dict[str, Any]) -> dict[str, Any]:
    return {
        "conversations": [
            {"from": "system", "value": system_prompt},
            {"from": "human", "value": user_prompt},
            {"from": "gpt", "value": assistant_text},
        ],
        "metadata": metadata,
    }


def alpaca_example(system_prompt: str, user_prompt: str, assistant_text: str, metadata: dict[str, Any]) -> dict[str, Any]:
    return {
        "instruction": f"{system_prompt}\n\n{user_prompt}",
        "input": "",
        "output": assistant_text,
        "metadata": metadata,
    }


def completion_example(system_prompt: str, user_prompt: str, assistant_text: str, metadata: dict[str, Any]) -> dict[str, Any]:
    return {
        "prompt": f"<|system|>\n{system_prompt}\n<|user|>\n{user_prompt}\n<|assistant|>\n",
        "completion": assistant_text,
        "metadata": metadata,
    }


def format_project_name(handle: str) -> str:
    return PROJECT_NAME_MAP.get(handle, handle.lstrip("@"))


def load_seed_examples() -> list[dict[str, Any]]:
    return json.loads(SEED_PATH.read_text())


def load_organic_examples(limit: int = 48) -> list[dict[str, Any]]:
    """Load strict editorial organic examples from the existing corpus."""

    examples: list[dict[str, Any]] = []
    seen_texts: set[str] = set()

    for source_name in ("train.jsonl", "val.jsonl"):
        path = SOURCE_DIR / source_name
        for line in path.read_text().splitlines():
            record = json.loads(line)
            metadata = record.get("metadata", {})
            text = normalize_text(record["messages"][-1]["content"])
            content_type = metadata.get("content_type", "general")
            if not is_editorial_candidate(text, content_type):
                continue
            if text in seen_texts:
                continue

            examples.append(
                {
                    "text": text,
                    "project": format_project_name(metadata.get("source_handle", "Project")),
                    "category": metadata.get("category", "defi"),
                    "content_type": content_type,
                    "likes": metadata.get("likes", 0),
                    "source_handle": metadata.get("source_handle", ""),
                    "score": organic_score(text, content_type),
                }
            )
            seen_texts.add(text)

    examples.sort(key=lambda item: (item["score"], item["likes"]), reverse=True)
    return examples[:limit]


def build_seed_context(seed: dict[str, Any]) -> str:
    return normalize_text(seed["context"]).replace("\\n", "\n")


def seed_examples_to_tasks(seed: dict[str, Any]) -> list[dict[str, Any]]:
    """Build direct generation and rewrite tasks from one manual seed."""

    context = build_seed_context(seed)
    output = normalize_text(seed["output"])
    metadata_base = {
        "source": "manual_seed",
        "project": seed["project"],
        "topic": seed.get("topic"),
        "tone": seed.get("tone"),
        "seed_id": seed["id"],
    }

    tasks = []
    for idx, template in enumerate(GENERATE_PROMPT_VARIANTS):
        tasks.append(
            {
                "system": EDITORIAL_SYSTEM_PROMPT,
                "user": template.format(context=context),
                "assistant": output,
                "metadata": {**metadata_base, "task": "generate", "prompt_variant": idx},
            }
        )

    draft = seed.get("draft")
    if draft:
        for idx, template in enumerate(REWRITE_PROMPT_VARIANTS):
            tasks.append(
                {
                    "system": EDITORIAL_SYSTEM_PROMPT,
                    "user": template.format(context=context, draft=normalize_text(draft)),
                    "assistant": output,
                    "metadata": {**metadata_base, "task": "rewrite", "prompt_variant": idx},
                }
            )

    return tasks


def organic_example_to_task(example: dict[str, Any]) -> dict[str, Any]:
    """Build a rewrite task from one curated organic tweet."""

    context = "\n".join(
        [
            f"Project: {example['project']}",
            f"Category: {example['category']}",
            f"Content Type: {example['content_type'].replace('_', ' ')}",
            f"Source Facts: {example['text']}",
        ]
    )
    draft = make_generic_draft(example["text"])
    user_prompt = REWRITE_PROMPT_VARIANTS[example["score"] % len(REWRITE_PROMPT_VARIANTS)].format(
        context=context,
        draft=draft,
    )
    return {
        "system": EDITORIAL_SYSTEM_PROMPT,
        "user": user_prompt,
        "assistant": example["text"],
        "metadata": {
            "source": "organic_rewrite",
            "task": "rewrite",
            "project": example["project"],
            "topic": example["content_type"],
            "source_handle": example["source_handle"],
            "score": example["score"],
        },
    }


def split_examples(examples: list[dict[str, Any]], val_ratio: float = 0.12, seed: int = 42) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split deterministically while keeping manual seeds represented in train."""

    rng = random.Random(seed)
    manual = [item for item in examples if item["metadata"]["source"] == "manual_seed"]
    organic = [item for item in examples if item["metadata"]["source"] != "manual_seed"]

    rng.shuffle(manual)
    rng.shuffle(organic)

    manual_val = max(2, int(len(manual) * val_ratio)) if manual else 0
    organic_val = max(8, int(len(organic) * val_ratio)) if organic else 0

    val = manual[:manual_val] + organic[:organic_val]
    train = manual[manual_val:] + organic[organic_val:]
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def convert_tasks(tasks: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    sharegpt = []
    alpaca = []
    completion = []
    for task in tasks:
        sharegpt.append(sharegpt_example(task["system"], task["user"], task["assistant"], task["metadata"]))
        alpaca.append(alpaca_example(task["system"], task["user"], task["assistant"], task["metadata"]))
        completion.append(completion_example(task["system"], task["user"], task["assistant"], task["metadata"]))
    return sharegpt, alpaca, completion


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def summarize(tasks: list[dict[str, Any]]) -> dict[str, Any]:
    source_counts = Counter(task["metadata"]["source"] for task in tasks)
    task_counts = Counter(task["metadata"]["task"] for task in tasks)
    project_counts = Counter(task["metadata"].get("project", "unknown") for task in tasks)
    return {
        "total_examples": len(tasks),
        "sources": dict(source_counts),
        "tasks": dict(task_counts),
        "top_projects": dict(project_counts.most_common(12)),
    }


def build_dataset() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    seed_tasks = []
    for seed in load_seed_examples():
        seed_tasks.extend(seed_examples_to_tasks(seed))

    organic_examples = load_organic_examples()
    organic_tasks = [organic_example_to_task(example) for example in organic_examples]

    all_tasks = seed_tasks + organic_tasks
    return split_examples(all_tasks)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_tasks, val_tasks = build_dataset()
    train_summary = summarize(train_tasks)
    val_summary = summarize(val_tasks)

    train_sharegpt, train_alpaca, train_completion = convert_tasks(train_tasks)
    val_sharegpt, val_alpaca, val_completion = convert_tasks(val_tasks)

    write_json(OUTPUT_DIR / "train_sharegpt.json", train_sharegpt)
    write_json(OUTPUT_DIR / "val_sharegpt.json", val_sharegpt)
    write_json(OUTPUT_DIR / "train_alpaca.json", train_alpaca)
    write_json(OUTPUT_DIR / "val_alpaca.json", val_alpaca)
    write_jsonl(OUTPUT_DIR / "train_alpaca.jsonl", train_alpaca)
    write_jsonl(OUTPUT_DIR / "val_alpaca.jsonl", val_alpaca)
    write_jsonl(OUTPUT_DIR / "train_completion.jsonl", train_completion)
    write_jsonl(OUTPUT_DIR / "val_completion.jsonl", val_completion)
    write_json(
        OUTPUT_DIR / "dataset_summary.json",
        {
            "train": train_summary,
            "val": val_summary,
        },
    )

    print("Editorial fine-tune dataset built.")
    print(f"Train examples: {train_summary['total_examples']}")
    print(f"Val examples: {val_summary['total_examples']}")
    print(f"Train source mix: {train_summary['sources']}")
    print(f"Train task mix: {train_summary['tasks']}")
    print("\nSample training example:")
    print(json.dumps(train_sharegpt[0], ensure_ascii=False, indent=2)[:1400])


if __name__ == "__main__":
    main()
