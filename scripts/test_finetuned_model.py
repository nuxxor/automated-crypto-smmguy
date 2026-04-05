#!/usr/bin/env python3
"""
Test fine-tuned Qwen2.5-32B model with 15 sample outputs.
English crypto tweets with non-Latin detection and regeneration.
"""

import json
from pathlib import Path
from unsloth import FastLanguageModel

PROJECT_ROOT = Path(__file__).parent.parent
ADAPTER_PATH = str(PROJECT_ROOT / "models" / "smm-qwen32b-lora" / "final")
MAX_REGENERATION_ATTEMPTS = 3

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


def has_non_latin_content(text: str, threshold: float = 0.10) -> bool:
    """Check if text has significant non-Latin content (Chinese, Arabic, etc.)."""
    return get_non_latin_ratio(text) > threshold


# Test prompts - diverse crypto topics (English)
TEST_PROMPTS = [
    # EigenLayer/EigenCloud
    {"topic": "eigenlayer", "context": "EigenCloud just hit $18B TVL with 31 AVS protocols"},
    {"topic": "eigenlayer", "context": "Restaking narrative is heating up, EigenLayer leads"},

    # Ethereum
    {"topic": "ethereum", "context": "ETH broke $4000, institutional flows increasing"},
    {"topic": "ethereum", "context": "Vitalik proposed EIP for blob space optimization"},

    # DeFi
    {"topic": "defi", "context": "Aave v4 launching with cross-chain liquidity"},
    {"topic": "defi", "context": "Uniswap hits $2T cumulative volume milestone"},

    # L2s
    {"topic": "arbitrum", "context": "Arbitrum STIP 2.0 passed, 100M ARB allocated"},
    {"topic": "base", "context": "Base TVL hits $10B, surpassing Optimism"},

    # Bitcoin
    {"topic": "bitcoin", "context": "Bitcoin ETF inflows hit record $1B daily"},
    {"topic": "bitcoin", "context": "Ordinals activity resurging with Runes launch"},

    # AI + Crypto
    {"topic": "ai_crypto", "context": "AI agent tokens pumping, Virtuals leading"},
    {"topic": "ai_crypto", "context": "Bittensor TAO hits ATH on decentralized AI hype"},

    # Memecoins
    {"topic": "meme", "context": "Solana memecoins seeing 100x pumps daily"},

    # Market
    {"topic": "market", "context": "Altseason starting, BTC dominance dropping"},
    {"topic": "macro", "context": "Fed signals rate cuts, risk assets rallying"},
]

# Number guard added to prevent hallucination
NUMBER_GUARD = "CRITICAL: Only include specific numbers if they are provided in the context. Never invent statistics."

def format_prompt(topic: str, context: str) -> str:
    """Format input for the fine-tuned model - ENGLISH with number guard."""
    return f"""<|im_start|>system
You are an expert crypto Twitter content creator. Write engaging, viral tweets about cryptocurrency and blockchain topics.
{NUMBER_GUARD}
<|im_end|>
<|im_start|>user
Topic: {topic}
Context: {context}

Write a viral crypto tweet based on this information. Make it engaging, informative, and Twitter-worthy. Write in English only.
<|im_end|>
<|im_start|>assistant
"""


def generate_tweet(model, tokenizer, topic: str, context: str) -> tuple[str, int]:
    """Generate tweet with non-Latin detection and regeneration."""
    prompt = format_prompt(topic, context)

    for attempt in range(MAX_REGENERATION_ATTEMPTS):
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        # Vary temperature slightly on retries
        temp = 0.7 + (attempt * 0.1)

        outputs = model.generate(
            **inputs,
            max_new_tokens=150,
            temperature=temp,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )

        generated = tokenizer.decode(outputs[0], skip_special_tokens=False)

        if "<|im_start|>assistant" in generated:
            response = generated.split("<|im_start|>assistant")[-1]
            response = response.split("<|im_end|>")[0].strip()
        else:
            response = generated[len(prompt):].strip()

        # Check for non-Latin content
        if not has_non_latin_content(response):
            return response, attempt + 1

        print(f"     [REGEN] Non-Latin detected (attempt {attempt + 1}), regenerating...")

    # Return last attempt if all failed
    return response, MAX_REGENERATION_ATTEMPTS


def main():
    print("=" * 70)
    print("Fine-tuned Model Test - Qwen2.5-32B + LoRA (ENGLISH)")
    print("With non-Latin detection and regeneration")
    print("=" * 70)

    print("\n[1] Loading model...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=ADAPTER_PATH,
        max_seq_length=512,
        dtype=None,
        load_in_4bit=True,
    )
    FastLanguageModel.for_inference(model)
    print("    Model loaded!")

    print(f"\n[2] Generating {len(TEST_PROMPTS)} sample tweets...\n")
    print("-" * 70)

    results = []
    regeneration_stats = {"total": 0, "regenerated": 0}

    for i, prompt_data in enumerate(TEST_PROMPTS, 1):
        topic = prompt_data["topic"]
        context = prompt_data["context"]

        response, attempts = generate_tweet(model, tokenizer, topic, context)

        regeneration_stats["total"] += 1
        if attempts > 1:
            regeneration_stats["regenerated"] += 1

        # Check final non-Latin ratio for reporting
        non_latin_ratio = get_non_latin_ratio(response)
        status = "" if non_latin_ratio < 0.10 else f" [NON-LATIN: {non_latin_ratio:.0%}]"

        print(f"[{i:02d}] {topic.upper()}{status}")
        print(f"     Context: {context}")
        print(f"     Tweet: {response[:280]}")
        if attempts > 1:
            print(f"     (Generated after {attempts} attempts)")
        print("-" * 70)

        results.append({
            "topic": topic,
            "context": context,
            "generated_tweet": response,
            "attempts": attempts,
            "non_latin_ratio": non_latin_ratio,
        })

    output_file = PROJECT_ROOT / "data" / "model_test_outputs_en.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n[3] Results saved to: {output_file}")
    print(f"\n[4] Regeneration stats:")
    print(f"    Total: {regeneration_stats['total']}")
    print(f"    Regenerated: {regeneration_stats['regenerated']}")
    print(f"    Success rate: {(regeneration_stats['total'] - regeneration_stats['regenerated']) / regeneration_stats['total'] * 100:.0f}%")


if __name__ == "__main__":
    main()
