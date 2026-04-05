from scripts.build_editorial_finetune_dataset import (
    is_editorial_candidate,
    make_generic_draft,
    organic_example_to_task,
    seed_examples_to_tasks,
)


def test_is_editorial_candidate_accepts_clean_metric_tweet() -> None:
    text = "Aave protocol has generated $105 million in revenue so far in 2025. That’s already its highest annual total."
    assert is_editorial_candidate(text, "milestone") is True


def test_is_editorial_candidate_rejects_marketing_tweet() -> None:
    text = "Save the date - December 17. We’re unveiling the next evolution of Coinbase, live on X."
    assert is_editorial_candidate(text, "milestone") is False


def test_make_generic_draft_turns_crisp_tweet_into_bland_input() -> None:
    text = "Ondo at $3.5B while tokenized treasuries keep pulling in capital. The RWA bid still looks real."
    draft = make_generic_draft(text)

    assert draft != text
    assert "continued growth" in draft.lower() or "notable development" in draft.lower()


def test_seed_examples_to_tasks_builds_generate_and_rewrite_variants() -> None:
    seed = {
        "id": "ondo_rwa_bid",
        "project": "Ondo",
        "topic": "milestone",
        "tone": "neutral",
        "context": "Project: Ondo\nMarket Cap: $3.5B\nSignal: tokenized treasuries keep pulling in capital\nCategory: RWA",
        "draft": "Ondo is already at a $3.5B market cap as tokenized treasuries keep pulling in capital across the RWA market.",
        "output": "Ondo at $3.5B while tokenized treasuries keep pulling in capital. The RWA bid still looks real.",
    }

    tasks = seed_examples_to_tasks(seed)

    assert len(tasks) == 6
    assert {task["metadata"]["task"] for task in tasks} == {"generate", "rewrite"}


def test_organic_example_to_task_creates_rewrite_prompt() -> None:
    example = {
        "text": "Hyperliquid reached a new all-time high in 24h volume of >$8.5B. Open Interest also reached a new all-time high of >$3B.",
        "project": "Hyperliquid",
        "category": "defi",
        "content_type": "milestone",
        "likes": 100,
        "source_handle": "HyperliquidX",
        "score": 14,
    }

    task = organic_example_to_task(example)

    assert task["metadata"]["task"] == "rewrite"
    assert "Draft" in task["user"] or "Weak draft" in task["user"]
    assert task["assistant"] == example["text"]
