from datetime import datetime

from src.generation.tweet_pipeline import GeneratedTweet, TweetTone, TweetTopic
from src.ops.launch import (
    build_review_record,
    feedback_records_to_examples,
    serialize_tweet,
    split_train_val,
    summarize_preflight,
)


def _tweet() -> GeneratedTweet:
    return GeneratedTweet(
        text="Aave now has $1.23B in TVL. That base is up 2.5% in 24h. For a $10.5B asset, that is still real size coming back into the market right now.",
        project="Aave",
        topic=TweetTopic.TVL_UPDATE,
        tone=TweetTone.ANALYTICAL,
        context_summary="Project: Aave",
        context_full="Project: Aave\nTVL: $1.23B\n24h Change: up 2.5%\nMarket Cap: $10.5B",
        warnings=[],
        ai_score=0.21,
        ai_passed=True,
        quality_passed=True,
        quality={"passed": True, "style_penalty": 0.0},
        generated_at=datetime(2026, 4, 5, 12, 0, 0),
    )


def test_serialize_tweet_includes_trace_fields() -> None:
    payload = serialize_tweet(_tweet(), include_trace=True)

    assert payload["project"] == "Aave"
    assert payload["context_full"].startswith("Project: Aave")
    assert payload["quality"]["style_penalty"] == 0.0


def test_build_review_record_defaults_to_pending_review() -> None:
    record = build_review_record(_tweet(), record_id="aave_1")

    assert record["id"] == "aave_1"
    assert record["status"] == "pending_review"
    assert record["selected_text"] == record["text"]


def test_feedback_records_to_examples_uses_edited_text_and_filters_rejected() -> None:
    reviewed = [
        {
            "id": "edited_case",
            "project": "Aave",
            "topic": "tvl_update",
            "tone": "analytical",
            "status": "edited",
            "context_full": "Project: Aave\nTVL: $1.23B",
            "selected_text": "draft",
            "edited_text": "edited final",
            "quality_passed": True,
            "ai_score": 0.22,
        },
        {
            "id": "rejected_case",
            "project": "Aave",
            "topic": "tvl_update",
            "tone": "analytical",
            "status": "rejected",
            "context_full": "Project: Aave\nTVL: $1.23B",
            "selected_text": "bad draft",
        },
    ]

    rows = feedback_records_to_examples(reviewed)

    assert len(rows) == 1
    assert rows[0]["messages"][-1]["content"] == "edited final"
    assert rows[0]["metadata"]["status"] == "edited"


def test_split_train_val_keeps_rows_in_both_sets_when_possible() -> None:
    rows = [{"id": str(i)} for i in range(6)]

    train, val = split_train_val(rows, val_ratio=0.2)

    assert train
    assert val
    assert len(train) + len(val) == 6


def test_summarize_preflight_flags_threshold_failures() -> None:
    summary = summarize_preflight(
        pytest_exit_code=0,
        benchmark_summary={
            "total": 4,
            "passed": 2,
            "results": [
                {"ai_score": 0.2},
                {"ai_score": 0.4},
                {"ai_score": 0.3},
                {"ai_score": 0.5},
            ],
        },
        min_pass_rate=0.75,
        max_avg_ai_score=0.3,
    )

    assert summary["ready"] is False
    assert summary["checks"]["benchmark_pass_rate_ok"] is False
    assert summary["checks"]["benchmark_ai_ok"] is False

