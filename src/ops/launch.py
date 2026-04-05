from __future__ import annotations

from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Any

from src.generation.tweet_pipeline import GeneratedTweet


def _enum_value(value: Any) -> Any:
    return value.value if hasattr(value, "value") else value


def serialize_tweet(tweet: GeneratedTweet, *, include_trace: bool = False) -> dict[str, Any]:
    """Convert a generated tweet to a stable export shape."""

    payload: dict[str, Any] = {
        "text": tweet.text,
        "project": tweet.project,
        "topic": _enum_value(tweet.topic),
        "tone": _enum_value(tweet.tone),
        "char_count": tweet.char_count,
        "has_non_latin": tweet.has_non_latin,
        "regeneration_attempts": tweet.regeneration_attempts,
        "warnings": list(getattr(tweet, "warnings", [])),
        "sources": list(getattr(tweet, "sources", [])),
        "quality_passed": getattr(tweet, "quality_passed", True),
        "ai_score": getattr(tweet, "ai_score", None),
        "ai_passed": getattr(tweet, "ai_passed", None),
        "ai_signals": dict(getattr(tweet, "ai_signals", {})),
        "safety": dict(getattr(tweet, "safety", {})),
        "generated_at": tweet.generated_at.isoformat(),
        "context_summary": getattr(tweet, "context_summary", ""),
    }
    if include_trace:
        payload["context_full"] = getattr(tweet, "context_full", "") or getattr(tweet, "context_summary", "")
        payload["quality"] = dict(getattr(tweet, "quality", {}))
    return payload


def build_review_record(
    tweet: GeneratedTweet,
    *,
    record_id: str | None = None,
    created_at: str | None = None,
) -> dict[str, Any]:
    """Build a human-review queue entry from a generated tweet."""

    payload = serialize_tweet(tweet, include_trace=True)
    payload.update(
        {
            "id": record_id or f"{tweet.project.lower().replace(' ', '_')}_{_enum_value(tweet.topic)}",
            "status": "pending_review",
            "selected_text": tweet.text,
            "edited_text": None,
            "review_notes": None,
            "reviewed_at": None,
            "created_at": created_at or datetime.now(UTC).isoformat(),
        }
    )
    return payload


def review_records_to_markdown(records: Iterable[dict[str, Any]]) -> str:
    """Render queue items into a compact markdown review sheet."""

    lines = ["# Tweet Review Queue", ""]
    for index, record in enumerate(records, 1):
        lines.extend(
            [
                f"## {index}. {record['project']} · {record['topic']}",
                "",
                f"- Status: `{record.get('status', 'pending_review')}`",
                f"- Chars: `{record.get('char_count')}`",
                f"- Quality Passed: `{record.get('quality_passed')}`",
                f"- AI Score: `{record.get('ai_score')}`",
                "",
                "```text",
                record["text"],
                "```",
                "",
                "Context:",
                "```text",
                record.get("context_full") or record.get("context_summary", ""),
                "```",
                "",
            ]
        )
    return "\n".join(lines).rstrip() + "\n"


def normalize_review_status(status: str | None) -> str:
    normalized = (status or "").strip().lower()
    if normalized in {"approved", "approve"}:
        return "approved"
    if normalized in {"edited", "edit"}:
        return "edited"
    if normalized in {"rejected", "reject"}:
        return "rejected"
    if normalized in {"pending", "pending_review"}:
        return "pending_review"
    raise ValueError(f"Unsupported review status: {status}")


def feedback_records_to_examples(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert reviewed queue rows into finetune-friendly examples."""

    rows: list[dict[str, Any]] = []
    for record in records:
        status = normalize_review_status(record.get("status"))
        if status not in {"approved", "edited"}:
            continue

        context = (record.get("context_full") or record.get("context_summary") or "").strip()
        final_text = (record.get("edited_text") or record.get("selected_text") or record.get("text") or "").strip()
        if not context or not final_text:
            continue

        rows.append(
            {
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You write sharp, human-sounding crypto tweets from context. "
                            "Stay grounded in the context and sound edited, not generic."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Write one tweet from this context.\n\n{context}",
                    },
                    {
                        "role": "assistant",
                        "content": final_text,
                    },
                ],
                "metadata": {
                    "source": "review_feedback",
                    "project": record.get("project"),
                    "topic": record.get("topic"),
                    "tone": record.get("tone"),
                    "status": status,
                    "record_id": record.get("id"),
                    "ai_score": record.get("ai_score"),
                    "quality_passed": record.get("quality_passed"),
                },
            }
        )
    return rows


def split_train_val(rows: list[dict[str, Any]], *, val_ratio: float = 0.15) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically split feedback rows into train/val."""

    if not rows:
        return [], []
    if len(rows) == 1:
        return rows, []

    val_every = max(2, round(1 / max(0.01, min(val_ratio, 0.5))))
    train: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []
    for index, row in enumerate(rows, 1):
        if index % val_every == 0:
            val.append(row)
        else:
            train.append(row)
    if not train:
        train, val = rows[:-1], rows[-1:]
    return train, val


def summarize_preflight(
    *,
    pytest_exit_code: int | None,
    benchmark_summary: dict[str, Any],
    min_pass_rate: float,
    max_avg_ai_score: float | None,
) -> dict[str, Any]:
    """Summarize launch-readiness checks and decide pass/fail."""

    total = benchmark_summary.get("total", 0) or 0
    passed = benchmark_summary.get("passed", 0) or 0
    pass_rate = passed / total if total else 0.0
    ai_scores = [
        result.get("ai_score")
        for result in benchmark_summary.get("results", [])
        if result.get("ai_score") is not None
    ]
    avg_ai_score = (sum(ai_scores) / len(ai_scores)) if ai_scores else None

    checks = {
        "pytest_passed": pytest_exit_code in {None, 0},
        "benchmark_pass_rate_ok": pass_rate >= min_pass_rate,
        "benchmark_ai_ok": avg_ai_score is None or max_avg_ai_score is None or avg_ai_score <= max_avg_ai_score,
    }
    ready = all(checks.values())

    return {
        "ready": ready,
        "checks": checks,
        "pytest_exit_code": pytest_exit_code,
        "benchmark_total": total,
        "benchmark_passed": passed,
        "benchmark_pass_rate": round(pass_rate, 4),
        "benchmark_avg_ai_score": round(avg_ai_score, 4) if avg_ai_score is not None else None,
        "min_pass_rate": min_pass_rate,
        "max_avg_ai_score": max_avg_ai_score,
    }
