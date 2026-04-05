from datetime import datetime, timezone

from src.reply_guy.models import ReplyCandidate
from src.reply_guy.qa import ReplyQA


def _candidate() -> ReplyCandidate:
    return ReplyCandidate(
        tweet_id="123",
        author_username="someone",
        tweet_text="EigenLayer update: restaking is live.",
        tweet_url="https://x.com/someone/status/123",
        created_at=datetime.now(timezone.utc),
    )


def test_reply_qa_sets_ai_and_safety_fields() -> None:
    qa = ReplyQA()
    result = qa.check("I think the key tradeoff here is composability vs. simplicity over time.", _candidate())

    assert result.ai_score is not None
    assert isinstance(result.ai_passed, bool)
    assert isinstance(result.safety_passed, bool)


def test_reply_qa_blocks_unsafe_content_via_rules() -> None:
    qa = ReplyQA(min_length=10)  # keep test string short-ish
    result = qa.check("This is shit and it will rug people.", _candidate())

    assert result.safety_passed is False
    assert result.passed is False
    assert result.safety_category is not None
