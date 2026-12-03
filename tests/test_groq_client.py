import pytest
from types import SimpleNamespace

from app.groq_client import (
    classify_error,
    validate_citations,
    generate_answer,
    is_citation_compliant,
)
from app.retrieval import RetrievalEngine


class FakeRateLimitError(Exception):
    status_code = 429


class FakeTimeoutError(Exception):
    pass


def test_rate_limit_error():
    error = FakeRateLimitError("Rate limit exceeded")
    assert classify_error(error) == "rate_limited"


def test_timeout_error():
    error = FakeTimeoutError("Request timed out")
    assert classify_error(error) == "timeout"


def test_general_error():
    error = ValueError("Unexpected problem")
    assert classify_error(error) == "error"


def test_valid_citation():
    answer = (
        "The Transformer uses attention "
        "[attention_is_all_you_need, p. 3]."
    )
    passages = [
        {"paper": "attention_is_all_you_need", "page": 3}
    ]

    result = validate_citations(answer, passages)

    assert result["has_citations"] is True
    assert result["all_citations_valid"] is True
    assert len(result["valid_citations"]) == 1


def test_invalid_citation():
    answer = (
        "The Transformer uses attention "
        "[attention_is_all_you_need, p. 9]."
    )
    passages = [
        {"paper": "attention_is_all_you_need", "page": 3}
    ]

    result = validate_citations(answer, passages)

    assert result["all_citations_valid"] is False
    assert len(result["invalid_citations"]) == 1


def test_missing_citation():
    answer = "The Transformer uses attention."
    passages = [
        {"paper": "attention_is_all_you_need", "page": 3}
    ]

    result = validate_citations(answer, passages)

    assert result["has_citations"] is False
    assert result["all_citations_valid"] is False


def test_paper_name_normalization():
    answer = (
        "Attention is important "
        "[Attention Is All You Need, p. 3]."
    )
    passages = [
        {"paper": "attention_is_all_you_need", "page": 3}
    ]

    result = validate_citations(answer, passages)

    assert result["all_citations_valid"] is True


def test_empty_passages_refuse_without_groq_call():

    class UnexpectedGroqCall:
        @property
        def chat(self):
            raise AssertionError(
                "Groq should not be called when retrieval is empty"
            )

    result = generate_answer(
        client=UnexpectedGroqCall(),
        question="What is self-attention?",
        passages=[],
    )

    assert result["status"] == "ok"
    assert "not contain enough information" in result["answer"]
    assert result["ttft_ms"] is None
    assert result["tokens_in"] == 0
    assert result["tokens_out"] == 0
    assert result["error"] is None


def test_generate_answer_reads_groq_namespaced_usage():
    class FakeStream:
        def __iter__(self):
            return iter([
                SimpleNamespace(
                    usage=None,
                    x_groq=SimpleNamespace(
                        usage={
                            "prompt_tokens": 12,
                            "completion_tokens": 4,
                        }
                    ),
                    choices=[],
                )
            ])

        def close(self):
            pass

    class FakeRawResponse:
        headers = {}

        def parse(self):
            return FakeStream()

    class FakeCreate:
        def create(self, **kwargs):
            return FakeRawResponse()

    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                with_raw_response=SimpleNamespace(create=FakeCreate().create)
            )
        )
    )

    result = generate_answer(
        client=client,
        question="What is self-attention?",
        passages=[
            {
                "paper": "attention_is_all_you_need",
                "page": 3,
                "text": "Self-attention relates sequence positions.",
            }
        ],
    )

    assert result["tokens_in"] == 12
    assert result["tokens_out"] == 4


def test_evidence_gate_accepts_score_above_threshold():
    engine = RetrievalEngine.__new__(RetrievalEngine)

    result = engine.evaluate_evidence(
        [{"score": 0.20}],
        min_score=0.1238,
    )

    assert result["has_evidence"] is True
    assert result["highest_score"] == 0.20


def test_evidence_gate_rejects_score_below_threshold():
    engine = RetrievalEngine.__new__(RetrievalEngine)

    result = engine.evaluate_evidence(
        [{"score": 0.10}],
        min_score=0.1238,
    )

    assert result["has_evidence"] is False
    assert result["highest_score"] == 0.10
    assert "below" in result["reason"]


def test_evidence_gate_rejects_empty_results():
    engine = RetrievalEngine.__new__(RetrievalEngine)

    result = engine.evaluate_evidence(
        [],
        min_score=0.1238,
    )

    assert result["has_evidence"] is False
    assert result["highest_score"] == 0.0
    assert "No passages" in result["reason"]


def test_citation_compliance_accepts_valid_citations():
    assert is_citation_compliant(
        {"all_citations_valid": True}
    ) is True


def test_citation_compliance_rejects_invalid_citations():
    assert is_citation_compliant(
        {"all_citations_valid": False}
    ) is False


def test_citation_compliance_rejects_missing_validation():
    assert is_citation_compliant(None) is False
