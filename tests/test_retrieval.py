import numpy as np
import pytest

import app.retrieval as retrieval
from app.retrieval import RetrievalEngine


class FakeEmbeddingModel:
    def __init__(self, model_name):
        pass

    def encode(self, texts, **kwargs):
        vectors = []

        for text in texts:
            text = text.lower()
            if "cat" in text:
                vectors.append([1.0, 0.0])
            elif "dog" in text:
                vectors.append([0.0, 1.0])
            else:
                vectors.append([0.5, 0.5])

        return np.array(vectors, dtype=float)


@pytest.fixture
def engine(monkeypatch):
    monkeypatch.setattr(
        retrieval,
        "SentenceTransformer",
        FakeEmbeddingModel
    )

    chunks = [
        {
            "chunk_id": "paper_1_1",
            "paper": "paper",
            "page": 1,
            "text": "Cats are useful animals."
        },
        {
            "chunk_id": "paper_1_2",
            "paper": "paper",
            "page": 1,
            "text": "Cats are friendly pets."
        },
        {
            "chunk_id": "paper_2_1",
            "paper": "paper",
            "page": 2,
            "text": "Dogs are loyal animals."
        }
    ]

    return RetrievalEngine(chunks)


def test_tfidf_search_returns_results(engine):
    results = engine.search("cats", top_k=2, method="tfidf")

    assert len(results) == 2
    assert results[0]["method"] == "tfidf"
    assert results[0]["score"] >= results[1]["score"]


@pytest.mark.parametrize(
    "method",
    ["tfidf", "semantic", "hybrid", "two_stage"]
)
def test_all_retrieval_methods(engine, method):
    results = engine.search("cats", top_k=2, method=method)

    assert len(results) == 2
    assert all(item["method"] == method for item in results)


def test_unique_pages(engine):
    results = engine.search(
        "cats",
        top_k=3,
        method="tfidf",
        unique_pages=True
    )

    pages = [(item["paper"], item["page"]) for item in results]

    assert len(pages) == len(set(pages))


def test_empty_query_rejected(engine):
    with pytest.raises(ValueError):
        engine.search("   ")


def test_invalid_method_rejected(engine):
    with pytest.raises(ValueError):
        engine.search("cats", method="invalid")


def test_invalid_top_k_rejected(engine):
    with pytest.raises(ValueError):
        engine.search("cats", top_k=0)


def test_empty_chunks_rejected(monkeypatch):
    with pytest.raises(ValueError):
        RetrievalEngine([])


def test_evidence_gate(engine):
    results = engine.search("cats", top_k=2, method="tfidf")

    evidence = engine.evaluate_evidence(results, min_score=0.0)

    assert evidence["has_evidence"] is True


def test_empty_evidence(engine):
    evidence = engine.evaluate_evidence([], min_score=0.5)

    assert evidence["has_evidence"] is False


def test_diagnostics(engine):
    results = engine.search("cats", top_k=2, method="tfidf")
    diagnostics = engine.get_diagnostics(results)

    assert diagnostics["retrieved_count"] == 2
    assert diagnostics["highest_score"] >= 0
    assert "paper" in diagnostics["papers_found"]
