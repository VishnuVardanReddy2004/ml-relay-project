import pytest
from app.chunking import create_chunks


def test_create_chunks_with_overlap():
    words = [f"word{i}" for i in range(600)]

    documents = [{
        "paper": "test_paper",
        "page": 1,
        "text": " ".join(words)
    }]

    chunks = create_chunks(
        documents,
        chunk_size=250,
        overlap=50
    )

    assert len(chunks) == 3
    assert chunks[0]["word_count"] == 250
    assert chunks[1]["word_count"] == 250
    assert chunks[2]["word_count"] == 200

    # Verify the 50-word overlap.
    assert chunks[0]["text"].split()[-50:] == (
        chunks[1]["text"].split()[:50]
    )


def test_chunk_metadata():
    documents = [{
        "paper": "attention",
        "page": 5,
        "text": "one two three four five"
    }]

    chunks = create_chunks(documents)

    assert chunks[0]["paper"] == "attention"
    assert chunks[0]["page"] == 5
    assert chunks[0]["word_count"] == 5
    assert chunks[0]["chunk_id"] == "attention_5_1"


def test_empty_document():
    documents = [{
        "paper": "test",
        "page": 1,
        "text": ""
    }]

    assert create_chunks(documents) == []


def test_invalid_chunk_size():
    with pytest.raises(ValueError):
        create_chunks([], chunk_size=0)


def test_invalid_overlap():
    with pytest.raises(ValueError):
        create_chunks([], chunk_size=100, overlap=100)
