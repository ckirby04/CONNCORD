"""Tests for corpus indexing and search."""

from apps.app4_rag.build_corpus import build_corpus_from_mock, chunk_text
from apps.app4_rag.index_corpus import CorpusIndex


def test_mock_corpus_has_chunks():
    chunks = build_corpus_from_mock()
    assert len(chunks) >= 10


def test_chunk_text_short():
    text = "This is a short text that should not be chunked."
    chunks = chunk_text(text, chunk_size=512)
    assert len(chunks) == 1
    assert chunks[0] == text


def test_chunk_text_long():
    words = ["word"] * 1000
    text = " ".join(words)
    chunks = chunk_text(text, chunk_size=100, overlap=20)
    assert len(chunks) > 1
    # Each chunk should have roughly 100 words
    for chunk in chunks[:-1]:
        assert len(chunk.split()) <= 101


def test_index_build_and_search():
    chunks = build_corpus_from_mock()
    idx = CorpusIndex()
    idx.build(chunks, use_tfidf_fallback=True)

    results = idx.search("belatacept mTOR resistance", top_k=3)
    assert len(results) == 3
    # Each result is (chunk, score) tuple
    for chunk, score in results:
        assert hasattr(chunk, "text")
        assert isinstance(score, float)


def test_index_search_relevance():
    chunks = build_corpus_from_mock()
    idx = CorpusIndex()
    idx.build(chunks, use_tfidf_fallback=True)

    # Search for belatacept-specific content
    results = idx.search("belatacept CD28 costimulation blockade", top_k=3)
    top_chunk = results[0][0]
    # Top result should mention belatacept
    assert "belatacept" in top_chunk.text.lower() or "cd28" in top_chunk.text.lower()
