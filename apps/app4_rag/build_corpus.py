"""
Literature corpus construction for the RAG system.
Handles chunking, topic tagging, and serialization.
"""

import json
from dataclasses import asdict
from pathlib import Path
from typing import List

from apps.app4_rag.schemas import LiteratureChunk
from tests.fixtures.mock_literature import get_mock_chunks


# Valid topic tags
TOPIC_TAGS = [
    "drug_mechanism", "tacrolimus", "belatacept", "iscalimab", "everolimus", "sirolimus", "MMF",
    "mTOR_pathway", "FKBP1A", "calcineurin", "CD80_CD86", "CD40_CD40L", "IMPDH2",
    "rejection_ACR", "rejection_ABMR", "rejection_borderline",
    "CD8_exhaustion", "clonal_expansion", "resident_memory",
    "biomarker", "clinical_outcome", "treatment_response",
]


def build_corpus_from_mock() -> List[LiteratureChunk]:
    """Build corpus from hardcoded mock literature chunks."""
    return get_mock_chunks()


def chunk_text(
    text: str,
    chunk_size: int = 512,
    overlap: int = 64,
) -> List[str]:
    """
    Split text into overlapping chunks of approximately chunk_size tokens.
    Uses whitespace tokenization as a simple approximation.

    Parameters
    ----------
    text : str
        Input text to chunk.
    chunk_size : int
        Target tokens per chunk.
    overlap : int
        Overlap tokens between consecutive chunks.
    """
    words = text.split()
    if len(words) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start = end - overlap

    return chunks


def build_corpus_from_texts(
    papers: List[dict],
    chunk_size: int = 512,
    overlap: int = 64,
) -> List[LiteratureChunk]:
    """
    Build chunked corpus from a list of paper dicts.

    Parameters
    ----------
    papers : list of dict
        Each dict must have: paper_id, title, year, journal, section, text.
        Optionally: topic_tags.
    chunk_size : int
        Target tokens per chunk.
    overlap : int
        Overlap tokens.

    Returns
    -------
    List of LiteratureChunk objects.
    """
    chunks = []
    for paper in papers:
        text_chunks = chunk_text(paper["text"], chunk_size=chunk_size, overlap=overlap)
        for chunk_text_str in text_chunks:
            chunks.append(LiteratureChunk(
                paper_id=paper["paper_id"],
                title=paper["title"],
                year=paper["year"],
                journal=paper["journal"],
                section=paper.get("section", ""),
                text=chunk_text_str,
                topic_tags=paper.get("topic_tags", []),
            ))
    return chunks


def save_corpus(chunks: List[LiteratureChunk], path: Path) -> None:
    """Serialize corpus to JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = [asdict(c) for c in chunks]
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_corpus(path: Path) -> List[LiteratureChunk]:
    """Load corpus from JSON."""
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    return [LiteratureChunk(**d) for d in data]
