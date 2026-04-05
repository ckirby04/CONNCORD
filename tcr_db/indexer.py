"""
Pinecone index management for the TCR Similarity Database.

Handles creating the index, upserting TCR vectors with metadata,
and batch operations. Every confirmed alloreactive CDR3 sequence
gets stored here — the database grows with every patient processed.
"""

import logging
import os
import threading
import time
from typing import Dict, List

from tcr_db.embedder import CDR3Embedder
from tcr_db.schemas import TCRRecord

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_pc = None
_index = None


def _get_index():
    """Connect to Pinecone and return the index (thread-safe). Creates it if needed."""
    global _pc, _index
    if _index is not None:
        return _index
    with _lock:
        if _index is not None:
            return _index

        from pinecone import Pinecone, ServerlessSpec

        api_key = os.environ.get("PINECONE_API_KEY")
        if not api_key:
            raise RuntimeError("PINECONE_API_KEY environment variable not set")

        index_name = os.environ.get("PINECONE_INDEX_NAME", "alloscan-tcr-db")
        _pc = Pinecone(api_key=api_key)

        # Create index if it doesn't exist
        existing = [idx.name for idx in _pc.list_indexes()]
        if index_name not in existing:
            _pc.create_index(
                name=index_name,
                dimension=320,  # ESM-2 8M embedding dimension
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region="us-east-1"),
            )
            # Wait for index to be ready
            for _ in range(30):
                desc = _pc.describe_index(index_name)
                if desc.status.get("ready", False):
                    break
                time.sleep(1)

        _index = _pc.Index(index_name)
    return _index


def _build_metadata(record: TCRRecord) -> Dict:
    """Build Pinecone metadata dict from a TCRRecord.

    Uses explicit sentinel values to preserve None semantics:
    - alloreactivity_probability: stored as -1.0 when not assessed (None)
    - alloreactivity_method: stored as "" when not assessed (None)
    """
    return {
        "patient_id": record.patient_id,
        "clone_id": record.clone_id,
        "TRA_cdr3": record.TRA_cdr3,
        "TRB_cdr3": record.TRB_cdr3,
        "TRB_v_gene": record.TRB_v_gene,
        "TRB_j_gene": record.TRB_j_gene,
        "hla_a": record.hla_a,
        "hla_b": record.hla_b,
        "hla_dr": record.hla_dr,
        "n_hla_mismatches": record.n_hla_mismatches,
        "is_regimen": record.is_regimen,
        "rejection_type": record.rejection_type,
        "banff_class": record.banff_class,
        "treatment_response": record.treatment_response,
        "alloreactivity_confirmed": record.alloreactivity_confirmed,
        "alloreactivity_method": record.alloreactivity_method if record.alloreactivity_method is not None else "",
        "alloreactivity_probability": record.alloreactivity_probability if record.alloreactivity_probability is not None else -1.0,
        "cd8_subset": record.cd8_subset,
        "clone_size": record.clone_size,
        "post_transplant_day": record.post_transplant_day,
    }


def _make_vector_id(record: TCRRecord) -> str:
    """Build a unique Pinecone vector ID using :: separator to avoid collisions."""
    return f"{record.patient_id}::{record.clone_id}"


class PineconeIndexer:
    """Manages upserting TCR records to Pinecone."""

    def __init__(self):
        self.index = _get_index()
        self.embedder = CDR3Embedder()

    def upsert_tcr(self, record: TCRRecord) -> None:
        """
        Embed and store a single TCR record in Pinecone.
        Called automatically after each new patient is processed.
        """
        embedding = self.embedder.embed(record.TRB_cdr3)
        vector = {
            "id": _make_vector_id(record),
            "values": embedding,
            "metadata": _build_metadata(record),
        }
        self.index.upsert(vectors=[vector])

    def upsert_batch(self, records: List[TCRRecord], batch_size: int = 100) -> int:
        """
        Batch upsert multiple TCR records. Returns count of records upserted.
        """
        if not records:
            return 0

        embeddings = self.embedder.embed_batch([r.TRB_cdr3 for r in records])
        count = 0

        for i in range(0, len(records), batch_size):
            batch_records = records[i : i + batch_size]
            batch_embeddings = embeddings[i : i + batch_size]

            vectors = [
                {
                    "id": _make_vector_id(record),
                    "values": embedding,
                    "metadata": _build_metadata(record),
                }
                for record, embedding in zip(batch_records, batch_embeddings)
            ]

            self.index.upsert(vectors=vectors)
            count += len(vectors)

        return count
