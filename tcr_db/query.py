"""
TCR similarity queries against the Pinecone database.

Provides nearest-neighbor search for CDR3 sequences and
alloreactivity estimation from database evidence.
"""

import logging
from typing import Dict, List, Optional

from tcr_db.schemas import AlloreactivityEstimate, SimilarityResult

logger = logging.getLogger(__name__)


def _parse_allo_probability(value) -> Optional[float]:
    """Convert Pinecone metadata alloreactivity_probability back to Optional[float].

    Sentinel value -1.0 means 'not assessed' (stored as -1.0 to preserve None semantics).
    """
    if value is None or value < 0:
        return None
    return float(value)


def query_similar_tcrs(
    cdr3_sequence: str,
    top_k: int = 20,
    hla_filter: Optional[Dict[str, str]] = None,
    is_regimen: Optional[str] = None,
    confirmed_only: bool = False,
) -> List[SimilarityResult]:
    """
    Find the most similar previously observed TCRs to a query CDR3 sequence.

    This answers: "Have we seen a clone like this before,
    and if so, was it alloreactive and how did treatment go?"

    Parameters
    ----------
    cdr3_sequence : str
        CDR3 amino acid sequence of the query clone.
    top_k : int
        Number of nearest neighbors to return.
    hla_filter : dict, optional
        HLA alleles to filter by. Supports 'hla_a', 'hla_b', 'hla_dr' keys.
    is_regimen : str, optional
        Filter to a specific IS drug.
    confirmed_only : bool
        If True, return only MLR-confirmed alloreactive clones.

    Returns
    -------
    List of SimilarityResult with similarity scores and metadata.

    Raises
    ------
    ValueError
        If cdr3_sequence is empty.
    """
    if not cdr3_sequence or not cdr3_sequence.strip():
        raise ValueError("cdr3_sequence must be a non-empty amino acid string")

    from tcr_db.embedder import CDR3Embedder
    from tcr_db.indexer import _get_index

    embedder = CDR3Embedder()
    query_vector = embedder.embed(cdr3_sequence)

    # Build metadata filter
    filter_dict = {}
    if confirmed_only:
        filter_dict["alloreactivity_confirmed"] = {"$eq": True}
    if is_regimen:
        filter_dict["is_regimen"] = {"$eq": is_regimen}
    if hla_filter:
        for key in ("hla_dr", "hla_a", "hla_b"):
            if hla_filter.get(key):
                filter_dict[key] = {"$eq": hla_filter[key]}

    index = _get_index()
    results = index.query(
        vector=query_vector,
        top_k=top_k,
        filter=filter_dict if filter_dict else None,
        include_metadata=True,
    )

    return [
        SimilarityResult(
            clone_id=match.metadata.get("clone_id", ""),
            TRB_cdr3=match.metadata.get("TRB_cdr3", ""),
            similarity_score=match.score,
            alloreactivity_confirmed=match.metadata.get("alloreactivity_confirmed", False),
            alloreactivity_probability=_parse_allo_probability(
                match.metadata.get("alloreactivity_probability")
            ),
            rejection_type=match.metadata.get("rejection_type", ""),
            treatment_response=match.metadata.get("treatment_response", ""),
            is_regimen=match.metadata.get("is_regimen", ""),
            cd8_subset=match.metadata.get("cd8_subset", ""),
        )
        for match in results.matches
    ]


def estimate_alloreactivity(
    cdr3_sequence: str,
    hla_context: Optional[Dict[str, str]] = None,
) -> AlloreactivityEstimate:
    """
    Estimate alloreactivity probability for a CDR3 sequence from database neighbors.

    This is the key function that replaces Jurkat 76 wet lab validation
    for new clones — using database evidence instead of bench experiments.

    Parameters
    ----------
    cdr3_sequence : str
        CDR3 amino acid sequence of the query clone.
    hla_context : dict, optional
        Patient HLA alleles for filtered search.

    Returns
    -------
    AlloreactivityEstimate with probability, confidence, and supporting evidence.
    """
    if not cdr3_sequence or not cdr3_sequence.strip():
        return AlloreactivityEstimate()

    neighbors = query_similar_tcrs(cdr3_sequence, top_k=10, hla_filter=hla_context)

    if not neighbors:
        return AlloreactivityEstimate()

    # Weight alloreactivity by similarity score
    confirmed_neighbors = [n for n in neighbors if n.alloreactivity_confirmed]

    total_weight = sum(n.similarity_score for n in neighbors)
    if total_weight <= 0:
        return AlloreactivityEstimate()

    weighted_score = sum(
        n.similarity_score * (1.0 if n.alloreactivity_confirmed else 0.0)
        for n in neighbors
    ) / total_weight

    n_evidence = len(confirmed_neighbors)
    if n_evidence >= 5:
        confidence = "high"
    elif n_evidence >= 2:
        confidence = "moderate"
    else:
        confidence = "low"

    return AlloreactivityEstimate(
        alloreactivity_probability=weighted_score,
        confidence=confidence,
        n_supporting_clones=n_evidence,
        top_match_similarity=neighbors[0].similarity_score,
        top_match_cdr3=neighbors[0].TRB_cdr3,
    )
