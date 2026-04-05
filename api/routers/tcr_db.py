"""
FastAPI router for the TCR Similarity Database (Pinecone).
"""

from typing import Optional

from fastapi import APIRouter, HTTPException, Query

from tcr_db.schemas import AlloreactivityEstimate, SimilarityResult, TCRRecord

router = APIRouter(tags=["tcr_db"])


@router.post("/upsert")
def upsert_tcr(record: TCRRecord):
    """Add a confirmed TCR clone to the Pinecone database."""
    try:
        from tcr_db.indexer import PineconeIndexer

        indexer = PineconeIndexer()
        indexer.upsert_tcr(record)
        return {"status": "ok", "id": f"{record.patient_id}_{record.clone_id}"}
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))


@router.get("/query", response_model=list[SimilarityResult])
def query_similar(
    cdr3: str = Query(..., description="CDR3 amino acid sequence"),
    top_k: int = Query(20, ge=1, le=100),
    hla_dr: Optional[str] = Query(None, description="HLA-DR allele filter"),
    is_regimen: Optional[str] = Query(None),
    confirmed_only: bool = Query(False),
):
    """Query similar TCRs by CDR3 sequence."""
    try:
        from tcr_db.query import query_similar_tcrs

        hla_filter = {"hla_dr": hla_dr} if hla_dr else None
        return query_similar_tcrs(
            cdr3_sequence=cdr3,
            top_k=top_k,
            hla_filter=hla_filter,
            is_regimen=is_regimen,
            confirmed_only=confirmed_only,
        )
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))


@router.get("/alloreactivity", response_model=AlloreactivityEstimate)
def estimate_alloreactivity_endpoint(
    cdr3: str = Query(..., description="CDR3 amino acid sequence"),
    hla_dr: Optional[str] = Query(None, description="HLA-DR allele for context"),
):
    """Estimate alloreactivity probability for a CDR3 sequence from database evidence."""
    try:
        from tcr_db.query import estimate_alloreactivity

        hla_context = {"hla_dr": hla_dr} if hla_dr else None
        return estimate_alloreactivity(cdr3_sequence=cdr3, hla_context=hla_context)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
