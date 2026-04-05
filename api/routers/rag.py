"""
FastAPI router for the RAG Immunosuppression Advisor (App 4).
"""

import json
from pathlib import Path

from fastapi import APIRouter, HTTPException

from api.schemas.rag import RAGReportRequest, RAGReportResponse, RAGSignatureRequest
from apps.app4_rag.rag_engine import RAGEngine

router = APIRouter(tags=["rag"])

# Singleton engine (initialized on first request)
_engine: RAGEngine | None = None


def _get_engine(use_mock: bool = True) -> RAGEngine:
    global _engine
    if _engine is None or _engine.use_mock != use_mock:
        _engine = RAGEngine(use_mock=use_mock)
    return _engine


@router.post("/report", response_model=RAGReportResponse)
def generate_report(request: RAGReportRequest):
    """
    Generate an IS recommendation report for a patient.

    In mock mode, uses synthetic fixture data and mock literature corpus.
    """
    try:
        engine = _get_engine(use_mock=request.use_mock)

        if request.use_mock:
            from tests.fixtures.conftest import create_synthetic_adata

            adata = create_synthetic_adata(patient_id=request.patient_id)
        else:
            raise HTTPException(
                status_code=501,
                detail="Real data mode not yet implemented. Use use_mock=true.",
            )

        report = engine.generate_report_from_adata(
            adata, request.patient_id, top_k=request.top_k
        )

        return RAGReportResponse(
            report=report,
            retrieval_count=request.top_k,
            mock_mode=request.use_mock,
        )

    except (ValueError, KeyError) as e:
        raise HTTPException(status_code=422, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))


@router.post("/report/from-signature", response_model=RAGReportResponse)
def generate_report_from_signature(request: RAGSignatureRequest):
    """
    Generate an IS recommendation report from a pre-extracted gene signature.
    Useful for demos and testing without AnnData dependencies.
    """
    try:
        engine = _get_engine(use_mock=True)
        report = engine.generate_report(request.signature, top_k=request.top_k)

        return RAGReportResponse(
            report=report,
            retrieval_count=request.top_k,
            mock_mode=True,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/drug-map")
def get_drug_map():
    """Return the drug-gene target mapping."""
    path = Path("data/drug_targets/drug_gene_map.json")
    if not path.exists():
        raise HTTPException(status_code=404, detail="Drug map not found")
    return json.loads(path.read_text(encoding="utf-8"))
