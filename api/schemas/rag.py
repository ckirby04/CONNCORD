"""
API request/response schemas for the RAG endpoint.
"""

from typing import Optional

from pydantic import BaseModel, Field

from apps.app4_rag.schemas import ISReport


class RAGReportRequest(BaseModel):
    patient_id: str
    use_mock: bool = Field(default=True, description="Use mock corpus and fixtures")
    top_k: int = Field(default=8, ge=1, le=20, description="Number of literature chunks to retrieve")


class RAGSignatureRequest(BaseModel):
    signature: dict = Field(description="Gene signature dict from extract_cd8exp_signature()")
    top_k: int = Field(default=8, ge=1, le=20)


class RAGReportResponse(BaseModel):
    report: ISReport
    retrieval_count: int
    mock_mode: bool
