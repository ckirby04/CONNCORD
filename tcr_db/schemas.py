"""
Pydantic schemas for the TCR Similarity Database.
These define the data contract for TCR records stored in Pinecone
and the results returned from similarity queries.
"""

import re
from typing import Optional

from pydantic import BaseModel, Field, field_validator


# Valid amino acid characters
_AA_PATTERN = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]+$")


class TCRRecord(BaseModel):
    """A single TCR clone record to be stored in Pinecone."""

    # Identity
    patient_id: str
    clone_id: str
    TRA_cdr3: str = ""
    TRB_cdr3: str = Field(..., min_length=5)
    TRB_v_gene: str = ""
    TRB_j_gene: str = ""

    # HLA context (alloreactivity is HLA-restricted)
    hla_a: str = ""
    hla_b: str = ""
    hla_dr: str = ""
    n_hla_mismatches: int = 0

    # Clinical context
    is_regimen: str = ""
    rejection_type: str = ""
    banff_class: str = ""
    treatment_response: str = ""

    # Ground truth
    alloreactivity_confirmed: bool = False
    alloreactivity_method: Optional[str] = None
    alloreactivity_probability: Optional[float] = None

    # Phenotype at time of collection
    cd8_subset: str = ""
    clone_size: int = 0
    post_transplant_day: int = 0

    @field_validator("TRB_cdr3")
    @classmethod
    def validate_cdr3(cls, v: str) -> str:
        if not _AA_PATTERN.match(v):
            raise ValueError(f"TRB_cdr3 must contain only amino acid characters, got: {v!r}")
        return v


class SimilarityResult(BaseModel):
    """A single result from a Pinecone similarity query."""

    clone_id: str
    TRB_cdr3: str
    similarity_score: float = Field(ge=0.0)
    alloreactivity_confirmed: bool = False
    alloreactivity_probability: Optional[float] = None
    rejection_type: str = ""
    treatment_response: str = ""
    is_regimen: str = ""
    cd8_subset: str = ""


class AlloreactivityEstimate(BaseModel):
    """Estimated alloreactivity for a query CDR3 sequence based on database neighbors."""

    alloreactivity_probability: Optional[float] = None
    confidence: str = "insufficient_data"
    n_supporting_clones: int = 0
    top_match_similarity: Optional[float] = None
    top_match_cdr3: Optional[str] = None
