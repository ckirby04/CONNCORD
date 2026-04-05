"""
Pydantic schemas for the Clonotype Expansion Detector (App 2).
These are API contracts — do not change field names without updating all consumers.
"""

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class ClonotypePrediction(BaseModel):
    clone_id: str
    TRA_cdr3: str
    TRB_cdr3: str
    clone_size: int
    expansion_score: float = Field(ge=0.0, le=1.0)
    is_expanded_predicted: bool
    confidence: Literal["high", "moderate", "low", "borderline"]
    alloreactivity_probability: float = Field(ge=0.0, le=1.0)
    phenotype_cluster: str
    borderline_flag: bool = False
    component_scores: Dict[str, float] = Field(default_factory=dict)
    flag_for_expert_review: bool = False
    alloreactivity_confidence: str = "insufficient_data"
    n_database_supporting_clones: int = 0
    top_database_match_cdr3: Optional[str] = None
    top_database_match_similarity: Optional[float] = None


class ExpansionDetectionResult(BaseModel):
    sample_id: str
    total_clonotypes: int
    expanded_count: int
    borderline_count: int
    predictions: List[ClonotypePrediction]
    model_version: str = "0.1.0"
