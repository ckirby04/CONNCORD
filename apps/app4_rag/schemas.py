"""
Pydantic schemas for the RAG Immunosuppression Advisor (App 4).
These are API contracts — do not change field names without updating all consumers.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Literal, Optional

from pydantic import BaseModel, Field, model_validator


@dataclass
class LiteratureChunk:
    paper_id: str
    title: str
    year: int
    journal: str
    section: str
    text: str
    topic_tags: List[str] = field(default_factory=list)


class DrugAssessment(BaseModel):
    drug: str
    current_regimen: bool
    sensitivity_markers_present: List[str] = Field(default_factory=list)
    resistance_markers_present: List[str] = Field(default_factory=list)
    recommendation: Literal["continue", "switch_to", "add", "reduce", "avoid"]
    evidence_citations: List[str] = Field(default_factory=list)
    confidence: Literal["high", "moderate", "low"]


class RiskFlag(BaseModel):
    flag: str
    supporting_genes: List[str] = Field(default_factory=list)
    clinical_implication: str


class ISReport(BaseModel):
    patient_id: str
    generated_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    is_regimen_current: str
    cd8exp_dominant_phenotype: Literal["activated", "exhausted", "resident_memory", "mixed"]
    drug_assessments: List[DrugAssessment]
    primary_recommendation: str
    risk_flags: List[RiskFlag] = Field(default_factory=list)
    comparator_cohorts: List[str] = Field(default_factory=list)
    confidence_overall: Literal["high", "moderate", "low"]
    limitations: str
    flag_for_expert_review: bool = False

    @model_validator(mode="after")
    def check_confidence_flag(self):
        """Flag for expert review when confidence is low."""
        if self.confidence_overall == "low":
            self.flag_for_expert_review = True
        return self
