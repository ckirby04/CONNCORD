"""
Pydantic schemas for the Rejection Classifier (App 1).
"""

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field, model_validator


class RejectionPrediction(BaseModel):
    sample_id: str
    sample_source: Literal["biopsy", "urine"] = "biopsy"
    rejection_probability: float = Field(ge=0.0, le=1.0)
    rejection_predicted: bool
    banff_class_predicted: Literal["1A", "1B", "2A", "2B", "3", "borderline", "none"]
    banff_class_probabilities: Dict[str, float]
    treatment_response_predicted: Literal["first_line", "escalation_required", "refractory"]
    confidence_score: float = Field(ge=0.0, le=1.0)
    flag_for_expert_review: bool = False
    n_expanded_clones_detected: int = 0
    dominant_cd8_phenotype: str = ""
    mtor_activation_score: float = 0.0
    fkbp1a_expression_score: float = 0.0
    top_alloreactive_clones: List[Dict] = Field(default_factory=list)
    key_pathway_activations: List[str] = Field(default_factory=list)
    attention_top_cells: List[str] = Field(default_factory=list)
    attention_weights: Dict[str, float] = Field(default_factory=dict)
    key_features: List[str] = Field(default_factory=list)
    recommended_action: Literal["routine_followup", "repeat_in_2wk", "for_cause_biopsy"]
    urine_cd8rm_caveat: Optional[str] = None

    @model_validator(mode="after")
    def check_confidence_flag(self):
        if self.confidence_score < 0.7:
            self.flag_for_expert_review = True
        return self
