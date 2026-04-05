"""
FastAPI router for the Clonotype Expansion Detector (App 2).
"""

import logging

from fastapi import APIRouter, HTTPException

from apps.app2_clonotype.schemas import ExpansionDetectionResult, ClonotypePrediction
from apps.app2_clonotype.features import build_all_features, build_clone_df
from apps.app2_clonotype.detector import ClonotypExpansionDetector
from apps.app2_clonotype.alloreactivity import AlloreactivityPredictor

logger = logging.getLogger(__name__)

router = APIRouter(tags=["clonotype"])

_detector: ClonotypExpansionDetector | None = None
_allo_predictor: AlloreactivityPredictor | None = None


@router.post("/detect", response_model=ExpansionDetectionResult)
def detect_expansion(
    patient_id: str = "TXP-001",
    use_mock: bool = True,
    enrich_with_pinecone: bool = False,
):
    """
    Detect clonally expanded clonotypes in a sample.
    Trains on the fly with mock data (will use pre-trained models in production).
    Set enrich_with_pinecone=True to add database-backed alloreactivity evidence.
    """
    global _detector, _allo_predictor

    try:
        if use_mock:
            from tests.fixtures.conftest import create_synthetic_adata
            adata = create_synthetic_adata(patient_id=patient_id)
        else:
            raise HTTPException(status_code=501, detail="Real data mode not implemented")

        # Pinecone-enriched path
        if enrich_with_pinecone:
            from apps.app2_clonotype.enrichment import detect_and_enrich
            predictions = detect_and_enrich(adata, patient_id=patient_id)
            sample_id = adata.obs["sample_id"].iloc[0]
            return ExpansionDetectionResult(
                sample_id=sample_id,
                total_clonotypes=len(predictions),
                expanded_count=sum(1 for p in predictions if p.is_expanded_predicted),
                borderline_count=sum(1 for p in predictions if p.borderline_flag),
                predictions=predictions,
            )

        # Local-only detection path
        clone_df, freq, seq, expr = build_all_features(adata)
        if clone_df.empty:
            raise HTTPException(status_code=422, detail="No clonotypes found")

        # Fit detector (in production, would load pre-trained)
        _detector = ClonotypExpansionDetector()
        labels = clone_df["is_expanded"].astype(int)
        _detector.fit(freq, seq, expr, labels=labels, ae_epochs=20)
        preds = _detector.predict(freq, seq, expr)

        # Alloreactivity
        _allo_predictor = AlloreactivityPredictor()
        _allo_predictor.fit(clone_df)
        allo_probs = _allo_predictor.predict(clone_df)

        # Build predictions
        predictions = []
        for i, (_, row) in enumerate(clone_df.iterrows()):
            p = preds[i]
            predictions.append(ClonotypePrediction(
                clone_id=row["clone_id"],
                TRA_cdr3=str(row.get("TRA_cdr3", "")),
                TRB_cdr3=str(row.get("TRB_cdr3", "")),
                clone_size=int(row["clone_id_size"]),
                expansion_score=p["expansion_score"],
                is_expanded_predicted=p["is_expanded_predicted"],
                confidence=p["confidence"],
                alloreactivity_probability=float(allo_probs[i]),
                phenotype_cluster=str(row.get("cd8_subset", "unknown")),
                borderline_flag=p["borderline_flag"],
                component_scores=p["component_scores"],
                flag_for_expert_review=p["confidence"] == "borderline",
            ))

        sample_id = adata.obs["sample_id"].iloc[0]
        return ExpansionDetectionResult(
            sample_id=sample_id,
            total_clonotypes=len(predictions),
            expanded_count=sum(1 for p in predictions if p.is_expanded_predicted),
            borderline_count=sum(1 for p in predictions if p.borderline_flag),
            predictions=predictions,
        )

    except (ValueError, KeyError) as e:
        raise HTTPException(status_code=422, detail=str(e))
