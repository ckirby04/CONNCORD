"""
FastAPI router for the Rejection Classifier (App 1).
"""

from fastapi import APIRouter, HTTPException

from apps.app1_classifier.schemas import RejectionPrediction
from apps.app1_classifier.data_prep import prepare_sample
from apps.app1_classifier.fusion import RejectionClassifierTrainer

router = APIRouter(tags=["classifier"])

_trainer: RejectionClassifierTrainer | None = None


@router.post("/predict", response_model=RejectionPrediction)
def predict_rejection(patient_id: str = "TXP-001", use_mock: bool = True):
    """
    Run rejection classifier on a sample.
    Trains on the fly with mock data (will use pre-trained models in production).
    """
    global _trainer

    try:
        if use_mock:
            from tests.fixtures.conftest import create_synthetic_adata
            adata = create_synthetic_adata(patient_id=patient_id)
        else:
            raise HTTPException(status_code=501, detail="Real data mode not implemented")

        sample_id = adata.obs["sample_id"].iloc[0]
        sample = prepare_sample(adata, sample_id, pathway_dim=30, interaction_dim=50)

        n_genes = sample["cell_expr"].shape[1]

        # Train on the fly (in production, load pre-trained checkpoint)
        if _trainer is None:
            _trainer = RejectionClassifierTrainer(
                n_genes=n_genes, pathway_dim=30, interaction_dim=50
            )
            # Quick training on this sample (POC only)
            for _ in range(10):
                _trainer.train_step(
                    cell_expr=sample["cell_expr"],
                    pathway_scores=sample["pathway_scores"],
                    interaction_feats=sample["interaction_feats"],
                    rejection_label=sample["rejection_label"],
                    banff_label=sample["banff_label"],
                    response_label=sample["response_label"],
                )

        pred = _trainer.predict(
            sample["cell_expr"],
            sample["pathway_scores"],
            sample["interaction_feats"],
        )

        return RejectionPrediction(
            sample_id=sample_id,
            rejection_probability=pred["rejection_probability"],
            rejection_predicted=pred["rejection_predicted"],
            banff_class_predicted=pred["banff_class_predicted"],
            banff_class_probabilities=pred["banff_class_probabilities"],
            treatment_response_predicted=pred["treatment_response_predicted"],
            confidence_score=pred["confidence_score"],
            attention_weights=pred["attention_weights_top10"],
            recommended_action=pred["recommended_action"],
        )

    except (ValueError, KeyError) as e:
        raise HTTPException(status_code=422, detail=str(e))
