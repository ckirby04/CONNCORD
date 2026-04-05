"""Tests for the Rejection Classifier (App 1)."""

import torch
import numpy as np
import anndata as ad

from apps.app1_classifier.cell_level_model import CellLevelEncoder, SampleLevelAggregator
from apps.app1_classifier.pathway_model import compute_pathway_scores, PATHWAY_GENE_SETS
from apps.app1_classifier.tcr_features import extract_tcr_features_mock, TCR_FEATURE_DIM
from apps.app1_classifier.fusion import (
    AsymmetricTverskyLoss,
    RejectionClassifier,
    RejectionClassifierTrainer,
    BANFF_CLASSES,
)
from apps.app1_classifier.data_prep import prepare_sample, prepare_dataset
from apps.app1_classifier.schemas import RejectionPrediction
from tests.fixtures.conftest import create_synthetic_adata


def test_cell_level_encoder():
    encoder = CellLevelEncoder(n_genes=100, embedding_dim=64)
    x = torch.randn(10, 100)
    out = encoder(x)
    assert out.shape == (10, 64)


def test_sample_level_aggregator():
    agg = SampleLevelAggregator(embedding_dim=64)
    embeddings = torch.randn(10, 64)
    biopsy_emb, attn = agg(embeddings)
    assert biopsy_emb.shape == (64,)
    assert attn.shape == (10, 1)
    assert torch.allclose(attn.sum(), torch.tensor(1.0), atol=1e-5)


def test_asymmetric_tversky_loss():
    loss_fn = AsymmetricTverskyLoss(alpha=0.7, beta=0.3)
    pred = torch.tensor([2.0, -2.0, 2.0])
    target = torch.tensor([1.0, 0.0, 1.0])
    loss = loss_fn(pred, target)
    assert loss.item() >= 0.0
    assert loss.item() <= 1.0


def test_tversky_loss_penalizes_fn():
    """With alpha > beta, FN penalty should dominate the loss gradient."""
    loss_fn = AsymmetricTverskyLoss(alpha=0.7, beta=0.3)

    # Mixed predictions with some FN
    pred_with_fn = torch.tensor([2.0, -2.0, -2.0])  # misses 2 positives
    target = torch.tensor([1.0, 1.0, 1.0])
    loss_fn_heavy = loss_fn(pred_with_fn, target)

    # Mixed predictions with some FP
    pred_with_fp = torch.tensor([2.0, 2.0, 2.0])  # all correct
    loss_correct = loss_fn(pred_with_fp, target)

    # Predictions with FN should have higher loss than correct predictions
    assert loss_fn_heavy.item() > loss_correct.item()


def test_pathway_scores():
    adata = create_synthetic_adata(patient_id="TXP-001")
    scores = compute_pathway_scores(adata)
    assert len(scores) == 1  # one sample
    assert "cytotoxicity" in scores.columns or "mtor_activation" in scores.columns


def test_tcr_features_mock():
    clones = [
        {"TRB_cdr3": "CASSLAPGATNEKLFF", "clone_size": 5, "cd8_subset": "CD8ACTIV"},
        {"TRB_cdr3": "CASSLQGATEAFF", "clone_size": 3, "cd8_subset": "CD8EXH"},
    ]
    feats = extract_tcr_features_mock(clones)
    assert feats.shape == (TCR_FEATURE_DIM,)
    assert feats[0].item() == 2.0  # n_expanded_clones


def test_tcr_features_mock_empty():
    feats = extract_tcr_features_mock([])
    assert feats.shape == (TCR_FEATURE_DIM,)
    assert feats.sum().item() == 0.0


def test_prepare_sample():
    adata = create_synthetic_adata(patient_id="TXP-001")
    sample = prepare_sample(adata, "SAMPLE-001", pathway_dim=30, tcr_dim=50)
    assert sample["cell_expr"].shape == (50, 100)
    assert sample["pathway_scores"].shape == (30,)
    assert sample["tcr_feats"].shape == (50,)
    assert "rejection_label" in sample
    assert "banff_label" in sample


def test_rejection_classifier_forward():
    model = RejectionClassifier(n_genes=100, pathway_dim=30, tcr_dim=50)
    cells = torch.randn(20, 100)
    pathway = torch.randn(30)
    tcr = torch.randn(50)
    out = model(cells, pathway, tcr)
    assert "rejection_logit" in out
    assert "banff_logits" in out
    assert out["banff_logits"].shape == (len(BANFF_CLASSES),)


def test_trainer_train_and_predict():
    adatas = [
        create_synthetic_adata(patient_id="TXP-001", sample_id="S1", rng_seed=42),
        create_synthetic_adata(patient_id="TXP-002", sample_id="S2", rng_seed=43),
    ]
    combined = ad.concat(adatas, join="outer")
    combined.obs_names_make_unique()

    dataset = prepare_dataset(combined, pathway_dim=30, tcr_dim=50)
    n_genes = dataset[0]["cell_expr"].shape[1]

    trainer = RejectionClassifierTrainer(n_genes=n_genes, pathway_dim=30, tcr_dim=50)

    # Train 3 epochs
    for _ in range(3):
        for sample in dataset:
            trainer.train_step(
                cell_expr=sample["cell_expr"],
                pathway_scores=sample["pathway_scores"],
                tcr_feats=sample["tcr_feats"],
                rejection_label=sample["rejection_label"],
                banff_label=sample["banff_label"],
                response_label=sample["response_label"],
            )

    # Predict
    pred = trainer.predict(
        dataset[0]["cell_expr"],
        dataset[0]["pathway_scores"],
        dataset[0]["tcr_feats"],
    )
    assert 0 <= pred["rejection_probability"] <= 1
    assert pred["banff_class_predicted"] in BANFF_CLASSES
    assert pred["recommended_action"] in ("routine_followup", "repeat_in_2wk", "for_cause_biopsy")


def test_rejection_prediction_schema():
    pred = RejectionPrediction(
        sample_id="S1",
        rejection_probability=0.85,
        rejection_predicted=True,
        banff_class_predicted="1A",
        banff_class_probabilities={"1A": 0.6, "none": 0.1},
        treatment_response_predicted="first_line",
        confidence_score=0.45,
        recommended_action="for_cause_biopsy",
    )
    assert pred.flag_for_expert_review is True  # confidence < 0.7
    assert pred.sample_source == "biopsy"  # default


def test_rejection_prediction_high_confidence():
    pred = RejectionPrediction(
        sample_id="S2",
        rejection_probability=0.1,
        rejection_predicted=False,
        banff_class_predicted="none",
        banff_class_probabilities={"none": 0.9},
        treatment_response_predicted="first_line",
        confidence_score=0.9,
        recommended_action="routine_followup",
    )
    assert pred.flag_for_expert_review is False
