"""Tests for the Clonotype Expansion Detector (App 2)."""

import numpy as np

from apps.app2_clonotype.features import (
    build_all_features,
    build_clone_df,
    compute_charge,
    compute_hydrophobicity,
    frequency_features,
    sequence_features,
)
from apps.app2_clonotype.detector import ClonotypExpansionDetector, CDR3Autoencoder
from apps.app2_clonotype.alloreactivity import AlloreactivityPredictor
from apps.app2_clonotype.schemas import ClonotypePrediction
from tests.fixtures.conftest import create_synthetic_adata


def test_compute_charge():
    assert compute_charge("RRR") > 0  # positive
    assert compute_charge("DDD") < 0  # negative
    assert compute_charge("AAA") == 0  # neutral
    assert compute_charge("") == 0


def test_compute_hydrophobicity():
    assert compute_hydrophobicity("III") > 0  # hydrophobic
    assert compute_hydrophobicity("RRR") < 0  # hydrophilic
    assert compute_hydrophobicity("") == 0


def test_build_clone_df():
    adata = create_synthetic_adata(patient_id="TXP-001")
    clone_df = build_clone_df(adata)
    assert len(clone_df) == 5  # 5 clonotypes in fixture
    assert "TRB_cdr3" in clone_df.columns
    assert "is_expanded" in clone_df.columns


def test_frequency_features():
    adata = create_synthetic_adata(patient_id="TXP-001")
    clone_df = build_clone_df(adata)
    freq = frequency_features(clone_df)
    assert "clone_size" in freq.columns
    assert "log_clone_size" in freq.columns
    assert freq["clone_frequency"].sum() <= 1.0 + 1e-6


def test_build_all_features():
    adata = create_synthetic_adata(patient_id="TXP-001")
    clone_df, freq, seq, expr = build_all_features(adata)
    assert len(clone_df) == len(freq) == len(seq) == len(expr)
    assert len(clone_df) > 0


def test_detector_fit_predict():
    adata = create_synthetic_adata(patient_id="TXP-001")
    clone_df, freq, seq, expr = build_all_features(adata)

    detector = ClonotypExpansionDetector()
    labels = clone_df["is_expanded"].astype(int)
    detector.fit(freq, seq, expr, labels=labels, ae_epochs=10)

    preds = detector.predict(freq, seq, expr)
    assert len(preds) == len(clone_df)

    for p in preds:
        assert 0.0 <= p["expansion_score"] <= 1.0
        assert p["confidence"] in ("high", "moderate", "borderline")
        assert "frequency_anomaly" in p["component_scores"]


def test_detector_expanded_scores_higher():
    adata = create_synthetic_adata(patient_id="TXP-001")
    clone_df, freq, seq, expr = build_all_features(adata)

    detector = ClonotypExpansionDetector()
    labels = clone_df["is_expanded"].astype(int)
    detector.fit(freq, seq, expr, labels=labels, ae_epochs=10)
    preds = detector.predict(freq, seq, expr)

    expanded_scores = [p["expansion_score"] for p, e in zip(preds, labels) if e == 1]
    unexpanded_scores = [p["expansion_score"] for p, e in zip(preds, labels) if e == 0]

    # Expanded clones should have higher mean score
    assert np.mean(expanded_scores) > np.mean(unexpanded_scores)


def test_detector_unsupervised():
    """Test detector without labels (RF skipped)."""
    adata = create_synthetic_adata(patient_id="TXP-001")
    clone_df, freq, seq, expr = build_all_features(adata)

    detector = ClonotypExpansionDetector()
    detector.fit(freq, seq, expr, labels=None, ae_epochs=10)

    preds = detector.predict(freq, seq, expr)
    assert len(preds) == len(clone_df)


def test_alloreactivity_predictor():
    adata = create_synthetic_adata(patient_id="TXP-001")
    clone_df = build_clone_df(adata)

    allo = AlloreactivityPredictor()
    metrics = allo.fit(clone_df)
    assert "loo_accuracy" in metrics
    assert metrics["n_positives"] == 5

    probs = allo.predict(clone_df)
    assert len(probs) == len(clone_df)
    assert all(0 <= p <= 1 for p in probs)


def test_clonotype_prediction_schema():
    pred = ClonotypePrediction(
        clone_id="clonotype_1",
        TRA_cdr3="CAVSDLEPNSSASKIIF",
        TRB_cdr3="CASSLAPGATNEKLFF",
        clone_size=8,
        expansion_score=0.85,
        is_expanded_predicted=True,
        confidence="high",
        alloreactivity_probability=0.72,
        phenotype_cluster="CD8EXP",
    )
    assert pred.expansion_score == 0.85
    assert pred.is_expanded_predicted is True


def test_cdr3_autoencoder():
    """Test autoencoder forward pass."""
    ae = CDR3Autoencoder(input_dim=20, latent_dim=8)
    import torch
    x = torch.randn(5, 20)
    recon, z = ae(x)
    assert recon.shape == (5, 20)
    assert z.shape == (5, 8)
