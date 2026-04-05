"""Tests for TCR/Pinecone feature extraction (App 1 Scale 3)."""

import torch

from apps.app1_classifier.tcr_features import (
    TCR_FEATURE_DIM,
    extract_tcr_features_mock,
)


def test_mock_features_shape():
    clones = [
        {"TRB_cdr3": "CASSLAPGATNEKLFF", "clone_size": 5, "cd8_subset": "CD8ACTIV"},
        {"TRB_cdr3": "CASSLQGATEAFF", "clone_size": 3, "cd8_subset": "CD8EXH"},
    ]
    feats = extract_tcr_features_mock(clones)
    assert feats.shape == (TCR_FEATURE_DIM,)
    assert feats.dtype == torch.float32


def test_mock_features_empty():
    feats = extract_tcr_features_mock([])
    assert feats.shape == (TCR_FEATURE_DIM,)
    assert feats.sum().item() == 0.0


def test_mock_features_n_clones():
    clones = [
        {"TRB_cdr3": "AAA", "clone_size": 2, "cd8_subset": "CD8EXP"},
        {"TRB_cdr3": "BBB", "clone_size": 4, "cd8_subset": "CD8EXP"},
        {"TRB_cdr3": "CCC", "clone_size": 6, "cd8_subset": "CD8RM"},
    ]
    feats = extract_tcr_features_mock(clones)
    # First feature is n_expanded_clones
    assert feats[0].item() == 3.0


def test_mock_features_phenotype_fractions():
    clones = [
        {"TRB_cdr3": "AAA", "clone_size": 2, "cd8_subset": "CD8ACTIV"},
        {"TRB_cdr3": "BBB", "clone_size": 3, "cd8_subset": "CD8ACTIV"},
        {"TRB_cdr3": "CCC", "clone_size": 4, "cd8_subset": "CD8EXH"},
        {"TRB_cdr3": "DDD", "clone_size": 1, "cd8_subset": "CD8RM"},
    ]
    feats = extract_tcr_features_mock(clones)
    # frac_phenotype_cd8activ should be 2/4 = 0.5 (index 7)
    assert abs(feats[7].item() - 0.5) < 0.01
    # frac_phenotype_cd8exh should be 1/4 = 0.25 (index 8)
    assert abs(feats[8].item() - 0.25) < 0.01


def test_mock_features_clone_size_stats():
    clones = [
        {"TRB_cdr3": "AAA", "clone_size": 2, "cd8_subset": "CD8EXP"},
        {"TRB_cdr3": "BBB", "clone_size": 8, "cd8_subset": "CD8EXP"},
    ]
    feats = extract_tcr_features_mock(clones)
    # total_clone_size = 10 (index 12)
    assert feats[12].item() == 10.0
    # mean_clone_size = 5 (index 13)
    assert feats[13].item() == 5.0
    # max_clone_size = 8 (index 14)
    assert feats[14].item() == 8.0


def test_mock_features_deterministic():
    clones = [{"TRB_cdr3": "CASSLAPGATNEKLFF", "clone_size": 5, "cd8_subset": "CD8ACTIV"}]
    feats1 = extract_tcr_features_mock(clones)
    feats2 = extract_tcr_features_mock(clones)
    assert torch.allclose(feats1, feats2)
