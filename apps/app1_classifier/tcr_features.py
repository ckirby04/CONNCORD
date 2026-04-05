"""
Scale 3 — TCR/Pinecone features for the rejection classifier.

Extracts a fixed 50-dimensional feature vector from expanded clonotypes
by querying the Pinecone TCR Similarity Database for alloreactivity
estimates and aggregating the results.
"""

from typing import Dict, List

import torch


# Feature names for the 50-dimensional TCR feature vector
TCR_FEATURE_NAMES = [
    "n_expanded_clones",
    "mean_alloreactivity_probability",
    "max_alloreactivity_probability",
    "n_high_confidence_alloreactive",
    "n_database_confirmed_matches",
    "mean_top_match_similarity",
    "max_top_match_similarity",
    "frac_phenotype_cd8activ",
    "frac_phenotype_cd8exh",
    "frac_phenotype_cd8rm",
    "frac_phenotype_cd8exp",
    "frac_phenotype_cd8prolif",
    "total_clone_size",
    "mean_clone_size",
    "max_clone_size",
]
# Pad to 50 features
TCR_FEATURE_DIM = 50


def extract_tcr_features(expanded_clones: List[Dict]) -> torch.Tensor:
    """
    Extract a 50-dimensional TCR feature vector from expanded clonotypes
    by querying the Pinecone database for alloreactivity evidence.

    Parameters
    ----------
    expanded_clones : list of dict
        Each dict should have at minimum: TRB_cdr3, clone_size, cd8_subset.
        Optional: hla_context dict for filtered queries.

    Returns
    -------
    torch.Tensor of shape (50,)
    """
    from tcr_db.query import estimate_alloreactivity

    features = _init_features()

    if not expanded_clones:
        return _features_to_tensor(features)

    features["n_expanded_clones"] = len(expanded_clones)

    allo_probs = []
    similarities = []

    for clone in expanded_clones:
        cdr3 = clone.get("TRB_cdr3", "")
        if not cdr3:
            continue

        hla_context = clone.get("hla_context")
        result = estimate_alloreactivity(cdr3, hla_context=hla_context)

        if result.alloreactivity_probability is not None:
            allo_probs.append(result.alloreactivity_probability)
            if result.alloreactivity_probability > 0.8:
                features["n_high_confidence_alloreactive"] += 1
            if result.alloreactivity_probability > 0.0 and result.n_supporting_clones > 0:
                features["n_database_confirmed_matches"] += 1

        if result.top_match_similarity is not None:
            similarities.append(result.top_match_similarity)

    if allo_probs:
        features["mean_alloreactivity_probability"] = sum(allo_probs) / len(allo_probs)
        features["max_alloreactivity_probability"] = max(allo_probs)
    if similarities:
        features["mean_top_match_similarity"] = sum(similarities) / len(similarities)
        features["max_top_match_similarity"] = max(similarities)

    _compute_phenotype_and_size_features(features, expanded_clones)

    return _features_to_tensor(features)


def extract_tcr_features_mock(expanded_clones: List[Dict]) -> torch.Tensor:
    """
    Mock version of TCR feature extraction for testing without Pinecone.
    Uses deterministic values derived from clone properties.

    Parameters
    ----------
    expanded_clones : list of dict
        Each dict should have: TRB_cdr3, clone_size, cd8_subset.

    Returns
    -------
    torch.Tensor of shape (50,)
    """
    features = _init_features()

    if not expanded_clones:
        return _features_to_tensor(features)

    features["n_expanded_clones"] = len(expanded_clones)

    # Mock alloreactivity: derive from CDR3 length as a proxy
    for clone in expanded_clones:
        cdr3 = clone.get("TRB_cdr3", "")
        cdr3_len = len(cdr3) if cdr3 else 0
        mock_prob = min(1.0, cdr3_len / 20.0)  # longer CDR3 → higher mock prob
        if mock_prob > 0.8:
            features["n_high_confidence_alloreactive"] += 1

    n = len(expanded_clones)
    features["mean_alloreactivity_probability"] = 0.5
    features["max_alloreactivity_probability"] = 0.8
    features["n_database_confirmed_matches"] = min(n, 3)
    features["mean_top_match_similarity"] = 0.7
    features["max_top_match_similarity"] = 0.9

    _compute_phenotype_and_size_features(features, expanded_clones)

    return _features_to_tensor(features)


def _init_features() -> Dict[str, float]:
    """Initialize all features to zero."""
    return {name: 0.0 for name in TCR_FEATURE_NAMES}


def _compute_phenotype_and_size_features(features: Dict[str, float], clones: List[Dict]) -> None:
    """Compute phenotype fractions and clone size stats in-place."""
    n = len(clones)
    if n == 0:
        return

    phenotype_counts = {}
    sizes = []
    for clone in clones:
        subset = clone.get("cd8_subset", "unknown").lower()
        phenotype_counts[subset] = phenotype_counts.get(subset, 0) + 1
        sizes.append(clone.get("clone_size", 1))

    features["frac_phenotype_cd8activ"] = phenotype_counts.get("cd8activ", 0) / n
    features["frac_phenotype_cd8exh"] = phenotype_counts.get("cd8exh", 0) / n
    features["frac_phenotype_cd8rm"] = phenotype_counts.get("cd8rm", 0) / n
    features["frac_phenotype_cd8exp"] = phenotype_counts.get("cd8exp", 0) / n
    features["frac_phenotype_cd8prolif"] = phenotype_counts.get("cd8prolif", 0) / n
    features["total_clone_size"] = sum(sizes)
    features["mean_clone_size"] = sum(sizes) / n
    features["max_clone_size"] = max(sizes)


def _features_to_tensor(features: Dict[str, float]) -> torch.Tensor:
    """Convert feature dict to a zero-padded tensor of TCR_FEATURE_DIM dimensions."""
    values = [features.get(name, 0.0) for name in TCR_FEATURE_NAMES]
    # Pad to target dimension
    while len(values) < TCR_FEATURE_DIM:
        values.append(0.0)
    return torch.tensor(values[:TCR_FEATURE_DIM], dtype=torch.float32)
