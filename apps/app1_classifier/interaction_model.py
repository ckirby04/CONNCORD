"""
Scale 3 — Cell-Cell Interaction Model for rejection classification.

Computes ligand-receptor interaction features between cell type pairs.
These interactions capture the intercellular signaling patterns that
characterize rejection (e.g., CD8 T cells attacking tubular epithelium).
"""

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


# Key alloimmune ligand-receptor interactions to track
ALLOIMMUNE_INTERACTIONS: Dict[str, List[Tuple[str, str]]] = {
    "CD8_to_tubular": [
        ("PRF1", "TNFRSF10A"),  # perforin-mediated killing
        ("GZMB", "CASP3"),       # granzyme B pathway (proxy)
        ("FASLG", "FAS"),        # Fas-mediated apoptosis
    ],
    "CD4_to_CD8": [
        ("IL2", "IL2RA"),        # IL-2 help signal
        ("IFNG", "IFNGR1"),      # IFN-gamma activation (proxy via STAT1)
    ],
    "macrophage_activation": [
        ("TNF", "TNFRSF1A"),     # TNF signaling
        ("IL1B", "IL1R1"),       # IL-1 signaling (proxy)
        ("CCL2", "CCR2"),        # monocyte recruitment (proxy)
    ],
    "B_cell_DSA": [
        ("CD40", "CD40LG"),      # T-B cell help
    ],
}

# Map cell types to their expected roles
CELL_TYPE_ROLES = {
    "CD8+ T cell": "effector",
    "CD4+ T cell": "helper",
    "NK cell": "effector",
    "B cell": "humoral",
    "Monocyte": "innate",
    "Dendritic cell": "antigen_presenting",
}


def compute_interaction_features(adata) -> pd.DataFrame:
    """
    Compute ligand-receptor interaction features per sample.

    For each interaction pair, estimates the co-expression potential
    by computing the product of mean ligand expression in source cells
    and mean receptor expression in target cells.

    Parameters
    ----------
    adata : AnnData
        Must have 'cell_type' and 'sample_id' in .obs.

    Returns
    -------
    DataFrame with one row per sample, one column per interaction feature.
    """
    samples = adata.obs["sample_id"].unique()
    records = []

    for sid in samples:
        sample_mask = adata.obs["sample_id"] == sid
        sample_adata = adata[sample_mask]
        features = _compute_sample_interactions(sample_adata)
        features["sample_id"] = sid
        records.append(features)

    df = pd.DataFrame(records).set_index("sample_id")
    return df.fillna(0.0)


def _compute_sample_interactions(adata) -> Dict[str, float]:
    """Compute interaction features for a single sample."""
    features = {}

    # Get cell type masks
    cell_types = {}
    if "cell_type" in adata.obs.columns:
        for ct in adata.obs["cell_type"].unique():
            cell_types[ct] = adata.obs["cell_type"] == ct

    # Compute interaction scores
    for interaction_name, lr_pairs in ALLOIMMUNE_INTERACTIONS.items():
        for ligand, receptor in lr_pairs:
            score = _lr_interaction_score(adata, ligand, receptor, cell_types, interaction_name)
            feature_name = f"{interaction_name}_{ligand}_{receptor}"
            features[feature_name] = score

    # Aggregate interaction scores per category
    for cat_name in ALLOIMMUNE_INTERACTIONS:
        cat_features = [v for k, v in features.items() if k.startswith(cat_name)]
        if cat_features:
            features[f"{cat_name}_mean"] = np.mean(cat_features)
            features[f"{cat_name}_max"] = np.max(cat_features)

    return features


def _lr_interaction_score(
    adata,
    ligand: str,
    receptor: str,
    cell_types: Dict[str, np.ndarray],
    interaction_name: str,
) -> float:
    """
    Compute a ligand-receptor interaction score.

    Score = mean(ligand in source cells) * mean(receptor in target cells)
    Source/target determined by the interaction category.
    """
    if ligand not in adata.var_names or receptor not in adata.var_names:
        return 0.0

    # Determine source and target cell types
    source_types, target_types = _get_source_target(interaction_name)

    # Get source cells
    source_mask = np.zeros(adata.n_obs, dtype=bool)
    for ct, mask in cell_types.items():
        if ct in source_types:
            source_mask |= mask.values if hasattr(mask, "values") else mask

    # Get target cells (all cells if no specific target)
    target_mask = np.zeros(adata.n_obs, dtype=bool)
    for ct, mask in cell_types.items():
        if ct in target_types:
            target_mask |= mask.values if hasattr(mask, "values") else mask

    if not source_mask.any() or not target_mask.any():
        return 0.0

    # Ligand expression in source
    lig_subset = adata[source_mask][:, ligand]
    lig_x = lig_subset.X
    if hasattr(lig_x, "toarray"):
        lig_x = lig_x.toarray()
    lig_mean = float(np.mean(lig_x))

    # Receptor expression in target
    rec_subset = adata[target_mask][:, receptor]
    rec_x = rec_subset.X
    if hasattr(rec_x, "toarray"):
        rec_x = rec_x.toarray()
    rec_mean = float(np.mean(rec_x))

    return lig_mean * rec_mean


def _get_source_target(interaction_name: str) -> Tuple[List[str], List[str]]:
    """Map interaction category to source and target cell types."""
    mapping = {
        "CD8_to_tubular": (["CD8+ T cell", "NK cell"], ["CD8+ T cell", "CD4+ T cell", "Monocyte"]),
        "CD4_to_CD8": (["CD4+ T cell"], ["CD8+ T cell"]),
        "macrophage_activation": (["Monocyte"], ["CD8+ T cell", "CD4+ T cell"]),
        "B_cell_DSA": (["B cell"], ["CD4+ T cell"]),
    }
    return mapping.get(interaction_name, (list(CELL_TYPE_ROLES.keys()), list(CELL_TYPE_ROLES.keys())))


def compute_interaction_features_tensor(adata) -> "torch.Tensor":
    """Compute interaction features and return as PyTorch tensor."""
    import torch
    df = compute_interaction_features(adata)
    return torch.FloatTensor(df.values)
