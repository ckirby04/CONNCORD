"""
Cell type and CD8+ T cell subset annotation using canonical marker genes.
"""

from typing import Dict, List

import numpy as np

# Canonical marker genes for broad cell types
CELL_TYPE_MARKERS: Dict[str, List[str]] = {
    "CD8+ T cell": ["CD8A", "CD8B"],
    "CD4+ T cell": ["CD4"],
    "Treg": ["CD4", "FOXP3"],
    "NK cell": ["GNLY", "NKG7"],
    "B cell": ["CD19", "MS4A1"],
    "Monocyte": ["CD14", "LYZ"],
    "Dendritic cell": ["CLEC9A", "CLEC4C"],
}

# CD8+ T cell subset markers (9 clusters from JCI Figure 3)
CD8_SUBSET_MARKERS: Dict[str, Dict[str, List[str]]] = {
    "CD8ACTIV": {
        "high": ["PRF1", "GZMB", "IFNG", "HLA-DRA"],
        "low": [],
    },
    "CD8EXP": {
        "high": ["GZMB"],
        "low": [],
        "requires_expansion": True,
    },
    "CD8EXH": {
        "high": ["TOX", "PDCD1", "HAVCR2", "LAG3", "TIGIT"],
        "low": ["PRF1", "GZMB"],
    },
    "CD8RM": {
        "high": ["ITGAE", "CXCR6"],
        "low": [],
    },
    "CD8NAIVE": {
        "high": ["CCR7", "SELL", "LEF1"],
        "low": ["GZMB", "PRF1"],
    },
    "CD8CM": {
        "high": ["CCR7"],
        "low": ["GZMB"],
    },
    "CD8PROLIF": {
        "high": ["MKI67", "TOP2A"],
        "low": [],
    },
    "CD8IEL": {
        "high": ["ITGAE"],
        "low": ["CCR7"],
    },
    "CD8REG": {
        "high": [],
        "low": [],
    },
}


def _safe_mean_expression(adata, cell_mask, gene: str) -> float:
    """Compute mean expression of a gene for masked cells, safely handling sparse matrices."""
    if gene not in adata.var_names:
        return 0.0
    subset = adata[cell_mask, gene]
    x = subset.X
    if hasattr(x, "toarray"):
        x = x.toarray()
    return float(np.mean(x))


def _score_markers(adata, cell_mask, markers: List[str]) -> float:
    """Average expression across a set of marker genes."""
    scores = [_safe_mean_expression(adata, cell_mask, g) for g in markers]
    return np.mean(scores) if scores else 0.0


def annotate_cell_types(adata) -> "adata":
    """
    Assign broad cell type labels based on marker gene expression.
    Stores result in adata.obs['cell_type'].
    """
    import pandas as pd

    cell_types = []

    for i in range(adata.n_obs):
        cell_mask = np.zeros(adata.n_obs, dtype=bool)
        cell_mask[i] = True

        best_type = "Unknown"
        best_score = 0.0

        for ct, markers in CELL_TYPE_MARKERS.items():
            score = _score_markers(adata, cell_mask, markers)
            if score > best_score:
                best_score = score
                best_type = ct

        cell_types.append(best_type)

    adata.obs["cell_type"] = pd.Categorical(cell_types)
    return adata


def annotate_cd8_subsets(adata) -> "adata":
    """
    Assign CD8+ T cell subset labels for CD8+ cells.
    Uses marker gene expression and clonal expansion status.
    Stores result in adata.obs['cd8_subset'].
    """
    import pandas as pd

    cd8_mask = adata.obs["cell_type"] == "CD8+ T cell"
    subsets = pd.Series("none", index=adata.obs.index)

    for i in range(adata.n_obs):
        if not cd8_mask.iloc[i]:
            continue

        cell_mask = np.zeros(adata.n_obs, dtype=bool)
        cell_mask[i] = True

        best_subset = "CD8REG"  # fallback
        best_score = -1.0

        for subset_name, criteria in CD8_SUBSET_MARKERS.items():
            # Check expansion requirement
            if criteria.get("requires_expansion", False):
                is_expanded = adata.obs["is_expanded"].iloc[i] if "is_expanded" in adata.obs.columns else False
                if not is_expanded:
                    continue

            high_score = _score_markers(adata, cell_mask, criteria["high"]) if criteria["high"] else 0.0
            low_score = _score_markers(adata, cell_mask, criteria["low"]) if criteria["low"] else 0.0

            score = high_score - low_score
            if score > best_score:
                best_score = score
                best_subset = subset_name

        subsets.iloc[i] = best_subset

    adata.obs["cd8_subset"] = pd.Categorical(subsets)
    return adata
