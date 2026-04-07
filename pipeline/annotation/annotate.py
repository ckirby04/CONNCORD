"""
Cell type and CD8+ T cell subset annotation using canonical marker genes.
Cluster names are EXACT from paper Figures 1-3 — do not modify or invent new names.
"""

from typing import Dict, List

import numpy as np

# Broad cell type annotation (16 clusters, Figure 1)
CLUSTER_16_ANNOTATIONS = {
    0: "gamma_delta_T", 1: "CD4_T", 2: "CD8_T", 3: "Proliferating_T",
    4: "CD8_T", 5: "B_cell", 6: "Myeloid", 7: "Myeloid", 8: "pDC",
    9: "Proximal_tubule", 10: "Proximal_tubule", 11: "Proximal_tubule",
    12: "Loop_of_Henle", 13: "Distal_tubule", 14: "Endothelial", 15: "Distal_tubule",
}

# Canonical marker genes for broad cell types (used for fixture/fallback annotation)
CELL_TYPE_MARKERS: Dict[str, List[str]] = {
    "CD8_T": ["CD8A", "CD8B"],
    "CD4_T": ["CD4"],
    "gamma_delta_T": ["TRDC"],
    "NK cell": ["GNLY", "NKG7"],
    "B_cell": ["CD19", "MS4A1"],
    "Myeloid": ["CD14", "LYZ"],
    "pDC": ["CLEC4C"],
    "Proximal_tubule": ["SLC34A1", "CUBN"],
    "Endothelial": ["PECAM1"],
}

# 9-cluster CD8+ T cell annotation (Figure 3)
# CRITICAL: CD8NAIVE, CD8IEL, CD8REG do not exist in this paper
CD8_SUBSET_MARKERS: Dict[str, Dict] = {
    "CD8CIRCM_1": {
        "high": ["S1PR1", "PRF1", "GZMB"],
        "low": [],
    },
    "CD8CIRCM_2": {
        "high": ["S1PR1"],
        "low": ["GZMB"],
    },
    "CD8RM_1": {
        "high": ["ZNF683", "CD69", "CXCR6"],
        "low": ["S1PR1"],
    },
    "CD8EXH_1": {
        "high": ["TOX", "HAVCR2", "PDCD1", "TIGIT", "LAG3"],
        "low": ["PRF1"],
    },
    "CD8RM_2": {
        "high": ["ZNF683", "CD69", "CXCR6", "GZMB", "IFNG"],
        "low": ["S1PR1"],
    },
    "CD8EXH_2": {
        "high": ["TOX", "HAVCR2", "PDCD1", "TIGIT", "LAG3"],
        "low": ["GZMB"],
    },
    "CD8ACTIV": {
        "high": ["GZMB", "IFNG", "PRF1", "HLA-DRA", "CX3CR1"],
        "low": [],
    },
    "CD8EXH_3": {
        "high": ["TOX", "HAVCR2", "PDCD1", "TIGIT", "LAG3"],
        "low": [],
    },
    "CD8PROLIF": {
        "high": ["MKI67", "TOP2A"],
        "low": [],
    },
}

# Marker panels from paper
ACTIVATION_MARKERS = ["PRF1", "GZMB", "IFNG", "HLA-DRA", "CX3CR1", "TBX21", "MKI67"]
EXHAUSTION_MARKERS = ["TOX", "PDCD1", "HAVCR2", "LAG3", "TIGIT", "NR4A1", "NKG7"]
MEMORY_MARKERS = ["ZNF683", "PRDM1", "CD69", "ITGAE", "CXCR6", "S1PR1", "SELL"]

# CD8EXP signature genes — higher than CD8UNEXP (Figure 4C)
CD8EXP_SIGNATURE_GENES = [
    "HLA-DRB5", "HLA-DRA", "HLA-DQA2", "HLA-DRB1", "HLA-DPA1", "HLA-DPB1", "HLA-DQA1",
    "GZMH", "GZMB", "GNLY", "PRF1", "KLRD1", "KLRG1", "IFNG",
    "CCL3", "CCL4", "CCL4L2", "ITGAE", "TNFRSF9",
]

# Highest-risk pattern: new clone with this signature = immediate alert
PATHOGENIC_CD8RM_MARKERS = ["ZNF683", "CD160", "HOPX", "KLRB1", "CXCR6"]


def _get_gene_matrix(adata, genes: List[str]) -> np.ndarray:
    """Get expression matrix for genes, returning (n_cells, n_genes) dense array."""
    available = [g for g in genes if g in adata.var_names]
    if not available:
        return np.zeros((adata.n_obs, 1))
    x = adata[:, available].X
    if hasattr(x, "toarray"):
        x = x.toarray()
    return np.asarray(x)


def annotate_cell_types(adata):
    """
    Assign broad cell type labels based on marker gene expression.
    Uses Leiden cluster mapping when available, falls back to vectorized scoring.
    Stores result in adata.obs['cell_type'].
    """
    import pandas as pd

    # If Leiden clusters exist, use the paper's cluster-to-type mapping
    if "leiden_16" in adata.obs.columns or "leiden" in adata.obs.columns:
        leiden_key = "leiden_16" if "leiden_16" in adata.obs.columns else "leiden"
        adata.obs["cell_type"] = (
            adata.obs[leiden_key]
            .astype(int)
            .map(CLUSTER_16_ANNOTATIONS)
            .fillna("Unknown")
        )
        adata.obs["cell_type"] = pd.Categorical(adata.obs["cell_type"])
        return adata

    # Fallback: vectorized marker scoring (for fixtures / small datasets)
    ct_names = list(CELL_TYPE_MARKERS.keys())
    score_cols = []
    for ct, markers in CELL_TYPE_MARKERS.items():
        mat = _get_gene_matrix(adata, markers)
        score_cols.append(np.mean(mat, axis=1))

    score_matrix = np.column_stack(score_cols)
    best_idx = np.argmax(score_matrix, axis=1)
    max_scores = np.max(score_matrix, axis=1)
    cell_types = [ct_names[i] if max_scores[row] > 0 else "Unknown"
                  for row, i in enumerate(best_idx)]

    adata.obs["cell_type"] = pd.Categorical(cell_types)
    return adata


def identify_cd8_cells(adata):
    """
    Exact from paper: 'subsetting of CD8+ clusters and removal
    of cells expressing CD4, TRDC, and CD68'
    """
    cd8_types = ["CD8_T", "Proliferating_T", "CD8+ T cell"]
    cd8_mask = adata.obs["cell_type"].isin(cd8_types)

    for exclusion_gene in ["CD4", "TRDC", "CD68"]:
        if exclusion_gene in adata.var_names:
            gene_expr = adata[:, exclusion_gene].X
            if hasattr(gene_expr, "toarray"):
                gene_expr = gene_expr.toarray()
            cd8_mask = cd8_mask & (gene_expr.flatten() < 1)

    return adata[cd8_mask]


def annotate_cd8_subsets(adata):
    """
    Assign CD8+ T cell subset labels for CD8+ cells.
    Uses paper Figure 3 cluster names exactly. Vectorized scoring.
    Stores result in adata.obs['cd8_subset'].
    """
    import pandas as pd

    cd8_types = ["CD8_T", "Proliferating_T", "CD8+ T cell"]
    cd8_mask = adata.obs["cell_type"].isin(cd8_types).values
    subsets = np.full(adata.n_obs, "none", dtype=object)

    if not cd8_mask.any():
        adata.obs["cd8_subset"] = pd.Categorical(subsets)
        return adata

    cd8_adata = adata[cd8_mask]
    subset_names = list(CD8_SUBSET_MARKERS.keys())
    score_cols = []

    for criteria in CD8_SUBSET_MARKERS.values():
        high_mat = _get_gene_matrix(cd8_adata, criteria["high"])
        high_scores = np.mean(high_mat, axis=1) if criteria["high"] else np.zeros(cd8_adata.n_obs)
        low_mat = _get_gene_matrix(cd8_adata, criteria["low"])
        low_scores = np.mean(low_mat, axis=1) if criteria["low"] else np.zeros(cd8_adata.n_obs)
        score_cols.append(high_scores - low_scores)

    score_matrix = np.column_stack(score_cols)
    best_idx = np.argmax(score_matrix, axis=1)
    cd8_labels = [subset_names[i] for i in best_idx]

    subsets[cd8_mask] = cd8_labels
    adata.obs["cd8_subset"] = pd.Categorical(subsets)
    return adata
