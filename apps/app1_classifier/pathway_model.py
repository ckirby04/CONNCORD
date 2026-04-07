"""
Scale 2 — Pathway-Level Model for rejection classification.

Computes gene set enrichment scores per sample across therapeutically
relevant pathways, then uses gradient boosting for classification.
"""

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

try:
    import scanpy as sc
    HAS_SCANPY = True
except ImportError:
    HAS_SCANPY = False

# Pathway gene sets relevant to transplant rejection
PATHWAY_GENE_SETS: Dict[str, List[str]] = {
    "mtor_activation": ["MTOR", "RPTOR", "RICTOR", "RPS6KB1", "EIF4EBP1"],
    "mtor_negative_reg": ["TSC1", "TSC2"],  # Low = mTOR hyperactivation -> everolimus
    "fkbp_calcineurin": ["FKBP1A", "PPP3CA", "NFATC1", "NFATC2"],  # High -> tacrolimus
    "tnf_family": ["CD27", "TNFRSF9", "CD70"],
    "cd28_costimulation": ["CD28", "CD80", "CD86", "ICOS", "ICOSLG"],
    "cd40_pathway": ["CD40", "CD40LG", "TRAF2", "TRAF6"],
    "exhaustion": ["TOX", "PDCD1", "HAVCR2", "LAG3", "TIGIT", "NR4A1", "NKG7"],
    "cytotoxicity": ["PRF1", "GZMB", "GZMH", "GZMK", "GNLY", "FASLG", "KLRD1"],
    "ifn_gamma": ["IFNG", "STAT1", "IRF1", "CXCL9", "CXCL10"],
    "resident_memory": ["ZNF683", "CD69", "ITGAE", "CXCR6", "PRDM1"],
    "tissue_egress": ["S1PR1", "SELL"],
    "proliferation": ["MKI67", "TOP2A", "CDK1", "PCNA"],
    "chemokines": ["CCL3", "CCL4", "CCL4L2", "CX3CR1"],
    "purine_synthesis": ["IMPDH1", "IMPDH2"],
}


def compute_pathway_scores(adata) -> pd.DataFrame:
    """
    Compute per-sample pathway enrichment scores.

    For each pathway, computes the mean expression of its gene set
    across all cells in the sample. When scanpy is available, uses
    sc.tl.score_genes() for more robust scoring.

    Returns DataFrame with one row per sample, one column per pathway.
    """
    samples = adata.obs["sample_id"].unique()
    records = []

    for sid in samples:
        sample_mask = adata.obs["sample_id"] == sid
        sample_adata = adata[sample_mask]

        scores = {}
        for pathway_name, genes in PATHWAY_GENE_SETS.items():
            available = [g for g in genes if g in adata.var_names]
            if not available:
                scores[pathway_name] = 0.0
                continue

            if HAS_SCANPY and len(available) >= 2:
                try:
                    sc.tl.score_genes(sample_adata, available, score_name="_tmp_score")
                    scores[pathway_name] = float(sample_adata.obs["_tmp_score"].mean())
                except Exception:
                    scores[pathway_name] = _manual_score(sample_adata, available)
            else:
                scores[pathway_name] = _manual_score(sample_adata, available)

        # Add clonotype expansion metrics
        if "is_expanded" in sample_adata.obs.columns:
            n_expanded = sample_adata.obs["is_expanded"].sum()
            n_total = len(sample_adata)
            scores["expansion_fraction"] = n_expanded / max(n_total, 1)
            scores["n_expanded_clones"] = n_expanded

        # Cell type composition features
        if "cell_type" in sample_adata.obs.columns:
            ct_counts = sample_adata.obs["cell_type"].value_counts(normalize=True)
            for ct in ["CD8+ T cell", "CD4+ T cell", "NK cell", "B cell", "Monocyte"]:
                scores[f"frac_{ct.replace(' ', '_').replace('+', '')}"] = ct_counts.get(ct, 0.0)

        scores["sample_id"] = sid
        records.append(scores)

    df = pd.DataFrame(records).set_index("sample_id")
    return df.fillna(0.0)


def _manual_score(adata, genes: List[str]) -> float:
    """Manual pathway scoring: mean expression of available genes."""
    subset = adata[:, genes]
    x = subset.X
    if hasattr(x, "toarray"):
        x = x.toarray()
    return float(np.mean(x))


def compute_pathway_features_tensor(adata) -> "torch.Tensor":
    """
    Compute pathway scores and return as a PyTorch tensor.
    Used by the fusion model during training.
    """
    import torch

    scores_df = compute_pathway_scores(adata)
    return torch.FloatTensor(scores_df.values)
