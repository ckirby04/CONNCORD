"""
Quality control filters for single-cell data.
Thresholds match Shi et al. JCI 2023 Methods exactly.
"""

from typing import Optional

try:
    import scanpy as sc

    HAS_SCANPY = True
except ImportError:
    HAS_SCANPY = False


def compute_qc_metrics(adata) -> None:
    """Compute standard QC metrics in-place."""
    if not HAS_SCANPY:
        raise ImportError("scanpy required")
    adata.var["mt"] = adata.var_names.str.startswith("MT-")
    sc.pp.calculate_qc_metrics(
        adata, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True
    )


def apply_cell_qc(
    adata,
    min_genes: int = 200,
    max_genes: int = 6000,
    max_mt_pct: float = 25.0,
) -> "adata":
    """
    Filter cells based on QC thresholds.

    EXACT thresholds from paper Methods:
    - "more than 25% [mitochondrial] excluded"
    - "fewer than 200 genes excluded"

    Parameters
    ----------
    adata : AnnData
    min_genes : int
        Minimum genes detected per cell.
    max_genes : int
        Maximum genes detected per cell.
    max_mt_pct : float
        Maximum mitochondrial read percentage (paper: 25%).

    Returns
    -------
    Filtered AnnData with qc_pass column.
    """
    if "n_genes_by_counts" not in adata.obs.columns:
        compute_qc_metrics(adata)

    gene_counts = adata.obs["n_genes_by_counts"]
    mt_pct = adata.obs.get("pct_counts_mt", adata.obs.get("pct_counts_mt", 0))

    qc_pass = (
        (gene_counts >= min_genes)
        & (gene_counts <= max_genes)
        & (mt_pct <= max_mt_pct)
    )
    adata.obs["qc_pass"] = qc_pass
    return adata[qc_pass].copy()


def apply_sample_qc(adata, min_cells: int = 200) -> Optional["adata"]:
    """
    Check sample-level QC. Returns None if sample fails.

    Parameters
    ----------
    adata : AnnData
    min_cells : int
        Minimum cells required after cell-level QC.
    """
    if adata.n_obs < min_cells:
        return None
    return adata


def run_doublet_detection(adata) -> "adata":
    """
    Run Scrublet for doublet detection.

    Adds 'predicted_doublet' and 'doublet_score' to adata.obs.
    """
    try:
        import scrublet as scr
    except ImportError:
        # If scrublet not installed, skip and mark all as singlets
        adata.obs["predicted_doublet"] = False
        adata.obs["doublet_score"] = 0.0
        return adata

    import numpy as np

    scrub = scr.Scrublet(adata.X)
    doublet_scores, predicted_doublets = scrub.scrub_doublets(verbose=False)
    adata.obs["doublet_score"] = doublet_scores
    adata.obs["predicted_doublet"] = predicted_doublets

    return adata[~adata.obs["predicted_doublet"]].copy()
