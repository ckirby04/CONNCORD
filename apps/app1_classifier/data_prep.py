"""
Data preparation utilities for the Rejection Classifier.
Bridges AnnData objects to PyTorch tensors for the multi-scale model.
"""

from typing import Dict, List, Optional

import numpy as np
import torch

from apps.app1_classifier.fusion import BANFF_CLASSES, RESPONSE_CLASSES
from apps.app1_classifier.pathway_model import compute_pathway_scores
from apps.app1_classifier.tcr_features import extract_tcr_features_mock


def prepare_sample(
    adata,
    sample_id: str,
    pathway_dim: int = 30,
    tcr_dim: int = 50,
) -> Dict[str, torch.Tensor]:
    """
    Prepare a single biopsy sample for the classifier.

    Extracts cell expressions, pathway scores, and TCR features,
    then pads/truncates to expected dimensions.

    Parameters
    ----------
    adata : AnnData
        Full dataset (multi-sample OK, will filter to sample_id).
    sample_id : str
    pathway_dim : int
        Expected pathway feature dimension.
    tcr_dim : int
        Expected TCR feature dimension.

    Returns
    -------
    Dict with 'cell_expr', 'pathway_scores', 'tcr_feats' tensors,
    plus label tensors if labels are available in .obs.
    """
    sample_mask = adata.obs["sample_id"] == sample_id
    sample_adata = adata[sample_mask]

    # Scale 1: Cell-level expression matrix
    x = sample_adata.X
    if hasattr(x, "toarray"):
        x = x.toarray()
    cell_expr = torch.FloatTensor(x)

    # Scale 2: Pathway scores
    pathway_df = compute_pathway_scores(sample_adata)
    pathway_vals = pathway_df.values.flatten()
    pathway_tensor = _pad_or_truncate(pathway_vals, pathway_dim)

    # Scale 3: TCR/Pinecone features (mock when Pinecone unavailable)
    expanded_clones = _extract_expanded_clone_info(sample_adata)
    tcr_tensor = extract_tcr_features_mock(expanded_clones)
    tcr_tensor = _pad_or_truncate(tcr_tensor.numpy(), tcr_dim)

    result = {
        "cell_expr": cell_expr,
        "pathway_scores": pathway_tensor,
        "tcr_feats": tcr_tensor,
    }

    # Extract labels if available
    obs = sample_adata.obs.iloc[0]

    if "is_rejection" in sample_adata.obs.columns:
        result["rejection_label"] = torch.tensor(
            1.0 if obs["is_rejection"] else 0.0
        )

    if "banff_class" in sample_adata.obs.columns:
        banff = str(obs["banff_class"])
        banff_idx = BANFF_CLASSES.index(banff) if banff in BANFF_CLASSES else len(BANFF_CLASSES) - 1
        result["banff_label"] = torch.tensor(banff_idx, dtype=torch.long)

    # Treatment response label (derived from rejection type for synthetic data)
    if "rejection_type" in sample_adata.obs.columns:
        rtype = str(obs["rejection_type"])
        if rtype == "none":
            resp_idx = 0  # first_line (no rejection = easy case)
        elif rtype == "borderline":
            resp_idx = 0  # first_line
        else:
            resp_idx = 1  # escalation_required
        result["response_label"] = torch.tensor(resp_idx, dtype=torch.long)

    return result


def _pad_or_truncate(arr: np.ndarray, target_dim: int) -> torch.Tensor:
    """Pad with zeros or truncate to target dimension."""
    arr = np.asarray(arr, dtype=np.float32).flatten()
    if len(arr) >= target_dim:
        return torch.FloatTensor(arr[:target_dim])
    else:
        padded = np.zeros(target_dim, dtype=np.float32)
        padded[:len(arr)] = arr
        return torch.FloatTensor(padded)


def _extract_expanded_clone_info(adata) -> List[Dict]:
    """Extract expanded clone info from AnnData for TCR feature computation."""
    clones = []
    if "clone_id" not in adata.obs.columns or "is_expanded" not in adata.obs.columns:
        return clones

    expanded = adata.obs[adata.obs["is_expanded"] == True]  # noqa: E712
    for clone_id in expanded["clone_id"].unique():
        clone_str = str(clone_id)
        if clone_str in ("nan", "none", "None", ""):
            continue
        clone_cells = expanded[expanded["clone_id"] == clone_id]
        # Use clone_id_size if available (true clone size), else count cells
        if "clone_id_size" in clone_cells.columns:
            size = int(clone_cells["clone_id_size"].iloc[0])
        else:
            size = len(clone_cells)
        clones.append({
            "TRB_cdr3": str(clone_cells["TRB_cdr3"].iloc[0]) if "TRB_cdr3" in clone_cells.columns else "",
            "clone_size": size,
            "cd8_subset": str(clone_cells["cd8_subset"].iloc[0]) if "cd8_subset" in clone_cells.columns else "unknown",
        })
    return clones


def prepare_dataset(
    adata,
    pathway_dim: int = 30,
    tcr_dim: int = 50,
) -> List[Dict[str, torch.Tensor]]:
    """
    Prepare all samples in an AnnData for training.

    Returns list of sample dicts (one per unique sample_id).
    """
    samples = adata.obs["sample_id"].unique()
    dataset = []
    for sid in samples:
        sample_data = prepare_sample(adata, sid, pathway_dim, tcr_dim)
        dataset.append(sample_data)
    return dataset
