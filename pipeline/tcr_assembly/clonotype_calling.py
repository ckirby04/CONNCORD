"""
TCR assembly and clonotype calling using scirpy.
"""

from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

try:
    import scirpy as ir

    HAS_SCIRPY = True
except ImportError:
    HAS_SCIRPY = False


def load_vdj(vdj_path: Path) -> "ad.AnnData":
    """Load V(D)J data from Cell Ranger output."""
    if not HAS_SCIRPY:
        raise ImportError("scirpy required. Install with: pip install scirpy")
    return ir.io.read_10x_vdj(str(vdj_path))


def call_clonotypes(adata) -> "adata":
    """
    Define clonotypes and compute expansion metrics.

    Requires TCR data already merged into adata (via scirpy or fixture data).
    If TCR columns already exist in .obs (from fixtures), uses those directly.

    Adds/updates columns:
        clone_id, clone_id_size, is_expanded
    """
    # If already has clone_id from fixtures or prior processing, just compute metrics
    if "clone_id" in adata.obs.columns and adata.obs["clone_id"].notna().any():
        _compute_expansion_metrics(adata)
        return adata

    # Otherwise, run scirpy clonotype calling
    if not HAS_SCIRPY:
        raise ImportError("scirpy required for de novo clonotype calling")

    ir.tl.chain_qc(adata)
    ir.pp.ir_dist(adata, metric="identity", sequence="aa")
    ir.tl.define_clonotypes(adata, receptor_arms="all", dual_ir="primary_only")
    ir.tl.clonal_expansion(adata)

    _compute_expansion_metrics(adata)
    return adata


def _compute_expansion_metrics(adata) -> None:
    """Compute clone sizes and expansion flags from clone_id column."""
    clone_counts = adata.obs["clone_id"].value_counts()

    adata.obs["clone_id_size"] = adata.obs["clone_id"].map(clone_counts).fillna(0).astype(int)
    # EXACT expansion definition from paper:
    # "Clonotypes with identical CDR3alpha/beta sequences present in MORE THAN 2 cells"
    # Exactly 2 cells = UNEXPANDED. Use strictly > 2, never >= 2.
    adata.obs["is_expanded"] = adata.obs["clone_id_size"] > 2


def compute_cross_sample_overlap(
    adatas: List["ad.AnnData"],
    patient_id: str,
) -> pd.DataFrame:
    """
    Compute Jaccard overlap of clonotypes between all pairs of samples for a patient.

    Parameters
    ----------
    adatas : list of AnnData
        Per-sample AnnData objects for the same patient.
    patient_id : str
        Patient identifier.

    Returns
    -------
    DataFrame with pairwise Jaccard indices.
    """
    sample_clonotypes = {}
    for adata in adatas:
        sid = adata.obs["sample_id"].iloc[0]
        clones = set(adata.obs["clone_id"].dropna().unique()) - {"none", "nan", ""}
        sample_clonotypes[sid] = clones

    samples = list(sample_clonotypes.keys())
    n = len(samples)
    overlap = pd.DataFrame(np.zeros((n, n)), index=samples, columns=samples)

    for i in range(n):
        for j in range(n):
            s1 = sample_clonotypes[samples[i]]
            s2 = sample_clonotypes[samples[j]]
            union = len(s1 | s2)
            if union == 0:
                overlap.iloc[i, j] = 0.0
            else:
                overlap.iloc[i, j] = len(s1 & s2) / union

    return overlap
