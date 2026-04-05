"""
Feature engineering for clonotype expansion detection.
Three complementary feature representations:
  1. Frequency features — clone size, rank, frequency
  2. CDR3 sequence features — length, physicochemical, V/J gene usage
  3. Gene expression context — marker gene expression per clonotype
"""

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

# Amino acid properties for CDR3 physicochemical features
AA_CHARGE = {
    "R": 1, "K": 1, "H": 0.5,  # positive
    "D": -1, "E": -1,            # negative
    "A": 0, "C": 0, "F": 0, "G": 0, "I": 0, "L": 0, "M": 0,
    "N": 0, "P": 0, "Q": 0, "S": 0, "T": 0, "V": 0, "W": 0, "Y": 0,
}

AA_HYDROPHOBICITY = {
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5, "M": 1.9, "A": 1.8,
    "G": -0.4, "T": -0.7, "S": -0.8, "W": -0.9, "Y": -1.3, "P": -1.6,
    "H": -3.2, "D": -3.5, "E": -3.5, "N": -3.5, "Q": -3.5, "K": -3.9, "R": -4.5,
}

MARKER_GENES = [
    "GZMB", "PRF1", "TOX", "PDCD1", "HAVCR2", "LAG3", "TIGIT",
    "MKI67", "IFNG", "TNF", "ITGAE", "CXCR6", "FKBP1A", "MTOR",
]


def compute_charge(cdr3: str) -> float:
    """Net charge of a CDR3 amino acid sequence."""
    if not cdr3 or cdr3 == "":
        return 0.0
    return sum(AA_CHARGE.get(aa, 0) for aa in cdr3) / max(len(cdr3), 1)


def compute_hydrophobicity(cdr3: str) -> float:
    """Mean hydrophobicity (Kyte-Doolittle) of a CDR3 sequence."""
    if not cdr3 or cdr3 == "":
        return 0.0
    return sum(AA_HYDROPHOBICITY.get(aa, 0) for aa in cdr3) / max(len(cdr3), 1)


def frequency_features(clone_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute frequency-based features for each clonotype.

    Parameters
    ----------
    clone_df : DataFrame
        Must have columns: clone_id, clone_id_size.
        One row per unique clonotype.
    """
    total_cells = clone_df["clone_id_size"].sum()
    return pd.DataFrame({
        "clone_size": clone_df["clone_id_size"],
        "clone_frequency": clone_df["clone_id_size"] / max(total_cells, 1),
        "log_clone_size": np.log1p(clone_df["clone_id_size"]),
        "rank_in_sample": clone_df["clone_id_size"].rank(ascending=False, method="min"),
    }, index=clone_df.index)


def sequence_features(clone_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute CDR3 sequence-based features for each clonotype.

    Parameters
    ----------
    clone_df : DataFrame
        Must have columns: TRA_cdr3, TRB_cdr3, TRB_v_gene, TRB_j_gene.
    """
    tra_cdr3 = clone_df["TRA_cdr3"].fillna("")
    trb_cdr3 = clone_df["TRB_cdr3"].fillna("")

    features = pd.DataFrame({
        "TRA_cdr3_len": tra_cdr3.str.len(),
        "TRB_cdr3_len": trb_cdr3.str.len(),
        "TRB_charge": trb_cdr3.apply(compute_charge),
        "TRB_hydrophobicity": trb_cdr3.apply(compute_hydrophobicity),
        "TRA_charge": tra_cdr3.apply(compute_charge),
        "TRA_hydrophobicity": tra_cdr3.apply(compute_hydrophobicity),
        "cdr3_len_ratio": tra_cdr3.str.len() / trb_cdr3.str.len().replace(0, 1),
    }, index=clone_df.index)

    # V/J gene usage encoding
    vj_features = encode_vj_genes(clone_df)
    return pd.concat([features, vj_features], axis=1)


def encode_vj_genes(clone_df: pd.DataFrame) -> pd.DataFrame:
    """
    One-hot encode V and J gene usage. Uses label encoding + one-hot
    to handle unseen genes gracefully.
    """
    vj_cols = ["TRB_v_gene", "TRB_j_gene"]
    frames = []

    for col in vj_cols:
        if col not in clone_df.columns:
            continue
        values = clone_df[col].fillna("unknown").astype(str)
        dummies = pd.get_dummies(values, prefix=col, dtype=float)
        frames.append(dummies)

    if frames:
        return pd.concat(frames, axis=1).fillna(0.0)
    return pd.DataFrame(index=clone_df.index)


def expression_context_features(adata, clone_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute mean expression of key marker genes per clonotype.

    Parameters
    ----------
    adata : AnnData
        Full annotated dataset.
    clone_df : DataFrame
        One row per unique clonotype, must have 'clone_id' column.
    """
    available_genes = [g for g in MARKER_GENES if g in adata.var_names]
    records = {}

    for _, row in clone_df.iterrows():
        cid = row["clone_id"]
        cell_mask = adata.obs["clone_id"] == cid
        n_cells = cell_mask.sum()

        if n_cells == 0:
            records[cid] = {g: 0.0 for g in available_genes}
            continue

        # Subset to this clonotype's cells and marker genes only (safe sparse handling)
        subset = adata[cell_mask][:, available_genes]
        x = subset.X
        if hasattr(x, "toarray"):
            x = x.toarray()

        mean_expr = np.mean(x, axis=0)
        records[cid] = {g: float(mean_expr[i]) for i, g in enumerate(available_genes)}

    return pd.DataFrame(records).T.reindex(clone_df.index).fillna(0.0)


def build_clone_df(adata) -> pd.DataFrame:
    """
    Build a per-clonotype DataFrame from AnnData.
    One row per unique clonotype, aggregating cell-level metadata.
    """
    tcr_cells = adata.obs[adata.obs["clone_id"].notna() & (adata.obs["clone_id"] != "none")].copy()

    if tcr_cells.empty:
        return pd.DataFrame()

    clone_df = tcr_cells.groupby("clone_id").agg({
        "clone_id_size": "first",
        "is_expanded": "first",
        "TRA_cdr3": "first",
        "TRB_cdr3": "first",
        "TRB_v_gene": "first",
        "TRB_j_gene": "first",
        "cd8_subset": lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else "unknown",
        "sample_id": "first",
    }).reset_index()

    clone_df = clone_df.set_index("clone_id", drop=False)
    return clone_df


def build_all_features(adata) -> tuple:
    """
    Build all three feature sets from AnnData.

    Returns
    -------
    (clone_df, freq_feats, seq_feats, expr_feats) — all aligned DataFrames
    """
    clone_df = build_clone_df(adata)
    if clone_df.empty:
        return clone_df, pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    freq_feats = frequency_features(clone_df)
    seq_feats = sequence_features(clone_df)
    expr_feats = expression_context_features(adata, clone_df)

    return clone_df, freq_feats, seq_feats, expr_feats
