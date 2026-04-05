"""
Data ingestion pipeline: Cell Ranger outputs → AnnData objects with clinical metadata.
"""

from pathlib import Path
from typing import Optional

import pandas as pd

try:
    import anndata as ad
    import scanpy as sc

    HAS_SCANPY = True
except ImportError:
    HAS_SCANPY = False

try:
    import scirpy as ir

    HAS_SCIRPY = True
except ImportError:
    HAS_SCIRPY = False


def load_cellranger_sample(
    gex_path: Path,
    vdj_path: Optional[Path] = None,
    clinical_csv: Optional[Path] = None,
    sample_id: Optional[str] = None,
) -> "ad.AnnData":
    """
    Load a single sample from Cell Ranger output.

    Parameters
    ----------
    gex_path : Path
        Path to filtered_feature_bc_matrix.h5 or filtered_feature_bc_matrix/ directory.
    vdj_path : Path, optional
        Path to V(D)J output directory containing filtered_contig_annotations.csv.
    clinical_csv : Path, optional
        Path to clinical metadata CSV. Must contain a 'sample_id' column.
    sample_id : str, optional
        Sample identifier. If not provided, inferred from gex_path.

    Returns
    -------
    AnnData with .obs populated from clinical metadata and TCR data.
    """
    if not HAS_SCANPY:
        raise ImportError("scanpy is required for data ingestion. Install with: pip install scanpy")

    gex_path = Path(gex_path)
    sample_id = sample_id or gex_path.parent.name

    # Load gene expression
    if gex_path.suffix == ".h5":
        adata = sc.read_10x_h5(str(gex_path))
    elif gex_path.is_dir():
        adata = sc.read_10x_mtx(str(gex_path))
    else:
        raise ValueError(f"Unsupported GEX format: {gex_path}")

    adata.var_names_make_unique()
    adata.obs["sample_id"] = sample_id

    # Attach clinical metadata
    if clinical_csv is not None:
        clinical = pd.read_csv(clinical_csv)
        if "sample_id" not in clinical.columns:
            raise ValueError("Clinical CSV must contain 'sample_id' column")
        meta = clinical[clinical["sample_id"] == sample_id]
        if len(meta) == 0:
            raise ValueError(f"No clinical metadata found for sample_id={sample_id}")
        for col in meta.columns:
            if col != "sample_id":
                adata.obs[col] = meta[col].iloc[0]

    # Attach TCR data
    if vdj_path is not None and HAS_SCIRPY:
        vdj_path = Path(vdj_path)
        tcr_adata = ir.io.read_10x_vdj(str(vdj_path))
        # Merge TCR annotations into main adata
        ir.pp.merge_with_ir(adata, tcr_adata)

    return adata


def load_h5ad(path: Path) -> "ad.AnnData":
    """Load a pre-processed H5AD file."""
    if not HAS_SCANPY:
        raise ImportError("anndata is required. Install with: pip install anndata")
    return ad.read_h5ad(str(path))


def load_from_fixture(patient_id: str = "TXP-001") -> "ad.AnnData":
    """Load synthetic fixture data for development/testing."""
    from tests.fixtures.conftest import create_synthetic_adata

    return create_synthetic_adata(patient_id=patient_id)
