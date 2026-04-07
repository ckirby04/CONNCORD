"""
Data ingestion pipeline: Cell Ranger outputs -> AnnData objects with clinical metadata.

Memory strategy: one sample at a time, write H5AD, free RAM, repeat.
"""

import gc
import os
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

# Clinical metadata from paper Table 1 and Table 2
CLINICAL_METADATA = {
    "NR_1": {
        "is_rejection": False, "rejection_type": "none", "banff_class": "none",
        "is_regimen": "tacrolimus", "sample_source": "biopsy",
        "post_transplant_day": None, "biopsy_type": "protocol",
    },
    "NR_2": {
        "is_rejection": False, "rejection_type": "none", "banff_class": "none",
        "is_regimen": "iscalimab", "sample_source": "biopsy",
        "post_transplant_day": None, "biopsy_type": "protocol",
    },
    "NR_3": {
        "is_rejection": False, "rejection_type": "none", "banff_class": "none",
        "is_regimen": "iscalimab", "sample_source": "biopsy",
        "post_transplant_day": None, "biopsy_type": "protocol",
    },
    "TAC_1": {
        "is_rejection": True, "rejection_type": "ACR", "banff_class": "unknown",
        "is_regimen": "tacrolimus", "sample_source": "biopsy",
        "post_transplant_day": None, "biopsy_type": "for_cause",
    },
    "TAC_2": {
        "is_rejection": True, "rejection_type": "ACR", "banff_class": "unknown",
        "is_regimen": "tacrolimus", "sample_source": "biopsy",
        "post_transplant_day": None, "biopsy_type": "for_cause",
    },
    "TAC_3": {
        "is_rejection": True, "rejection_type": "ACR", "banff_class": "1B",
        "is_regimen": "tacrolimus", "sample_source": "biopsy",
        "post_transplant_day": 217, "biopsy_type": "for_cause",
    },
    "TAC_4": {
        "is_rejection": True, "rejection_type": "ACR", "banff_class": "unknown",
        "is_regimen": "tacrolimus", "sample_source": "biopsy",
        "post_transplant_day": None, "biopsy_type": "for_cause",
    },
    "BELA_1": {
        "is_rejection": True, "rejection_type": "ACR", "banff_class": "2A",
        "is_regimen": "belatacept", "sample_source": "biopsy",
        "post_transplant_day": 111, "biopsy_type": "for_cause",
    },
    "BELA_2": {
        "is_rejection": True, "rejection_type": "ACR", "banff_class": "unknown",
        "is_regimen": "belatacept", "sample_source": "biopsy",
        "post_transplant_day": None, "biopsy_type": "for_cause",
    },
    "BELA_3": {
        "is_rejection": True, "rejection_type": "ACR", "banff_class": "unknown",
        "is_regimen": "belatacept", "sample_source": "biopsy",
        "post_transplant_day": None, "biopsy_type": "for_cause",
    },
    "ISCAL_1": {
        "is_rejection": True, "rejection_type": "ACR", "banff_class": "1A",
        "is_regimen": "iscalimab", "sample_source": "biopsy",
        "post_transplant_day": 60, "biopsy_type": "for_cause",
    },
    "ISCAL_2": {
        "is_rejection": True, "rejection_type": "ACR", "banff_class": "unknown",
        "is_regimen": "iscalimab", "sample_source": "biopsy",
        "post_transplant_day": None, "biopsy_type": "for_cause",
    },
    "ISCAL_3": {
        "is_rejection": True, "rejection_type": "ACR", "banff_class": "1B",
        "is_regimen": "iscalimab", "sample_source": "biopsy",
        "post_transplant_day": 137, "biopsy_type": "for_cause",
    },
}

CELLRANGER_DIR = os.environ.get(
    "CELLRANGER_OUTPUTS",
    os.path.expanduser("~/alloscan/data/raw/PRJNA974568/cellranger_outputs"),
)
PROCESSED_DIR = os.environ.get(
    "PROCESSED_DIR",
    os.path.expanduser("~/alloscan/data/processed"),
)


def ingest_sample(sample_id: str) -> str:
    """
    Ingest a single Cell Ranger sample into a processed H5AD file.
    Loads one sample at a time to stay within 32 GB RAM.
    """
    if not HAS_SCANPY:
        raise ImportError("scanpy required for data ingestion")

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    output_path = os.path.join(PROCESSED_DIR, f"{sample_id}.h5ad")
    if os.path.exists(output_path):
        print(f"{sample_id}: already processed, skipping")
        return output_path

    h5_path = os.path.join(CELLRANGER_DIR, sample_id, "filtered_feature_bc_matrix.h5")
    adata = sc.read_10x_h5(h5_path)
    adata.var_names_make_unique()

    meta = CLINICAL_METADATA.get(sample_id, {})
    for key, val in meta.items():
        adata.obs[key] = val
    adata.obs["sample_id"] = sample_id
    adata.obs["patient_id"] = sample_id

    # Attach TCR data
    tcr_path = os.path.join(CELLRANGER_DIR, sample_id, "filtered_contig_annotations.csv")
    if os.path.exists(tcr_path) and HAS_SCIRPY:
        try:
            tcr = ir.io.read_10x_vdj(tcr_path)
            ir.pp.merge_with_ir(adata, tcr)
        except Exception as e:
            print(f"{sample_id}: WARNING TCR load failed: {e}")

    # Collapse TRA/TRB gene variants (matching paper Methods)
    for col in adata.obs.columns:
        if ("TRA_" in col or "TRB_" in col) and hasattr(adata.obs[col], "str"):
            adata.obs[col] = adata.obs[col].str.split("/").str[0]

    adata.write_h5ad(output_path, compression="gzip")
    print(f"{sample_id}: written {adata.n_obs} cells to {output_path}")

    del adata
    gc.collect()
    return output_path


def ingest_all() -> list:
    """Ingest all 13 index biopsies sequentially."""
    return [ingest_sample(sid) for sid in CLINICAL_METADATA]


def load_cellranger_sample(
    gex_path: Path,
    vdj_path: Optional[Path] = None,
    clinical_csv: Optional[Path] = None,
    sample_id: Optional[str] = None,
) -> "ad.AnnData":
    """Load a single sample from Cell Ranger output (generic interface)."""
    if not HAS_SCANPY:
        raise ImportError("scanpy required for data ingestion")

    gex_path = Path(gex_path)
    sample_id = sample_id or gex_path.parent.name

    if gex_path.suffix == ".h5":
        adata = sc.read_10x_h5(str(gex_path))
    elif gex_path.is_dir():
        adata = sc.read_10x_mtx(str(gex_path))
    else:
        raise ValueError(f"Unsupported GEX format: {gex_path}")

    adata.var_names_make_unique()
    adata.obs["sample_id"] = sample_id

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

    if vdj_path is not None and HAS_SCIRPY:
        vdj_path = Path(vdj_path)
        tcr_adata = ir.io.read_10x_vdj(str(vdj_path))
        ir.pp.merge_with_ir(adata, tcr_adata)

    return adata
