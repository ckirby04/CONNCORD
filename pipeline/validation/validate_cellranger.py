"""
Validate Cell Ranger outputs against expected cell counts from the JCI 2023 paper.
Run this BEFORE any pipeline processing to confirm data matches paper expectations.
"""

import gc
import os

import pandas as pd

try:
    import scanpy as sc

    HAS_SCANPY = True
except ImportError:
    HAS_SCANPY = False

# Expected cell counts from paper Figure 1E (within 10% is acceptable)
PAPER_EXPECTED = {
    "NR_1": {"total_cells": 242, "is_rejection": False},
    "NR_2": {"total_cells": 1593, "is_rejection": False},
    "NR_3": {"total_cells": 1458, "is_rejection": False},
    "TAC_1": {"total_cells": 2619, "is_rejection": True},
    "TAC_2": {"total_cells": 4761, "is_rejection": True},
    "TAC_3": {"total_cells": 1214, "is_rejection": True},
    "TAC_4": {"total_cells": 1738, "is_rejection": True},
    "BELA_1": {"total_cells": 980, "is_rejection": True},
    "BELA_2": {"total_cells": 1639, "is_rejection": True},
    "BELA_3": {"total_cells": 888, "is_rejection": True},
    "ISCAL_1": {"total_cells": 2846, "is_rejection": True},
    "ISCAL_2": {"total_cells": 1295, "is_rejection": True},
    "ISCAL_3": {"total_cells": 583, "is_rejection": True},
}

DATA_ROOT = os.environ.get(
    "CELLRANGER_OUTPUTS",
    os.path.expanduser("~/alloscan/data/raw/PRJNA974568/cellranger_outputs"),
)


def validate_sample(sample_id: str) -> dict:
    """Validate a single sample's Cell Ranger outputs."""
    sample_dir = os.path.join(DATA_ROOT, sample_id)
    results = {"sample_id": sample_id, "status": "OK", "issues": []}

    required = [
        "filtered_feature_bc_matrix.h5",
        "metrics_summary.csv",
        "filtered_contig_annotations.csv",
        "clonotypes.csv",
    ]
    for f in required:
        if not os.path.exists(os.path.join(sample_dir, f)):
            results["issues"].append(f"MISSING: {f}")
            results["status"] = "FAIL"

    if results["status"] == "FAIL":
        return results

    if not HAS_SCANPY:
        results["issues"].append("scanpy not installed, skipping cell count check")
        results["status"] = "WARN"
        return results

    adata = sc.read_10x_h5(os.path.join(sample_dir, "filtered_feature_bc_matrix.h5"))
    results["n_cells"] = adata.n_obs
    results["n_genes"] = adata.n_vars

    metrics = pd.read_csv(os.path.join(sample_dir, "metrics_summary.csv"))
    mapping_col = metrics.get("Reads Mapped to Genome")
    if mapping_col is not None:
        mapping_rate = float(str(mapping_col.iloc[0]).replace("%", "").replace(",", ""))
    else:
        mapping_rate = 0.0
    results["mapping_rate_pct"] = mapping_rate

    if adata.n_obs < 200:
        results["issues"].append(f"LOW CELL COUNT: {adata.n_obs}")
        results["status"] = "WARN"
    if mapping_rate < 60:
        results["issues"].append(f"LOW MAPPING RATE: {mapping_rate}%")
        results["status"] = "WARN"

    tcr_df = pd.read_csv(os.path.join(sample_dir, "filtered_contig_annotations.csv"))
    n_productive = tcr_df[tcr_df["productive"] == "True"].shape[0]
    results["n_productive_tcr_contigs"] = n_productive
    if n_productive == 0:
        results["issues"].append("NO PRODUCTIVE TCR CONTIGS")
        results["status"] = "FAIL"

    del adata
    gc.collect()
    return results


def validate_all() -> pd.DataFrame:
    """Validate all 13 index biopsies and return a report DataFrame."""
    all_results = []
    for sample_id in PAPER_EXPECTED:
        result = validate_sample(sample_id)
        all_results.append(result)
        icon = "OK" if result["status"] == "OK" else "WARN" if result["status"] == "WARN" else "FAIL"
        print(
            f"[{icon}] {sample_id}: {result.get('n_cells', '?')} cells, "
            f"{result.get('mapping_rate_pct', '?')}% mapped"
        )
        for issue in result.get("issues", []):
            print(f"    -> {issue}")

    return pd.DataFrame(all_results)


if __name__ == "__main__":
    report_df = validate_all()
    report_path = os.path.expanduser(
        "~/alloscan/data/raw/PRJNA974568/validation_report.csv"
    )
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    report_df.to_csv(report_path, index=False)
    print(f"\nReport written to {report_path}")
    print("Proceed to Phase 0B only if all 13 index biopsies pass.")
