"""
Multi-sample integration pipeline.

Memory strategy: normalize per-sample, select HVGs to reduce to 3000 genes,
then concatenate. 13 x 10,000 cells x 3,000 genes fits in 32 GB.
"""

import gc
import os
from typing import List, Optional

try:
    import anndata as ad
    import scanpy as sc

    HAS_SCANPY = True
except ImportError:
    HAS_SCANPY = False

INTEGRATED_DIR = os.environ.get(
    "INTEGRATED_DIR",
    os.path.expanduser("~/alloscan/data/integrated"),
)


def integrate_samples(
    adatas: List["ad.AnnData"],
    n_hvgs: int = 3000,
    batch_key: str = "sample_id",
    leiden_resolution: float = 0.5,
    use_harmony: bool = True,
    output_path: Optional[str] = None,
) -> "ad.AnnData":
    """
    Integrate multiple samples into a single AnnData.

    Memory-efficient: normalizes and reduces to HVGs per-sample BEFORE
    concatenation, keeping peak RAM within 32 GB for 13 samples.

    Steps:
    1. Per-sample: normalize, log1p, HVG selection (reduce to 3000 genes)
    2. Concatenate reduced samples
    3. Re-select HVGs across combined data
    4. Scale, PCA, Harmony batch correction
    5. UMAP + Leiden clustering (~16 clusters matching paper Figure 1)
    """
    if not HAS_SCANPY:
        raise ImportError("scanpy required")

    # Step 1: Per-sample HVG reduction
    reduced = []
    sample_ids = []
    for adata in adatas:
        sid = adata.obs["sample_id"].iloc[0] if "sample_id" in adata.obs.columns else "unknown"
        sample_ids.append(sid)
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        sc.pp.highly_variable_genes(adata, n_top_genes=min(n_hvgs, adata.n_vars), flavor="seurat")
        adata_reduced = adata[:, adata.var["highly_variable"]].copy()
        reduced.append(adata_reduced)

    # Step 2: Concatenate
    combined = reduced[0].concatenate(
        reduced[1:], batch_key=batch_key, batch_categories=sample_ids
    )
    del reduced
    gc.collect()

    # Step 3: Re-select HVGs across combined
    sc.pp.highly_variable_genes(
        combined, n_top_genes=min(n_hvgs, combined.n_vars),
        batch_key=batch_key, flavor="seurat",
    )
    combined = combined[:, combined.var["highly_variable"]].copy()

    # Step 4: Scale + PCA
    sc.pp.scale(combined, max_value=10)
    sc.tl.pca(combined, n_comps=50, svd_solver="arpack")

    # Harmony batch correction
    if use_harmony and batch_key in combined.obs.columns:
        try:
            import harmonypy

            ho = harmonypy.run_harmony(
                combined.obsm["X_pca"], combined.obs, batch_key, max_iter_harmony=30
            )
            combined.obsm["X_pca_harmony"] = ho.Z_corr.T
            use_rep = "X_pca_harmony"
        except ImportError:
            use_rep = "X_pca"
    else:
        use_rep = "X_pca"

    # Step 5: Neighbors + UMAP + Leiden
    sc.pp.neighbors(combined, use_rep=use_rep, n_neighbors=15, n_pcs=50)
    sc.tl.umap(combined)
    sc.tl.leiden(combined, resolution=leiden_resolution, key_added="leiden_16")

    # Save if output path provided
    if output_path is None:
        os.makedirs(INTEGRATED_DIR, exist_ok=True)
        output_path = os.path.join(INTEGRATED_DIR, "integrated_all_samples.h5ad")

    combined.write_h5ad(output_path, compression="gzip")
    print(f"Integrated {combined.n_obs} cells, {combined.n_vars} genes -> {output_path}")

    return combined
