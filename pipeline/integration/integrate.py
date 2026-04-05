"""
Multi-sample integration pipeline: concatenation, normalization, HVG, batch correction, clustering.
"""

from typing import List, Optional

try:
    import anndata as ad
    import scanpy as sc

    HAS_SCANPY = True
except ImportError:
    HAS_SCANPY = False


def integrate_samples(
    adatas: List["ad.AnnData"],
    n_hvgs: int = 3000,
    batch_key: str = "sample_id",
    leiden_resolution: float = 0.5,
    use_harmony: bool = True,
) -> "ad.AnnData":
    """
    Integrate multiple samples into a single AnnData.

    Steps:
    1. Concatenate all samples
    2. Normalize and log-transform
    3. Select highly variable genes
    4. PCA
    5. Batch correction (Harmony)
    6. UMAP + Leiden clustering

    Parameters
    ----------
    adatas : list of AnnData
        Per-sample AnnData objects (must share var_names).
    n_hvgs : int
        Number of highly variable genes to select.
    batch_key : str
        Column in .obs to use for batch correction.
    leiden_resolution : float
        Leiden clustering resolution.
    use_harmony : bool
        Whether to apply Harmony batch correction.

    Returns
    -------
    Integrated AnnData with UMAP embeddings and cluster labels.
    """
    if not HAS_SCANPY:
        raise ImportError("scanpy required")

    # Concatenate
    adata = ad.concat(adatas, join="outer")
    adata.obs_names_make_unique()

    # Store raw counts
    adata.layers["counts"] = adata.X.copy()

    # Normalize
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)

    # HVG selection
    sc.pp.highly_variable_genes(adata, n_top_genes=min(n_hvgs, adata.n_vars), flavor="seurat_v3",
                                 layer="counts")

    # Subset to HVGs for dimensionality reduction
    adata.raw = adata
    adata_hvg = adata[:, adata.var["highly_variable"]].copy()

    # Scale
    sc.pp.scale(adata_hvg, max_value=10)

    # PCA
    sc.tl.pca(adata_hvg, n_comps=50)

    # Batch correction with Harmony
    if use_harmony and batch_key in adata_hvg.obs.columns:
        try:
            import harmonypy

            ho = harmonypy.run_harmony(
                adata_hvg.obsm["X_pca"], adata_hvg.obs, batch_key
            )
            adata_hvg.obsm["X_pca_harmony"] = ho.Z_corr.T
            use_rep = "X_pca_harmony"
        except ImportError:
            use_rep = "X_pca"
    else:
        use_rep = "X_pca"

    # Neighbors + UMAP + Leiden
    sc.pp.neighbors(adata_hvg, use_rep=use_rep)
    sc.tl.umap(adata_hvg)
    sc.tl.leiden(adata_hvg, resolution=leiden_resolution, key_added="leiden")

    # Transfer results back to full adata
    adata.obsm["X_pca"] = adata_hvg.obsm["X_pca"]
    adata.obsm["X_umap"] = adata_hvg.obsm["X_umap"]
    adata.obs["leiden"] = adata_hvg.obs["leiden"]

    return adata
