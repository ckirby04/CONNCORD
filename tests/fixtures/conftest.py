"""
Synthetic AnnData fixtures for testing. These contain NO real patient data.
All values are randomly generated for development and CI purposes.
"""

import numpy as np
import pytest

# Lazy imports to allow tests to run even without full bioinfo stack
try:
    import anndata as ad
    from scipy.sparse import csr_matrix

    HAS_ANNDATA = True
except ImportError:
    HAS_ANNDATA = False


# All marker genes referenced across the spec
MARKER_GENES = [
    # CD8 subset markers
    "CD8A", "CD8B", "CD4", "FOXP3",
    # NK
    "GNLY", "NKG7",
    # B cells
    "CD19", "MS4A1",
    # Monocytes
    "CD14", "LYZ",
    # DCs
    "CLEC9A", "CLEC4C",
    # Activation / cytotoxicity
    "PRF1", "GZMB", "GZMK", "IFNG", "TNF", "HLA-DRA", "FASLG",
    # Exhaustion
    "TOX", "PDCD1", "HAVCR2", "LAG3", "TIGIT", "CTLA4",
    # Resident memory
    "ITGAE", "CXCR6",
    # Naive / CM
    "CCR7", "SELL", "LEF1",
    # Proliferation
    "MKI67", "TOP2A", "CDK1", "PCNA",
    # mTOR pathway
    "MTOR", "RPTOR", "RICTOR", "TSC1", "TSC2", "EIF4EBP1", "RPS6KB1",
    # Calcineurin / NFAT
    "FKBP1A", "PPP3CA", "NFATC1", "NFATC2",
    # Costimulation
    "CD28", "CD80", "CD86", "ICOS", "ICOSLG",
    # CD40 pathway
    "CD40", "CD40LG", "TRAF2", "TRAF6",
    # TNF family
    "TNFSF10", "TNFSF4", "TNFSF14", "TNFRSF9",
    # Purine synthesis
    "IMPDH1", "IMPDH2", "GMPS",
    # IFN-gamma signaling
    "STAT1", "IRF1", "CXCL9", "CXCL10",
    # Other
    "TRAF1", "BIRC3", "IL2", "IL2RA",
    # Urine markers
    "KRT7", "KRT20", "UPK1A", "UPK2", "UPK3A", "EPCAM",
    "LCN2", "HAVCR1", "SLC34A1", "CUBN",
]

# Pad to 100 genes with filler names
FILLER_GENES = [f"GENE_{i}" for i in range(100 - len(MARKER_GENES))]
ALL_GENES = MARKER_GENES + FILLER_GENES

# Patient definitions
PATIENTS = {
    "TXP-001": {
        "is_regimen": "tacrolimus",
        "is_rejection": True,
        "rejection_type": "ACR",
        "banff_class": "1A",
        "banff_t": 2, "banff_i": 2, "banff_v": 0,
        "banff_g": 0, "banff_ptc": 0, "c4d": 0,
        "creatinine": 2.1, "egfr": 35, "alc": 800,
        "tacrolimus_trough": 8.5,
    },
    "TXP-002": {
        "is_regimen": "belatacept",
        "is_rejection": False,
        "rejection_type": "none",
        "banff_class": "none",
        "banff_t": 0, "banff_i": 0, "banff_v": 0,
        "banff_g": 0, "banff_ptc": 0, "c4d": 0,
        "creatinine": 1.2, "egfr": 65, "alc": 1200,
        "tacrolimus_trough": 0.0,
    },
    "TXP-003": {
        "is_regimen": "iscalimab",
        "is_rejection": True,
        "rejection_type": "borderline",
        "banff_class": "borderline",
        "banff_t": 1, "banff_i": 1, "banff_v": 0,
        "banff_g": 0, "banff_ptc": 0, "c4d": 0,
        "creatinine": 1.8, "egfr": 42, "alc": 950,
        "tacrolimus_trough": 0.0,
    },
}

# Clonotype definitions
CLONOTYPES = [
    {"clone_id": "clonotype_1", "TRA_cdr3": "CAVSDLEPNSSASKIIF", "TRB_cdr3": "CASSLAPGATNEKLFF", "size": 8, "expanded": True},
    {"clone_id": "clonotype_2", "TRA_cdr3": "CAVSDSNYQLIW", "TRB_cdr3": "CASSLGQAYEQYF", "size": 5, "expanded": True},
    {"clone_id": "clonotype_3", "TRA_cdr3": "CAVTGANNLFF", "TRB_cdr3": "CASSQETQYF", "size": 1, "expanded": False},
    {"clone_id": "clonotype_4", "TRA_cdr3": "CAVRPLPNSSASKIIF", "TRB_cdr3": "CASSFSTCSANYGYTF", "size": 1, "expanded": False},
    {"clone_id": "clonotype_5", "TRA_cdr3": "CAVSGGGADGLTF", "TRB_cdr3": "CASSYRGTEAFF", "size": 1, "expanded": False},
]

# Paper Figure 3 subsets only — CD8NAIVE, CD8IEL, CD8REG do not exist in this paper
# CD8EXP is an expansion status used for RAG signature extraction, not a Figure 3 cluster
CD8_SUBSETS = ["CD8ACTIV", "CD8EXP", "CD8EXH_1", "CD8EXH_2", "CD8EXH_3", "CD8RM_1", "CD8RM_2", "CD8CIRCM_1", "CD8CIRCM_2", "CD8PROLIF"]
CELL_TYPES = ["CD8+ T cell", "CD4+ T cell", "NK cell", "B cell", "Monocyte", "Dendritic cell"]


def _create_synthetic_adata(
    n_cells: int = 50,
    patient_id: str = "TXP-001",
    sample_id: str = "SAMPLE-001",
    rng_seed: int = 42,
):
    """Create a single synthetic AnnData object for testing."""
    if not HAS_ANNDATA:
        pytest.skip("anndata not installed")

    rng = np.random.default_rng(rng_seed)
    n_genes = len(ALL_GENES)
    patient = PATIENTS[patient_id]

    # Sparse expression matrix with realistic sparsity (~70% zeros)
    dense = rng.exponential(scale=0.5, size=(n_cells, n_genes)).astype(np.float32)
    mask = rng.random((n_cells, n_genes)) < 0.7
    dense[mask] = 0.0
    X = csr_matrix(dense)

    # Boost specific marker genes for CD8EXP cells (first 13 cells)
    cd8exp_cells = slice(0, 13)
    gzmb_idx = ALL_GENES.index("GZMB")
    prf1_idx = ALL_GENES.index("PRF1")
    fkbp1a_idx = ALL_GENES.index("FKBP1A")
    rptor_idx = ALL_GENES.index("RPTOR")
    rictor_idx = ALL_GENES.index("RICTOR")
    tox_idx = ALL_GENES.index("TOX")
    mtor_idx = ALL_GENES.index("MTOR")
    impdh2_idx = ALL_GENES.index("IMPDH2")

    dense_mod = X.toarray()
    dense_mod[cd8exp_cells, gzmb_idx] = rng.uniform(2.0, 5.0, size=13)
    dense_mod[cd8exp_cells, prf1_idx] = rng.uniform(1.5, 4.0, size=13)
    dense_mod[cd8exp_cells, fkbp1a_idx] = rng.uniform(1.0, 3.0, size=13)
    dense_mod[cd8exp_cells, rptor_idx] = rng.uniform(1.5, 3.5, size=13)
    dense_mod[cd8exp_cells, rictor_idx] = rng.uniform(1.0, 3.0, size=13)
    dense_mod[cd8exp_cells, tox_idx] = rng.uniform(0.5, 2.0, size=13)
    dense_mod[cd8exp_cells, mtor_idx] = rng.uniform(1.0, 2.5, size=13)
    dense_mod[cd8exp_cells, impdh2_idx] = rng.uniform(0.8, 2.0, size=13)
    X = csr_matrix(dense_mod)

    # Assign clonotypes to cells
    clone_ids = []
    clone_sizes = []
    is_expanded = []
    tra_cdr3 = []
    trb_cdr3 = []
    cell_idx = 0
    for ct in CLONOTYPES:
        for _ in range(min(ct["size"], n_cells - cell_idx)):
            clone_ids.append(ct["clone_id"])
            clone_sizes.append(ct["size"])
            is_expanded.append(ct["expanded"])
            tra_cdr3.append(ct["TRA_cdr3"])
            trb_cdr3.append(ct["TRB_cdr3"])
            cell_idx += 1
    # Fill remaining cells with no clonotype
    while cell_idx < n_cells:
        clone_ids.append("none")
        clone_sizes.append(0)
        is_expanded.append(False)
        tra_cdr3.append("")
        trb_cdr3.append("")
        cell_idx += 1

    # Assign cell types and CD8 subsets
    cell_types = []
    cd8_subsets = []
    for i in range(n_cells):
        if i < 13:
            cell_types.append("CD8+ T cell")
            cd8_subsets.append("CD8EXP" if is_expanded[i] else rng.choice(CD8_SUBSETS))
        elif i < 20:
            cell_types.append("CD8+ T cell")
            cd8_subsets.append(rng.choice(CD8_SUBSETS))
        elif i < 30:
            cell_types.append("CD4+ T cell")
            cd8_subsets.append("none")
        elif i < 35:
            cell_types.append("NK cell")
            cd8_subsets.append("none")
        elif i < 40:
            cell_types.append("B cell")
            cd8_subsets.append("none")
        elif i < 45:
            cell_types.append("Monocyte")
            cd8_subsets.append("none")
        else:
            cell_types.append("Dendritic cell")
            cd8_subsets.append("none")

    import pandas as pd

    obs = pd.DataFrame({
        "sample_id": sample_id,
        "patient_id": patient_id,
        "biopsy_date": "2025-01-15",
        "post_transplant_day": 60,
        "banff_class": patient["banff_class"],
        "is_rejection": patient["is_rejection"],
        "rejection_type": patient["rejection_type"],
        "banff_t": patient["banff_t"],
        "banff_i": patient["banff_i"],
        "banff_v": patient["banff_v"],
        "banff_g": patient["banff_g"],
        "banff_ptc": patient["banff_ptc"],
        "c4d": patient["c4d"],
        "is_regimen": patient["is_regimen"],
        "tacrolimus_trough": patient["tacrolimus_trough"],
        "creatinine": patient["creatinine"],
        "egfr": patient["egfr"],
        "alc": patient["alc"],
        "biopsy_type": "for_cause" if patient["is_rejection"] else "protocol",
        "sample_source": "biopsy",
        "cell_type": cell_types,
        "cd8_subset": cd8_subsets,
        "clone_id": clone_ids,
        "clone_id_size": clone_sizes,
        "is_expanded": is_expanded,
        "TRA_cdr3": tra_cdr3,
        "TRB_cdr3": trb_cdr3,
        "TRA_v_gene": "TRAV12-1",
        "TRA_j_gene": "TRAJ26",
        "TRB_v_gene": "TRBV7-9",
        "TRB_d_gene": "TRBD1",
        "TRB_j_gene": "TRBJ2-1",
        "dual_TRA": False,
        "qc_pass": True,
        "pct_counts_mt": rng.uniform(1.0, 15.0, size=n_cells),
        "n_genes_by_counts": rng.integers(300, 4000, size=n_cells),
    }, index=[f"cell_{i}" for i in range(n_cells)])

    var = pd.DataFrame(index=ALL_GENES)
    var.index.name = "gene"

    adata = ad.AnnData(X=X, obs=obs, var=var)
    return adata


@pytest.fixture
def synthetic_adata_txp001():
    """Synthetic AnnData for TXP-001 (tacrolimus, ACR rejection)."""
    return _create_synthetic_adata(patient_id="TXP-001", sample_id="SAMPLE-001", rng_seed=42)


@pytest.fixture
def synthetic_adata_txp002():
    """Synthetic AnnData for TXP-002 (belatacept, no rejection)."""
    return _create_synthetic_adata(patient_id="TXP-002", sample_id="SAMPLE-002", rng_seed=43)


@pytest.fixture
def synthetic_adata_txp003():
    """Synthetic AnnData for TXP-003 (iscalimab, borderline rejection)."""
    return _create_synthetic_adata(patient_id="TXP-003", sample_id="SAMPLE-003", rng_seed=44)


@pytest.fixture
def synthetic_adata_combined():
    """Combined AnnData with all 3 patients."""
    if not HAS_ANNDATA:
        pytest.skip("anndata not installed")
    import anndata as ad

    adatas = [
        _create_synthetic_adata(patient_id="TXP-001", sample_id="SAMPLE-001", rng_seed=42),
        _create_synthetic_adata(patient_id="TXP-002", sample_id="SAMPLE-002", rng_seed=43),
        _create_synthetic_adata(patient_id="TXP-003", sample_id="SAMPLE-003", rng_seed=44),
    ]
    combined = ad.concat(adatas, join="outer")
    combined.obs_names_make_unique()
    return combined


# Export the factory for non-pytest usage
create_synthetic_adata = _create_synthetic_adata
