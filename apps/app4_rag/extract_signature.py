"""
CD8EXP gene signature extraction from AnnData objects.
Extracts expression profiles of expanded CD8+ T cell clonotypes across
therapeutically relevant gene panels.
"""

from typing import Dict, List, Optional

import numpy as np


# Gene panels organized by therapeutic pathway
GENE_PANELS: Dict[str, List[str]] = {
    "mtor_pathway": ["MTOR", "RPTOR", "RICTOR", "TSC1", "TSC2", "EIF4EBP1", "RPS6KB1"],
    "exhaustion": ["TOX", "PDCD1", "HAVCR2", "LAG3", "TIGIT", "CTLA4"],
    "activation": ["PRF1", "GZMB", "GZMK", "IFNG", "TNF", "HLA-DRA"],
    "fkbp_calcineurin": ["FKBP1A", "PPP3CA", "NFATC1", "NFATC2"],
    "costimulation": ["CD28", "CD80", "CD86", "ICOS"],
    "cd40_pathway": ["CD40", "CD40LG", "TRAF2", "TRAF6"],
    "tnf_family": ["TNFSF10", "TNFSF4", "TNFSF14", "TNFRSF9"],
    "purine_synthesis": ["IMPDH1", "IMPDH2", "GMPS"],
}


def _safe_mean_expression(adata, cell_mask: np.ndarray, genes: List[str]) -> Dict[str, float]:
    """
    Compute mean expression for a set of genes across masked cells.
    Only subsets the matrix — never calls .toarray() on the full matrix.
    """
    available_genes = [g for g in genes if g in adata.var_names]
    if not available_genes or not cell_mask.any():
        return {g: 0.0 for g in genes}

    # Subset to masked cells AND requested genes only (small matrix)
    subset = adata[cell_mask][:, available_genes]
    x = subset.X
    if hasattr(x, "toarray"):
        x = x.toarray()

    mean_expr = np.mean(x, axis=0)
    result = {}
    for i, gene in enumerate(available_genes):
        result[gene] = float(mean_expr[i])

    # Genes not in var_names get 0.0
    for gene in genes:
        if gene not in result:
            result[gene] = 0.0

    return result


def extract_cd8exp_signature(adata, patient_id: str) -> Dict:
    """
    Extract the CD8EXP gene expression signature for a patient.

    Parameters
    ----------
    adata : AnnData
        Annotated data with cd8_subset and patient_id in .obs.
    patient_id : str
        Patient identifier.

    Returns
    -------
    dict with keys:
        - One entry per gene panel (dict of gene -> mean expression)
        - 'is_regimen': current immunosuppression regimen
        - 'patient_id': patient identifier
        - 'n_cd8exp_cells': number of CD8EXP cells found
        - 'dominant_phenotype': inferred dominant phenotype
        - 'warning': optional warning message
    """
    # Validate patient exists
    patient_mask = adata.obs["patient_id"] == patient_id
    if not patient_mask.any():
        raise ValueError(f"No cells found for patient_id={patient_id}")

    # Filter to CD8EXP cells for this patient
    cd8exp_mask = patient_mask & (adata.obs["cd8_subset"] == "CD8EXP")
    n_cd8exp = int(cd8exp_mask.sum())

    signature: Dict = {}
    warning = None

    if n_cd8exp == 0:
        warning = f"No CD8EXP cells found for patient {patient_id}. Using all CD8+ T cells as fallback."
        # Fallback: use all CD8+ T cells
        cd8_mask = patient_mask & (adata.obs["cell_type"] == "CD8+ T cell")
        if not cd8_mask.any():
            warning = f"No CD8+ T cells found for patient {patient_id}. Returning zero signature."
            cd8_mask = patient_mask  # last resort: all cells
        cell_mask = cd8_mask.values if hasattr(cd8_mask, "values") else cd8_mask
    else:
        cell_mask = cd8exp_mask.values if hasattr(cd8exp_mask, "values") else cd8exp_mask

    # Extract expression for each gene panel
    for panel_name, genes in GENE_PANELS.items():
        signature[panel_name] = _safe_mean_expression(adata, cell_mask, genes)

    # Determine dominant phenotype from expression patterns
    signature["dominant_phenotype"] = _infer_dominant_phenotype(signature)

    # Attach metadata
    patient_obs = adata.obs[patient_mask]
    signature["is_regimen"] = str(patient_obs["is_regimen"].iloc[0])
    signature["patient_id"] = patient_id
    signature["n_cd8exp_cells"] = n_cd8exp

    if warning:
        signature["warning"] = warning

    return signature


def _infer_dominant_phenotype(signature: Dict) -> str:
    """Infer the dominant CD8EXP phenotype from gene panel expression."""
    activation_score = np.mean(list(signature.get("activation", {}).values()))
    exhaustion_score = np.mean(list(signature.get("exhaustion", {}).values()))

    # Simple heuristic; would be replaced by model-based classification
    if activation_score > 1.5 and exhaustion_score < 0.5:
        return "activated"
    elif exhaustion_score > 1.0 and activation_score < 1.0:
        return "exhausted"
    elif activation_score > 0.5 and exhaustion_score > 0.5:
        return "mixed"
    else:
        return "mixed"


def signature_to_text(signature: Dict) -> str:
    """
    Convert a gene signature dict to a human-readable text summary.
    Used for RAG query construction.
    """
    lines = []
    lines.append(f"Patient {signature['patient_id']} on {signature['is_regimen']} maintenance.")
    lines.append(f"CD8EXP cells: {signature['n_cd8exp_cells']}.")
    lines.append(f"Dominant phenotype: {signature['dominant_phenotype']}.")

    if signature.get("warning"):
        lines.append(f"Note: {signature['warning']}")

    lines.append("")
    lines.append("Gene expression profile of rejection-driving CD8EXP clones:")

    for panel_name, panel_data in signature.items():
        if not isinstance(panel_data, dict):
            continue
        # Identify upregulated genes (> 1.0 mean expression)
        high_genes = [f"{g}={v:.2f}" for g, v in panel_data.items() if v > 1.0]
        low_genes = [f"{g}={v:.2f}" for g, v in panel_data.items() if 0 < v <= 1.0]

        if high_genes:
            lines.append(f"  {panel_name} (elevated): {', '.join(high_genes)}")
        if low_genes:
            lines.append(f"  {panel_name} (low): {', '.join(low_genes)}")

    return "\n".join(lines)
