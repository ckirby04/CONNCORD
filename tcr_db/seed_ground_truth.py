"""
Seed the Pinecone TCR Similarity Database with the 5 confirmed alloreactive
TCRs from ISCAL_1 PTD 60 (Jurkat 76 MLR validation, Figure 3E).

Clone numbers 1, 2, 6, 8, 11 — extract exact CDR3 sequences from
ISCAL_1 filtered_contig_annotations.csv by matching the top expanded
clonotypes by clone size.

Run AFTER Phase 0 pipeline completes and clonotype calling is done.
"""

import logging
import os

import pandas as pd

logger = logging.getLogger(__name__)

# Ground truth alloreactive TCR records.
# TRA_cdr3 and TRB_cdr3 must be populated from NCBI data after Cell Ranger runs.
GROUND_TRUTH_ALLOREACTIVE_TCRS = [
    {
        "clone_label": f"ISCAL1_clone{n}",
        "patient_id": "ISCAL_1",
        "is_regimen": "iscalimab",
        "alloreactivity_confirmed": True,
        "alloreactivity_method": "Jurkat76_MLR",
        "post_transplant_day": 60,
        "banff_class": "1A",
        "rejection_type": "ACR",
        "cd8_subset": "CD8ACTIV",
        "TRA_cdr3": None,  # populate from NCBI data
        "TRB_cdr3": None,  # populate from NCBI data
    }
    for n in [1, 2, 6, 8, 11]
]


def extract_ground_truth_cdr3s(cellranger_outputs_dir: str = None) -> list:
    """
    Extract CDR3 sequences for the 5 confirmed alloreactive clones from ISCAL_1.

    Reads filtered_contig_annotations.csv and clonotypes.csv from ISCAL_1,
    identifies the top 5 expanded clonotypes by size, and maps their CDR3 sequences
    to the ground truth records.

    Returns list of dicts ready for Pinecone upsert.
    """
    if cellranger_outputs_dir is None:
        cellranger_outputs_dir = os.environ.get(
            "CELLRANGER_OUTPUTS",
            os.path.expanduser("~/alloscan/data/raw/PRJNA974568/cellranger_outputs"),
        )

    iscal1_dir = os.path.join(cellranger_outputs_dir, "ISCAL_1")
    contigs_path = os.path.join(iscal1_dir, "filtered_contig_annotations.csv")
    clonotypes_path = os.path.join(iscal1_dir, "clonotypes.csv")

    if not os.path.exists(contigs_path):
        logger.warning("ISCAL_1 contigs not found at %s — cannot extract ground truth", contigs_path)
        return []

    contigs = pd.read_csv(contigs_path)
    productive = contigs[contigs["productive"] == "True"]

    # Get top 5 expanded clonotypes by frequency
    if os.path.exists(clonotypes_path):
        clonotypes = pd.read_csv(clonotypes_path)
        top5 = clonotypes.nlargest(5, "frequency")
        top5_ids = top5["clonotype_id"].tolist()
    else:
        # Fall back to counting from contigs
        clone_sizes = productive["raw_clonotype_id"].value_counts()
        top5_ids = clone_sizes.head(5).index.tolist()

    records = []
    for i, clone_id in enumerate(top5_ids):
        clone_contigs = productive[productive["raw_clonotype_id"] == clone_id]

        tra_rows = clone_contigs[clone_contigs["chain"] == "TRA"]
        trb_rows = clone_contigs[clone_contigs["chain"] == "TRB"]

        tra_cdr3 = tra_rows["cdr3"].iloc[0] if not tra_rows.empty else ""
        trb_cdr3 = trb_rows["cdr3"].iloc[0] if not trb_rows.empty else ""
        trb_v = trb_rows["v_gene"].iloc[0] if not trb_rows.empty else ""
        trb_j = trb_rows["j_gene"].iloc[0] if not trb_rows.empty else ""

        if not trb_cdr3:
            logger.warning("Clone %s has no TRB CDR3 — skipping", clone_id)
            continue

        gt = GROUND_TRUTH_ALLOREACTIVE_TCRS[i].copy()
        gt["TRA_cdr3"] = tra_cdr3
        gt["TRB_cdr3"] = trb_cdr3
        gt["TRB_v_gene"] = trb_v
        gt["TRB_j_gene"] = trb_j
        gt["clone_id"] = clone_id
        gt["clone_size"] = len(clone_contigs["barcode"].unique())
        records.append(gt)

    return records


def seed_pinecone(records: list = None) -> int:
    """
    Upsert ground truth TCR records to Pinecone.
    Returns number of records upserted.
    """
    if records is None:
        records = extract_ground_truth_cdr3s()

    if not records:
        logger.warning("No ground truth records to seed")
        return 0

    from tcr_db.indexer import PineconeIndexer
    from tcr_db.schemas import TCRRecord

    indexer = PineconeIndexer()
    tcr_records = []
    for r in records:
        tcr_records.append(
            TCRRecord(
                patient_id=r["patient_id"],
                clone_id=r.get("clone_id", r["clone_label"]),
                TRA_cdr3=r.get("TRA_cdr3", ""),
                TRB_cdr3=r["TRB_cdr3"],
                TRB_v_gene=r.get("TRB_v_gene", ""),
                TRB_j_gene=r.get("TRB_j_gene", ""),
                is_regimen=r["is_regimen"],
                rejection_type=r["rejection_type"],
                banff_class=r["banff_class"],
                cd8_subset=r.get("cd8_subset", ""),
                clone_size=r.get("clone_size", 0),
                post_transplant_day=r["post_transplant_day"],
                alloreactivity_confirmed=r["alloreactivity_confirmed"],
                alloreactivity_method=r["alloreactivity_method"],
                alloreactivity_probability=1.0,
            )
        )

    count = indexer.upsert_batch(tcr_records)
    logger.info("Seeded Pinecone with %d ground truth TCRs", count)
    return count
