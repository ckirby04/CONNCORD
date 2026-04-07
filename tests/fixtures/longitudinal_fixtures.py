"""
Longitudinal ground truth fixtures from paper Tables 2.
Hardcoded timepoints for 4 patients with serial biopsies.
These contain NO real patient sequences — only aggregate counts and metadata.
"""

LONGITUDINAL_GROUND_TRUTH = {
    "TAC_3": {
        "is_regimen": "tacrolimus",
        "timepoints": [
            {
                "ptd": 217, "banff_class": "1B", "n_expanded": 26,
                "total_clonotypes": 336, "total_cells": 684,
            },
            {
                "ptd": 232, "banff_class": "BL", "n_expanded": 24,
                "total_clonotypes": 182, "total_cells": 383,
                "overlap_with_prior": 10,
                "notes": "CD8EXP freq 7.7%->13.2% despite improvement. CD8RM appeared.",
            },
            {
                "ptd": 295, "banff_class": "NR", "n_expanded": 5,
                "total_clonotypes": 95, "total_cells": 147,
                "overlap_with_prior": 3,
            },
        ],
    },
    "BELA_1": {
        "is_regimen": "belatacept",
        "timepoints": [
            {
                "ptd": 111, "banff_class": "2A", "n_expanded": 8,
                "total_clonotypes": 321, "total_cells": 401,
                "notes": "CD8EXP in CD8CIRCM + CD8ACTIV — belatacept-resistant memory phenotype",
            },
            {
                "ptd": 125, "banff_class": "BL", "n_expanded": 4,
                "total_clonotypes": 241, "total_cells": 274,
                "overlap_with_prior": 1,
                "notes": "Limited DEG changes despite histologic improvement",
            },
        ],
    },
    "ISCAL_1": {
        "is_regimen": "iscalimab",
        "timepoints": [
            {
                "ptd": 60, "banff_class": "1A", "n_expanded": 35,
                "total_clonotypes": 536, "total_cells": 728,
                "notes": "5 TCRs confirmed alloreactive — Pinecone ground truth",
            },
            {
                "ptd": 78, "banff_class": "NR", "n_expanded": 28,
                "total_clonotypes": 448, "total_cells": 583,
                "notes": "CD8ACTIV->CD8EXH. Freq 6.5%->6.3%. Treatment working.",
            },
            {
                "ptd": 336, "banff_class": "NR", "n_expanded": 1,
                "total_clonotypes": 43, "total_cells": 55,
                "notes": "ONE clone persisted 1 year as CD8RM (ZNF683+). Confirmed alloreactive.",
            },
        ],
    },
    "ISCAL_3": {
        "is_regimen": "iscalimab",
        "timepoints": [
            {
                "ptd": 137, "banff_class": "1B",
                "n_expanded_biopsy": 7, "n_expanded_urine": 11,
                "biopsy_urine_overlap": 4,
                "notes": "CD8RM in biopsy only — NOT in urine. Retained in kidney.",
            },
            {
                "ptd": 151, "banff_class": "1B",
                "n_expanded_biopsy": 43, "n_expanded_urine": 21,
                "biopsy_urine_overlap": 16,
                "notes": "ALL PTD 137 CD8EXP still present — treatment-refractory emerging",
            },
            {
                "ptd": 179, "banff_class": "BL",
                "n_expanded_biopsy": 18, "n_expanded_urine": 12,
                "biopsy_urine_overlap": 7,
                "notes": "72% previously observed. Majority shifted to CD8EXH.",
            },
            {
                "ptd": 291, "banff_class": "1B_mixed",
                "n_expanded_biopsy": 16, "n_expanded_urine": 3,
                "biopsy_urine_overlap": 1,
                "dsa_positive": True,
                "notes": "TREATMENT-REFRACTORY. New ZNF683+CD160+ clone = HIGHEST RISK PATTERN. DSA positive.",
            },
        ],
    },
}

# Phenotype transition risk table from JCI paper observations
PHENOTYPE_TRANSITION_RISK = {
    ("CD8RM", "CD8ACTIV"): "HIGH",      # Reactivation of resident memory -> escalate IS
    ("CD8EXH", "CD8ACTIV"): "HIGH",     # Re-emergence from exhaustion — dangerous
    ("CD8ACTIV", "CD8EXH"): "LOW",      # Exhaustion = treatment working
    ("CD8ACTIV", "CD8RM"): "MODERATE",  # Persistent but adapting
    ("CD8EXP", "CD8EXP"): "HIGH",       # Persistent expansion despite treatment
}

# Highest-risk pattern: new clone with this signature = immediate alert
PATHOGENIC_CD8RM_MARKERS = ["ZNF683", "CD160", "HOPX", "KLRB1", "CXCR6"]

# Urine-biopsy overlap ground truth from ISCAL_3 Figure 8C Venn diagrams
ISCAL3_URINE_BIOPSY_OVERLAP = {
    137: {"biopsy_only": 3, "overlap": 4, "urine_only": 7},
    151: {"biopsy_only": 27, "overlap": 16, "urine_only": 5},
    179: {"biopsy_only": 11, "overlap": 7, "urine_only": 5},
    291: {"biopsy_only": 15, "overlap": 1, "urine_only": 2},
}
