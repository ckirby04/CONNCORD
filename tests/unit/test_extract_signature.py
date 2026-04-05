"""Tests for CD8EXP gene signature extraction."""

import pytest

from apps.app4_rag.extract_signature import (
    GENE_PANELS,
    extract_cd8exp_signature,
    signature_to_text,
)

# Import fixture factory
from tests.fixtures.conftest import create_synthetic_adata


def test_extract_signature_basic():
    adata = create_synthetic_adata(patient_id="TXP-001")
    sig = extract_cd8exp_signature(adata, "TXP-001")

    assert sig["patient_id"] == "TXP-001"
    assert sig["is_regimen"] == "tacrolimus"
    assert sig["n_cd8exp_cells"] > 0
    assert sig["dominant_phenotype"] in ("activated", "exhausted", "resident_memory", "mixed")

    # All gene panels present
    for panel in GENE_PANELS:
        assert panel in sig
        assert isinstance(sig[panel], dict)


def test_extract_signature_gene_values_positive():
    adata = create_synthetic_adata(patient_id="TXP-001")
    sig = extract_cd8exp_signature(adata, "TXP-001")

    # Boosted genes should have elevated expression
    assert sig["activation"]["GZMB"] > 1.0
    assert sig["activation"]["PRF1"] > 1.0
    assert sig["fkbp_calcineurin"]["FKBP1A"] > 0.5


def test_extract_signature_invalid_patient():
    adata = create_synthetic_adata(patient_id="TXP-001")
    with pytest.raises(ValueError, match="No cells found"):
        extract_cd8exp_signature(adata, "NONEXISTENT")


def test_signature_to_text():
    adata = create_synthetic_adata(patient_id="TXP-001")
    sig = extract_cd8exp_signature(adata, "TXP-001")
    text = signature_to_text(sig)

    assert "TXP-001" in text
    assert "tacrolimus" in text
    assert "GZMB" in text


def test_extract_signature_all_patients():
    for pid in ["TXP-001", "TXP-002", "TXP-003"]:
        adata = create_synthetic_adata(patient_id=pid)
        sig = extract_cd8exp_signature(adata, pid)
        assert sig["patient_id"] == pid
