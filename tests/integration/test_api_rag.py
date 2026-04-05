"""Integration tests for the RAG API endpoints."""

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"


def test_drug_map():
    response = client.get("/v1/rag/drug-map")
    assert response.status_code == 200
    data = response.json()
    assert "tacrolimus" in data
    assert "belatacept" in data
    assert "primary_targets" in data["tacrolimus"]


@patch("apps.app4_rag.rag_engine.RAGEngine._call_claude")
def test_generate_report_mock(mock_claude):
    """Test report generation with mocked Claude API."""
    mock_claude.return_value = '''{
        "patient_id": "TXP-001",
        "is_regimen_current": "tacrolimus",
        "cd8exp_dominant_phenotype": "mixed",
        "drug_assessments": [
            {
                "drug": "tacrolimus",
                "current_regimen": true,
                "sensitivity_markers_present": ["FKBP1A"],
                "resistance_markers_present": [],
                "recommendation": "continue",
                "evidence_citations": ["Woodle JCI 2023"],
                "confidence": "high"
            }
        ],
        "primary_recommendation": "Continue tacrolimus.",
        "risk_flags": [],
        "comparator_cohorts": [],
        "confidence_overall": "high",
        "limitations": "Mock data only."
    }'''

    response = client.post(
        "/v1/rag/report",
        json={"patient_id": "TXP-001", "use_mock": True, "top_k": 5},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["report"]["patient_id"] == "TXP-001"
    assert data["mock_mode"] is True
    assert len(data["report"]["drug_assessments"]) >= 1


def test_generate_report_invalid_patient():
    """Test that an invalid patient ID returns 422."""
    with patch("apps.app4_rag.rag_engine.RAGEngine._call_claude") as mock_claude:
        mock_claude.return_value = '{}'
        response = client.post(
            "/v1/rag/report",
            json={"patient_id": "INVALID-999", "use_mock": True},
        )
        # Should get 422 because create_synthetic_adata will fail for unknown patient
        assert response.status_code == 422
