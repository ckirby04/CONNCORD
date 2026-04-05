"""Tests for App 4 Pydantic schemas."""

from apps.app4_rag.schemas import DrugAssessment, ISReport, RiskFlag


def test_drug_assessment_valid():
    da = DrugAssessment(
        drug="tacrolimus",
        current_regimen=True,
        sensitivity_markers_present=["FKBP1A"],
        resistance_markers_present=[],
        recommendation="continue",
        evidence_citations=["Woodle JCI 2023"],
        confidence="high",
    )
    assert da.drug == "tacrolimus"
    assert da.recommendation == "continue"


def test_is_report_low_confidence_flags_review():
    report = ISReport(
        patient_id="TXP-001",
        is_regimen_current="tacrolimus",
        cd8exp_dominant_phenotype="mixed",
        drug_assessments=[],
        primary_recommendation="Insufficient data",
        confidence_overall="low",
        limitations="Limited evidence",
    )
    assert report.flag_for_expert_review is True


def test_is_report_high_confidence_no_flag():
    report = ISReport(
        patient_id="TXP-001",
        is_regimen_current="tacrolimus",
        cd8exp_dominant_phenotype="activated",
        drug_assessments=[],
        primary_recommendation="Continue current regimen",
        confidence_overall="high",
        limitations="None",
    )
    assert report.flag_for_expert_review is False


def test_is_report_serialization():
    report = ISReport(
        patient_id="TXP-001",
        is_regimen_current="belatacept",
        cd8exp_dominant_phenotype="exhausted",
        drug_assessments=[
            DrugAssessment(
                drug="everolimus",
                current_regimen=False,
                sensitivity_markers_present=["RPTOR", "RICTOR"],
                resistance_markers_present=[],
                recommendation="add",
                evidence_citations=["Kaplan 2020"],
                confidence="high",
            )
        ],
        primary_recommendation="Add everolimus",
        risk_flags=[
            RiskFlag(
                flag="mTOR hyperactivation",
                supporting_genes=["RPTOR", "RICTOR"],
                clinical_implication="Belatacept resistance likely",
            )
        ],
        confidence_overall="moderate",
        limitations="Small cohort",
    )
    data = report.model_dump()
    assert data["patient_id"] == "TXP-001"
    assert len(data["drug_assessments"]) == 1
    assert len(data["risk_flags"]) == 1

    # Round-trip
    report2 = ISReport(**data)
    assert report2.patient_id == report.patient_id
