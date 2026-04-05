#!/usr/bin/env python
"""
Demo script: generates IS recommendation reports for 3 synthetic patients.
Run: python scripts/demo.py
"""

import json
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from apps.app4_rag.rag_engine import RAGEngine
from tests.fixtures.conftest import create_synthetic_adata


def main():
    print("=" * 70)
    print("  Transplant AI — RAG Immunosuppression Advisor Demo")
    print("=" * 70)
    print()

    engine = RAGEngine(use_mock=True)
    patients = ["TXP-001", "TXP-002", "TXP-003"]

    for pid in patients:
        print(f"\n{'-' * 70}")
        print(f"  Generating report for {pid}...")
        print(f"{'-' * 70}")

        adata = create_synthetic_adata(patient_id=pid)
        report = engine.generate_report_from_adata(adata, pid, top_k=5)

        print(f"\n  Patient:    {report.patient_id}")
        print(f"  Regimen:    {report.is_regimen_current}")
        print(f"  Phenotype:  {report.cd8exp_dominant_phenotype}")
        print(f"  Confidence: {report.confidence_overall}")
        if report.flag_for_expert_review:
            print(f"  *** FLAGGED FOR EXPERT REVIEW ***")

        print(f"\n  Primary Recommendation:")
        print(f"    {report.primary_recommendation}")

        print(f"\n  Drug Assessments:")
        for da in report.drug_assessments:
            current = " (current)" if da.current_regimen else ""
            print(f"    {da.drug}{current}: {da.recommendation.upper()} [{da.confidence}]")
            if da.sensitivity_markers_present:
                print(f"      Sensitivity: {', '.join(da.sensitivity_markers_present)}")
            if da.resistance_markers_present:
                print(f"      Resistance: {', '.join(da.resistance_markers_present)}")
            if da.evidence_citations:
                print(f"      Evidence: {'; '.join(da.evidence_citations[:2])}")

        if report.risk_flags:
            print(f"\n  Risk Flags:")
            for rf in report.risk_flags:
                print(f"    - {rf.flag}")
                print(f"      {rf.clinical_implication}")

        print(f"\n  Limitations: {report.limitations}")

    print(f"\n{'=' * 70}")
    print("  Demo complete. To start the API server:")
    print("    uvicorn api.main:app --reload")
    print("  Then open: http://localhost:8000/static/index.html")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
