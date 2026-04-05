"""Tests for the TCR Similarity Database module."""

from unittest.mock import MagicMock, patch

from tcr_db.schemas import AlloreactivityEstimate, SimilarityResult, TCRRecord


def test_tcr_record_schema():
    record = TCRRecord(
        patient_id="TXP-001",
        clone_id="clone_1",
        TRB_cdr3="CASSLAPGATNEKLFF",
        TRA_cdr3="CAVSDLEPNSSASKIIF",
        TRB_v_gene="TRBV7-9",
        TRB_j_gene="TRBJ1-1",
        hla_dr="DRB1*04:01",
        is_regimen="tacrolimus",
        rejection_type="ACR",
        banff_class="1A",
        cd8_subset="CD8ACTIV",
        clone_size=5,
        post_transplant_day=60,
        alloreactivity_confirmed=True,
        alloreactivity_method="MLR",
        alloreactivity_probability=0.95,
    )
    assert record.patient_id == "TXP-001"
    assert record.alloreactivity_confirmed is True


def test_tcr_record_defaults():
    record = TCRRecord(patient_id="TXP-002", clone_id="c1", TRB_cdr3="CASSLQGATEAFF")
    assert record.hla_a == ""
    assert record.alloreactivity_confirmed is False
    assert record.alloreactivity_probability is None


def test_tcr_record_rejects_empty_cdr3():
    import pytest
    with pytest.raises(Exception):
        TCRRecord(patient_id="TXP-002", clone_id="c1", TRB_cdr3="")


def test_tcr_record_rejects_invalid_cdr3():
    import pytest
    with pytest.raises(Exception):
        TCRRecord(patient_id="TXP-002", clone_id="c1", TRB_cdr3="CASS123")


def test_similarity_result_schema():
    result = SimilarityResult(
        clone_id="clone_5",
        TRB_cdr3="CASSLAPGATNEKLFF",
        similarity_score=0.94,
        alloreactivity_confirmed=True,
        alloreactivity_probability=0.9,
        rejection_type="ACR",
        is_regimen="tacrolimus",
    )
    assert result.similarity_score == 0.94


def test_alloreactivity_estimate_defaults():
    est = AlloreactivityEstimate()
    assert est.alloreactivity_probability is None
    assert est.confidence == "insufficient_data"
    assert est.n_supporting_clones == 0


def test_alloreactivity_estimate_populated():
    est = AlloreactivityEstimate(
        alloreactivity_probability=0.82,
        confidence="high",
        n_supporting_clones=7,
        top_match_similarity=0.96,
        top_match_cdr3="CASSLAPGATNEKLFF",
    )
    assert est.confidence == "high"
    assert est.n_supporting_clones == 7


def test_estimate_alloreactivity_logic():
    """Test the weighted scoring logic in estimate_alloreactivity."""
    # Mock the query function to return controlled results
    mock_neighbors = [
        SimilarityResult(
            clone_id="c1", TRB_cdr3="AAA", similarity_score=0.9,
            alloreactivity_confirmed=True,
        ),
        SimilarityResult(
            clone_id="c2", TRB_cdr3="BBB", similarity_score=0.8,
            alloreactivity_confirmed=True,
        ),
        SimilarityResult(
            clone_id="c3", TRB_cdr3="CCC", similarity_score=0.7,
            alloreactivity_confirmed=False,
        ),
    ]

    with patch("tcr_db.query.query_similar_tcrs", return_value=mock_neighbors):
        from tcr_db.query import estimate_alloreactivity
        result = estimate_alloreactivity("TESTCDR3")

    assert result.alloreactivity_probability is not None
    # Weighted: (0.9*1.0 + 0.8*1.0 + 0.7*0.0) / (0.9 + 0.8 + 0.7) = 1.7/2.4 ≈ 0.708
    assert abs(result.alloreactivity_probability - (1.7 / 2.4)) < 0.01
    assert result.confidence == "moderate"  # 2 confirmed neighbors
    assert result.n_supporting_clones == 2
    assert result.top_match_cdr3 == "AAA"


def test_estimate_alloreactivity_no_neighbors():
    """No neighbors returns default insufficient_data estimate."""
    with patch("tcr_db.query.query_similar_tcrs", return_value=[]):
        from tcr_db.query import estimate_alloreactivity
        result = estimate_alloreactivity("TESTCDR3")

    assert result.alloreactivity_probability is None
    assert result.confidence == "insufficient_data"


def test_estimate_alloreactivity_high_confidence():
    """5+ confirmed neighbors gives high confidence."""
    mock_neighbors = [
        SimilarityResult(
            clone_id=f"c{i}", TRB_cdr3=f"SEQ{i}", similarity_score=0.9 - i * 0.05,
            alloreactivity_confirmed=True,
        )
        for i in range(6)
    ]

    with patch("tcr_db.query.query_similar_tcrs", return_value=mock_neighbors):
        from tcr_db.query import estimate_alloreactivity
        result = estimate_alloreactivity("TESTCDR3")

    assert result.confidence == "high"
    assert result.n_supporting_clones == 6
