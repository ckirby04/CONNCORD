"""
Pinecone-enriched clonotype detection.

Combines the existing ensemble detector with database-backed alloreactivity
estimates, and auto-upserts high-confidence clones back to Pinecone.
"""

import logging
from typing import Dict, List, Optional

from apps.app2_clonotype.schemas import ClonotypePrediction

logger = logging.getLogger(__name__)


def detect_and_enrich(
    adata,
    patient_id: str,
    hla_context: Optional[Dict[str, str]] = None,
    auto_upsert_threshold: float = 0.8,
) -> List[ClonotypePrediction]:
    """
    Detect expanded clonotypes AND enrich each with Pinecone similarity evidence.

    Parameters
    ----------
    adata : AnnData
        Single-sample dataset with TCR annotations.
    patient_id : str
        Patient study code.
    hla_context : dict, optional
        Patient HLA alleles for filtered Pinecone queries.
    auto_upsert_threshold : float
        Auto-upsert clones with alloreactivity_probability above this threshold.

    Returns
    -------
    List of enriched ClonotypePrediction objects.
    """
    from apps.app2_clonotype.alloreactivity import AlloreactivityPredictor
    from apps.app2_clonotype.detector import ClonotypExpansionDetector
    from apps.app2_clonotype.features import build_all_features
    from tcr_db.query import estimate_alloreactivity
    from tcr_db.schemas import TCRRecord

    # Step 1: Run anomaly ensemble
    clone_df, freq, seq, expr = build_all_features(adata)
    if clone_df.empty:
        return []

    detector = ClonotypExpansionDetector()
    labels = clone_df["is_expanded"].astype(int)
    detector.fit(freq, seq, expr, labels=labels, ae_epochs=20)
    preds = detector.predict(freq, seq, expr)

    # Local alloreactivity predictor
    allo_predictor = AlloreactivityPredictor()
    allo_predictor.fit(clone_df)
    allo_probs = allo_predictor.predict(clone_df)

    # Step 2: Enrich each candidate with Pinecone evidence
    predictions = []
    upsert_candidates = []

    for i, (_, row) in enumerate(clone_df.iterrows()):
        p = preds[i]
        trb_cdr3 = str(row.get("TRB_cdr3", ""))

        # Query Pinecone for database evidence
        db_allo_prob = None
        db_confidence = "insufficient_data"
        db_n_supporting = 0
        db_top_match_cdr3 = None
        db_top_match_sim = None

        if trb_cdr3:
            try:
                db_result = estimate_alloreactivity(trb_cdr3, hla_context=hla_context)
                db_allo_prob = db_result.alloreactivity_probability
                db_confidence = db_result.confidence
                db_n_supporting = db_result.n_supporting_clones
                db_top_match_cdr3 = db_result.top_match_cdr3
                db_top_match_sim = db_result.top_match_similarity
            except Exception:
                logger.warning("Pinecone query failed for clone %s, using local predictor", trb_cdr3, exc_info=True)

        # Use database probability if available, fall back to local predictor
        final_allo_prob = db_allo_prob if db_allo_prob is not None else float(allo_probs[i])

        prediction = ClonotypePrediction(
            clone_id=row["clone_id"],
            TRA_cdr3=str(row.get("TRA_cdr3", "")),
            TRB_cdr3=trb_cdr3,
            clone_size=int(row["clone_id_size"]),
            expansion_score=p["expansion_score"],
            is_expanded_predicted=p["is_expanded_predicted"],
            confidence=p["confidence"],
            alloreactivity_probability=final_allo_prob,
            phenotype_cluster=str(row.get("cd8_subset", "unknown")),
            borderline_flag=p["borderline_flag"],
            component_scores=p["component_scores"],
            flag_for_expert_review=p["confidence"] == "borderline",
            alloreactivity_confidence=db_confidence,
            n_database_supporting_clones=db_n_supporting,
            top_database_match_cdr3=db_top_match_cdr3,
            top_database_match_similarity=db_top_match_sim,
        )
        predictions.append(prediction)

        # Step 3: Collect high-confidence clones for auto-upsert
        if final_allo_prob > auto_upsert_threshold and trb_cdr3:
            obs = adata.obs
            sample_obs = obs.iloc[0]
            upsert_candidates.append(TCRRecord(
                patient_id=patient_id,
                clone_id=row["clone_id"],
                TRA_cdr3=str(row.get("TRA_cdr3", "")),
                TRB_cdr3=trb_cdr3,
                TRB_v_gene=str(row.get("TRB_v_gene", "")),
                TRB_j_gene=str(row.get("TRB_j_gene", "")),
                is_regimen=str(sample_obs.get("is_regimen", "")),
                rejection_type=str(sample_obs.get("rejection_type", "")),
                banff_class=str(sample_obs.get("banff_class", "")),
                cd8_subset=str(row.get("cd8_subset", "")),
                clone_size=int(row["clone_id_size"]),
                post_transplant_day=int(sample_obs.get("post_transplant_day", 0)),
                alloreactivity_confirmed=False,
                alloreactivity_method="predicted",
                alloreactivity_probability=final_allo_prob,
            ))

    # Step 4: Auto-upsert to Pinecone
    if upsert_candidates:
        try:
            from tcr_db.indexer import PineconeIndexer

            indexer = PineconeIndexer()
            indexer.upsert_batch(upsert_candidates)
        except Exception:
            logger.warning("Pinecone batch upsert failed for %d clones", len(upsert_candidates), exc_info=True)

    return predictions
