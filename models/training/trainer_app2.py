"""
Full training pipeline for App 2 (Clonotype Expansion Detector).
Handles data prep, model fitting, evaluation, and logging.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from apps.app2_clonotype.alloreactivity import AlloreactivityPredictor
from apps.app2_clonotype.detector import ClonotypExpansionDetector
from apps.app2_clonotype.features import build_all_features
from models.training.logger import TrainingLogger
from models.training.metrics import (
    binary_classification_metrics,
    calibration_metrics,
    expansion_detection_metrics,
)


def train_val_split_clones(
    clone_df: pd.DataFrame,
    freq: pd.DataFrame,
    seq: pd.DataFrame,
    expr: pd.DataFrame,
    val_fraction: float = 0.2,
    seed: int = 42,
) -> Tuple:
    """Split clone-level data into train/val sets, stratified by expansion status."""
    rng = np.random.default_rng(seed)
    n = len(clone_df)

    # Stratified split
    expanded_idx = clone_df.index[clone_df["is_expanded"]].tolist()
    unexpanded_idx = clone_df.index[~clone_df["is_expanded"]].tolist()

    rng.shuffle(expanded_idx)
    rng.shuffle(unexpanded_idx)

    n_val_exp = max(1, int(len(expanded_idx) * val_fraction))
    n_val_unexp = max(1, int(len(unexpanded_idx) * val_fraction))

    val_idx = expanded_idx[:n_val_exp] + unexpanded_idx[:n_val_unexp]
    train_idx = expanded_idx[n_val_exp:] + unexpanded_idx[n_val_unexp:]

    return (
        clone_df.loc[train_idx], freq.loc[train_idx], seq.loc[train_idx], expr.loc[train_idx],
        clone_df.loc[val_idx], freq.loc[val_idx], seq.loc[val_idx], expr.loc[val_idx],
    )


def evaluate_detector(
    detector: ClonotypExpansionDetector,
    clone_df: pd.DataFrame,
    freq: pd.DataFrame,
    seq: pd.DataFrame,
    expr: pd.DataFrame,
) -> Tuple[Dict, List[Dict]]:
    """Evaluate the detector on a dataset split."""
    preds = detector.predict(freq, seq, expr)
    labels = clone_df["is_expanded"].astype(int).values
    scores = np.array([p["expansion_score"] for p in preds])

    metrics = expansion_detection_metrics(labels, scores, threshold=detector.threshold)
    metrics["calibration"] = calibration_metrics(labels, scores)

    predictions = []
    for i, (_, row) in enumerate(clone_df.iterrows()):
        predictions.append({
            "clone_id": row["clone_id"],
            "true_expanded": bool(row["is_expanded"]),
            "expansion_score": preds[i]["expansion_score"],
            "predicted_expanded": preds[i]["is_expanded_predicted"],
            "confidence": preds[i]["confidence"],
            "component_scores": preds[i]["component_scores"],
        })

    return metrics, predictions


def run_training(
    adata,
    ae_epochs: int = 50,
    val_fraction: float = 0.2,
    ensemble_weights: Tuple[float, float, float] = (0.3, 0.4, 0.3),
    threshold: float = 0.5,
    run_name: Optional[str] = None,
) -> Dict:
    """
    Full training pipeline for the clonotype expansion detector.

    Parameters
    ----------
    adata : AnnData
        Dataset with TCR annotations and expansion labels.
    ae_epochs : int
        Training epochs for the autoencoder component.
    val_fraction : float
        Fraction for validation.
    ensemble_weights : tuple
        Weights for (IsoForest, RF, Autoencoder).
    threshold : float
        Operating threshold for expansion detection.
    run_name : str, optional
        Name for this training run.

    Returns
    -------
    Dict with metrics, predictions, and run directory.
    """
    logger = TrainingLogger("app2_clonotype", run_name=run_name)

    # Build features
    clone_df, freq, seq, expr = build_all_features(adata)
    print(f"Total clonotypes: {len(clone_df)}")
    print(f"Expanded: {clone_df['is_expanded'].sum()}, Unexpanded: {(~clone_df['is_expanded']).sum()}")

    logger.log_config({
        "n_clonotypes": len(clone_df),
        "n_expanded": int(clone_df["is_expanded"].sum()),
        "ae_epochs": ae_epochs,
        "val_fraction": val_fraction,
        "ensemble_weights": list(ensemble_weights),
        "threshold": threshold,
        "freq_features": list(freq.columns),
        "seq_features": list(seq.columns),
        "expr_features": list(expr.columns),
    })

    # Split
    (train_df, train_freq, train_seq, train_expr,
     val_df, val_freq, val_seq, val_expr) = train_val_split_clones(
        clone_df, freq, seq, expr, val_fraction
    )
    print(f"Train: {len(train_df)}, Val: {len(val_df)}")

    # Fit detector on training data
    detector = ClonotypExpansionDetector(
        ensemble_weights=ensemble_weights,
        threshold=threshold,
    )
    train_labels = train_df["is_expanded"].astype(int)
    detector.fit(train_freq, train_seq, train_expr, labels=train_labels, ae_epochs=ae_epochs)

    # Evaluate
    print("\nEvaluating on training set...")
    train_metrics, train_preds = evaluate_detector(detector, train_df, train_freq, train_seq, train_expr)
    logger.log_evaluation(train_metrics, split="train")
    logger.log_predictions(train_preds, split="train")

    print("Evaluating on validation set...")
    val_metrics, val_preds = evaluate_detector(detector, val_df, val_freq, val_seq, val_expr)
    logger.log_evaluation(val_metrics, split="val")
    logger.log_predictions(val_preds, split="val")

    # Alloreactivity predictor
    print("\nTraining alloreactivity predictor...")
    allo = AlloreactivityPredictor()
    allo_metrics = allo.fit(clone_df)
    allo_probs = allo.predict(clone_df)
    logger.log_evaluation({"alloreactivity": allo_metrics}, split="alloreactivity")

    # Save models
    model_dir = logger.checkpoint_dir / "detector"
    detector.save(model_dir)
    print(f"Detector saved to {model_dir}")

    # Summary
    final = {
        "train_sensitivity": train_metrics.get("sensitivity"),
        "train_auroc": train_metrics.get("auroc"),
        "val_sensitivity": val_metrics.get("sensitivity"),
        "val_auroc": val_metrics.get("auroc"),
        "val_ppv": val_metrics.get("ppv_at_threshold"),
    }
    logger.finish(final)

    print(f"\nTraining complete. Results saved to: {logger.run_dir}")
    print(f"  Train AUROC: {train_metrics.get('auroc', 'N/A')}")
    print(f"  Val AUROC: {val_metrics.get('auroc', 'N/A')}")
    print(f"  Val sensitivity: {val_metrics.get('sensitivity', 'N/A')}")

    return {
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "alloreactivity_metrics": allo_metrics,
        "run_dir": str(logger.run_dir),
    }
