"""
Full training pipeline for App 1 (Rejection Classifier).
Handles data splitting, training loop, evaluation, checkpointing, and early stopping.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from apps.app1_classifier.data_prep import prepare_dataset
from apps.app1_classifier.fusion import (
    BANFF_CLASSES,
    RESPONSE_CLASSES,
    RejectionClassifierTrainer,
)
from models.training.logger import TrainingLogger
from models.training.metrics import (
    binary_classification_metrics,
    calibration_metrics,
    multiclass_metrics,
)


def train_val_split(
    dataset: List[Dict[str, torch.Tensor]],
    val_fraction: float = 0.2,
    seed: int = 42,
) -> Tuple[List, List]:
    """Split dataset into train and validation sets."""
    rng = np.random.default_rng(seed)
    n = len(dataset)
    indices = rng.permutation(n)
    val_size = max(1, int(n * val_fraction))

    val_idx = indices[:val_size]
    train_idx = indices[val_size:]

    train_set = [dataset[i] for i in train_idx]
    val_set = [dataset[i] for i in val_idx]
    return train_set, val_set


def evaluate_classifier(
    trainer: RejectionClassifierTrainer,
    dataset: List[Dict[str, torch.Tensor]],
) -> Dict:
    """
    Run evaluation on a dataset split.
    Returns comprehensive metrics for all task heads.
    """
    all_rej_true = []
    all_rej_prob = []
    all_banff_true = []
    all_banff_pred = []
    all_resp_true = []
    all_resp_pred = []
    all_confidence = []
    predictions = []

    for sample in dataset:
        pred = trainer.predict(
            sample["cell_expr"],
            sample["pathway_scores"],
            sample["interaction_feats"],
        )

        rej_true = sample["rejection_label"].item()
        all_rej_true.append(rej_true)
        all_rej_prob.append(pred["rejection_probability"])
        all_banff_true.append(sample["banff_label"].item())
        all_banff_pred.append(BANFF_CLASSES.index(pred["banff_class_predicted"]))
        all_resp_true.append(sample["response_label"].item())
        all_resp_pred.append(RESPONSE_CLASSES.index(pred["treatment_response_predicted"]))
        all_confidence.append(pred["confidence_score"])

        predictions.append({
            "rejection_true": rej_true,
            "rejection_prob": pred["rejection_probability"],
            "banff_true": BANFF_CLASSES[sample["banff_label"].item()],
            "banff_pred": pred["banff_class_predicted"],
            "response_pred": pred["treatment_response_predicted"],
            "confidence": pred["confidence_score"],
            "action": pred["recommended_action"],
        })

    rej_true = np.array(all_rej_true)
    rej_prob = np.array(all_rej_prob)

    metrics = {
        "rejection": binary_classification_metrics(rej_true, rej_prob),
        "banff": multiclass_metrics(
            np.array(all_banff_true), np.array(all_banff_pred), BANFF_CLASSES
        ),
        "response": multiclass_metrics(
            np.array(all_resp_true), np.array(all_resp_pred), RESPONSE_CLASSES
        ),
        "calibration": calibration_metrics(rej_true, rej_prob),
        "mean_confidence": float(np.mean(all_confidence)),
    }

    return metrics, predictions


def run_training(
    adata,
    n_epochs: int = 50,
    val_fraction: float = 0.2,
    patience: int = 10,
    lr: float = 1e-3,
    pathway_dim: int = 30,
    interaction_dim: int = 50,
    checkpoint_dir: Optional[str] = None,
    run_name: Optional[str] = None,
) -> Dict:
    """
    Full training pipeline for the rejection classifier.

    Parameters
    ----------
    adata : AnnData
        Combined multi-sample dataset with rejection labels.
    n_epochs : int
        Maximum training epochs.
    val_fraction : float
        Fraction of samples for validation.
    patience : int
        Early stopping patience (epochs without val improvement).
    lr : float
        Learning rate.
    pathway_dim, interaction_dim : int
        Feature dimensions for pathway and interaction scales.
    checkpoint_dir : str, optional
        Directory to save model checkpoints.
    run_name : str, optional
        Name for this training run.

    Returns
    -------
    Dict with final metrics and training history.
    """
    logger = TrainingLogger("app1_classifier", run_name=run_name)

    # Prepare dataset
    dataset = prepare_dataset(adata, pathway_dim=pathway_dim, interaction_dim=interaction_dim)
    n_genes = dataset[0]["cell_expr"].shape[1]

    logger.log_config({
        "n_samples": len(dataset),
        "n_genes": n_genes,
        "n_epochs": n_epochs,
        "val_fraction": val_fraction,
        "patience": patience,
        "lr": lr,
        "pathway_dim": pathway_dim,
        "interaction_dim": interaction_dim,
    })

    # Split
    train_set, val_set = train_val_split(dataset, val_fraction)
    print(f"Training: {len(train_set)} samples, Validation: {len(val_set)} samples")

    # Initialize trainer
    trainer = RejectionClassifierTrainer(
        n_genes=n_genes,
        pathway_dim=pathway_dim,
        interaction_dim=interaction_dim,
        lr=lr,
    )

    # Training loop with early stopping
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0

    for epoch in range(n_epochs):
        # Train
        train_losses = []
        for sample in train_set:
            losses = trainer.train_step(
                cell_expr=sample["cell_expr"],
                pathway_scores=sample["pathway_scores"],
                interaction_feats=sample["interaction_feats"],
                rejection_label=sample["rejection_label"],
                banff_label=sample["banff_label"],
                response_label=sample["response_label"],
            )
            train_losses.append(losses)

        avg_train = {k: np.mean([l[k] for l in train_losses]) for k in train_losses[0]}

        # Validate
        val_metrics = None
        if val_set:
            val_losses = []
            trainer.model.eval()
            for sample in val_set:
                with torch.no_grad():
                    # Compute val loss without gradient
                    cell_expr = sample["cell_expr"].to(trainer.device)
                    pathway = sample["pathway_scores"].to(trainer.device)
                    interaction = sample["interaction_feats"].to(trainer.device)

                    outputs = trainer.model(cell_expr, pathway, interaction)
                    rej_loss = trainer.rejection_loss(
                        outputs["rejection_logit"],
                        sample["rejection_label"].float().to(trainer.device),
                    )
                    val_losses.append(rej_loss.item())

            avg_val_loss = np.mean(val_losses)
            val_metrics = {"rejection_loss": avg_val_loss}

            # Early stopping check
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                best_epoch = epoch
                epochs_without_improvement = 0
                # Save best checkpoint
                trainer.save(str(logger.checkpoint_dir / "best_model.pt"))
            else:
                epochs_without_improvement += 1

        logger.log_epoch(epoch, avg_train, val_metrics)

        if epoch % 10 == 0 or epoch == n_epochs - 1:
            val_info = f", val_loss={avg_val_loss:.4f}" if val_metrics else ""
            print(f"Epoch {epoch}: train_loss={avg_train['total']:.4f}{val_info}")

        if epochs_without_improvement >= patience:
            print(f"Early stopping at epoch {epoch} (best epoch: {best_epoch})")
            break

    # Load best model for final evaluation
    best_path = logger.checkpoint_dir / "best_model.pt"
    if best_path.exists():
        trainer.load(str(best_path))

    # Final evaluation on both splits
    print("\nEvaluating on training set...")
    train_metrics, train_preds = evaluate_classifier(trainer, train_set)
    logger.log_evaluation(train_metrics, split="train")
    logger.log_predictions(train_preds, split="train")

    if val_set:
        print("Evaluating on validation set...")
        val_eval_metrics, val_preds = evaluate_classifier(trainer, val_set)
        logger.log_evaluation(val_eval_metrics, split="val")
        logger.log_predictions(val_preds, split="val")
    else:
        val_eval_metrics = {}

    # Save final model
    trainer.save(str(logger.checkpoint_dir / "final_model.pt"))

    final = {
        "best_epoch": best_epoch,
        "train_auroc": train_metrics["rejection"].get("auroc"),
        "val_auroc": val_eval_metrics.get("rejection", {}).get("auroc") if val_eval_metrics else None,
    }
    logger.finish(final)

    print(f"\nTraining complete. Results saved to: {logger.run_dir}")
    print(f"  Train rejection AUROC: {train_metrics['rejection'].get('auroc', 'N/A')}")
    if val_eval_metrics:
        print(f"  Val rejection AUROC: {val_eval_metrics['rejection'].get('auroc', 'N/A')}")

    return {
        "train_metrics": train_metrics,
        "val_metrics": val_eval_metrics,
        "run_dir": str(logger.run_dir),
        "best_epoch": best_epoch,
    }
