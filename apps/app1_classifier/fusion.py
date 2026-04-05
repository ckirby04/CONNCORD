"""
Multi-Scale Fusion Rejection Classifier.

Combines three scales of biological signal:
  Scale 1: Cell-level gene expression (attention-based MIL)
  Scale 2: Pathway-level enrichment scores
  Scale 3: Cell-cell interaction features

Multi-task output heads:
  - Binary rejection prediction
  - Banff class (7-way: 1A, 1B, 2A, 2B, 3, borderline, none)
  - Treatment response (3-way: first_line, escalation, refractory)
  - Confidence calibration
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from apps.app1_classifier.cell_level_model import CellLevelEncoder, SampleLevelAggregator


BANFF_CLASSES = ["1A", "1B", "2A", "2B", "3", "borderline", "none"]
RESPONSE_CLASSES = ["first_line", "escalation_required", "refractory"]


class AsymmetricTverskyLoss(nn.Module):
    """
    Asymmetric Tversky loss for extreme class imbalance.
    Heavily penalizes false negatives (missed rejections).

    alpha: weight for false negatives (high → maximize sensitivity)
    beta: weight for false positives
    """

    def __init__(self, alpha: float = 0.7, beta: float = 0.3):
        super().__init__()
        self.alpha = alpha
        self.beta = beta

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = torch.sigmoid(pred)
        TP = (pred * target).sum()
        FP = (pred * (1 - target)).sum()
        FN = ((1 - pred) * target).sum()
        tversky = TP / (TP + self.alpha * FN + self.beta * FP + 1e-8)
        return 1 - tversky


class RejectionClassifier(nn.Module):
    """
    Multi-scale fusion model for rejection classification.

    Architecture:
        Cell embeddings (from CellLevelEncoder + attention aggregation)
        → concat with pathway scores + interaction features
        → fusion MLP
        → multi-task output heads
    """

    def __init__(
        self,
        n_genes: int = 100,
        cell_embedding_dim: int = 256,
        pathway_dim: int = 30,
        interaction_dim: int = 50,
        fusion_hidden: int = 256,
    ):
        super().__init__()

        # Scale 1: Cell-level
        self.cell_encoder = CellLevelEncoder(n_genes=n_genes, embedding_dim=cell_embedding_dim)
        self.aggregator = SampleLevelAggregator(embedding_dim=cell_embedding_dim)

        # Fusion layer
        total_dim = cell_embedding_dim + pathway_dim + interaction_dim
        self.fusion = nn.Sequential(
            nn.Linear(total_dim, fusion_hidden),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(fusion_hidden, 128),
            nn.ReLU(),
        )

        # Multi-task output heads
        self.rejection_head = nn.Linear(128, 1)           # binary rejection
        self.banff_head = nn.Linear(128, len(BANFF_CLASSES))  # 7-way Banff
        self.response_head = nn.Linear(128, len(RESPONSE_CLASSES))  # 3-way response
        self.confidence_head = nn.Linear(128, 1)           # calibrated confidence

    def forward(
        self,
        cell_expressions: torch.Tensor,
        pathway_scores: torch.Tensor,
        interaction_features: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass for a single biopsy sample.

        Parameters
        ----------
        cell_expressions : Tensor (n_cells, n_genes)
        pathway_scores : Tensor (pathway_dim,)
        interaction_features : Tensor (interaction_dim,)

        Returns
        -------
        Dict with keys: rejection_logit, banff_logits, response_logits,
                        confidence, attention_weights
        """
        # Scale 1: cell-level encoding + attention aggregation
        cell_embeddings = self.cell_encoder(cell_expressions)  # (n_cells, embed_dim)
        biopsy_embedding, attn_weights = self.aggregator(cell_embeddings)  # (embed_dim,)

        # Concatenate all scales
        fused = torch.cat([
            biopsy_embedding,
            pathway_scores,
            interaction_features,
        ], dim=-1)

        # Fusion MLP
        fused = self.fusion(fused)

        # Multi-task heads
        rejection_logit = self.rejection_head(fused).squeeze(-1)
        banff_logits = self.banff_head(fused)
        response_logits = self.response_head(fused)
        confidence = torch.sigmoid(self.confidence_head(fused)).squeeze(-1)

        return {
            "rejection_logit": rejection_logit,
            "banff_logits": banff_logits,
            "response_logits": response_logits,
            "confidence": confidence,
            "attention_weights": attn_weights,
        }


class RejectionClassifierTrainer:
    """
    Training and inference wrapper for the RejectionClassifier.

    Handles:
    - Multi-task loss computation
    - Training loop
    - Inference with structured output
    """

    def __init__(
        self,
        n_genes: int = 100,
        pathway_dim: int = 30,
        interaction_dim: int = 50,
        tversky_alpha: float = 0.7,
        tversky_beta: float = 0.3,
        lr: float = 1e-3,
        device: Optional[str] = None,
    ):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        self.model = RejectionClassifier(
            n_genes=n_genes,
            pathway_dim=pathway_dim,
            interaction_dim=interaction_dim,
        ).to(self.device)

        # Loss functions
        self.rejection_loss = AsymmetricTverskyLoss(alpha=tversky_alpha, beta=tversky_beta)
        self.banff_loss = nn.CrossEntropyLoss(
            weight=torch.ones(len(BANFF_CLASSES)).to(self.device)
        )
        self.response_loss = nn.CrossEntropyLoss()
        self.confidence_loss = nn.MSELoss()

        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)

    def train_step(
        self,
        cell_expr: torch.Tensor,
        pathway_scores: torch.Tensor,
        interaction_feats: torch.Tensor,
        rejection_label: torch.Tensor,
        banff_label: torch.Tensor,
        response_label: torch.Tensor,
    ) -> Dict[str, float]:
        """
        Single training step on one biopsy sample.

        Returns dict of loss components.
        """
        self.model.train()
        self.optimizer.zero_grad()

        cell_expr = cell_expr.to(self.device)
        pathway_scores = pathway_scores.to(self.device)
        interaction_feats = interaction_feats.to(self.device)
        rejection_label = rejection_label.to(self.device)
        banff_label = banff_label.to(self.device)
        response_label = response_label.to(self.device)

        outputs = self.model(cell_expr, pathway_scores, interaction_feats)

        # Multi-task loss
        loss_rej = self.rejection_loss(outputs["rejection_logit"], rejection_label.float())
        loss_banff = self.banff_loss(outputs["banff_logits"].unsqueeze(0), banff_label.unsqueeze(0))
        loss_resp = self.response_loss(outputs["response_logits"].unsqueeze(0), response_label.unsqueeze(0))

        # Confidence calibration: target confidence = 1 if prediction matches label
        pred_correct = (torch.sigmoid(outputs["rejection_logit"]) > 0.5) == rejection_label.bool()
        conf_target = pred_correct.float()
        loss_conf = self.confidence_loss(outputs["confidence"], conf_target)

        # Weighted total loss (rejection gets highest weight for clinical safety)
        total_loss = 0.5 * loss_rej + 0.25 * loss_banff + 0.15 * loss_resp + 0.1 * loss_conf

        total_loss.backward()
        self.optimizer.step()

        return {
            "total": total_loss.item(),
            "rejection": loss_rej.item(),
            "banff": loss_banff.item(),
            "response": loss_resp.item(),
            "confidence": loss_conf.item(),
        }

    def train_epoch(self, dataloader) -> Dict[str, float]:
        """
        Train for one epoch over a dataloader.

        Each item in dataloader should be a dict with:
            cell_expr, pathway_scores, interaction_feats,
            rejection_label, banff_label, response_label
        """
        epoch_losses = {}

        for batch in dataloader:
            losses = self.train_step(
                cell_expr=batch["cell_expr"],
                pathway_scores=batch["pathway_scores"],
                interaction_feats=batch["interaction_feats"],
                rejection_label=batch["rejection_label"],
                banff_label=batch["banff_label"],
                response_label=batch["response_label"],
            )

            for k, v in losses.items():
                epoch_losses.setdefault(k, []).append(v)

        return {k: np.mean(v) for k, v in epoch_losses.items()}

    @torch.no_grad()
    def predict(
        self,
        cell_expr: torch.Tensor,
        pathway_scores: torch.Tensor,
        interaction_feats: torch.Tensor,
    ) -> Dict:
        """
        Run inference on a single biopsy sample.

        Returns structured prediction dict.
        """
        self.model.eval()

        cell_expr = cell_expr.to(self.device)
        pathway_scores = pathway_scores.to(self.device)
        interaction_feats = interaction_feats.to(self.device)

        outputs = self.model(cell_expr, pathway_scores, interaction_feats)

        # Rejection probability
        rej_prob = torch.sigmoid(outputs["rejection_logit"]).item()

        # Banff class
        banff_probs = F.softmax(outputs["banff_logits"], dim=-1).cpu().numpy()
        banff_pred_idx = int(np.argmax(banff_probs))
        banff_pred = BANFF_CLASSES[banff_pred_idx]

        # Treatment response
        resp_probs = F.softmax(outputs["response_logits"], dim=-1).cpu().numpy()
        resp_pred_idx = int(np.argmax(resp_probs))
        resp_pred = RESPONSE_CLASSES[resp_pred_idx]

        # Confidence
        confidence = outputs["confidence"].item()

        # Attention weights (top contributing cells)
        attn = outputs["attention_weights"].squeeze(-1).cpu().numpy()

        # Recommended action based on probability and confidence
        if rej_prob > 0.7:
            action = "for_cause_biopsy"
        elif rej_prob > 0.3:
            action = "repeat_in_2wk"
        else:
            action = "routine_followup"

        return {
            "rejection_probability": rej_prob,
            "rejection_predicted": rej_prob > 0.5,
            "banff_class_predicted": banff_pred,
            "banff_class_probabilities": {
                cls: float(banff_probs[i]) for i, cls in enumerate(BANFF_CLASSES)
            },
            "treatment_response_predicted": resp_pred,
            "confidence_score": confidence,
            "attention_weights_top10": {
                f"cell_{idx}": float(attn[idx])
                for idx in np.argsort(attn)[-10:][::-1]
            },
            "recommended_action": action,
        }

    def save(self, path: str) -> None:
        """Save model checkpoint."""
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
        }, path)

    def load(self, path: str) -> None:
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
