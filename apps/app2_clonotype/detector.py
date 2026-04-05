"""
Clonotype Expansion Detector — three-model ensemble.

Model 1: Isolation Forest on frequency features (unsupervised anomaly detection)
Model 2: Random Forest classifier on sequence + expression features (supervised)
Model 3: Autoencoder on combined features (reconstruction-error anomaly detection)

The ensemble combines scores with tunable weights for maximum sensitivity.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from apps.app2_clonotype.schemas import ClonotypePrediction, ExpansionDetectionResult


class CDR3Autoencoder(nn.Module):
    """Autoencoder for anomaly detection on combined CDR3 + expression features."""

    def __init__(self, input_dim: int, latent_dim: int = 32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64), nn.ReLU(),
            nn.Linear(64, 128), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(128, input_dim),
        )

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z), z


class ClonotypExpansionDetector:
    """
    Ensemble detector for clonotype expansion.

    Combines three models that each capture different signals:
    - Isolation Forest: statistical anomalies in clone frequency
    - Random Forest: learned patterns from labeled data
    - Autoencoder: reconstruction error on feature space
    """

    def __init__(
        self,
        iso_contamination: float = 0.05,
        rf_n_estimators: int = 500,
        ae_latent_dim: int = 32,
        ensemble_weights: Tuple[float, float, float] = (0.3, 0.4, 0.3),
        threshold: float = 0.5,
    ):
        self.iso_forest = IsolationForest(
            contamination=iso_contamination,
            n_estimators=200,
            random_state=42,
        )
        self.rf_classifier = RandomForestClassifier(
            n_estimators=rf_n_estimators,
            class_weight={0: 1, 1: 20},
            max_features="sqrt",
            random_state=42,
        )
        self.ae_latent_dim = ae_latent_dim
        self.autoencoder: Optional[CDR3Autoencoder] = None

        self.freq_scaler = StandardScaler()
        self.seq_scaler = StandardScaler()
        self.expr_scaler = StandardScaler()
        self.combined_scaler = StandardScaler()

        self.ensemble_weights = ensemble_weights
        self.threshold = threshold
        self._is_fitted = False
        self._has_labels = False

    def fit(
        self,
        freq_features: pd.DataFrame,
        seq_features: pd.DataFrame,
        expr_features: pd.DataFrame,
        labels: Optional[pd.Series] = None,
        ae_epochs: int = 50,
        ae_lr: float = 1e-3,
    ) -> None:
        """
        Fit all three models.

        Parameters
        ----------
        freq_features, seq_features, expr_features : DataFrame
            Aligned feature DataFrames from features.py.
        labels : Series, optional
            Binary expansion labels (1=expanded, 0=not). If None,
            the RF classifier is skipped and only unsupervised models are used.
        ae_epochs : int
            Training epochs for the autoencoder.
        ae_lr : float
            Learning rate for the autoencoder.
        """
        # Scale features
        freq_scaled = self.freq_scaler.fit_transform(freq_features.fillna(0))
        seq_scaled = self.seq_scaler.fit_transform(seq_features.fillna(0))
        expr_scaled = self.expr_scaler.fit_transform(expr_features.fillna(0))

        # Model 1: Isolation Forest on frequency features
        self.iso_forest.fit(freq_scaled)

        # Model 2: Random Forest (only if labels available)
        if labels is not None:
            combined_for_rf = np.hstack([freq_scaled, seq_scaled, expr_scaled])
            self.rf_classifier.fit(combined_for_rf, labels.astype(int))
            self._has_labels = True

        # Model 3: Autoencoder on combined features
        combined = np.hstack([seq_scaled, expr_scaled])
        combined_scaled = self.combined_scaler.fit_transform(combined).astype(np.float32)

        input_dim = combined_scaled.shape[1]
        self.autoencoder = CDR3Autoencoder(input_dim, self.ae_latent_dim)
        self._train_autoencoder(combined_scaled, epochs=ae_epochs, lr=ae_lr)

        self._is_fitted = True

    def _train_autoencoder(
        self,
        data: np.ndarray,
        epochs: int = 50,
        lr: float = 1e-3,
        batch_size: int = 32,
    ) -> None:
        """Train the autoencoder on normal data for anomaly detection."""
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.autoencoder.to(device)
        self.autoencoder.train()

        tensor_data = torch.FloatTensor(data).to(device)
        dataset = TensorDataset(tensor_data, tensor_data)
        loader = DataLoader(dataset, batch_size=min(batch_size, len(data)), shuffle=True)

        optimizer = torch.optim.Adam(self.autoencoder.parameters(), lr=lr)
        criterion = nn.MSELoss()

        for epoch in range(epochs):
            total_loss = 0.0
            for batch_x, _ in loader:
                optimizer.zero_grad()
                recon, _ = self.autoencoder(batch_x)
                loss = criterion(recon, batch_x)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

    def predict(
        self,
        freq_features: pd.DataFrame,
        seq_features: pd.DataFrame,
        expr_features: pd.DataFrame,
    ) -> List[Dict]:
        """
        Predict expansion scores for each clonotype.

        Returns list of dicts with scores per clonotype.
        """
        if not self._is_fitted:
            raise RuntimeError("Detector not fitted. Call fit() first.")

        freq_scaled = self.freq_scaler.transform(freq_features.fillna(0))
        seq_scaled = self.seq_scaler.transform(seq_features.fillna(0))
        expr_scaled = self.expr_scaler.transform(expr_features.fillna(0))

        # Model 1: Isolation Forest anomaly scores
        iso_scores = self._iso_forest_score(freq_scaled)

        # Model 2: Random Forest probabilities
        if self._has_labels:
            combined_for_rf = np.hstack([freq_scaled, seq_scaled, expr_scaled])
            rf_scores = self.rf_classifier.predict_proba(combined_for_rf)[:, 1]
        else:
            rf_scores = np.full(len(freq_scaled), 0.5)

        # Model 3: Autoencoder reconstruction error
        combined = np.hstack([seq_scaled, expr_scaled])
        combined_scaled = self.combined_scaler.transform(combined).astype(np.float32)
        ae_scores = self._autoencoder_score(combined_scaled)

        # Ensemble
        w1, w2, w3 = self.ensemble_weights
        ensemble_scores = w1 * iso_scores + w2 * rf_scores + w3 * ae_scores

        results = []
        for i in range(len(ensemble_scores)):
            score = float(ensemble_scores[i])
            results.append({
                "expansion_score": score,
                "is_expanded_predicted": score > self.threshold,
                "confidence": self._calibrate_confidence(score),
                "borderline_flag": 0.35 <= score <= 0.65,
                "component_scores": {
                    "frequency_anomaly": float(iso_scores[i]),
                    "sequence_classifier": float(rf_scores[i]),
                    "expression_reconstruction": float(ae_scores[i]),
                },
            })

        return results

    def _iso_forest_score(self, X: np.ndarray) -> np.ndarray:
        """Convert Isolation Forest decision function to [0, 1] anomaly scores."""
        raw = self.iso_forest.decision_function(X)
        # decision_function: negative = anomaly, positive = normal
        # Convert to: high = more anomalous (likely expanded)
        scores = -raw
        # Normalize to [0, 1]
        scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)
        return scores

    def _autoencoder_score(self, X: np.ndarray) -> np.ndarray:
        """Compute reconstruction error as anomaly score."""
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.autoencoder.eval()
        self.autoencoder.to(device)

        with torch.no_grad():
            tensor_x = torch.FloatTensor(X).to(device)
            recon, _ = self.autoencoder(tensor_x)
            errors = torch.mean((recon - tensor_x) ** 2, dim=1).cpu().numpy()

        # Normalize to [0, 1]
        errors = (errors - errors.min()) / (errors.max() - errors.min() + 1e-8)
        return errors

    def _calibrate_confidence(self, score: float) -> str:
        """Map ensemble score to confidence level."""
        if score > 0.8 or score < 0.2:
            return "high"
        elif score > 0.65 or score < 0.35:
            return "moderate"
        else:
            return "borderline"

    def save(self, path: Path) -> None:
        """Save all model components."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        import joblib
        joblib.dump(self.iso_forest, path / "iso_forest.joblib")
        joblib.dump(self.freq_scaler, path / "freq_scaler.joblib")
        joblib.dump(self.seq_scaler, path / "seq_scaler.joblib")
        joblib.dump(self.expr_scaler, path / "expr_scaler.joblib")
        joblib.dump(self.combined_scaler, path / "combined_scaler.joblib")

        if self._has_labels:
            joblib.dump(self.rf_classifier, path / "rf_classifier.joblib")

        if self.autoencoder is not None:
            torch.save(self.autoencoder.state_dict(), path / "autoencoder.pt")

        meta = {
            "ensemble_weights": list(self.ensemble_weights),
            "threshold": self.threshold,
            "has_labels": self._has_labels,
            "ae_latent_dim": self.ae_latent_dim,
            "saved_at": datetime.now().isoformat(),
        }
        (path / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    def load(self, path: Path) -> None:
        """Load all model components."""
        path = Path(path)
        import joblib

        self.iso_forest = joblib.load(path / "iso_forest.joblib")
        self.freq_scaler = joblib.load(path / "freq_scaler.joblib")
        self.seq_scaler = joblib.load(path / "seq_scaler.joblib")
        self.expr_scaler = joblib.load(path / "expr_scaler.joblib")
        self.combined_scaler = joblib.load(path / "combined_scaler.joblib")

        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        self.ensemble_weights = tuple(meta["ensemble_weights"])
        self.threshold = meta["threshold"]
        self._has_labels = meta["has_labels"]
        self.ae_latent_dim = meta["ae_latent_dim"]

        if self._has_labels:
            self.rf_classifier = joblib.load(path / "rf_classifier.joblib")

        ae_path = path / "autoencoder.pt"
        if ae_path.exists():
            # Need to know input_dim — infer from scaler
            input_dim = self.combined_scaler.n_features_in_
            self.autoencoder = CDR3Autoencoder(input_dim, self.ae_latent_dim)
            self.autoencoder.load_state_dict(torch.load(ae_path, weights_only=True))

        self._is_fitted = True
