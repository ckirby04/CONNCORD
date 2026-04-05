"""
Alloreactivity prediction for expanded clonotypes.

Trained on the 5 Jurkat 76 MLR-confirmed alloreactive TCR sequences from the
JCI paper as positive examples, with unexpanded clonotypes as negatives.

Features: V/J gene usage, CDR3 length, CDR3 physicochemical properties.
Output: alloreactivity probability [0, 1] per clonotype.
"""

from typing import List

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import StandardScaler

from apps.app2_clonotype.features import compute_charge, compute_hydrophobicity

# Known alloreactive TCRs from JCI 2023 Jurkat 76 MLR validation
# These are the positive training examples
KNOWN_ALLOREACTIVE_TCRS = [
    {"TRB_cdr3": "CASSLAPGATNEKLFF", "TRB_v_gene": "TRBV7-9", "TRB_j_gene": "TRBJ1-4"},
    {"TRB_cdr3": "CASSLGQAYEQYF", "TRB_v_gene": "TRBV7-9", "TRB_j_gene": "TRBJ2-7"},
    {"TRB_cdr3": "CASSQETQYF", "TRB_v_gene": "TRBV4-2", "TRB_j_gene": "TRBJ2-5"},
    {"TRB_cdr3": "CASSFSTCSANYGYTF", "TRB_v_gene": "TRBV6-1", "TRB_j_gene": "TRBJ1-2"},
    {"TRB_cdr3": "CASSYRGTEAFF", "TRB_v_gene": "TRBV6-5", "TRB_j_gene": "TRBJ1-1"},
]


def _extract_alloreactivity_features(cdr3: str, v_gene: str, j_gene: str) -> np.ndarray:
    """Extract features for alloreactivity prediction from a single TCR."""
    features = [
        len(cdr3) if cdr3 else 0,
        compute_charge(cdr3),
        compute_hydrophobicity(cdr3),
        # Count of each amino acid category
        sum(1 for aa in (cdr3 or "") if aa in "RKFH"),    # positive/aromatic
        sum(1 for aa in (cdr3 or "") if aa in "DE"),       # negative
        sum(1 for aa in (cdr3 or "") if aa in "AVILM"),    # hydrophobic
        sum(1 for aa in (cdr3 or "") if aa in "STCNQ"),    # polar
        sum(1 for aa in (cdr3 or "") if aa in "GP"),       # special
        # V gene family (numeric encoding of family number)
        _v_gene_family_num(v_gene),
        # J gene number
        _j_gene_num(j_gene),
    ]
    return np.array(features, dtype=np.float32)


def _v_gene_family_num(v_gene: str) -> float:
    """Extract numeric V gene family (e.g., TRBV7-9 -> 7)."""
    if not v_gene or v_gene == "unknown":
        return 0.0
    try:
        # Parse "TRBV7-9" -> 7
        family = v_gene.replace("TRBV", "").replace("TRAV", "").split("-")[0]
        return float(family)
    except (ValueError, IndexError):
        return 0.0


def _j_gene_num(j_gene: str) -> float:
    """Extract numeric J gene number (e.g., TRBJ2-1 -> 2.1)."""
    if not j_gene or j_gene == "unknown":
        return 0.0
    try:
        parts = j_gene.replace("TRBJ", "").replace("TRAJ", "").split("-")
        return float(parts[0]) + float(parts[1]) / 10 if len(parts) > 1 else float(parts[0])
    except (ValueError, IndexError):
        return 0.0


class AlloreactivityPredictor:
    """
    Predicts alloreactivity probability for TCR clonotypes.

    Uses gradient boosting trained on the small set of confirmed alloreactive
    TCRs from Jurkat 76 MLR experiments. Given only 5 positive examples,
    this model provides a rough probability score that improves as more
    MLR-validated TCRs become available.
    """

    def __init__(self):
        self.model = GradientBoostingClassifier(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.1,
            random_state=42,
        )
        self.scaler = StandardScaler()
        self._is_fitted = False

    def fit(self, clone_df: pd.DataFrame) -> dict:
        """
        Fit the alloreactivity predictor.

        Uses known alloreactive TCRs as positives and unexpanded clonotypes
        from clone_df as negatives.

        Parameters
        ----------
        clone_df : DataFrame
            Must have: TRB_cdr3, TRB_v_gene, TRB_j_gene, is_expanded.

        Returns
        -------
        dict with training metrics (LOO cross-validation on the tiny dataset).
        """
        # Build positive examples from known alloreactive TCRs
        pos_features = []
        for tcr in KNOWN_ALLOREACTIVE_TCRS:
            feats = _extract_alloreactivity_features(
                tcr["TRB_cdr3"], tcr["TRB_v_gene"], tcr["TRB_j_gene"]
            )
            pos_features.append(feats)

        # Build negative examples from unexpanded clonotypes
        neg_df = clone_df[~clone_df["is_expanded"]].head(20)  # limit negatives
        neg_features = []
        for _, row in neg_df.iterrows():
            feats = _extract_alloreactivity_features(
                str(row.get("TRB_cdr3", "")),
                str(row.get("TRB_v_gene", "unknown")),
                str(row.get("TRB_j_gene", "unknown")),
            )
            neg_features.append(feats)

        if not neg_features:
            # No negatives available — can't train
            self._is_fitted = False
            return {"error": "No negative examples available"}

        X = np.vstack(pos_features + neg_features)
        y = np.array([1] * len(pos_features) + [0] * len(neg_features))

        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)
        self._is_fitted = True

        # Leave-one-out CV on the tiny dataset for calibration
        metrics = self._loo_evaluate(X_scaled, y)
        return metrics

    def predict(self, clone_df: pd.DataFrame) -> np.ndarray:
        """
        Predict alloreactivity probability for each clonotype.

        Returns array of probabilities [0, 1].
        """
        if not self._is_fitted:
            return np.full(len(clone_df), 0.5)

        features = []
        for _, row in clone_df.iterrows():
            feats = _extract_alloreactivity_features(
                str(row.get("TRB_cdr3", "")),
                str(row.get("TRB_v_gene", "unknown")),
                str(row.get("TRB_j_gene", "unknown")),
            )
            features.append(feats)

        X = np.vstack(features)
        X_scaled = self.scaler.transform(X)
        probs = self.model.predict_proba(X_scaled)[:, 1]
        return probs

    def _loo_evaluate(self, X: np.ndarray, y: np.ndarray) -> dict:
        """Leave-one-out cross-validation for the tiny training set."""
        loo = LeaveOneOut()
        correct = 0
        total = 0

        for train_idx, test_idx in loo.split(X):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            model = GradientBoostingClassifier(
                n_estimators=50, max_depth=2, random_state=42
            )
            model.fit(X_train, y_train)
            pred = model.predict(X_test)
            correct += (pred == y_test).sum()
            total += 1

        return {
            "loo_accuracy": correct / max(total, 1),
            "n_positives": int(y.sum()),
            "n_negatives": int((1 - y).sum()),
            "n_total": len(y),
        }
