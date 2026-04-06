"""
modules/model.py
══════════════════════════════════════════════════════════════
All machine-learning logic for AI Boy.

DESIGN DECISIONS (good for interviews):
  • RandomForest chosen for interpretability + robustness to
    noisy tabular data; no feature scaling required.
  • class_weight="balanced" handles any residual imbalance.
  • min_samples_leaf=3 prevents overfitting on the synthetic set.
  • Model is trained ONCE at startup and reused for all requests
    (stateless prediction — safe for concurrent Flask requests).
  • Pickle used for simplicity; joblib is a better prod choice.

SCALABILITY NOTES:
  • Swap RandomForest → XGBoost by changing __init__ only.
  • Replace pickle with MLflow model registry for versioning.
  • Add a /retrain endpoint to refresh model without restart.
══════════════════════════════════════════════════════════════
"""

import os
import pickle
import logging
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

logger = logging.getLogger(__name__)

# ── Paths & column names ──────────────────────────────────────────
MODEL_PATH   = os.path.join("data", "mood_model.pkl")
FEATURE_COLS = [
    "SleepHours",
    "ScreenTime",
    "UnlockCount",
    "SocialInteraction",
    "ActivityLevel",
]
TARGET_COL = "EmotionalState"


class MoodPredictor:
    """
    Wraps a RandomForestClassifier for mood detection.

    Public interface:
        .load_or_train(df)  → trains or loads from disk
        .predict(dict)      → returns prediction + probabilities
        .accuracy           → float, set after training
        .feature_importance → dict {feature: importance}
    """

    def __init__(self):
        # Hyperparameters tuned for ~800-row synthetic dataset
        self.model = RandomForestClassifier(
            n_estimators=150,
            max_depth=8,            # shallower trees = less overfitting
            min_samples_split=10,   # needs 10 samples to split a node
            min_samples_leaf=5,     # each leaf must have ≥5 samples
            max_features="sqrt",    # use sqrt(n_features) per split
            random_state=42,
            class_weight="balanced",
            n_jobs=-1,
        )
        self.label_encoder   = LabelEncoder()
        self.is_trained      = False
        self.classes_        = []
        self.accuracy        = 0.0
        self.cv_mean         = 0.0
        self.cv_std          = 0.0
        self.feature_importance = {}
        self.classification_report_str = ""

    # ── Training ──────────────────────────────────────────────────

    def train(self, df: pd.DataFrame) -> None:
        """
        Train the model on df and compute evaluation metrics.

        Args:
            df: DataFrame with FEATURE_COLS + TARGET_COL columns.

        Raises:
            ValueError: if required columns are missing.
        """
        # Validate columns
        missing = set(FEATURE_COLS + [TARGET_COL]) - set(df.columns)
        if missing:
            raise ValueError(f"Dataset missing columns: {missing}")

        logger.info(f"[model] Training on {len(df)} rows...")
        t0 = time.time()

        X     = df[FEATURE_COLS].values
        y     = df[TARGET_COL].values
        y_enc = self.label_encoder.fit_transform(y)
        self.classes_ = list(self.label_encoder.classes_)

        # Stratified split keeps class ratios in both halves
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
        )

        self.model.fit(X_train, y_train)
        self.is_trained = True

        # ── Evaluation ────────────────────────────────────────────
        y_pred       = self.model.predict(X_test)
        self.accuracy = round(float(accuracy_score(y_test, y_pred)), 4)

        # 5-fold cross-validation for a more honest accuracy estimate
        cv = cross_val_score(self.model, X, y_enc, cv=5, scoring="accuracy")
        self.cv_mean = round(float(cv.mean()), 4)
        self.cv_std  = round(float(cv.std()),  4)

        self.classification_report_str = classification_report(
            y_test, y_pred, target_names=self.classes_
        )

        # ── Feature importance ────────────────────────────────────
        raw = self.model.feature_importances_
        self.feature_importance = {
            feat: round(float(imp), 4)
            for feat, imp in zip(FEATURE_COLS, raw)
        }

        elapsed = round(time.time() - t0, 2)
        logger.info(f"[model] Training done in {elapsed}s")
        logger.info(f"[model] Test accuracy : {self.accuracy:.1%}")
        logger.info(f"[model] CV accuracy   : {self.cv_mean:.1%} ± {self.cv_std:.1%}")
        logger.info(f"[model] Feature importance: {self.feature_importance}")

    # ── Save / load ───────────────────────────────────────────────

    def save(self) -> None:
        """Persist model + encoder to disk."""
        os.makedirs("data", exist_ok=True)
        payload = {
            "model":   self.model,
            "encoder": self.label_encoder,
            "meta": {
                "accuracy":     self.accuracy,
                "cv_mean":      self.cv_mean,
                "cv_std":       self.cv_std,
                "feature_imp":  self.feature_importance,
                "classes":      self.classes_,
            }
        }
        with open(MODEL_PATH, "wb") as f:
            pickle.dump(payload, f)
        logger.info(f"[model] Saved to {MODEL_PATH}")

    def load(self) -> bool:
        """
        Load model from disk if it exists.

        Returns:
            True if loaded successfully, False if no file found.
        """
        if not os.path.exists(MODEL_PATH):
            logger.info("[model] No saved model found — will train fresh.")
            return False
        try:
            with open(MODEL_PATH, "rb") as f:
                payload = pickle.load(f)
            self.model              = payload["model"]
            self.label_encoder      = payload["encoder"]
            self.classes_           = list(self.label_encoder.classes_)
            self.is_trained         = True
            meta = payload.get("meta", {})
            self.accuracy           = meta.get("accuracy", 0.0)
            self.cv_mean            = meta.get("cv_mean",  0.0)
            self.feature_importance = meta.get("feature_imp", {})
            logger.info(f"[model] Loaded from disk. Accuracy: {self.accuracy:.1%}")
            return True
        except Exception as e:
            logger.warning(f"[model] Load failed ({e}) — retraining.")
            return False

    def load_or_train(self, df: pd.DataFrame) -> None:
        """Convenience: load saved model or train if absent/corrupt."""
        if not self.load():
            self.train(df)
            self.save()

    # ── Prediction ────────────────────────────────────────────────

    def predict(self, data_dict: dict) -> dict:
        """
        Predict mood from a dict of feature values.

        Args:
            data_dict: {SleepHours, ScreenTime, UnlockCount,
                        SocialInteraction, ActivityLevel}

        Returns:
            {prediction, probabilities, confidence}

        Raises:
            RuntimeError: if model has not been trained yet.
            ValueError:   if a required feature key is missing.
        """
        if not self.is_trained:
            raise RuntimeError("Model is not trained. Call load_or_train() first.")

        missing = set(FEATURE_COLS) - set(data_dict.keys())
        if missing:
            raise ValueError(f"Missing features: {missing}")

        features = np.array([[data_dict[c] for c in FEATURE_COLS]])
        idx      = self.model.predict(features)[0]
        proba    = self.model.predict_proba(features)[0]
        label    = self.label_encoder.inverse_transform([idx])[0]
        probs    = {
            cls: round(float(p), 3)
            for cls, p in zip(self.classes_, proba)
        }
        confidence = round(float(max(proba)), 3)

        logger.info(
            f"[model] Prediction: {label} "
            f"(conf={confidence:.0%}) | input={data_dict}"
        )

        return {
            "prediction":    label,
            "probabilities": probs,
            "confidence":    confidence,
        }
