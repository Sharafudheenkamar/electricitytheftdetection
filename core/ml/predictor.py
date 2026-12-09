"""Prediction service that loads the persisted Random Forest pipeline.

The model is loaded once per process and reused. Predictions never retrain the
model and always arrange features in the exact training order.
"""
from __future__ import annotations

import threading
from decimal import Decimal
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .feature_config import FEATURE_NAMES, METADATA_PATH, MODEL_PATH
from .train_model import load_metadata


class ModelNotTrainedError(Exception):
    """Raised when a prediction is requested before the model is trained."""


class FeatureValidationError(Exception):
    """Raised when the supplied feature payload is incomplete or invalid."""


_load_lock = threading.Lock()
_cached_model = None
_cached_path = None
_cached_metadata = None


def model_available(model_path: Path | str = MODEL_PATH) -> bool:
    return Path(model_path).exists()


def load_model(model_path: Path | str = MODEL_PATH):
    """Load and cache the trained model pipeline."""
    global _cached_model, _cached_path, _cached_metadata
    model_path = Path(model_path)
    if not model_path.exists():
        raise ModelNotTrainedError(
            "The theft-detection model has not been trained yet. "
            "Run 'python manage.py train_theft_model' first."
        )
    with _load_lock:
        if _cached_model is None or _cached_path != str(model_path):
            _cached_model = joblib.load(model_path)
            _cached_path = str(model_path)
            _cached_metadata = load_metadata(METADATA_PATH)
        return _cached_model


def get_model_version() -> str:
    metadata = load_metadata(METADATA_PATH)
    if metadata:
        return metadata.get("model_version", "unknown")
    return "unknown"


def validate_features(feature_values: dict) -> list[float]:
    """Validate and order features for the model."""
    missing = [name for name in FEATURE_NAMES if name not in feature_values]
    if missing:
        raise FeatureValidationError(
            "Missing required features: " + ", ".join(missing)
        )

    ordered = []
    for name in FEATURE_NAMES:
        raw = feature_values[name]
        try:
            value = float(raw)
        except (TypeError, ValueError) as exc:
            raise FeatureValidationError(
                f"Feature '{name}' must be numeric, received {raw!r}."
            ) from exc
        if not np.isfinite(value):
            raise FeatureValidationError(f"Feature '{name}' must be finite.")
        ordered.append(value)
    return ordered


def predict(feature_values: dict, model_path: Path | str = MODEL_PATH) -> dict:
    """Return prediction, label and suspicious-class probability."""
    ordered = validate_features(feature_values)
    model = load_model(model_path)
    # Use a DataFrame so the fitted pipeline sees the same feature names it
    # was trained with (avoids scikit-learn feature-name warnings).
    X = pd.DataFrame([ordered], columns=FEATURE_NAMES)
    prediction = int(model.predict(X)[0])
    probabilities = model.predict_proba(X)[0]
    # Locate the suspicious class (1) robustly.
    class_index = list(model.named_steps["classifier"].classes_).index(1)
    probability = float(probabilities[class_index])
    return {
        "prediction": prediction,
        "label": "suspicious" if prediction == 1 else "normal",
        "suspicious_probability": round(probability, 4),
        "model_version": get_model_version(),
    }


def metadata() -> dict | None:
    return load_metadata(METADATA_PATH)


def clear_cache():
    """Reset the cached model (used by tests)."""
    global _cached_model, _cached_path, _cached_metadata
    with _load_lock:
        _cached_model = None
        _cached_path = None
        _cached_metadata = None
