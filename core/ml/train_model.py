"""Train the Random Forest theft-detection model.

Steps: load the synthetic CSV, validate columns, impute missing values, drop
duplicates, perform a group-aware train/test split, train, evaluate, and save
both the model artifact and a JSON metadata file used by the dashboards.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline

from .feature_config import (
    DATASET_PATH,
    FEATURE_NAMES,
    GROUP_COLUMN,
    MAX_DEPTH,
    METADATA_PATH,
    MODEL_NAME,
    MODEL_PATH,
    N_ESTIMATORS,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
)


class DatasetValidationError(Exception):
    """Raised when the synthetic dataset is missing or malformed."""


def validate_dataset(df: pd.DataFrame) -> None:
    required = [*FEATURE_NAMES, TARGET_COLUMN]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise DatasetValidationError(
            "Dataset is missing required columns: " + ", ".join(missing)
        )
    if df.empty:
        raise DatasetValidationError("Dataset contains no records.")

    labels = set(df[TARGET_COLUMN].dropna().unique().tolist())
    if not labels.issubset({0, 1}):
        raise DatasetValidationError(
            f"Target column must contain only 0/1 values, found: {sorted(labels)}"
        )


def load_dataset(path: Path | str = DATASET_PATH) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise DatasetValidationError(
            f"Dataset not found at {path}. Run 'python manage.py generate_dataset' first."
        )
    df = pd.read_csv(path)
    validate_dataset(df)
    return df


def _prepare_data(df: pd.DataFrame):
    original_rows = len(df)
    # Handle missing values in features with the median of each column.
    features = df[FEATURE_NAMES].apply(pd.to_numeric, errors="coerce")
    target = df[TARGET_COLUMN].astype(int)
    if GROUP_COLUMN in df.columns:
        groups = df[GROUP_COLUMN].astype(str)
    else:
        groups = None
    duplicates = int(features.duplicated().sum())
    return features, target, groups, original_rows, duplicates


def _split(features, target, groups):
    if groups is not None and groups.nunique() > 2:
        splitter = GroupShuffleSplit(
            n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE
        )
        train_idx, test_idx = next(splitter.split(features, target, groups))
        return (
            features.iloc[train_idx], features.iloc[test_idx],
            target.iloc[train_idx], target.iloc[test_idx],
            "group",
        )
    X_train, X_test, y_train, y_test = train_test_split(
        features, target, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=target
    )
    return X_train, X_test, y_train, y_test, "stratified"


def train_model(dataset_path: Path | str = DATASET_PATH,
                model_path: Path | str = MODEL_PATH,
                metadata_path: Path | str = METADATA_PATH) -> dict:
    """Train, evaluate and persist the model. Returns the metadata dict."""
    dataset_path = Path(dataset_path)
    model_path = Path(model_path)
    metadata_path = Path(metadata_path)

    df = load_dataset(dataset_path)
    features, target, groups, original_rows, duplicates = _prepare_data(df)
    X_train, X_test, y_train, y_test, split_strategy = _split(features, target, groups)

    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=N_ESTIMATORS,
                    max_depth=MAX_DEPTH,
                    random_state=RANDOM_STATE,
                    class_weight="balanced",
                    n_jobs=-1,
                ),
            ),
        ]
    )
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    labels = [0, 1]
    cm = confusion_matrix(y_test, y_pred, labels=labels).tolist()
    report_dict = classification_report(
        y_test, y_pred, labels=labels, target_names=["normal", "suspicious"],
        zero_division=0, output_dict=True,
    )
    report_text = classification_report(
        y_test, y_pred, labels=labels, target_names=["normal", "suspicious"],
        zero_division=0,
    )

    clf = pipeline.named_steps["classifier"]
    importances = clf.feature_importances_.tolist()
    feature_importance = sorted(
        [
            {"feature": name, "importance": round(float(imp), 6)}
            for name, imp in zip(FEATURE_NAMES, importances)
        ],
        key=lambda item: item["importance"],
        reverse=True,
    )

    metrics = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 6),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 6),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 6),
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)

    trained_at = datetime.now(timezone.utc)
    metadata = {
        "model_name": MODEL_NAME,
        "model_file": str(model_path),
        "training_timestamp": trained_at.isoformat(),
        "model_version": f"rf-{trained_at:%Y%m%d%H%M%S}",
        "dataset_path": str(dataset_path),
        "dataset_size": int(original_rows),
        "records_used": int(len(features)),
        "duplicate_feature_rows": duplicates,
        "feature_names": FEATURE_NAMES,
        "feature_descriptions": {
            "avg_daily_consumption": "Average daily kWh",
            "previous_month_units": "Previous monthly consumption",
            "current_month_units": "Current monthly consumption",
            "consumption_change_percent": "Percentage consumption change",
            "night_consumption_ratio": "Night consumption proportion",
            "weekend_consumption_ratio": "Weekend consumption proportion",
            "meter_reading_variation": "Meter reading variation",
            "meter_offline_hours": "Meter offline duration (hours)",
            "transformer_loss_ratio": "Unexplained transformer loss ratio",
            "sudden_drop_flag": "Sudden consumption drop indicator",
            "unusual_pattern_score": "Simulated anomaly score",
        },
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "split_strategy": split_strategy,
        "class_distribution": {
            "normal": int((target == 0).sum()),
            "suspicious": int((target == 1).sum()),
        },
        "test_class_distribution": {
            "normal": int((y_test == 0).sum()),
            "suspicious": int((y_test == 1).sum()),
        },
        "metrics": metrics,
        "confusion_matrix": {
            "labels": ["normal", "suspicious"],
            "matrix": cm,
        },
        "classification_report": report_dict,
        "classification_report_text": report_text,
        "feature_importance": feature_importance,
        "sklearn_version": sklearn.__version__,
        "hyperparameters": {
            "n_estimators": N_ESTIMATORS,
            "max_depth": MAX_DEPTH,
            "random_state": RANDOM_STATE,
            "class_weight": "balanced",
            "test_size": TEST_SIZE,
        },
        "average_predicted_probability": round(float(np.mean(y_proba)), 6),
    }

    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def load_metadata(metadata_path: Path | str = METADATA_PATH) -> dict | None:
    metadata_path = Path(metadata_path)
    if not metadata_path.exists():
        return None
    try:
        return json.loads(metadata_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
