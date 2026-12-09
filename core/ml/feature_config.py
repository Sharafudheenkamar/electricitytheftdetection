"""Central configuration for the theft-detection ML pipeline.

The order of ``FEATURE_NAMES`` is the single source of truth for how features
are ordered both while training and while predicting.
"""
from pathlib import Path

ML_DIR = Path(__file__).resolve().parent
APP_DIR = ML_DIR.parent

DATASET_PATH = ML_DIR / "datasets" / "electricity_consumption.csv"
MODEL_PATH = ML_DIR / "saved_models" / "theft_detection_model.joblib"
METADATA_PATH = ML_DIR / "saved_models" / "model_metadata.json"

TARGET_COLUMN = "theft_label"
GROUP_COLUMN = "consumer_group"

FEATURE_NAMES = [
    "avg_daily_consumption",
    "previous_month_units",
    "current_month_units",
    "consumption_change_percent",
    "night_consumption_ratio",
    "weekend_consumption_ratio",
    "meter_reading_variation",
    "meter_offline_hours",
    "transformer_loss_ratio",
    "sudden_drop_flag",
    "unusual_pattern_score",
]

FEATURE_DESCRIPTIONS = {
    "avg_daily_consumption": "Average daily consumption in kWh",
    "previous_month_units": "Previous monthly consumption in kWh",
    "current_month_units": "Current monthly consumption in kWh",
    "consumption_change_percent": "Percentage change from previous to current month",
    "night_consumption_ratio": "Share of consumption recorded at night (0-1)",
    "weekend_consumption_ratio": "Share of consumption recorded on weekends (0-1)",
    "meter_reading_variation": "Coefficient of variation of meter readings",
    "meter_offline_hours": "Hours the meter was offline during the period",
    "transformer_loss_ratio": "Unexplained transformer loss as a ratio of supply",
    "sudden_drop_flag": "1 if a sudden consumption drop was detected, else 0",
    "unusual_pattern_score": "Composite anomaly score produced by the simulation (0-1)",
}

MODEL_NAME = "RandomForestClassifier"
RANDOM_STATE = 42
N_ESTIMATORS = 150
MAX_DEPTH = 12
TEST_SIZE = 0.20
DATASET_RECORDS = 12000
DATASET_SEED = 42
