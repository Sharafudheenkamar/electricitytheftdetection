"""Synthetic electricity-consumption dataset generator.

The dataset is entirely simulated. It is *not* real utility-company data. Each
consumer group (a simulated household/business) contributes several monthly
records so the training pipeline can perform a group-aware train/test split and
avoid leaking near-identical rows between the two sets.

Labels are produced from scenario *combinations*, never from a single feature
threshold, and a deliberate amount of overlap/noise is added so the problem is
not trivially separable.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from .feature_config import (
    DATASET_PATH,
    DATASET_RECORDS,
    DATASET_SEED,
    FEATURE_NAMES,
    GROUP_COLUMN,
    TARGET_COLUMN,
)

NORMAL_SCENARIOS = [
    "stable",
    "gradual_increase",
    "gradual_decrease",
    "seasonal",
    "random_variation",
]
SUSPICIOUS_SCENARIOS = [
    "sudden_reduction",
    "abnormal_variation",
    "unusual_offline",
    "unusual_pattern",
    "combined_indicators",
]


def _clip(value, low, high):
    return max(low, min(high, value))


def _build_record(rng, group_id, base_daily, month_index, scenario, label):
    """Create one consumer-month record for a given scenario."""
    # Base monthly usage with mild seasonality and noise.
    seasonal = 1.0 + 0.10 * math.sin((month_index / 4.0) * 2 * math.pi + rng.uniform(0, 2))
    previous_units = _clip(base_daily * 30 * seasonal * rng.normal(1.0, 0.06), 40, 3000)

    # Default feature values (normal-ish).
    change_percent = rng.normal(0, 6)
    night_ratio = rng.normal(0.32, 0.05)
    weekend_ratio = rng.normal(0.29, 0.05)
    variation = abs(rng.normal(0.12, 0.05))
    offline_hours = abs(rng.normal(1.0, 1.0))
    loss_ratio = _clip(rng.normal(0.035, 0.012), 0.005, 0.09)
    sudden_drop = 0
    unusual_score = _clip(rng.normal(0.18, 0.08), 0.0, 1.0)

    if scenario == "stable":
        change_percent = rng.normal(0, 4)
    elif scenario == "gradual_increase":
        change_percent = rng.uniform(6, 18)
    elif scenario == "gradual_decrease":
        change_percent = rng.uniform(-15, -5)
    elif scenario == "seasonal":
        change_percent = rng.uniform(-22, 22)
    elif scenario == "random_variation":
        change_percent = rng.normal(0, 12)
        variation = abs(rng.normal(0.22, 0.06))

    elif scenario == "sudden_reduction":
        change_percent = rng.uniform(-55, -28)
        sudden_drop = 1
        night_ratio = rng.normal(0.22, 0.05)
        unusual_score = _clip(rng.normal(0.6, 0.12), 0.0, 1.0)
    elif scenario == "abnormal_variation":
        variation = abs(rng.normal(0.65, 0.20))
        change_percent = rng.normal(-5, 18)
        unusual_score = _clip(rng.normal(0.68, 0.12), 0.0, 1.0)
    elif scenario == "unusual_offline":
        offline_hours = rng.uniform(14, 90)
        unusual_score = _clip(rng.normal(0.62, 0.13), 0.0, 1.0)
    elif scenario == "unusual_pattern":
        # Deliberately unusual night/weekend shares.
        night_ratio = rng.choice([rng.normal(0.08, 0.03), rng.normal(0.62, 0.08)])
        weekend_ratio = rng.normal(0.12, 0.05)
        change_percent = rng.normal(-10, 15)
        unusual_score = _clip(rng.normal(0.7, 0.12), 0.0, 1.0)
    elif scenario == "combined_indicators":
        change_percent = rng.uniform(-45, -22)
        variation = abs(rng.normal(0.55, 0.18))
        offline_hours = rng.uniform(8, 50)
        sudden_drop = 1
        loss_ratio = _clip(rng.normal(0.16, 0.06), 0.03, 0.40)
        night_ratio = rng.normal(0.16, 0.05)
        unusual_score = _clip(rng.normal(0.82, 0.10), 0.0, 1.0)

    current_units = _clip(previous_units * (1 + change_percent / 100.0), 20, 4000)
    avg_daily = current_units / 30.0

    # Add measurement noise so feature values are not perfectly clean.
    night_ratio = _clip(night_ratio + rng.normal(0, 0.02), 0.01, 0.90)
    weekend_ratio = _clip(weekend_ratio + rng.normal(0, 0.02), 0.02, 0.70)
    variation = _clip(variation + abs(rng.normal(0, 0.02)), 0.01, 1.5)
    offline_hours = _clip(offline_hours + abs(rng.normal(0, 0.6)), 0, 120)

    return {
        GROUP_COLUMN: group_id,
        "avg_daily_consumption": round(avg_daily, 3),
        "previous_month_units": round(previous_units, 3),
        "current_month_units": round(current_units, 3),
        "consumption_change_percent": round(change_percent, 3),
        "night_consumption_ratio": round(night_ratio, 4),
        "weekend_consumption_ratio": round(weekend_ratio, 4),
        "meter_reading_variation": round(variation, 4),
        "meter_offline_hours": round(offline_hours, 2),
        "transformer_loss_ratio": round(loss_ratio, 4),
        "sudden_drop_flag": sudden_drop,
        "unusual_pattern_score": round(unusual_score, 4),
        TARGET_COLUMN: label,
    }


def generate_dataset(
    output_path: Path | str = DATASET_PATH,
    total_records: int = DATASET_RECORDS,
    seed: int = DATASET_SEED,
    months_per_group: int = 4,
    suspicious_group_ratio: float = 0.32,
) -> pd.DataFrame:
    """Generate the synthetic dataset and write it to ``output_path``.

    Returns the generated ``DataFrame``. The random seed is fixed so runs are
    reproducible.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    n_groups = max(1, total_records // months_per_group)
    rows = []

    for idx in range(n_groups):
        group_id = f"C{idx:05d}"
        base_daily = float(rng.uniform(5.0, 45.0))
        # Some groups are inherently more suspicious than others.
        group_is_prone = rng.random() < suspicious_group_ratio

        for month in range(months_per_group):
            if group_is_prone:
                scenario = str(rng.choice(SUSPICIOUS_SCENARIOS))
                label = 1
                # Introduce subtle / borderline suspicious months.
                if rng.random() < 0.18:
                    scenario = str(rng.choice(["sudden_reduction", "unusual_offline", "abnormal_variation"]))
            else:
                scenario = str(rng.choice(NORMAL_SCENARIOS))
                label = 0
                # Even normal consumers can occasionally have noisy months.
                if rng.random() < 0.12:
                    scenario = str(rng.choice(["random_variation", "seasonal"]))

            record = _build_record(rng, group_id, base_daily, month, scenario, label)
            record["scenario"] = scenario
            rows.append(record)

    df = pd.DataFrame(rows)
    # Shuffle so consecutive rows are not grouped together.
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    ordered_cols = [GROUP_COLUMN, *FEATURE_NAMES, TARGET_COLUMN, "scenario"]
    df = df[ordered_cols]
    df.to_csv(output_path, index=False)
    return df


def dataset_summary(df: pd.DataFrame) -> dict:
    """Return descriptive statistics used by the dashboards."""
    total = int(len(df))
    suspicious = int((df[TARGET_COLUMN] == 1).sum()) if total else 0
    normal = total - suspicious
    return {
        "total_records": total,
        "normal_records": normal,
        "suspicious_records": suspicious,
        "normal_percent": round(normal / total * 100, 2) if total else 0,
        "suspicious_percent": round(suspicious / total * 100, 2) if total else 0,
        "groups": int(df[GROUP_COLUMN].nunique()) if total else 0,
        "location": str(DATASET_PATH),
    }
