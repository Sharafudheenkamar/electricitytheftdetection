"""Synthetic dataset generation and validation tests."""
from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
from django.test import SimpleTestCase

from core.ml.dataset_generator import dataset_summary, generate_dataset
from core.ml.feature_config import FEATURE_NAMES, GROUP_COLUMN, TARGET_COLUMN
from core.ml.train_model import DatasetValidationError, load_dataset, validate_dataset


class DatasetGenerationTests(SimpleTestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        self.path = Path(self.tmpdir.name) / "dataset.csv"

    def test_generates_expected_columns_and_size(self):
        df = generate_dataset(self.path, total_records=400, seed=42)
        expected = [GROUP_COLUMN, *FEATURE_NAMES, TARGET_COLUMN, "scenario"]
        self.assertEqual(list(df.columns), expected)
        self.assertEqual(len(df), 400)
        self.assertTrue(self.path.exists())
        self.assertEqual(df[GROUP_COLUMN].nunique(), 100)

    def test_dataset_has_both_classes_without_single_feature_label(self):
        df = generate_dataset(self.path, total_records=800, seed=7)
        labels = set(df[TARGET_COLUMN].unique())
        self.assertEqual(labels, {0, 1})

        # The label must not be reproducible from one trivially thresholded
        # feature. Both classes must appear on either side of the median of
        # several behavioural features.
        overlapping = 0
        for column in (
            "consumption_change_percent",
            "night_consumption_ratio",
            "meter_reading_variation",
            "unusual_pattern_score",
        ):
            median = df[column].median()
            low_labels = set(df.loc[df[column] <= median, TARGET_COLUMN])
            high_labels = set(df.loc[df[column] > median, TARGET_COLUMN])
            if low_labels == {0, 1} and high_labels == {0, 1}:
                overlapping += 1
        self.assertGreaterEqual(overlapping, 2)

    def test_generation_is_reproducible(self):
        first = generate_dataset(self.path, total_records=200, seed=123)
        second = generate_dataset(self.path, total_records=200, seed=123)
        pd.testing.assert_frame_equal(first, second)

    def test_different_seeds_produce_different_data(self):
        first = generate_dataset(self.path, total_records=200, seed=1)
        second = generate_dataset(self.path, total_records=200, seed=2)
        self.assertFalse(first.equals(second))

    def test_summary_counts_match_frame(self):
        df = generate_dataset(self.path, total_records=400, seed=5)
        summary = dataset_summary(df)
        self.assertEqual(summary["total_records"], len(df))
        self.assertEqual(
            summary["normal_records"] + summary["suspicious_records"], len(df)
        )
        self.assertEqual(summary["groups"], df[GROUP_COLUMN].nunique())
        self.assertNotEqual(summary["normal_records"], 0)
        self.assertNotEqual(summary["suspicious_records"], 0)

    def test_load_dataset_round_trip(self):
        generate_dataset(self.path, total_records=120, seed=9)
        loaded = load_dataset(self.path)
        self.assertEqual(len(loaded), 120)
        for name in FEATURE_NAMES:
            self.assertIn(name, loaded.columns)


class DatasetValidationTests(SimpleTestCase):
    def _frame(self):
        return pd.DataFrame(
            [{name: 1.0 for name in FEATURE_NAMES} | {TARGET_COLUMN: 0}]
        )

    def test_missing_columns_raise(self):
        df = self._frame().drop(columns=["night_consumption_ratio"])
        with self.assertRaises(DatasetValidationError):
            validate_dataset(df)

    def test_empty_dataset_raises(self):
        with self.assertRaises(DatasetValidationError):
            validate_dataset(pd.DataFrame(columns=[*FEATURE_NAMES, TARGET_COLUMN]))

    def test_invalid_target_raises(self):
        df = self._frame()
        df.loc[0, TARGET_COLUMN] = 2
        with self.assertRaises(DatasetValidationError):
            validate_dataset(df)

    def test_missing_file_raises(self):
        with self.assertRaises(DatasetValidationError):
            load_dataset("/tmp/opencode/does-not-exist-dataset.csv")
