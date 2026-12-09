"""Model training and prediction pipeline tests."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import joblib
import pandas as pd
from django.test import SimpleTestCase

from core.ml import predictor
from core.ml.dataset_generator import generate_dataset
from core.ml.feature_config import (
    FEATURE_NAMES,
    GROUP_COLUMN,
    MAX_DEPTH,
    MODEL_PATH,
    N_ESTIMATORS,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
)
from core.ml.train_model import _split, train_model


class TrainingTests(SimpleTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.tmpdir = tempfile.TemporaryDirectory()
        base = Path(cls.tmpdir.name)
        cls.dataset_path = base / "dataset.csv"
        cls.model_path = base / "model.joblib"
        cls.metadata_path = base / "metadata.json"
        generate_dataset(cls.dataset_path, total_records=600, seed=42)
        cls.metadata = train_model(
            dataset_path=cls.dataset_path,
            model_path=cls.model_path,
            metadata_path=cls.metadata_path,
        )

    @classmethod
    def tearDownClass(cls):
        cls.tmpdir.cleanup()
        super().tearDownClass()

    def test_artifacts_are_written(self):
        self.assertTrue(self.model_path.exists())
        self.assertTrue(self.metadata_path.exists())
        saved = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        self.assertEqual(saved["model_version"], self.metadata["model_version"])

    def test_hyperparameters_match_specification(self):
        params = self.metadata["hyperparameters"]
        self.assertEqual(params["n_estimators"], N_ESTIMATORS)
        self.assertEqual(params["max_depth"], MAX_DEPTH)
        self.assertEqual(params["random_state"], RANDOM_STATE)
        self.assertEqual(params["class_weight"], "balanced")
        self.assertEqual(params["test_size"], TEST_SIZE)
        self.assertEqual(N_ESTIMATORS, 150)
        self.assertEqual(MAX_DEPTH, 12)

    def test_metadata_contains_real_evaluated_metrics(self):
        metrics = self.metadata["metrics"]
        for name in ("accuracy", "precision", "recall", "f1_score"):
            self.assertGreaterEqual(metrics[name], 0.0, name)
            self.assertLessEqual(metrics[name], 1.0, name)
        self.assertEqual(self.metadata["feature_names"], FEATURE_NAMES)
        self.assertEqual(self.metadata["split_strategy"], "group")
        self.assertEqual(
            self.metadata["train_size"] + self.metadata["test_size"],
            self.metadata["records_used"],
        )
        matrix = self.metadata["confusion_matrix"]["matrix"]
        self.assertEqual(len(matrix), 2)
        self.assertEqual(len(matrix[0]), 2)

    def test_saved_model_can_predict_and_has_expected_estimators(self):
        pipeline = joblib.load(self.model_path)
        classifier = pipeline.named_steps["classifier"]
        self.assertEqual(classifier.n_estimators, 150)
        self.assertEqual(classifier.max_depth, 12)
        frame = pd.DataFrame(
            [{name: 1.0 for name in FEATURE_NAMES}], columns=FEATURE_NAMES
        )
        self.assertEqual(len(pipeline.predict(frame)), 1)
        self.assertEqual(len(pipeline.predict_proba(frame)[0]), 2)

    def test_group_split_never_shares_a_group(self):
        rng = pd.Series(range(60))
        features = pd.DataFrame(
            {"a": [float(i) for i in range(60)], "b": [float(i % 7) for i in range(60)]}
        )
        groups = pd.Series([f"G{i // 4}" for i in range(60)])
        X_train, X_test, _, _, strategy = _split(features, rng, groups)
        self.assertEqual(strategy, "group")
        train_groups = {groups.loc[index] for index in X_train.index}
        test_groups = {groups.loc[index] for index in X_test.index}
        self.assertFalse(train_groups & test_groups)


class PredictorTests(SimpleTestCase):
    def _features(self, **overrides):
        values = {name: 1.0 for name in FEATURE_NAMES}
        values.update(
            {
                "avg_daily_consumption": 12.5,
                "previous_month_units": 380.0,
                "current_month_units": 350.0,
                "consumption_change_percent": -7.9,
                "night_consumption_ratio": 0.33,
                "weekend_consumption_ratio": 0.29,
                "meter_reading_variation": 0.15,
                "meter_offline_hours": 1.0,
                "transformer_loss_ratio": 0.04,
                "sudden_drop_flag": 0,
                "unusual_pattern_score": 0.2,
            }
        )
        values.update(overrides)
        return values

    def test_validate_features_preserves_declared_order(self):
        ordered = predictor.validate_features(self._features())
        self.assertEqual(len(ordered), len(FEATURE_NAMES))
        self.assertEqual(ordered[0], 12.5)
        self.assertEqual(ordered[-1], 0.2)

    def test_validate_features_rejects_missing_key(self):
        values = self._features()
        values.pop("meter_offline_hours")
        with self.assertRaises(predictor.FeatureValidationError):
            predictor.validate_features(values)

    def test_validate_features_rejects_non_numeric(self):
        values = self._features(avg_daily_consumption="not-a-number")
        with self.assertRaises(predictor.FeatureValidationError):
            predictor.validate_features(values)

    def test_validate_features_rejects_non_finite(self):
        values = self._features(avg_daily_consumption=float("nan"))
        with self.assertRaises(predictor.FeatureValidationError):
            predictor.validate_features(values)

    def test_missing_model_raises_clear_error(self):
        missing = Path("/tmp/opencode/nonexistent-model.joblib")
        self.assertFalse(predictor.model_available(missing))
        with self.assertRaises(predictor.ModelNotTrainedError) as ctx:
            predictor.predict(self._features(), model_path=missing)
        self.assertIn("train_theft_model", str(ctx.exception))

    def test_load_model_rejects_missing_artifact(self):
        with self.assertRaises(predictor.ModelNotTrainedError):
            predictor.load_model("/tmp/opencode/nonexistent-model.joblib")

    def test_predict_with_saved_model_returns_consistent_result(self):
        if not predictor.model_available(MODEL_PATH):
            self.skipTest("Saved model artifact is not available.")
        predictor.clear_cache()
        result = predictor.predict(self._features())
        self.assertIn(result["prediction"], (0, 1))
        self.assertEqual(
            result["label"], "suspicious" if result["prediction"] == 1 else "normal"
        )
        self.assertGreaterEqual(result["suspicious_probability"], 0.0)
        self.assertLessEqual(result["suspicious_probability"], 1.0)
        self.assertIsInstance(result["model_version"], str)
        self.assertTrue(result["model_version"])

    def test_metadata_helper_returns_saved_metrics(self):
        metadata = predictor.metadata()
        if metadata is None:
            self.skipTest("Model metadata is not available.")
        self.assertIn("metrics", metadata)
        self.assertIn("feature_importance", metadata)
        self.assertIn("accuracy", metadata["metrics"])
