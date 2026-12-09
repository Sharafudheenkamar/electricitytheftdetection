"""Prediction orchestration and alert lifecycle tests."""
from __future__ import annotations

from datetime import timedelta
from decimal import Decimal
from unittest import mock

from django.test import TestCase
from django.urls import reverse
from django.utils import timezone

from core.models import (
    AlertSeverity,
    AlertStatus,
    AlertType,
    MeterStatus,
    ReadingStatus,
    SystemSetting,
    TheftAlert,
    TheftPrediction,
)
from core.services import theft_detector
from core.services.theft_detector import InsufficientDataError, extract_features

from .factories import (
    make_admin,
    make_consumer,
    make_meter,
    make_reading,
    make_tariff,
    make_transformer,
    make_user,
)

FEATURES = {
    "avg_daily_consumption": 6.0,
    "previous_month_units": 400.0,
    "current_month_units": 160.0,
    "consumption_change_percent": -60.0,
    "night_consumption_ratio": 0.08,
    "weekend_consumption_ratio": 0.12,
    "meter_reading_variation": 0.9,
    "meter_offline_hours": 30.0,
    "transformer_loss_ratio": 0.2,
    "sudden_drop_flag": 1,
    "unusual_pattern_score": 0.95,
}


class FeatureExtractionTests(TestCase):
    def setUp(self):
        self.transformer = make_transformer(technical_loss_percent="3")
        self.tariff = make_tariff()
        self.user = make_user("consumer1")
        self.consumer = make_consumer(self.user, self.tariff, self.transformer)
        self.meter = make_meter(self.consumer)

    def test_insufficient_readings_raise(self):
        make_reading(
            self.meter, "105.000", "100.000", timezone.now() - timedelta(days=1)
        )
        with self.assertRaises(InsufficientDataError):
            extract_features(self.meter)

    def test_features_have_documented_order_and_values(self):
        now = timezone.now()
        make_reading(self.meter, "110.000", "100.000", now - timedelta(days=5))
        make_reading(self.meter, "140.000", "110.000", now - timedelta(days=2))
        make_reading(self.meter, "160.000", "140.000", now - timedelta(days=1))
        features = extract_features(self.meter)
        self.assertEqual(list(features), list(theft_detector.FEATURE_NAMES))
        self.assertEqual(features["current_month_units"], 60.0)
        self.assertEqual(features["avg_daily_consumption"], 2.0)
        self.assertEqual(features["sudden_drop_flag"], 0)

    def test_missing_readings_are_not_silently_treated_as_data(self):
        now = timezone.now()
        make_reading(self.meter, "110.000", "100.000", now - timedelta(hours=6))
        make_reading(self.meter, "120.000", "110.000", now - timedelta(hours=4))
        make_reading(
            self.meter, "120.000", "120.000", now - timedelta(hours=2),
            status=ReadingStatus.MISSING,
        )
        features = extract_features(self.meter)
        self.assertEqual(features["current_month_units"], 20.0)
        self.assertGreater(features["meter_offline_hours"], 0)


@mock.patch("core.services.theft_detector.predictor.predict")
class PredictionAndAlertTests(TestCase):
    def setUp(self):
        self.admin = make_admin()
        self.transformer = make_transformer()
        self.tariff = make_tariff()
        self.user = make_user("consumer1")
        self.consumer = make_consumer(self.user, self.tariff, self.transformer)
        self.meter = make_meter(self.consumer)
        SystemSetting.set("theft_probability_threshold", "0.60")
        SystemSetting.set("alert_auto_create", "true")

    def _model_result(self, probability=0.9, prediction=1):
        return {
            "prediction": prediction,
            "label": "suspicious" if prediction == 1 else "normal",
            "suspicious_probability": probability,
            "model_version": "rf-test",
        }

    def test_suspicious_prediction_is_saved_and_creates_alert(self, predict_mock):
        predict_mock.return_value = self._model_result(0.91)
        prediction, alerted = theft_detector.predict_with_features(self.meter, FEATURES)
        self.assertTrue(alerted)
        self.assertEqual(prediction.prediction, 1)
        self.assertEqual(prediction.prediction_label, "suspicious")
        self.assertEqual(prediction.feature_snapshot, FEATURES)
        alert = TheftAlert.objects.get(prediction=prediction)
        self.assertEqual(alert.alert_type, AlertType.ML_PREDICTION)
        self.assertEqual(alert.severity, AlertSeverity.CRITICAL)
        self.assertEqual(alert.meter, self.meter)
        self.assertEqual(alert.transformer, self.transformer)
        self.assertIn("not proof of theft", alert.reason)

    def test_probability_below_threshold_creates_no_alert(self, predict_mock):
        predict_mock.return_value = self._model_result(0.42, prediction=0)
        prediction, alerted = theft_detector.predict_with_features(self.meter, FEATURES)
        self.assertFalse(alerted)
        self.assertEqual(TheftPrediction.objects.count(), 1)
        self.assertEqual(TheftAlert.objects.count(), 0)
        self.assertFalse(prediction.is_suspicious)

    def test_duplicate_alerts_are_suppressed_for_unresolved_alerts(self, predict_mock):
        predict_mock.return_value = self._model_result(0.72)
        theft_detector.predict_with_features(self.meter, FEATURES)
        theft_detector.predict_with_features(self.meter, FEATURES)
        self.assertEqual(TheftPrediction.objects.count(), 2)
        self.assertEqual(
            TheftAlert.objects.filter(alert_type=AlertType.ML_PREDICTION).count(), 1
        )

    def test_resolved_alert_allows_a_new_alert(self, predict_mock):
        predict_mock.return_value = self._model_result(0.72)
        theft_detector.predict_with_features(self.meter, FEATURES)
        TheftAlert.objects.update(status=AlertStatus.RESOLVED)
        theft_detector.predict_with_features(self.meter, FEATURES)
        self.assertEqual(
            TheftAlert.objects.filter(alert_type=AlertType.ML_PREDICTION).count(), 2
        )

    def test_alert_severity_scales_with_probability(self, predict_mock):
        predict_mock.return_value = self._model_result(0.63)
        theft_detector.predict_with_features(self.meter, FEATURES)
        alert = TheftAlert.objects.get()
        self.assertEqual(alert.severity, AlertSeverity.MEDIUM)

    def test_model_not_trained_error_is_collected_by_detection(self, predict_mock):
        now = timezone.now()
        make_reading(self.meter, "110.000", "100.000", now - timedelta(days=2))
        make_reading(self.meter, "120.000", "110.000", now - timedelta(days=1))
        predict_mock.side_effect = theft_detector.predictor.ModelNotTrainedError(
            "No model"
        )
        outcome = theft_detector.run_detection(period_hours=24)
        self.assertEqual(outcome["predictions"], 0)
        self.assertTrue(any("No model" in error for error in outcome["errors"]))


class AlertDetectorTests(TestCase):
    def setUp(self):
        self.admin = make_admin()
        self.transformer = make_transformer()
        self.tariff = make_tariff()
        self.user = make_user("consumer1")
        self.consumer = make_consumer(self.user, self.tariff, self.transformer)
        self.meter = make_meter(self.consumer)

    def test_abnormal_reading_alert_is_created_once(self):
        make_reading(
            self.meter, "300.000", "100.000", timezone.now() - timedelta(hours=1),
            status=ReadingStatus.ABNORMAL,
        )
        self.assertEqual(theft_detector.detect_abnormal_readings(hours=24), 1)
        self.assertEqual(theft_detector.detect_abnormal_readings(hours=24), 0)
        alert = TheftAlert.objects.get(alert_type=AlertType.ABNORMAL_READING)
        self.assertEqual(alert.severity, AlertSeverity.MEDIUM)
        self.assertEqual(alert.consumer, self.consumer)

    def test_old_abnormal_reading_is_ignored(self):
        make_reading(
            self.meter, "300.000", "100.000", timezone.now() - timedelta(hours=48),
            status=ReadingStatus.ABNORMAL,
        )
        self.assertEqual(theft_detector.detect_abnormal_readings(hours=24), 0)

    def test_offline_meter_alert_uses_configured_hours(self):
        SystemSetting.set("meter_offline_alert_hours", "6")
        self.meter.status = MeterStatus.OFFLINE
        self.meter.last_communication = timezone.now() - timedelta(hours=12)
        self.meter.save(update_fields=["status", "last_communication"])
        self.assertEqual(theft_detector.detect_offline_meters(), 1)
        self.assertEqual(theft_detector.detect_offline_meters(), 0)
        alert = TheftAlert.objects.get(alert_type=AlertType.METER_OFFLINE)
        self.assertIn("not treated as theft", alert.reason)

    def test_recently_offline_meter_does_not_alert(self):
        self.meter.status = MeterStatus.OFFLINE
        self.meter.last_communication = timezone.now() - timedelta(hours=1)
        self.meter.save(update_fields=["status", "last_communication"])
        self.assertEqual(theft_detector.detect_offline_meters(), 0)

    def test_never_communicated_offline_meter_alerts(self):
        self.meter.status = MeterStatus.OFFLINE
        self.meter.last_communication = None
        self.meter.save(update_fields=["status", "last_communication"])
        self.assertEqual(theft_detector.detect_offline_meters(hours=1), 1)


class AlertViewTests(TestCase):
    def setUp(self):
        self.admin = make_admin()
        self.transformer = make_transformer()
        self.tariff = make_tariff()
        self.user = make_user("consumer1")
        self.consumer = make_consumer(self.user, self.tariff, self.transformer)
        self.meter = make_meter(self.consumer)
        self.alert = TheftAlert.objects.create(
            alert_number="ALT-TEST-1",
            alert_type=AlertType.ML_PREDICTION,
            reason="Manual test alert",
            severity=AlertSeverity.HIGH,
            consumer=self.consumer,
            meter=self.meter,
        )

    def test_alert_detail_renders(self):
        self.client.force_login(self.admin)
        response = self.client.get(reverse("core:alert_detail", args=[self.alert.pk]))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, self.alert.alert_number)

    def test_consumer_cannot_see_alert_pages(self):
        self.client.force_login(self.user)
        self.assertEqual(
            self.client.get(reverse("core:alert_list")).status_code, 302
        )
        self.assertEqual(
            self.client.get(
                reverse("core:alert_detail", args=[self.alert.pk])
            ).status_code,
            302,
        )

    def test_under_investigation_update_clears_resolution(self):
        self.client.force_login(self.admin)
        response = self.client.post(
            reverse("core:alert_detail", args=[self.alert.pk]),
            {"status": AlertStatus.UNDER_INVESTIGATION, "remarks": "Field visit."},
            follow=True,
        )
        self.assertEqual(response.status_code, 200)
        self.alert.refresh_from_db()
        self.assertEqual(self.alert.status, AlertStatus.UNDER_INVESTIGATION)
        self.assertIsNone(self.alert.resolved_at)
        self.assertTrue(self.user.notifications.filter(notification_type="investigation").exists())

    def test_resolve_requires_remarks(self):
        self.client.force_login(self.admin)
        response = self.client.post(
            reverse("core:alert_detail", args=[self.alert.pk]),
            {"status": AlertStatus.RESOLVED, "remarks": ""},
        )
        self.assertEqual(response.status_code, 200)
        self.alert.refresh_from_db()
        self.assertEqual(self.alert.status, AlertStatus.NEW)
        self.assertContains(response, "Add investigation remarks")

    def test_resolve_sets_resolved_timestamp(self):
        self.client.force_login(self.admin)
        self.client.post(
            reverse("core:alert_detail", args=[self.alert.pk]),
            {"status": AlertStatus.RESOLVED, "remarks": "False alarm confirmed."},
        )
        self.alert.refresh_from_db()
        self.assertEqual(self.alert.status, AlertStatus.RESOLVED)
        self.assertIsNotNone(self.alert.resolved_at)

    def test_alert_list_filters_by_severity(self):
        TheftAlert.objects.create(
            alert_number="ALT-TEST-2",
            alert_type=AlertType.METER_OFFLINE,
            reason="Low severity test",
            severity=AlertSeverity.LOW,
            meter=self.meter,
        )
        self.client.force_login(self.admin)
        response = self.client.get(
            reverse("core:alert_list"), {"severity": AlertSeverity.LOW}
        )
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "ALT-TEST-2")
        self.assertNotContains(response, "ALT-TEST-1")
