"""Transformer energy-balance and analysis tests."""
from datetime import timedelta
from decimal import Decimal

from django.test import TestCase
from django.utils import timezone

from core.models import AlertType, ReadingStatus, SystemSetting, TransformerReading
from core.services import energy_analyzer, theft_detector

from .factories import (
    make_admin,
    make_consumer,
    make_meter,
    make_reading,
    make_tariff,
    make_transformer,
    make_user,
)


class EnergyBalanceTests(TestCase):
    def setUp(self):
        self.transformer = make_transformer(technical_loss_percent="3.00")
        self.tariff = make_tariff()
        self.meter_readings = {}
        for index in (1, 2):
            user = make_user(f"consumer{index}")
            consumer = make_consumer(
                user, self.tariff, self.transformer, number=f"CN-00{index}"
            )
            self.meter_readings[index] = make_meter(
                consumer, number=f"MTR-00{index}"
            )
        self.period_start = timezone.now() - timedelta(days=1)
        self.period_end = timezone.now()

    def _add_consumption(self, meter, units):
        when = self.period_end - timedelta(hours=6)
        make_reading(meter, Decimal(str(units)), Decimal("0"), when)

    def test_expected_energy_balance(self):
        self._add_consumption(self.meter_readings[1], 100)
        self._add_consumption(self.meter_readings[2], 50)
        TransformerReading.objects.create(
            transformer=self.transformer,
            energy_supplied=Decimal("200.000"),
            reading_time=self.period_end - timedelta(hours=3),
        )
        analysis = energy_analyzer.analyze_transformer(
            self.transformer, self.period_start, self.period_end
        )
        self.assertEqual(analysis.energy_supplied, Decimal("200.000"))
        self.assertEqual(analysis.energy_consumed, Decimal("150.000"))
        self.assertEqual(analysis.technical_loss, Decimal("6.000"))
        self.assertEqual(analysis.unexplained_energy, Decimal("44.000"))
        self.assertEqual(analysis.loss_percentage, Decimal("22.00"))
        self.assertEqual(analysis.status, "ok")
        self.assertEqual(analysis.total_meters, 2)
        self.assertEqual(analysis.meters_with_readings, 2)
        self.assertEqual(analysis.missing_readings, 0)

    def test_missing_meter_is_missing_data_not_theft(self):
        self._add_consumption(self.meter_readings[1], 100)
        TransformerReading.objects.create(
            transformer=self.transformer,
            energy_supplied=Decimal("150.000"),
            reading_time=self.period_end - timedelta(hours=3),
        )
        analysis = energy_analyzer.analyze_transformer(
            self.transformer, self.period_start, self.period_end
        )
        self.assertEqual(analysis.status, "missing_data")
        self.assertEqual(analysis.meters_with_readings, 1)
        self.assertEqual(analysis.missing_readings, 1)

    def test_negative_unexplained_is_explicit(self):
        self._add_consumption(self.meter_readings[1], 100)
        self._add_consumption(self.meter_readings[2], 90)
        TransformerReading.objects.create(
            transformer=self.transformer,
            energy_supplied=Decimal("150.000"),
            reading_time=self.period_end - timedelta(hours=3),
        )
        analysis = energy_analyzer.analyze_transformer(
            self.transformer, self.period_start, self.period_end
        )
        self.assertLess(analysis.unexplained_energy, 0)
        self.assertEqual(analysis.status, "negative_unexplained")

    def test_no_supply_status(self):
        analysis = energy_analyzer.analyze_transformer(
            self.transformer, self.period_start, self.period_end
        )
        self.assertEqual(analysis.energy_supplied, Decimal("0"))
        self.assertEqual(analysis.status, "no_supply")

    def test_invalid_period_raises(self):
        with self.assertRaises(ValueError):
            energy_analyzer.analyze_transformer(
                self.transformer, self.period_end, self.period_start
            )

    def test_high_loss_creates_transformer_alert(self):
        SystemSetting.set("transformer_loss_alert_percent", "10")
        self._add_consumption(self.meter_readings[1], 10)
        self._add_consumption(self.meter_readings[2], 10)
        TransformerReading.objects.create(
            transformer=self.transformer,
            energy_supplied=Decimal("100.000"),
            reading_time=self.period_end - timedelta(hours=3),
        )
        outcome = theft_detector.analyze_and_alert_transformer(
            self.transformer, self.period_start, self.period_end
        )
        self.assertTrue(outcome["alerted"])
        alert = self.transformer.alerts.get(alert_type=AlertType.TRANSFORMER_LOSS)
        self.assertEqual(alert.severity, "high")
        self.assertIn("not proof of theft", alert.reason)

    def test_missing_data_creates_low_severity_alert(self):
        self._add_consumption(self.meter_readings[1], 10)
        TransformerReading.objects.create(
            transformer=self.transformer,
            energy_supplied=Decimal("50.000"),
            reading_time=self.period_end - timedelta(hours=3),
        )
        outcome = theft_detector.analyze_and_alert_transformer(
            self.transformer, self.period_start, self.period_end
        )
        self.assertEqual(outcome["analysis"].status, "missing_data")
        self.assertTrue(
            self.transformer.alerts.filter(alert_type=AlertType.MISSING_DATA).exists()
        )

    def test_reading_outside_period_is_ignored(self):
        make_reading(
            self.meter_readings[1], Decimal("500.000"), Decimal("0"),
            self.period_start - timedelta(hours=2),
            status=ReadingStatus.VALID,
        )
        analysis = energy_analyzer.analyze_transformer(
            self.transformer, self.period_start, self.period_end
        )
        self.assertEqual(analysis.energy_consumed, Decimal("0"))


class EnergyAnalysisViewTests(TestCase):
    def setUp(self):
        self.admin = make_admin()
        self.transformer = make_transformer()
        self.client.force_login(self.admin)

    def test_analysis_page_lists_existing_analyses(self):
        response = self.client.get("/analysis/")
        self.assertEqual(response.status_code, 200)
        self.assertTemplateUsed(response, "core/energy_analysis.html")

    def test_post_runs_analysis(self):
        end = timezone.now()
        start = end - timedelta(days=1)
        response = self.client.post(
            "/analysis/",
            {
                "transformer": self.transformer.pk,
                "period_start": start.strftime("%Y-%m-%dT%H:%M"),
                "period_end": end.strftime("%Y-%m-%dT%H:%M"),
            },
            follow=True,
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.transformer.analyses.count(), 1)
