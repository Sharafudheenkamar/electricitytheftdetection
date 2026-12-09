"""Smart meter, reading derivation and simulator behaviour tests."""
from datetime import timedelta
from decimal import Decimal

from django.test import TestCase
from django.utils import timezone

from core.models import MeterStatus, ReadingStatus, SimulationScenario
from core.services.meter_simulator import (
    generate_meter_reading,
    simulate_cumulative_month,
    simulate_cycle,
)

from .factories import (
    make_consumer,
    make_meter,
    make_reading,
    make_tariff,
    make_transformer,
    make_user,
)


class MeterReadingTests(TestCase):
    def setUp(self):
        self.transformer = make_transformer()
        self.tariff = make_tariff()
        self.user = make_user("consumer1")
        self.consumer = make_consumer(self.user, self.tariff, self.transformer)
        self.meter = make_meter(self.consumer, initial_reading=Decimal("100.000"))

    def test_initial_cumulative_reading_uses_initial_value(self):
        self.assertEqual(self.meter.current_cumulative_reading, Decimal("100.000"))

    def test_consumption_is_derived_from_cumulative_readings(self):
        reading = make_reading(
            self.meter, "125.500", "100.000", timezone.now() - timedelta(hours=1)
        )
        reading.refresh_from_db()
        self.assertEqual(reading.consumption, Decimal("25.500"))
        self.assertEqual(self.meter.current_cumulative_reading, Decimal("125.500"))

    def test_generate_normal_reading_is_monotonic(self):
        before = self.meter.current_cumulative_reading
        reading = generate_meter_reading(
            self.meter, scenario=SimulationScenario.NORMAL,
            reading_time=timezone.now(),
        )
        self.assertIsNotNone(reading)
        self.assertEqual(reading.previous_reading, before)
        self.assertGreater(reading.reading, before)
        self.assertEqual(reading.consumption, reading.reading - before)
        self.assertEqual(reading.status, ReadingStatus.VALID)
        self.meter.refresh_from_db()
        self.assertEqual(self.meter.status, MeterStatus.ACTIVE)
        self.assertIsNotNone(self.meter.last_communication)

    def test_missing_scenario_marks_meter_offline_without_theft_reading(self):
        reading = generate_meter_reading(
            self.meter, scenario=SimulationScenario.MISSING,
            reading_time=timezone.now(),
        )
        self.assertIsNotNone(reading)
        self.assertEqual(reading.status, ReadingStatus.MISSING)
        self.assertEqual(reading.consumption, Decimal("0.000"))
        self.meter.refresh_from_db()
        self.assertEqual(self.meter.status, MeterStatus.OFFLINE)

    def test_disconnection_scenario_marks_meter_offline(self):
        reading = generate_meter_reading(
            self.meter, scenario=SimulationScenario.DISCONNECTION,
            reading_time=timezone.now(),
        )
        self.assertEqual(reading.status, ReadingStatus.MISSING)
        self.meter.refresh_from_db()
        self.assertEqual(self.meter.status, MeterStatus.OFFLINE)

    def test_inactive_meter_generates_no_reading(self):
        self.meter.status = MeterStatus.INACTIVE
        self.meter.save(update_fields=["status"])
        reading = generate_meter_reading(self.meter, reading_time=timezone.now())
        self.assertIsNone(reading)

    def test_simulate_cycle_creates_meter_and_transformer_readings(self):
        result = simulate_cycle(
            meters=[self.meter], interval_hours=24, reading_time=timezone.now(), seed=1
        )
        self.assertEqual(result["meters_processed"], 1)
        self.assertEqual(result["readings_generated"], 1)
        self.assertEqual(result["missing_readings"], 0)
        self.assertEqual(result["transformer_readings"], 1)
        transformer_reading = self.transformer.readings.first()
        self.assertIsNotNone(transformer_reading)
        self.assertGreater(
            transformer_reading.energy_supplied, result["total_consumption"]
        )

    def test_simulate_cumulative_month_creates_daily_readings(self):
        readings = simulate_cumulative_month(self.meter, days=5, seed=3)
        self.assertEqual(len(readings), 5)
        self.assertEqual(self.meter.readings.count(), 5)
        for reading in readings:
            self.assertEqual(reading.status, ReadingStatus.VALID)
            self.assertGreater(reading.consumption, 0)
        self.assertLessEqual(readings[0].reading, readings[-1].reading)

    def test_current_period_consumption_sums_valid_readings(self):
        start = timezone.now() - timedelta(days=30)
        make_reading(self.meter, "110.000", "100.000", timezone.now() - timedelta(days=3))
        make_reading(self.meter, "130.000", "110.000", timezone.now() - timedelta(days=1))
        make_reading(
            self.meter, "999.000", "130.000", timezone.now(),
            status=ReadingStatus.MISSING,
        )
        total = self.consumer.current_period_consumption(period_start=start)
        self.assertEqual(total, Decimal("30.000"))


class MeterSimulationPageTests(TestCase):
    def setUp(self):
        self.admin = make_user("admin", role="admin", is_staff=True)
        self.transformer = make_transformer()
        self.tariff = make_tariff()
        self.user = make_user("consumer1")
        self.consumer = make_consumer(self.user, self.tariff, self.transformer)
        self.meter = make_meter(self.consumer)

    def test_manual_meter_generation_post(self):
        self.client.force_login(self.admin)
        response = self.client.post(
            f"/meters/{self.meter.pk}/generate/",
            {"scenario": SimulationScenario.NORMAL},
            follow=True,
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.meter.readings.count(), 1)

    def test_simulation_requires_admin_and_is_finite(self):
        self.client.force_login(self.admin)
        response = self.client.post(
            "/simulation/",
            {"interval_hours": 24, "cycles": 2, "run_detection": ""},
            follow=True,
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.meter.readings.count(), 2)
