"""Python-based smart meter simulator.

No physical hardware is involved. Readings are generated with realistic-looking
consumption behaviour, cumulative totals are derived from successive readings,
and transformer-level supply readings are created for the same interval.
"""
from __future__ import annotations

import random
from collections import defaultdict
from datetime import timedelta
from decimal import Decimal

from django.db import transaction
from django.utils import timezone

from core.models import (
    MeterReading,
    MeterStatus,
    ReadingStatus,
    SimulationScenario,
    SmartMeter,
    Transformer,
    TransformerReading,
)

# Factor ranges applied to the meter's typical interval consumption.
SCENARIO_FACTORS = {
    SimulationScenario.NORMAL: (0.75, 1.25),
    SimulationScenario.HIGH: (2.0, 3.5),
    SimulationScenario.SUDDEN_DROP: (0.08, 0.30),
    SimulationScenario.IRREGULAR: (0.10, 4.0),
    SimulationScenario.ABNORMAL: (4.0, 8.0),
}


def _meter_daily_base(meter: SmartMeter) -> float:
    """Deterministic daily baseline (kWh) for a meter."""
    category = getattr(meter.consumer, "connection_type", "residential")
    rng = random.Random(f"meter-{meter.pk}-{category}")
    if category == "commercial":
        return rng.uniform(18.0, 60.0)
    if category == "industrial":
        return rng.uniform(60.0, 200.0)
    return rng.uniform(6.0, 22.0)


def _reading_time_free(meter: SmartMeter, reading_time) -> object:
    """Ensure the reading timestamp is unique for the meter."""
    guard = 0
    while MeterReading.objects.filter(meter=meter, reading_time=reading_time).exists():
        reading_time += timedelta(seconds=1)
        guard += 1
        if guard > 120:
            break
    return reading_time


def generate_meter_reading(
    meter: SmartMeter,
    scenario: str | None = None,
    reading_time=None,
    interval_hours: float = 1.0,
    rng: random.Random | None = None,
    daily_base: float | None = None,
) -> MeterReading | None:
    """Generate and persist one meter reading.

    Returns the created :class:`MeterReading`. Returns ``None`` only when the
    meter is inactive. Disconnection and missing-reading scenarios persist an
    explicit ``missing`` reading row so data gaps are auditable.
    """
    scenario = scenario or meter.simulation_scenario or SimulationScenario.NORMAL
    rng = rng or random.Random()
    reading_time = reading_time or timezone.now()
    reading_time = _reading_time_free(meter, reading_time)

    if meter.status == MeterStatus.INACTIVE:
        return None

    previous = meter.current_cumulative_reading
    base_daily = daily_base if daily_base is not None else _meter_daily_base(meter)
    typical = base_daily * (interval_hours / 24.0)

    status = ReadingStatus.VALID
    note = ""
    consumption = Decimal("0.000")

    if scenario in (SimulationScenario.DISCONNECTION, SimulationScenario.MISSING):
        status = ReadingStatus.MISSING
        meter.status = MeterStatus.OFFLINE
        if scenario == SimulationScenario.DISCONNECTION:
            note = "Meter disconnected - no reading received."
        else:
            note = "Expected reading missing from this interval."
        consumption = Decimal("0.000")
        reading_value = previous
    else:
        low, high = SCENARIO_FACTORS.get(scenario, SCENARIO_FACTORS[SimulationScenario.NORMAL])
        factor = rng.uniform(low, high)
        # Log-normal style jitter keeps normal usage believable.
        jitter = max(0.2, rng.gauss(1.0, 0.15))
        consumption = Decimal(str(round(typical * factor * jitter, 3)))
        if consumption < 0:
            consumption = Decimal("0.000")
        reading_value = (previous + consumption).quantize(Decimal("0.001"))
        if scenario == SimulationScenario.ABNORMAL:
            status = ReadingStatus.ABNORMAL
            note = "Abnormal reading variation detected by simulator."
        elif scenario == SimulationScenario.SUDDEN_DROP:
            note = "Sudden consumption reduction applied by simulator."
        elif scenario == SimulationScenario.HIGH:
            note = "High consumption scenario applied by simulator."
        elif scenario == SimulationScenario.IRREGULAR:
            note = "Irregular consumption scenario applied by simulator."

    reading = MeterReading.objects.create(
        meter=meter,
        reading=reading_value,
        previous_reading=previous,
        reading_time=reading_time,
        status=status,
        note=note,
    )
    # ``consumption`` is recalculated by MeterReading.save(), so read it back.
    if status == ReadingStatus.MISSING:
        reading.consumption = Decimal("0.000")
        reading.save(update_fields=["consumption"])

    if status != ReadingStatus.MISSING:
        meter.status = MeterStatus.ACTIVE
        meter.last_communication = reading_time
    meter.save(update_fields=["status", "last_communication", "updated_at"])
    return reading


def _safe_supply_ratio(transformer: Transformer, rng: random.Random, extra_loss_percent=None) -> Decimal:
    technical = Decimal(str(transformer.technical_loss_percent)) / Decimal("100")
    unexplained = Decimal(str(rng.uniform(0.01, 0.045)))
    if extra_loss_percent is not None:
        unexplained += Decimal(str(extra_loss_percent)) / Decimal("100")
    return technical + unexplained


@transaction.atomic
def simulate_cycle(
    meters=None,
    interval_hours: float = 1.0,
    scenario_map: dict | None = None,
    reading_time=None,
    extra_loss_percent: float | None = None,
    seed: int | None = None,
) -> dict:
    """Generate one reading per meter plus transformer readings.

    ``scenario_map`` maps meter ids to scenario overrides. When ``meters`` is
    ``None`` all active meters are simulated.
    """
    rng = random.Random(seed)
    reading_time = reading_time or timezone.now()
    scenario_map = scenario_map or {}

    if meters is None:
        meters = SmartMeter.objects.select_related("consumer", "transformer").filter(
            status__in=[MeterStatus.ACTIVE, MeterStatus.OFFLINE]
        )
    else:
        meters = list(meters)

    consumption_by_transformer = defaultdict(Decimal)
    created_readings = []
    missing = 0
    generated = 0
    offline = 0

    for meter in meters:
        scenario = scenario_map.get(meter.pk, meter.simulation_scenario)
        reading = generate_meter_reading(
            meter,
            scenario=scenario,
            reading_time=reading_time,
            interval_hours=interval_hours,
            rng=rng,
        )
        if reading is None:
            continue
        created_readings.append(reading)
        if reading.status == ReadingStatus.MISSING:
            missing += 1
            offline += 1
        else:
            generated += 1
            if meter.transformer_id:
                consumption_by_transformer[meter.transformer_id] += reading.consumption

    transformer_readings = []
    transformers = Transformer.objects.filter(pk__in=list(consumption_by_transformer.keys()))
    for transformer in transformers:
        total_consumption = consumption_by_transformer[transformer.pk]
        ratio = _safe_supply_ratio(transformer, rng, extra_loss_percent)
        supplied = (total_consumption * (Decimal("1") + ratio)).quantize(Decimal("0.001"))
        tr = TransformerReading.objects.create(
            transformer=transformer,
            energy_supplied=supplied,
            reading_time=reading_time,
            status=ReadingStatus.VALID,
            note="Simulated transformer supply for interval.",
        )
        transformer_readings.append(tr)

    return {
        "reading_time": reading_time,
        "meters_processed": generated + missing,
        "readings_generated": generated,
        "missing_readings": missing,
        "offline_events": offline,
        "transformer_readings": len(transformer_readings),
        "total_consumption": sum(
            (r.consumption for r in created_readings), Decimal("0")
        ),
    }


def simulate_cumulative_month(meter: SmartMeter, days: int = 30, daily_units: float | None = None,
                              end_time=None, seed: int | None = None):
    """Create one reading per day for ``days`` days (useful for billing demos)."""
    rng = random.Random(seed)
    end_time = end_time or timezone.now()
    base = daily_units if daily_units is not None else _meter_daily_base(meter)
    readings = []
    for day_offset in range(days, 0, -1):
        when = end_time - timedelta(days=day_offset - 1)
        reading = generate_meter_reading(
            meter,
            scenario=SimulationScenario.NORMAL,
            reading_time=when,
            interval_hours=24.0,
            rng=rng,
            daily_base=base,
        )
        if reading:
            readings.append(reading)
    return readings
