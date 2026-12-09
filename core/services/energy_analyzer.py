"""Transformer-level energy balance analysis.

Implements:
    E_consumed     = sum of consumer interval consumption
    E_technical    = E_supplied * configured technical loss %
    E_unexplained  = E_supplied - E_consumed - E_technical
    loss_percent   = E_unexplained / E_supplied * 100

Missing readings and negative unexplained energy are reported explicitly and
are never silently interpreted as electricity theft.
"""
from __future__ import annotations

from decimal import Decimal

from django.db.models import Q, Sum
from django.utils import timezone

from core.models import (
    EnergyAnalysis,
    MeterReading,
    MeterStatus,
    ReadingStatus,
    SmartMeter,
    Transformer,
    TransformerReading,
)


VALID_READING_STATUSES = [
    ReadingStatus.VALID,
    ReadingStatus.ABNORMAL,
    ReadingStatus.ESTIMATED,
]


def meters_for_transformer(transformer: Transformer):
    return SmartMeter.objects.select_related("consumer").filter(
        Q(transformer=transformer) | Q(consumer__transformer=transformer)
    ).distinct()


def analyze_transformer(
    transformer: Transformer,
    period_start,
    period_end,
    save: bool = True,
) -> EnergyAnalysis:
    """Compute and (optionally) persist the energy balance for a transformer."""
    if period_end <= period_start:
        raise ValueError("period_end must be after period_start.")

    meters = list(meters_for_transformer(transformer))
    total_supplied = (
        TransformerReading.objects.filter(
            transformer=transformer,
            reading_time__gt=period_start,
            reading_time__lte=period_end,
            status__in=VALID_READING_STATUSES,
        ).aggregate(total=Sum("energy_supplied"))["total"]
        or Decimal("0")
    )

    total_consumed = Decimal("0")
    meters_with_readings = 0
    for meter in meters:
        readings = MeterReading.objects.filter(
            meter=meter,
            reading_time__gt=period_start,
            reading_time__lte=period_end,
            status__in=VALID_READING_STATUSES,
        )
        if readings.exists():
            meters_with_readings += 1
            total_consumed += readings.aggregate(total=Sum("consumption"))["total"] or Decimal("0")

    total_meters = len(meters)
    missing = max(total_meters - meters_with_readings, 0)
    technical_loss = (
        total_supplied * Decimal(str(transformer.technical_loss_percent)) / Decimal("100")
    ).quantize(Decimal("0.001"))
    unexplained = (total_supplied - total_consumed - technical_loss).quantize(Decimal("0.001"))

    if total_supplied > 0:
        loss_percentage = (
            unexplained / total_supplied * Decimal("100")
        ).quantize(Decimal("0.01"))
    else:
        loss_percentage = Decimal("0.00")

    # Decide the status without hiding data-quality problems.
    if total_supplied <= 0:
        status = "no_supply"
    elif missing > 0:
        status = "missing_data"
    elif unexplained < 0:
        status = "negative_unexplained"
    else:
        status = "ok"

    if save:
        return EnergyAnalysis.objects.create(
            transformer=transformer,
            period_start=period_start,
            period_end=period_end,
            energy_supplied=total_supplied,
            energy_consumed=total_consumed,
            technical_loss=technical_loss,
            unexplained_energy=unexplained,
            loss_percentage=loss_percentage,
            total_meters=total_meters,
            meters_with_readings=meters_with_readings,
            missing_readings=missing,
            status=status,
        )

    return EnergyAnalysis(
        transformer=transformer,
        period_start=period_start,
        period_end=period_end,
        energy_supplied=total_supplied,
        energy_consumed=total_consumed,
        technical_loss=technical_loss,
        unexplained_energy=unexplained,
        loss_percentage=loss_percentage,
        total_meters=total_meters,
        meters_with_readings=meters_with_readings,
        missing_readings=missing,
        status=status,
    )


def latest_analysis(transformer: Transformer):
    return transformer.analyses.order_by("-created_at").first()


def analyze_all_transformers(period_start, period_end) -> list[EnergyAnalysis]:
    results = []
    for transformer in Transformer.objects.filter(status="active"):
        results.append(analyze_transformer(transformer, period_start, period_end))
    return results


def transformer_balance_series(transformer: Transformer, limit: int = 14) -> list[dict]:
    """Return recent transformer readings and matching consumption for charts."""
    analyses = list(
        transformer.analyses.order_by("-created_at")[:limit]
    )
    analyses.reverse()
    return [
        {
            "label": a.period_end.strftime("%d %b %H:%M"),
            "supplied": float(a.energy_supplied),
            "consumed": float(a.energy_consumed),
            "unexplained": float(a.unexplained_energy),
            "loss_percentage": float(a.loss_percentage),
        }
        for a in analyses
    ]
