"""Theft detection orchestration.

Turns stored meter readings into model features, calls the persisted Random
Forest model, saves every prediction, and generates investigation alerts.
Alerts are *indicators requiring review* and never establish theft.
"""
from __future__ import annotations

import statistics
from datetime import timedelta
from decimal import Decimal

from django.conf import settings
from django.db.models import Q, Sum
from django.utils import timezone

from core.ml import predictor
from core.ml.feature_config import FEATURE_NAMES
from core.models import (
    AlertSeverity,
    AlertStatus,
    AlertType,
    MeterReading,
    MeterStatus,
    ReadingStatus,
    SimulationScenario,
    SmartMeter,
    SystemSetting,
    TheftAlert,
    TheftPrediction,
    Transformer,
)

from . import energy_analyzer
from .notification_service import notify_alert, notify_admins
from .utils import make_reference

VALID_STATUSES = [ReadingStatus.VALID, ReadingStatus.ABNORMAL, ReadingStatus.ESTIMATED]


class InsufficientDataError(Exception):
    """Raised when a meter does not have enough readings to predict."""


def get_setting_decimal(key: str, default):
    return SystemSetting.get_decimal(key, default)


def theft_threshold() -> float:
    return float(get_setting_decimal(
        "theft_probability_threshold", str(settings.THEFT_PROBABILITY_THRESHOLD)
    ))


def _clip(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def extract_features(meter: SmartMeter, end=None, lookback_days: int = 30) -> dict:
    """Build the model feature vector from real stored meter readings."""
    end = end or timezone.now()
    start = end - timedelta(days=lookback_days)
    prev_start = start - timedelta(days=lookback_days)

    current_qs = MeterReading.objects.filter(
        meter=meter, reading_time__gt=start, reading_time__lte=end,
        status__in=VALID_STATUSES,
    )
    previous_qs = MeterReading.objects.filter(
        meter=meter, reading_time__gt=prev_start, reading_time__lte=start,
        status__in=VALID_STATUSES,
    )
    missing_qs = MeterReading.objects.filter(
        meter=meter, reading_time__gt=start, reading_time__lte=end,
        status=ReadingStatus.MISSING,
    )

    current_readings = list(current_qs)
    if len(current_readings) < 2:
        raise InsufficientDataError(
            f"Meter {meter.meter_number} has fewer than two valid readings in the "
            f"last {lookback_days} days; cannot build a reliable prediction."
        )

    current_units = sum((r.consumption for r in current_readings), Decimal("0"))
    previous_units = (
        previous_qs.aggregate(total=Sum("consumption"))["total"] or Decimal("0")
    )

    if previous_units > 0:
        change_percent = float((current_units - previous_units) / previous_units * Decimal("100"))
    else:
        change_percent = 0.0

    total_units = float(current_units)
    if total_units > 0:
        night_units = sum(
            float(r.consumption) for r in current_readings
            if r.reading_time.hour >= 20 or r.reading_time.hour < 6
        )
        weekend_units = sum(
            float(r.consumption) for r in current_readings
            if r.reading_time.weekday() >= 5
        )
        night_ratio = night_units / total_units
        weekend_ratio = weekend_units / total_units
    else:
        night_ratio = 0.0
        weekend_ratio = 0.0

    consumption_values = [float(r.consumption) for r in current_readings if r.consumption > 0]
    if len(consumption_values) >= 2:
        mean = statistics.fmean(consumption_values)
        variation = (statistics.pstdev(consumption_values) / mean) if mean else 0.0
    else:
        variation = 0.0

    # Meter offline duration from the meter state and any explicit gaps.
    offline_hours = float(missing_qs.count()) * 1.0
    if meter.status == MeterStatus.OFFLINE:
        last = meter.last_communication or start
        offline_hours += max((end - last).total_seconds() / 3600.0, 0.0)
    offline_hours = _clip(offline_hours, 0.0, 720.0)

    # Unexplained transformer loss ratio from the most recent analysis.
    analysis = None
    if meter.transformer_id:
        analysis = (
            meter.transformer.analyses.order_by("-created_at").first()
            if meter.transformer else None
        )
    if analysis and analysis.energy_supplied > 0:
        transformer_loss_ratio = float(analysis.unexplained_energy / analysis.energy_supplied)
    elif meter.transformer_id:
        transformer_loss_ratio = float(meter.transformer.technical_loss_percent) / 100.0
    else:
        transformer_loss_ratio = 0.0
    transformer_loss_ratio = _clip(transformer_loss_ratio, -1.0, 1.0)

    sudden_drop = 1 if (previous_units > 0 and change_percent <= -25.0) else 0

    night_dev = abs(night_ratio - 0.32)
    weekend_dev = abs(weekend_ratio - 0.29)
    unusual_score = _clip(
        0.30 * min(abs(change_percent) / 60.0, 1.0)
        + 0.25 * min(variation / 0.8, 1.0)
        + 0.20 * min(offline_hours / 48.0, 1.0)
        + 0.15 * min(night_dev / 0.30, 1.0)
        + 0.05 * min(weekend_dev / 0.20, 1.0)
        + 0.05 * sudden_drop,
        0.0,
        1.0,
    )

    features = {
        "avg_daily_consumption": round(total_units / lookback_days, 4),
        "previous_month_units": round(float(previous_units), 4),
        "current_month_units": round(total_units, 4),
        "consumption_change_percent": round(change_percent, 4),
        "night_consumption_ratio": round(night_ratio, 4),
        "weekend_consumption_ratio": round(weekend_ratio, 4),
        "meter_reading_variation": round(variation, 4),
        "meter_offline_hours": round(offline_hours, 4),
        "transformer_loss_ratio": round(transformer_loss_ratio, 4),
        "sudden_drop_flag": sudden_drop,
        "unusual_pattern_score": round(unusual_score, 4),
    }
    # Guarantee the documented feature order.
    return {name: features[name] for name in FEATURE_NAMES}


def _recent_alert_exists(meter, alert_type, hours: int = 24) -> bool:
    cutoff = timezone.now() - timedelta(hours=hours)
    return TheftAlert.objects.filter(
        meter=meter,
        alert_type=alert_type,
        created_at__gte=cutoff,
        status__in=[AlertStatus.NEW, AlertStatus.UNDER_INVESTIGATION],
    ).exists()


def create_alert(
    alert_type: str,
    reason: str,
    severity: str = AlertSeverity.MEDIUM,
    consumer=None,
    meter=None,
    transformer=None,
    prediction=None,
    ml_probability=None,
    notify: bool = True,
) -> TheftAlert:
    alert = TheftAlert.objects.create(
        alert_number=make_reference("ALT", TheftAlert, "alert_number"),
        alert_type=alert_type,
        reason=reason,
        severity=severity,
        consumer=consumer,
        meter=meter,
        transformer=transformer,
        prediction=prediction,
        ml_probability=ml_probability,
    )
    if notify:
        notify_alert(alert)
    return alert


def predict_with_features(meter: SmartMeter, features: dict, notes: str = "") -> tuple:
    """Run the model for a meter with an explicit feature snapshot."""
    result = predictor.predict(features)
    prediction = TheftPrediction.objects.create(
        consumer=meter.consumer,
        meter=meter,
        prediction=result["prediction"],
        prediction_label=result["label"],
        suspicious_probability=Decimal(str(result["suspicious_probability"])),
        model_version=result["model_version"],
        feature_snapshot=features,
        notes=notes,
    )

    alerted = False
    threshold = theft_threshold()
    if result["prediction"] == 1 and result["suspicious_probability"] >= threshold:
        if not _recent_alert_exists(meter, AlertType.ML_PREDICTION):
            severity = (
                AlertSeverity.CRITICAL
                if result["suspicious_probability"] >= 0.85
                else AlertSeverity.HIGH
                if result["suspicious_probability"] >= 0.70
                else AlertSeverity.MEDIUM
            )
            create_alert(
                alert_type=AlertType.ML_PREDICTION,
                reason=(
                    f"The Random Forest model classified meter {meter.meter_number} as "
                    f"suspicious with probability "
                    f"{result['suspicious_probability']:.2%}. Manual investigation is "
                    f"required; this is not proof of theft."
                ),
                severity=severity,
                consumer=meter.consumer,
                meter=meter,
                transformer=meter.transformer,
                prediction=prediction,
                ml_probability=Decimal(str(result["suspicious_probability"])),
            )
            alerted = True
    return prediction, alerted


def predict_meter(meter: SmartMeter, end=None) -> tuple:
    """Extract features from stored readings and predict for one meter."""
    features = extract_features(meter, end=end)
    return predict_with_features(meter, features)


def detect_abnormal_readings(hours: int = 24) -> int:
    """Create alerts for abnormal readings recorded recently."""
    cutoff = timezone.now() - timedelta(hours=hours)
    created = 0
    readings = MeterReading.objects.select_related(
        "meter__consumer", "meter__transformer"
    ).filter(status=ReadingStatus.ABNORMAL, reading_time__gte=cutoff)
    for reading in readings:
        if _recent_alert_exists(reading.meter, AlertType.ABNORMAL_READING):
            continue
        create_alert(
            alert_type=AlertType.ABNORMAL_READING,
            reason=(
                f"Abnormal reading variation on meter {reading.meter.meter_number}: "
                f"{reading.consumption} kWh consumed in the interval."
            ),
            severity=AlertSeverity.MEDIUM,
            consumer=reading.meter.consumer,
            meter=reading.meter,
            transformer=reading.meter.transformer,
        )
        created += 1
    return created


def detect_offline_meters(hours: int | None = None) -> int:
    """Create alerts for meters offline longer than the configured threshold."""
    threshold_hours = float(hours if hours is not None else get_setting_decimal(
        "meter_offline_alert_hours", "6"
    ))
    cutoff = timezone.now() - timedelta(hours=threshold_hours)
    created = 0
    offline_meters = SmartMeter.objects.select_related("consumer", "transformer").filter(
        status=MeterStatus.OFFLINE
    ).filter(Q(last_communication__lt=cutoff) | Q(last_communication__isnull=True))
    for meter in offline_meters:
        if _recent_alert_exists(meter, AlertType.METER_OFFLINE):
            continue
        create_alert(
            alert_type=AlertType.METER_OFFLINE,
            reason=(
                f"Meter {meter.meter_number} has been offline beyond the "
                f"{threshold_hours:g} hour threshold. Consumption data for this meter "
                f"is incomplete and is not treated as theft."
            ),
            severity=AlertSeverity.MEDIUM,
            consumer=meter.consumer,
            meter=meter,
            transformer=meter.transformer,
        )
        created += 1
    return created


def analyze_and_alert_transformer(transformer: Transformer, period_start, period_end) -> dict:
    """Run an energy analysis and raise the appropriate alert."""
    analysis = energy_analyzer.analyze_transformer(transformer, period_start, period_end)
    loss_threshold = float(get_setting_decimal("transformer_loss_alert_percent", "10"))
    alerted = False

    if analysis.status == "missing_data":
        if not TheftAlert.objects.filter(
            transformer=transformer, alert_type=AlertType.MISSING_DATA,
            created_at__gte=timezone.now() - timedelta(hours=24),
            status__in=[AlertStatus.NEW, AlertStatus.UNDER_INVESTIGATION],
        ).exists():
            create_alert(
                alert_type=AlertType.MISSING_DATA,
                reason=(
                    f"Energy analysis for {transformer.transformer_id} is incomplete: "
                    f"{analysis.missing_readings} of {analysis.total_meters} meters have no "
                    f"valid readings in the period. Results are provisional."
                ),
                severity=AlertSeverity.LOW,
                transformer=transformer,
            )
    elif analysis.status == "ok" and float(analysis.loss_percentage) >= loss_threshold:
        if not TheftAlert.objects.filter(
            transformer=transformer, alert_type=AlertType.TRANSFORMER_LOSS,
            created_at__gte=timezone.now() - timedelta(hours=24),
            status__in=[AlertStatus.NEW, AlertStatus.UNDER_INVESTIGATION],
        ).exists():
            create_alert(
                alert_type=AlertType.TRANSFORMER_LOSS,
                reason=(
                    f"Unexplained energy loss on {transformer.transformer_id} is "
                    f"{analysis.loss_percentage}% ({analysis.unexplained_energy} kWh), above "
                    f"the {loss_threshold:g}% alert threshold. This requires field "
                    f"verification and is not proof of theft."
                ),
                severity=AlertSeverity.HIGH,
                transformer=transformer,
            )
            alerted = True
    return {"analysis": analysis, "alerted": alerted}


def run_detection(period_hours: int = 24) -> dict:
    """Run predictions and all alert detectors. Used by CLI and dashboards."""
    period_end = timezone.now()
    period_start = period_end - timedelta(hours=period_hours)
    thresholds = theft_threshold()

    predictions = 0
    suspicious = 0
    errors = []
    for meter in SmartMeter.objects.select_related("consumer", "transformer").filter(
        status__in=[MeterStatus.ACTIVE, MeterStatus.OFFLINE],
        consumer__account_status="active",
    ):
        try:
            prediction, _ = predict_meter(meter)
            predictions += 1
            if prediction.is_suspicious:
                suspicious += 1
        except (InsufficientDataError, predictor.ModelNotTrainedError) as exc:
            errors.append(str(exc))

    abnormal_alerts = detect_abnormal_readings()
    offline_alerts = detect_offline_meters()

    transformer_alerts = 0
    for transformer in Transformer.objects.filter(status="active"):
        outcome = analyze_and_alert_transformer(transformer, period_start, period_end)
        if outcome["alerted"]:
            transformer_alerts += 1

    notify_admins(
        "Detection cycle completed",
        (
            f"Predictions: {predictions} ({suspicious} suspicious). "
            f"Abnormal reading alerts: {abnormal_alerts}. Offline alerts: {offline_alerts}. "
            f"Transformer loss alerts: {transformer_alerts}."
        ),
        notification_type="system",
    )

    return {
        "predictions": predictions,
        "suspicious": suspicious,
        "abnormal_alerts": abnormal_alerts,
        "offline_alerts": offline_alerts,
        "transformer_alerts": transformer_alerts,
        "threshold": thresholds,
        "errors": errors,
    }
