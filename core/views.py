"""Views for the Electricity Theft Detection System."""
from __future__ import annotations

import json
from datetime import timedelta
from decimal import Decimal

from django.conf import settings as django_settings
from django.contrib import messages
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.decorators import login_required
from django.core.management import call_command
from django.core.paginator import Paginator
from django.db.models import Count, Q, Sum
from django.db.models.functions import TruncDate, TruncMonth
from django.http import Http404, HttpResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.utils import timezone
from django.views.decorators.http import require_POST

from .decorators import admin_required, consumer_required
from .forms import (
    AlertInvestigationForm,
    BillGenerationForm,
    ConsumerForm,
    LoginForm,
    PaymentForm,
    ReportFilterForm,
    SimulationForm,
    SmartMeterForm,
    SystemSettingsForm,
    TariffForm,
    TariffSlabFormSet,
    TransformerAnalysisForm,
    TransformerForm,
    apply_bootstrap,
)
from .ml import predictor
from .ml.dataset_generator import DATASET_PATH, dataset_summary
from .ml.evaluate_model import evaluation_summary
from .ml.feature_config import FEATURE_DESCRIPTIONS, FEATURE_NAMES
from .ml.train_model import load_metadata
from .models import (
    AlertSeverity,
    AlertStatus,
    Bill,
    BillStatus,
    Consumer,
    EnergyAnalysis,
    MeterReading,
    MeterStatus,
    Notification,
    Payment,
    PaymentStatus,
    ReadingStatus,
    SimulationScenario,
    SmartMeter,
    SystemSetting,
    Tariff,
    TheftAlert,
    TheftPrediction,
    Transformer,
    TransformerReading,
    User,
    UserRole,
)
from .services import billing_service, energy_analyzer, report_service, theft_detector
from .services.meter_simulator import generate_meter_reading, simulate_cycle
from .services.notification_service import mark_all_read, notify_admins

VALID_READING_STATUSES = [ReadingStatus.VALID, ReadingStatus.ABNORMAL, ReadingStatus.ESTIMATED]


# ---------------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------------
def login_view(request):
    if request.user.is_authenticated:
        return redirect("core:dashboard")
    form = LoginForm(request, data=request.POST or None)
    if request.method == "POST":
        if form.is_valid():
            user = form.get_user()
            login(request, user)
            if form.cleaned_data.get("remember_me"):
                request.session.set_expiry(1209600)
            else:
                request.session.set_expiry(0)
            messages.success(request, f"Welcome back, {user.username}.")
            next_url = request.GET.get("next") or request.POST.get("next")
            return redirect(next_url or "core:dashboard")
        messages.error(request, "Invalid username or password.")
    return render(request, "core/login.html", {"form": form})


def logout_view(request):
    if request.user.is_authenticated:
        logout(request)
    messages.info(request, "You have been logged out.")
    return redirect("core:login")


@login_required
def dashboard(request):
    if request.user.is_administrator():
        return admin_dashboard(request)
    if not hasattr(request.user, "consumer_profile"):
        # Keep an inconsistent account from crashing the dashboard. Logging the
        # session out avoids a redirect loop back to this same view.
        messages.error(
            request,
            "No consumer profile is linked to this account. Contact an administrator.",
        )
        logout(request)
        return redirect("core:login")
    return consumer_dashboard(request)


def _daily_series(queryset, days: int = 14):
    end = timezone.localdate()
    start = end - timedelta(days=days - 1)
    rows = (
        queryset.filter(reading_time__date__gte=start, status__in=VALID_READING_STATUSES)
        .annotate(day=TruncDate("reading_time"))
        .values("day")
        .annotate(total=Sum("consumption"))
        .order_by("day")
    )
    lookup = {row["day"]: float(row["total"] or 0) for row in rows}
    labels, values = [], []
    for offset in range(days):
        day = start + timedelta(days=offset)
        labels.append(day.strftime("%d %b"))
        values.append(round(lookup.get(day, 0.0), 2))
    return {"labels": labels, "values": values}


def _monthly_series(queryset, field: str, months: int = 6):
    today = timezone.localdate()
    start = (today.replace(day=1) - timedelta(days=31 * (months - 1))).replace(day=1)
    # ``bill_date`` is a DateField while ``reading_time`` is a DateTimeField.
    date_lookup = f"{field}__date__gte" if field != "bill_date" else f"{field}__gte"
    rows = (
        queryset.filter(**{date_lookup: start})
        .annotate(month=TruncMonth(field))
        .values("month")
        .annotate(total=Sum("total_amount" if field == "bill_date" else "consumption"))
        .order_by("month")
    )
    lookup = {row["month"].strftime("%Y-%m"): float(row["total"] or 0) for row in rows}
    labels, values = [], []
    cursor = start
    for _ in range(months):
        labels.append(cursor.strftime("%b %Y"))
        values.append(round(lookup.get(cursor.strftime("%Y-%m"), 0.0), 2))
        # advance one month
        cursor = (cursor.replace(day=28) + timedelta(days=4)).replace(day=1)
    return {"labels": labels, "values": values}


def _latest_analyses(transformers):
    analyses = []
    for transformer in transformers:
        analysis = transformer.analyses.order_by("-created_at").first()
        if analysis:
            analyses.append(analysis)
    return analyses


@admin_required
def admin_dashboard(request):
    today = timezone.localdate()
    consumers = Consumer.objects.all()
    transformers = list(Transformer.objects.all())
    meters = SmartMeter.objects.all()
    latest_analyses = _latest_analyses(transformers)

    energy_supplied = sum((a.energy_supplied for a in latest_analyses), Decimal("0"))
    energy_consumed = sum((a.energy_consumed for a in latest_analyses), Decimal("0"))
    unexplained = sum((a.unexplained_energy for a in latest_analyses), Decimal("0"))
    loss_percentage = (
        (unexplained / energy_supplied * Decimal("100")).quantize(Decimal("0.01"))
        if energy_supplied > 0 else Decimal("0.00")
    )

    predictions = TheftPrediction.objects.all()
    analytics = {
        "total_consumers": consumers.count(),
        "active_consumers": consumers.filter(account_status="active").count(),
        "total_transformers": len(transformers),
        "total_meters": meters.count(),
        "active_meters": meters.filter(status=MeterStatus.ACTIVE).count(),
        "offline_meters": meters.filter(status=MeterStatus.OFFLINE).count(),
        "energy_supplied": energy_supplied,
        "energy_consumed": energy_consumed,
        "unexplained_energy": unexplained,
        "loss_percentage": loss_percentage,
        "normal_predictions": predictions.filter(prediction=0).count(),
        "suspicious_predictions": predictions.filter(prediction=1).count(),
        "new_alerts": TheftAlert.objects.filter(status=AlertStatus.NEW).count(),
        "open_alerts": TheftAlert.objects.exclude(
            status__in=[AlertStatus.RESOLVED, AlertStatus.FALSE_POSITIVE]
        ).count(),
        "total_bills": Bill.objects.count(),
        "total_billing_amount": Bill.objects.aggregate(total=Sum("total_amount"))["total"] or Decimal("0"),
        "pending_bills": Bill.objects.filter(
            status__in=[BillStatus.ISSUED, BillStatus.OVERDUE]
        ).count(),
        "pending_amount": Bill.objects.filter(
            status__in=[BillStatus.ISSUED, BillStatus.OVERDUE]
        ).aggregate(total=Sum("total_amount"))["total"] or Decimal("0"),
        "total_payments": Payment.objects.filter(status=PaymentStatus.COMPLETED).aggregate(
            total=Sum("amount")
        )["total"] or Decimal("0"),
    }

    # Chart data -----------------------------------------------------------
    daily = _daily_series(MeterReading.objects.all(), days=14)
    monthly = _monthly_series(MeterReading.objects.all(), "reading_time", months=6)
    revenue = _monthly_series(Bill.objects.all(), "bill_date", months=6)

    balance_labels = [a.transformer.transformer_id for a in latest_analyses]
    balance_supplied = [float(a.energy_supplied) for a in latest_analyses]
    balance_consumed = [float(a.energy_consumed) for a in latest_analyses]

    trend = list(EnergyAnalysis.objects.order_by("-created_at")[:14])
    trend.reverse()
    loss_trend = {
        "labels": [a.period_end.strftime("%d %b %H:%M") for a in trend],
        "values": [float(a.loss_percentage) for a in trend],
    }

    alert_start = today - timedelta(days=6)
    alert_rows = (
        TheftAlert.objects.filter(created_at__date__gte=alert_start)
        .annotate(day=TruncDate("created_at"))
        .values("day")
        .annotate(total=Count("id"))
        .order_by("day")
    )
    alert_lookup = {row["day"]: row["total"] for row in alert_rows}
    alert_history = {
        "labels": [(alert_start + timedelta(days=i)).strftime("%d %b") for i in range(7)],
        "values": [alert_lookup.get(alert_start + timedelta(days=i), 0) for i in range(7)],
    }

    charts = {
        "daily": daily,
        "monthly": monthly,
        "revenue": revenue,
        "transformer_balance": {
            "labels": balance_labels,
            "supplied": balance_supplied,
            "consumed": balance_consumed,
        },
        "loss_trend": loss_trend,
        "prediction_split": {
            "labels": ["Normal", "Suspicious"],
            "values": [analytics["normal_predictions"], analytics["suspicious_predictions"]],
        },
        "alert_history": alert_history,
    }

    context = {
        "analytics": analytics,
        "charts": charts,
        "recent_alerts": TheftAlert.objects.select_related("consumer", "transformer")[:6],
        "recent_predictions": TheftPrediction.objects.select_related("consumer", "meter")[:6],
        "recent_bills": Bill.objects.select_related("consumer")[:6],
        "model_trained": predictor.model_available(),
        "threshold": theft_detector.theft_threshold(),
        "active_page": "dashboard",
    }
    return render(request, "core/admin_dashboard.html", context)


@consumer_required
def consumer_dashboard(request):
    consumer = request.user.consumer_profile
    meter = getattr(consumer, "meter", None)
    latest_reading = meter.latest_reading if meter else None
    now = timezone.now()
    period_start = now - timedelta(days=30)

    readings_qs = MeterReading.objects.filter(meter=meter) if meter else MeterReading.objects.none()
    consumption_30 = readings_qs.filter(
        reading_time__gte=period_start, status__in=VALID_READING_STATUSES
    ).aggregate(total=Sum("consumption"))["total"] or Decimal("0")

    daily = _daily_series(readings_qs, days=14)
    monthly = _monthly_series(
        readings_qs, "reading_time", months=6  # type: ignore[arg-type]
    )
    # _monthly_series sums "consumption" for non-bill fields.
    bills = consumer.bills.select_related("consumer").all()
    latest_bill = bills.first()
    notifications = request.user.notifications.all()[:6]
    predictions = consumer.predictions.all()[:5]
    open_alerts = consumer.alerts.exclude(
        status__in=[AlertStatus.RESOLVED, AlertStatus.FALSE_POSITIVE]
    ).count()

    charts = {
        "daily": daily,
        "monthly": monthly,
        "bill_amounts": {
            "labels": [b.bill_date.strftime("%d %b") for b in reversed(list(bills[:6]))],
            "values": [float(b.total_amount) for b in reversed(list(bills[:6]))],
        },
    }

    context = {
        "consumer": consumer,
        "meter": meter,
        "latest_reading": latest_reading,
        "consumption_30": consumption_30,
        "latest_bill": latest_bill,
        "bills": bills[:6],
        "notifications": notifications,
        "predictions": predictions,
        "open_alerts": open_alerts,
        "charts": charts,
        "unread_count": request.user.notifications.filter(is_read=False).count(),
        "active_page": "dashboard",
    }
    return render(request, "core/consumer_dashboard.html", context)


# ---------------------------------------------------------------------------
# Consumer management (admin)
# ---------------------------------------------------------------------------
@admin_required
def consumer_list(request):
    qs = Consumer.objects.select_related("transformer", "tariff", "meter", "user")
    search = request.GET.get("q", "").strip()
    status = request.GET.get("status", "")
    transformer_id = request.GET.get("transformer", "")
    if search:
        qs = qs.filter(
            Q(name__icontains=search)
            | Q(consumer_number__icontains=search)
            | Q(phone__icontains=search)
        )
    if status:
        qs = qs.filter(account_status=status)
    if transformer_id:
        qs = qs.filter(transformer_id=transformer_id)
    paginator = Paginator(qs, 25)
    page = paginator.get_page(request.GET.get("page"))
    return render(request, "core/consumer_list.html", {
        "page_obj": page,
        "search": search,
        "status": status,
        "transformer_id": transformer_id,
        "transformers": Transformer.objects.all(),
        "active_page": "consumers",
    })


@admin_required
def consumer_create(request):
    form = ConsumerForm(request.POST or None)
    if request.method == "POST" and form.is_valid():
        consumer = form.save()
        messages.success(request, f"Consumer {consumer.consumer_number} created.")
        return redirect("core:consumer_detail", pk=consumer.pk)
    return render(request, "core/consumer_form.html", {
        "form": form, "title": "Add consumer", "active_page": "consumers",
    })


@admin_required
def consumer_detail(request, pk):
    consumer = get_object_or_404(
        Consumer.objects.select_related("transformer", "tariff", "meter", "user"), pk=pk
    )
    meter = getattr(consumer, "meter", None)
    readings = meter.readings.all()[:20] if meter else []
    bills = consumer.bills.all()[:10]
    predictions = consumer.predictions.all()[:10]
    alerts = consumer.alerts.all()[:10]
    consumption = consumer.current_period_consumption()
    return render(request, "core/consumer_detail.html", {
        "consumer": consumer,
        "meter": meter,
        "readings": readings,
        "bills": bills,
        "predictions": predictions,
        "alerts": alerts,
        "consumption": consumption,
        "active_page": "consumers",
    })


@admin_required
def consumer_edit(request, pk):
    consumer = get_object_or_404(Consumer, pk=pk)
    form = ConsumerForm(request.POST or None, instance=consumer)
    if request.method == "POST" and form.is_valid():
        form.save()
        messages.success(request, "Consumer updated.")
        return redirect("core:consumer_detail", pk=consumer.pk)
    return render(request, "core/consumer_form.html", {
        "form": form, "title": f"Edit {consumer.name}", "consumer": consumer,
        "active_page": "consumers",
    })


@admin_required
@require_POST
def consumer_toggle(request, pk):
    consumer = get_object_or_404(Consumer, pk=pk)
    if consumer.account_status == "active":
        consumer.account_status = "inactive"
        message = f"Consumer {consumer.consumer_number} deactivated."
    else:
        consumer.account_status = "active"
        message = f"Consumer {consumer.consumer_number} activated."
    consumer.save(update_fields=["account_status", "updated_at"])
    messages.success(request, message)
    return redirect("core:consumer_detail", pk=pk)


# ---------------------------------------------------------------------------
# Transformer management
# ---------------------------------------------------------------------------
@admin_required
def transformer_list(request):
    qs = Transformer.objects.annotate(
        consumer_count=Count("consumers", distinct=True),
        meter_count=Count("meters", distinct=True),
    )
    return render(request, "core/transformer_list.html", {
        "transformers": qs, "active_page": "transformers",
    })


@admin_required
def transformer_create(request):
    form = TransformerForm(request.POST or None)
    if request.method == "POST" and form.is_valid():
        transformer = form.save()
        messages.success(request, f"Transformer {transformer.transformer_id} created.")
        return redirect("core:transformer_detail", pk=transformer.pk)
    return render(request, "core/transformer_form.html", {
        "form": form, "title": "Add transformer", "active_page": "transformers",
    })


@admin_required
def transformer_detail(request, pk):
    transformer = get_object_or_404(Transformer, pk=pk)
    consumers = transformer.consumers.select_related("meter").all()
    analyses = transformer.analyses.all()[:14]
    readings = transformer.readings.all()[:20]
    latest = analyses[0] if analyses else None
    return render(request, "core/transformer_detail.html", {
        "transformer": transformer,
        "consumers": consumers,
        "analyses": analyses,
        "readings": readings,
        "latest": latest,
        "active_page": "transformers",
    })


@admin_required
def transformer_edit(request, pk):
    transformer = get_object_or_404(Transformer, pk=pk)
    form = TransformerForm(request.POST or None, instance=transformer)
    if request.method == "POST" and form.is_valid():
        form.save()
        messages.success(request, "Transformer updated.")
        return redirect("core:transformer_detail", pk=transformer.pk)
    return render(request, "core/transformer_form.html", {
        "form": form, "title": f"Edit {transformer.transformer_id}",
        "active_page": "transformers",
    })


# ---------------------------------------------------------------------------
# Meter management and simulation
# ---------------------------------------------------------------------------
@admin_required
def meter_list(request):
    qs = SmartMeter.objects.select_related("consumer", "transformer")
    search = request.GET.get("q", "").strip()
    status = request.GET.get("status", "")
    if search:
        qs = qs.filter(
            Q(meter_number__icontains=search) | Q(consumer__name__icontains=search)
        )
    if status:
        qs = qs.filter(status=status)
    paginator = Paginator(qs, 25)
    return render(request, "core/meter_list.html", {
        "page_obj": paginator.get_page(request.GET.get("page")),
        "search": search, "status": status, "active_page": "meters",
    })


@admin_required
def meter_create(request):
    form = SmartMeterForm(request.POST or None)
    if request.method == "POST" and form.is_valid():
        meter = form.save()
        messages.success(request, f"Meter {meter.meter_number} created.")
        return redirect("core:meter_detail", pk=meter.pk)
    return render(request, "core/meter_form.html", {
        "form": form, "title": "Add smart meter", "active_page": "meters",
    })


@admin_required
def meter_detail(request, pk):
    meter = get_object_or_404(
        SmartMeter.objects.select_related("consumer", "transformer"), pk=pk
    )
    readings_qs = meter.readings.all()
    paginator = Paginator(readings_qs, 30)
    page = paginator.get_page(request.GET.get("page"))
    daily = _daily_series(readings_qs, days=14)
    return render(request, "core/meter_detail.html", {
        "meter": meter,
        "page_obj": page,
        "daily": daily,
        "scenarios": SimulationScenario.choices,
        "active_page": "meters",
    })


@admin_required
def meter_edit(request, pk):
    meter = get_object_or_404(SmartMeter, pk=pk)
    form = SmartMeterForm(request.POST or None, instance=meter)
    if request.method == "POST" and form.is_valid():
        form.save()
        messages.success(request, "Meter updated.")
        return redirect("core:meter_detail", pk=meter.pk)
    return render(request, "core/meter_form.html", {
        "form": form, "title": f"Edit {meter.meter_number}", "active_page": "meters",
    })


@admin_required
@require_POST
def meter_generate(request, pk):
    meter = get_object_or_404(SmartMeter, pk=pk)
    scenario = request.POST.get("scenario") or meter.simulation_scenario
    if scenario not in dict(SimulationScenario.choices):
        messages.error(request, "Invalid simulation scenario.")
        return redirect("core:meter_detail", pk=meter.pk)
    reading = generate_meter_reading(
        meter, scenario=scenario, interval_hours=24.0,
        reading_time=timezone.now(),
    )
    if reading is None:
        messages.error(request, "Meter is inactive; no reading generated.")
    else:
        messages.success(
            request,
            f"Reading generated for {meter.meter_number}: {reading.consumption} kWh "
            f"({reading.get_status_display()}).",
        )
    return redirect("core:meter_detail", pk=meter.pk)


@admin_required
def simulation(request):
    form = SimulationForm(request.POST or None)
    if request.method == "POST" and form.is_valid():
        meter = form.cleaned_data["meter"]
        scenario = form.cleaned_data["scenario"]
        interval_hours = form.cleaned_data["interval_hours"]
        cycles = form.cleaned_data["cycles"]
        extra_loss = form.cleaned_data["extra_loss_percent"]
        scenario_map = {}
        meters = None
        if meter:
            meters = [meter]
            if scenario:
                scenario_map[meter.pk] = scenario
        elif scenario:
            for m in SmartMeter.objects.filter(status__in=[MeterStatus.ACTIVE, MeterStatus.OFFLINE]):
                scenario_map[m.pk] = scenario

        totals = {
            "readings_generated": 0, "missing_readings": 0,
            "transformer_readings": 0, "total_consumption": Decimal("0"),
        }
        now = timezone.now()
        for index in range(cycles):
            reading_time = now - timedelta(hours=interval_hours * (cycles - 1 - index))
            result = simulate_cycle(
                meters=meters,
                interval_hours=interval_hours,
                scenario_map=scenario_map,
                reading_time=reading_time,
                extra_loss_percent=extra_loss,
                seed=index,
            )
            totals["readings_generated"] += result["readings_generated"]
            totals["missing_readings"] += result["missing_readings"]
            totals["transformer_readings"] += result["transformer_readings"]
            totals["total_consumption"] += result["total_consumption"]

        messages.success(
            request,
            f"Simulated {cycles} interval(s): {totals['readings_generated']} readings, "
            f"{totals['missing_readings']} missing readings, "
            f"{totals['transformer_readings']} transformer readings, "
            f"{totals['total_consumption']} kWh consumed.",
        )
        if form.cleaned_data["run_detection"]:
            outcome = theft_detector.run_detection(period_hours=max(int(interval_hours * cycles), 1))
            messages.info(
                request,
                f"Detection: {outcome['predictions']} predictions "
                f"({outcome['suspicious']} suspicious), "
                f"{outcome['abnormal_alerts'] + outcome['offline_alerts'] + outcome['transformer_alerts']} alerts.",
            )
            for error in outcome["errors"][:3]:
                messages.warning(request, error)
        return redirect("core:simulation")

    recent = MeterReading.objects.select_related("meter", "meter__consumer")[:15]
    return render(request, "core/simulation.html", {
        "form": form,
        "recent_readings": recent,
        "meters": SmartMeter.objects.select_related("consumer")[:20],
        "active_page": "simulation",
    })


@admin_required
def readings(request):
    qs = MeterReading.objects.select_related("meter", "meter__consumer")
    meter_id = request.GET.get("meter", "")
    status = request.GET.get("status", "")
    date_from = request.GET.get("from", "")
    date_to = request.GET.get("to", "")
    if meter_id:
        qs = qs.filter(meter_id=meter_id)
    if status:
        qs = qs.filter(status=status)
    if date_from:
        qs = qs.filter(reading_time__date__gte=date_from)
    if date_to:
        qs = qs.filter(reading_time__date__lte=date_to)
    paginator = Paginator(qs, 40)
    return render(request, "core/reading_list.html", {
        "page_obj": paginator.get_page(request.GET.get("page")),
        "meters": SmartMeter.objects.select_related("consumer"),
        "meter_id": meter_id, "status": status, "date_from": date_from, "date_to": date_to,
        "statuses": ReadingStatus.choices,
        "active_page": "readings",
    })


# ---------------------------------------------------------------------------
# Energy analysis
# ---------------------------------------------------------------------------
@admin_required
def energy_analysis_view(request):
    form = TransformerAnalysisForm(request.POST or None)
    if request.method == "POST" and form.is_valid():
        transformer = form.cleaned_data["transformer"]
        start = form.cleaned_data["period_start"]
        end = form.cleaned_data["period_end"]
        outcome = theft_detector.analyze_and_alert_transformer(transformer, start, end)
        analysis = outcome["analysis"]
        messages.success(
            request,
            f"Analysis saved for {transformer.transformer_id}: unexplained "
            f"{analysis.unexplained_energy} kWh ({analysis.loss_percentage}%), "
            f"status {analysis.status}."
        )
        return redirect("core:energy_analysis")

    analyses = list(EnergyAnalysis.objects.select_related("transformer")[:20])
    chart_analyses = list(reversed(analyses[:10]))
    charts = {
        "labels": [a.period_end.strftime("%d %b %H:%M") for a in chart_analyses],
        "supplied": [float(a.energy_supplied) for a in chart_analyses],
        "consumed": [float(a.energy_consumed) for a in chart_analyses],
        "unexplained": [float(a.unexplained_energy) for a in chart_analyses],
        "loss": [float(a.loss_percentage) for a in chart_analyses],
    }
    return render(request, "core/energy_analysis.html", {
        "form": form,
        "analyses": analyses,
        "charts": charts,
        "transformers": Transformer.objects.all(),
        "active_page": "analysis",
    })


# ---------------------------------------------------------------------------
# Predictions and alerts
# ---------------------------------------------------------------------------
@admin_required
def prediction_list(request):
    qs = TheftPrediction.objects.select_related("consumer", "meter")
    consumer_id = request.GET.get("consumer", "")
    result = request.GET.get("result", "")
    date_from = request.GET.get("from", "")
    date_to = request.GET.get("to", "")
    if consumer_id:
        qs = qs.filter(consumer_id=consumer_id)
    if result in {"0", "1"}:
        qs = qs.filter(prediction=int(result))
    if date_from:
        qs = qs.filter(predicted_at__date__gte=date_from)
    if date_to:
        qs = qs.filter(predicted_at__date__lte=date_to)
    paginator = Paginator(qs, 30)
    return render(request, "core/prediction_list.html", {
        "page_obj": paginator.get_page(request.GET.get("page")),
        "consumers": Consumer.objects.all(),
        "consumer_id": consumer_id, "result": result,
        "date_from": date_from, "date_to": date_to,
        "model_trained": predictor.model_available(),
        "threshold": theft_detector.theft_threshold(),
        "active_page": "predictions",
    })


@admin_required
@require_POST
def run_predictions(request):
    if not predictor.model_available():
        messages.error(request, "Model not trained. Generate the dataset and train the model first.")
        return redirect("core:prediction_list")
    outcome = theft_detector.run_detection(period_hours=24)
    messages.success(
        request,
        f"Detection completed: {outcome['predictions']} predictions, "
        f"{outcome['suspicious']} suspicious, {outcome['abnormal_alerts']} abnormal-reading "
        f"alerts, {outcome['offline_alerts']} offline alerts, "
        f"{outcome['transformer_alerts']} transformer alerts.",
    )
    for error in outcome["errors"][:5]:
        messages.warning(request, error)
    return redirect("core:prediction_list")


@admin_required
def alert_list(request):
    qs = TheftAlert.objects.select_related("consumer", "meter", "transformer")
    consumer_id = request.GET.get("consumer", "")
    transformer_id = request.GET.get("transformer", "")
    severity = request.GET.get("severity", "")
    status = request.GET.get("status", "")
    alert_type = request.GET.get("type", "")
    date_from = request.GET.get("from", "")
    date_to = request.GET.get("to", "")
    if consumer_id:
        qs = qs.filter(consumer_id=consumer_id)
    if transformer_id:
        qs = qs.filter(transformer_id=transformer_id)
    if severity:
        qs = qs.filter(severity=severity)
    if status:
        qs = qs.filter(status=status)
    if alert_type:
        qs = qs.filter(alert_type=alert_type)
    if date_from:
        qs = qs.filter(created_at__date__gte=date_from)
    if date_to:
        qs = qs.filter(created_at__date__lte=date_to)
    paginator = Paginator(qs, 30)
    context = {
        "page_obj": paginator.get_page(request.GET.get("page")),
        "consumers": Consumer.objects.all(),
        "transformers": Transformer.objects.all(),
        "severities": AlertSeverity.choices,
        "statuses": AlertStatus.choices,
        "alert_types": TheftAlert._meta.get_field("alert_type").choices,
        "filters": request.GET,
        "active_page": "alerts",
    }
    return render(request, "core/alert_list.html", context)


@admin_required
def alert_detail(request, pk):
    alert = get_object_or_404(
        TheftAlert.objects.select_related("consumer", "meter", "transformer", "prediction"), pk=pk
    )
    form = AlertInvestigationForm(request.POST or None, instance=alert)
    if request.method == "POST" and form.is_valid():
        alert = form.save(commit=False)
        if alert.status in (AlertStatus.RESOLVED, AlertStatus.FALSE_POSITIVE):
            alert.resolved_at = timezone.now()
        else:
            alert.resolved_at = None
        alert.save()
        if alert.consumer and alert.consumer.user:
            Notification.objects.create(
                recipient=alert.consumer.user,
                title="Investigation update",
                message=(
                    f"Alert {alert.alert_number} is now marked "
                    f"'{alert.get_status_display()}'. {alert.remarks}"
                ).strip(),
                notification_type="investigation",
                link=reverse("core:alert_detail", args=[alert.pk]),
            )
        messages.success(request, "Alert investigation updated.")
        return redirect("core:alert_detail", pk=alert.pk)
    return render(request, "core/alert_detail.html", {
        "alert": alert, "form": form, "active_page": "alerts",
    })


# ---------------------------------------------------------------------------
# Billing and payments
# ---------------------------------------------------------------------------
@admin_required
def billing_list(request):
    qs = Bill.objects.select_related("consumer")
    status = request.GET.get("status", "")
    consumer_id = request.GET.get("consumer", "")
    if status:
        qs = qs.filter(status=status)
    if consumer_id:
        qs = qs.filter(consumer_id=consumer_id)
    paginator = Paginator(qs, 25)
    return render(request, "core/billing_list.html", {
        "page_obj": paginator.get_page(request.GET.get("page")),
        "consumers": Consumer.objects.all(),
        "statuses": BillStatus.choices,
        "status": status, "consumer_id": consumer_id,
        "form": BillGenerationForm(),
        "active_page": "billing",
    })


@admin_required
def generate_bills(request):
    form = BillGenerationForm(request.POST or None)
    if request.method == "POST" and form.is_valid():
        period_start = form.cleaned_data["period_start"]
        period_end = form.cleaned_data["period_end"]
        consumer = form.cleaned_data["consumer"]
        if consumer:
            try:
                bill, created = billing_service.generate_bill(
                    consumer, period_start, period_end,
                    due_days=form.cleaned_data["due_days"],
                )
                if created:
                    messages.success(request, f"Bill {bill.bill_number} generated.")
                else:
                    messages.info(request, f"Bill {bill.bill_number} already exists for this period.")
            except billing_service.BillingError as exc:
                messages.error(request, str(exc))
        else:
            outcome = billing_service.generate_bulk_bills(period_start, period_end)
            messages.success(
                request,
                f"Bills created: {outcome['created']}, skipped (already billed): {outcome['skipped']}.",
            )
            for error in outcome["errors"][:5]:
                messages.warning(request, error)
        return redirect("core:billing_list")
    return render(request, "core/bill_generate.html", {
        "form": form, "active_page": "billing",
    })


def _bill_for_user(request, pk):
    bill = get_object_or_404(Bill.objects.select_related("consumer__user", "tariff"), pk=pk)
    if request.user.is_administrator():
        return bill
    if bill.consumer.user_id and bill.consumer.user_id == request.user.id:
        return bill
    raise Http404("Bill not found.")


@login_required
def bill_detail(request, pk):
    bill = _bill_for_user(request, pk)
    payment_form = PaymentForm()
    return render(request, "core/bill_detail.html", {
        "bill": bill,
        "items": bill.items.all(),
        "payments": bill.payments.all(),
        "payment_form": payment_form,
        "is_admin": request.user.is_administrator(),
        "active_page": "billing" if request.user.is_administrator() else "dashboard",
    })


@admin_required
@require_POST
def bill_pay(request, pk):
    bill = get_object_or_404(Bill, pk=pk)
    form = PaymentForm(request.POST)
    if form.is_valid():
        try:
            payment = billing_service.record_payment(
                bill,
                amount=form.cleaned_data.get("amount"),
                method=form.cleaned_data["method"],
            )
            messages.success(
                request,
                f"Payment of ₹{payment.amount} recorded. Balance: ₹{bill.balance_due}.",
            )
        except billing_service.BillingError as exc:
            messages.error(request, str(exc))
    else:
        messages.error(request, "Invalid payment details.")
    return redirect("core:bill_detail", pk=bill.pk)


@login_required
def bill_pdf(request, pk):
    bill = _bill_for_user(request, pk)
    pdf = report_service.bill_pdf(bill)
    response = HttpResponse(pdf, content_type="application/pdf")
    response["Content-Disposition"] = f'attachment; filename="{bill.bill_number}.pdf"'
    return response


@login_required
def bill_print(request, pk):
    bill = _bill_for_user(request, pk)
    return render(request, "core/bill_print.html", {"bill": bill, "items": bill.items.all()})


@admin_required
def payment_list(request):
    qs = Payment.objects.select_related("bill", "bill__consumer")
    status = request.GET.get("status", "")
    if status:
        qs = qs.filter(status=status)
    paginator = Paginator(qs, 30)
    return render(request, "core/payment_list.html", {
        "page_obj": paginator.get_page(request.GET.get("page")),
        "statuses": PaymentStatus.choices,
        "status": status,
        "total_paid": Payment.objects.filter(status=PaymentStatus.COMPLETED).aggregate(
            total=Sum("amount")
        )["total"] or Decimal("0"),
        "active_page": "payments",
    })


# ---------------------------------------------------------------------------
# Consumer self-service
# ---------------------------------------------------------------------------
@consumer_required
def my_consumption(request):
    consumer = request.user.consumer_profile
    meter = getattr(consumer, "meter", None)
    qs = MeterReading.objects.filter(meter=meter) if meter else MeterReading.objects.none()
    paginator = Paginator(qs, 30)
    daily = _daily_series(qs, days=14)
    monthly = _monthly_series(qs, "reading_time", months=6)
    return render(request, "core/my_consumption.html", {
        "consumer": consumer,
        "meter": meter,
        "page_obj": paginator.get_page(request.GET.get("page")),
        "charts": {"daily": daily, "monthly": monthly},
        "active_page": "consumption",
    })


@consumer_required
def my_bills(request):
    consumer = request.user.consumer_profile
    bills = consumer.bills.all()
    return render(request, "core/my_bills.html", {
        "consumer": consumer,
        "bills": bills,
        "active_page": "bills",
    })


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------
@admin_required
def reports_view(request):
    form = ReportFilterForm(request.GET or None)
    headers = []
    rows = []
    title = "Select filters to preview a report"
    if form.is_valid():
        title, headers, rows = report_service.build_report(
            form.cleaned_data["report_type"],
            start=form.cleaned_data.get("start"),
            end=form.cleaned_data.get("end"),
            consumer=form.cleaned_data.get("consumer"),
            transformer=form.cleaned_data.get("transformer"),
        )
    return render(request, "core/reports.html", {
        "form": form,
        "title": title,
        "headers": headers,
        "rows": rows[:200],
        "row_count": len(rows),
        "show_preview": form.is_valid(),
        "active_page": "reports",
    })


@admin_required
def export_report(request, fmt):
    form = ReportFilterForm(request.GET or None)
    if not form.is_valid():
        messages.error(request, "Invalid report filters.")
        return redirect("core:reports")
    title, headers, rows = report_service.build_report(
        form.cleaned_data["report_type"],
        start=form.cleaned_data.get("start"),
        end=form.cleaned_data.get("end"),
        consumer=form.cleaned_data.get("consumer"),
        transformer=form.cleaned_data.get("transformer"),
    )
    filename = f"{form.cleaned_data['report_type']}_report"
    if fmt == "csv":
        payload = report_service.to_csv(headers, rows)
        response = HttpResponse(payload, content_type="text/csv")
        response["Content-Disposition"] = f'attachment; filename="{filename}.csv"'
        return response
    if fmt == "pdf":
        meta = [
            f"Generated: {timezone.localtime():%Y-%m-%d %H:%M}",
            f"Records: {len(rows)}",
        ]
        payload = report_service.to_pdf(title, headers, rows[:1000], meta_lines=meta)
        response = HttpResponse(payload, content_type="application/pdf")
        response["Content-Disposition"] = f'attachment; filename="{filename}.pdf"'
        return response
    messages.error(request, "Unsupported export format.")
    return redirect("core:reports")


# ---------------------------------------------------------------------------
# ML performance and management
# ---------------------------------------------------------------------------
@admin_required
def ml_performance(request):
    summary = evaluation_summary()
    dataset_info = None
    if DATASET_PATH.exists():
        try:
            import pandas as pd

            df = pd.read_csv(DATASET_PATH)
            dataset_info = dataset_summary(df)
        except Exception:  # pragma: no cover - corrupt file feedback only
            dataset_info = {"error": "Dataset exists but could not be read."}
    feature_rows = []
    if summary:
        feature_rows = summary["feature_importance"]
    context = {
        "summary": summary,
        "dataset_info": dataset_info,
        "feature_descriptions": FEATURE_DESCRIPTIONS,
        "feature_rows": feature_rows,
        "model_exists": predictor.model_available(),
        "threshold": theft_detector.theft_threshold(),
        "active_page": "ml",
    }
    return render(request, "core/ml_performance.html", context)


@admin_required
@require_POST
def ml_generate_dataset(request):
    try:
        call_command("generate_dataset")
        messages.success(request, "Synthetic dataset generated successfully.")
    except Exception as exc:  # pragma: no cover - surfaced to admin
        messages.error(request, f"Dataset generation failed: {exc}")
    return redirect("core:ml_performance")


@admin_required
@require_POST
def ml_train_model(request):
    try:
        call_command("train_theft_model")
        predictor.clear_cache()
        messages.success(request, "Random Forest model trained and saved.")
    except Exception as exc:  # pragma: no cover - surfaced to admin
        messages.error(request, f"Model training failed: {exc}")
    return redirect("core:ml_performance")


# ---------------------------------------------------------------------------
# Tariffs, settings, notifications
# ---------------------------------------------------------------------------
@admin_required
def tariff_list(request):
    tariffs = Tariff.objects.prefetch_related("slabs").annotate(
        consumer_count=Count("consumers")
    )
    return render(request, "core/tariff_list.html", {
        "tariffs": tariffs, "active_page": "tariffs",
    })


@admin_required
def tariff_create(request):
    tariff = Tariff()
    form = TariffForm(request.POST or None, instance=tariff)
    formset = TariffSlabFormSet(request.POST or None, instance=tariff)
    for slab_form in formset.forms:
        apply_bootstrap(slab_form)
    if request.method == "POST" and form.is_valid() and formset.is_valid():
        tariff = form.save()
        formset.instance = tariff
        formset.save()
        messages.success(request, f"Tariff '{tariff.name}' created.")
        return redirect("core:tariff_list")
    return render(request, "core/tariff_form.html", {
        "form": form, "formset": formset, "title": "Add tariff", "active_page": "tariffs",
    })


@admin_required
def tariff_edit(request, pk):
    tariff = get_object_or_404(Tariff, pk=pk)
    form = TariffForm(request.POST or None, instance=tariff)
    formset = TariffSlabFormSet(request.POST or None, instance=tariff)
    for slab_form in formset.forms:
        apply_bootstrap(slab_form)
    if request.method == "POST" and form.is_valid() and formset.is_valid():
        tariff = form.save()
        formset.save()
        messages.success(request, "Tariff updated.")
        return redirect("core:tariff_list")
    return render(request, "core/tariff_form.html", {
        "form": form, "formset": formset, "title": f"Edit {tariff.name}",
        "tariff": tariff, "active_page": "tariffs",
    })


@admin_required
@require_POST
def tariff_delete(request, pk):
    tariff = get_object_or_404(Tariff, pk=pk)
    if tariff.consumers.exists() or tariff.bills.exists():
        tariff.is_active = False
        tariff.save(update_fields=["is_active", "updated_at"])
        messages.info(request, "Tariff is in use and was deactivated instead of deleted.")
    else:
        tariff.delete()
        messages.success(request, "Tariff deleted.")
    return redirect("core:tariff_list")


@admin_required
def settings_view(request):
    form = SystemSettingsForm(request.POST or None)
    if request.method == "POST" and form.is_valid():
        form.save()
        messages.success(request, "System settings updated.")
        return redirect("core:settings")
    return render(request, "core/settings.html", {
        "form": form,
        "settings_list": SystemSetting.objects.all(),
        "model_metadata": load_metadata(),
        "active_page": "settings",
    })


@login_required
def notifications_view(request):
    notifications = request.user.notifications.all()
    paginator = Paginator(notifications, 30)
    return render(request, "core/notifications.html", {
        "page_obj": paginator.get_page(request.GET.get("page")),
        "active_page": "notifications",
    })


@login_required
@require_POST
def notification_mark_read(request, pk):
    notification = get_object_or_404(Notification, pk=pk, recipient=request.user)
    notification.is_read = True
    notification.save(update_fields=["is_read"])
    return redirect(request.POST.get("next") or "core:notifications")


@login_required
@require_POST
def notifications_mark_all_read(request):
    mark_all_read(request.user)
    messages.success(request, "All notifications marked as read.")
    return redirect("core:notifications")
