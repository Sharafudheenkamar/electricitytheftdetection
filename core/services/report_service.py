"""Report generation (CSV and PDF) for the dashboards."""
from __future__ import annotations

import csv
import io
from datetime import date, datetime

from django.db.models import Q
from django.utils import timezone

from core.models import (
    Bill,
    EnergyAnalysis,
    MeterReading,
    Payment,
    TheftAlert,
    TheftPrediction,
    Transformer,
)

REPORT_TYPES = {
    "consumption": "Consumer consumption report",
    "transformer": "Transformer energy analysis report",
    "energy_loss": "Unexplained energy loss report",
    "predictions": "Theft prediction report",
    "alerts": "Investigation alert report",
    "billing": "Monthly billing report",
    "payments": "Payment report",
    "ml_performance": "ML performance report",
}


def _apply_dates(qs, field: str, start: date | None, end: date | None):
    if start:
        qs = qs.filter(**{f"{field}__date__gte": start})
    if end:
        qs = qs.filter(**{f"{field}__date__lte": end})
    return qs


def build_report(report_type: str, start: date | None = None, end: date | None = None,
                 consumer=None, transformer=None) -> tuple[str, list[str], list[list]]:
    """Return ``(title, headers, rows)`` for a report type."""
    if report_type not in REPORT_TYPES:
        raise ValueError(f"Unknown report type: {report_type}")

    if report_type == "consumption":
        qs = MeterReading.objects.select_related("meter__consumer").all()
        qs = _apply_dates(qs, "reading_time", start, end)
        if consumer:
            qs = qs.filter(meter__consumer=consumer)
        if transformer:
            qs = qs.filter(Q(meter__transformer=transformer) | Q(meter__consumer__transformer=transformer))
        headers = ["Date", "Consumer", "Meter", "Cumulative (kWh)", "Consumption (kWh)", "Status"]
        rows = [
            [r.reading_time.strftime("%Y-%m-%d %H:%M"), r.meter.consumer.name,
             r.meter.meter_number, float(r.reading), float(r.consumption), r.get_status_display()]
            for r in qs.order_by("-reading_time")[:5000]
        ]
    elif report_type in ("transformer", "energy_loss"):
        qs = EnergyAnalysis.objects.select_related("transformer").all()
        qs = _apply_dates(qs, "created_at", start, end)
        if transformer:
            qs = qs.filter(transformer=transformer)
        if report_type == "energy_loss":
            qs = qs.filter(unexplained_energy__gt=0)
        headers = ["Period end", "Transformer", "Supplied", "Consumed", "Technical loss",
                   "Unexplained", "Loss %", "Status"]
        rows = [
            [a.period_end.strftime("%Y-%m-%d %H:%M"), a.transformer.transformer_id,
             float(a.energy_supplied), float(a.energy_consumed), float(a.technical_loss),
             float(a.unexplained_energy), float(a.loss_percentage), a.status]
            for a in qs.order_by("-created_at")[:5000]
        ]
    elif report_type == "predictions":
        qs = TheftPrediction.objects.select_related("consumer", "meter").all()
        qs = _apply_dates(qs, "predicted_at", start, end)
        if consumer:
            qs = qs.filter(consumer=consumer)
        headers = ["Predicted at", "Consumer", "Meter", "Result", "Suspicious probability", "Model version"]
        rows = [
            [p.predicted_at.strftime("%Y-%m-%d %H:%M"), p.consumer.name, p.meter.meter_number,
             p.prediction_label, float(p.suspicious_probability), p.model_version]
            for p in qs.order_by("-predicted_at")[:5000]
        ]
    elif report_type == "alerts":
        qs = TheftAlert.objects.select_related("consumer", "transformer").all()
        qs = _apply_dates(qs, "created_at", start, end)
        if consumer:
            qs = qs.filter(consumer=consumer)
        if transformer:
            qs = qs.filter(transformer=transformer)
        headers = ["Alert", "Created", "Type", "Consumer", "Transformer", "Severity", "Status", "Reason"]
        rows = [
            [a.alert_number, a.created_at.strftime("%Y-%m-%d %H:%M"), a.get_alert_type_display(),
             a.consumer.name if a.consumer else "", a.transformer.transformer_id if a.transformer else "",
             a.get_severity_display(), a.get_status_display(), a.reason]
            for a in qs.order_by("-created_at")[:5000]
        ]
    elif report_type == "billing":
        qs = Bill.objects.select_related("consumer").all()
        qs = _apply_dates(qs, "bill_date", start, end)
        if consumer:
            qs = qs.filter(consumer=consumer)
        headers = ["Bill", "Bill date", "Consumer", "Period", "Units", "Fixed", "Energy", "Tax", "Total", "Status"]
        rows = [
            [b.bill_number, b.bill_date.strftime("%Y-%m-%d"), b.consumer.name,
             f"{b.period_start} to {b.period_end}", float(b.units_consumed),
             float(b.fixed_charge), float(b.energy_charge), float(b.tax_amount),
             float(b.total_amount), b.get_status_display()]
            for b in qs.order_by("-bill_date")[:5000]
        ]
    elif report_type == "payments":
        qs = Payment.objects.select_related("bill__consumer").all()
        qs = _apply_dates(qs, "paid_at", start, end)
        headers = ["Paid at", "Bill", "Consumer", "Amount", "Method", "Status", "Reference"]
        rows = [
            [p.paid_at.strftime("%Y-%m-%d %H:%M"), p.bill.bill_number, p.bill.consumer.name,
             float(p.amount), p.get_method_display(), p.get_status_display(), p.transaction_reference]
            for p in qs.order_by("-paid_at")[:5000]
        ]
    else:  # ml_performance
        from core.ml.evaluate_model import evaluation_summary
        summary = evaluation_summary()
        headers = ["Metric", "Value"]
        if not summary:
            rows = [["Status", "Model not trained"]]
        else:
            rows = [
                ["Model", summary["metadata"].get("model_name", "")],
                ["Trained at", summary["trained_at"] or ""],
                ["Dataset size", summary["dataset_size"] or ""],
                ["Accuracy", summary["accuracy"]],
                ["Precision", summary["precision"]],
                ["Recall", summary["recall"]],
                ["F1 score", summary["f1_score"]],
                ["True positives", summary["true_positive"]],
                ["True negatives", summary["true_negative"]],
                ["False positives", summary["false_positive"]],
                ["False negatives", summary["false_negative"]],
                ["Scikit-learn version", summary["sklearn_version"]],
            ]
    return REPORT_TYPES[report_type], headers, rows


def to_csv(headers: list[str], rows: list[list]) -> bytes:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(headers)
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def to_pdf(title: str, headers: list[str], rows: list[list],
           meta_lines: list[str] | None = None) -> bytes:
    """Render a simple tabular PDF using ReportLab."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=landscape(A4), title=title)
    styles = getSampleStyleSheet()
    elements = [Paragraph(title, styles["Title"]), Spacer(1, 8)]
    for line in meta_lines or []:
        elements.append(Paragraph(line, styles["Normal"]))
    elements.append(Spacer(1, 12))

    data = [headers] + [[str(cell) for cell in row] for row in rows]
    table = Table(data, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f2342")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7),
                ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#c9d2e3")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef2f9")]),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    elements.append(table)
    doc.build(elements)
    return buffer.getvalue()


def bill_pdf(bill) -> bytes:
    """Render a consumer electricity bill as PDF."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, title=f"Bill {bill.bill_number}")
    styles = getSampleStyleSheet()
    elements = [
        Paragraph("Electricity Theft Detection System", styles["Title"]),
        Paragraph("Academic simulation - not an official utility bill", styles["Italic"]),
        Spacer(1, 10),
        Paragraph(f"<b>Bill No:</b> {bill.bill_number}", styles["Normal"]),
        Paragraph(f"<b>Consumer:</b> {bill.consumer.name} ({bill.consumer.consumer_number})", styles["Normal"]),
        Paragraph(f"<b>Address:</b> {bill.consumer.address}", styles["Normal"]),
        Paragraph(f"<b>Billing period:</b> {bill.period_start} to {bill.period_end}", styles["Normal"]),
        Paragraph(f"<b>Bill date:</b> {bill.bill_date} &nbsp;&nbsp; <b>Due date:</b> {bill.due_date}", styles["Normal"]),
        Spacer(1, 10),
        Paragraph(
            f"<b>Previous reading:</b> {bill.previous_reading} kWh &nbsp;&nbsp; "
            f"<b>Current reading:</b> {bill.current_reading} kWh &nbsp;&nbsp; "
            f"<b>Units consumed:</b> {bill.units_consumed} kWh",
            styles["Normal"],
        ),
        Spacer(1, 10),
    ]

    data = [["Description", "Units", "Rate", "Amount (Rs)"]]
    for item in bill.items.all():
        data.append([item.description, f"{item.units:g}", f"{item.rate:g}", f"{item.amount:.2f}"])
    data.append(["", "", "Total", f"{bill.total_amount:.2f}"])
    table = Table(data, colWidths=[90 * mm, 30 * mm, 30 * mm, 35 * mm])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f2342")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
                ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
            ]
        )
    )
    elements.append(table)
    elements += [
        Spacer(1, 14),
        Paragraph(f"Payment status: {bill.get_status_display()}", styles["Normal"]),
        Spacer(1, 6),
        Paragraph(
            "This bill was generated automatically from simulated smart-meter readings. "
            "The tariff rates are academic demonstration rates, not official electricity tariffs.",
            styles["Italic"],
        ),
    ]
    doc.build(elements)
    return buffer.getvalue()
