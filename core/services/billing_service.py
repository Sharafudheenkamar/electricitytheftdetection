"""Automatic tariff-based billing."""
from __future__ import annotations

import calendar
from datetime import date, timedelta
from decimal import Decimal

from django.db import transaction
from django.utils import timezone

from core.models import (
    Bill,
    BillItem,
    BillStatus,
    Consumer,
    MeterReading,
    Payment,
    PaymentMethod,
    PaymentStatus,
    ReadingStatus,
    Tariff,
)
from core.services.notification_service import notify_consumer
from core.services.utils import make_reference

MONEY = Decimal("0.01")
VALID_READING_STATUSES = [
    ReadingStatus.VALID,
    ReadingStatus.ABNORMAL,
    ReadingStatus.ESTIMATED,
]


class BillingError(Exception):
    """Raised when a bill cannot be generated for a consumer."""


class DuplicateBillError(BillingError):
    """Raised when a bill already exists for the consumer and period."""


def monthly_period(year: int, month: int) -> tuple[date, date]:
    """Return the first and last day of a calendar month."""
    last_day = calendar.monthrange(year, month)[1]
    return date(year, month, 1), date(year, month, last_day)


def calculate_slab_breakdown(units, tariff: Tariff) -> tuple[list[dict], Decimal]:
    """Return progressive slab rows and the total energy charge."""
    units = Decimal(str(units))
    if units < 0:
        raise BillingError("Units consumed cannot be negative.")
    slabs = list(tariff.slabs.order_by("from_unit", "order"))
    rows: list[dict] = []
    remaining = units
    energy_charge = Decimal("0.00")

    for slab in slabs:
        if remaining <= 0:
            break
        lower = Decimal(str(slab.from_unit))
        if slab.to_unit is None:
            capacity = remaining
        else:
            capacity = Decimal(str(slab.to_unit)) - lower
        if capacity <= 0:
            continue
        quantity = min(remaining, capacity)
        amount = (quantity * Decimal(str(slab.rate_per_unit))).quantize(MONEY)
        rows.append(
            {
                "description": f"Slab {lower:g} - "
                f"{('above' if slab.to_unit is None else format(Decimal(str(slab.to_unit)), 'g'))} kWh",
                "from_unit": lower,
                "to_unit": Decimal(str(slab.to_unit)) if slab.to_unit is not None else lower + quantity,
                "units": quantity,
                "rate": Decimal(str(slab.rate_per_unit)),
                "amount": amount,
            }
        )
        energy_charge += amount
        remaining -= quantity

    # Fallback: if slabs do not cover all units, charge the last rate.
    if remaining > 0 and slabs:
        last_rate = Decimal(str(slabs[-1].rate_per_unit))
        amount = (remaining * last_rate).quantize(MONEY)
        rows.append(
            {
                "description": f"Remaining units @ {last_rate}",
                "from_unit": units - remaining,
                "to_unit": units,
                "units": remaining,
                "rate": last_rate,
                "amount": amount,
            }
        )
        energy_charge += amount

    return rows, energy_charge.quantize(MONEY)


def _boundary_reading(consumer: Consumer, boundary: date):
    """Latest valid cumulative reading on or before ``boundary``."""
    meter = getattr(consumer, "meter", None)
    # The cached reverse relation can point at a meter that has since been
    # deleted (``pk`` becomes ``None``), so validate before querying with it.
    if not meter or meter.pk is None:
        raise BillingError(f"Consumer {consumer.consumer_number} has no assigned meter.")
    reading = MeterReading.objects.filter(
        meter=meter,
        status__in=VALID_READING_STATUSES,
        reading_time__date__lte=boundary,
    ).order_by("-reading_time").first()
    return reading, meter


@transaction.atomic
def generate_bill(
    consumer: Consumer,
    period_start: date,
    period_end: date,
    bill_date: date | None = None,
    due_days: int = 15,
    raise_on_duplicate: bool = False,
) -> tuple[Bill, bool]:
    """Generate one consumer bill for a billing period.

    Returns ``(bill, created)``. Existing bills are returned unchanged when
    ``raise_on_duplicate`` is false, preventing duplicate billing.
    """
    if period_end < period_start:
        raise BillingError("Billing period end must not precede the start.")

    existing = Bill.objects.filter(
        consumer=consumer, period_start=period_start, period_end=period_end
    ).first()
    if existing:
        if raise_on_duplicate:
            raise DuplicateBillError(
                f"A bill already exists for {consumer.consumer_number} for "
                f"{period_start} to {period_end}."
            )
        return existing, False

    if not consumer.tariff:
        raise BillingError(f"Consumer {consumer.consumer_number} has no tariff assigned.")

    previous_reading, meter = _boundary_reading(consumer, period_start)
    current_reading = MeterReading.objects.filter(
        meter=meter,
        status__in=VALID_READING_STATUSES,
        reading_time__date__lte=period_end,
    ).order_by("-reading_time").first()

    previous_value = (
        previous_reading.reading if previous_reading else meter.initial_reading
    )
    if current_reading is None:
        raise BillingError(
            f"No meter readings found up to {period_end} for {consumer.consumer_number}."
        )
    current_value = current_reading.reading

    units = (Decimal(str(current_value)) - Decimal(str(previous_value))).quantize(Decimal("0.001"))
    if units < 0:
        raise BillingError(
            "Current cumulative reading is lower than the previous reading; "
            "the meter data is inconsistent and was not billed."
        )
    if units == 0:
        raise BillingError(
            f"No consumption recorded for {consumer.consumer_number} during this period."
        )

    rows, energy_charge = calculate_slab_breakdown(units, consumer.tariff)
    fixed_charge = Decimal(str(consumer.tariff.fixed_charge)).quantize(MONEY)
    subtotal = (energy_charge + fixed_charge).quantize(MONEY)
    tax_amount = (subtotal * Decimal(str(consumer.tariff.tax_percent)) / Decimal("100")).quantize(MONEY)
    total = (subtotal + tax_amount).quantize(MONEY)

    bill_date = bill_date or timezone.localdate()
    bill = Bill.objects.create(
        bill_number=make_reference("BILL", Bill, "bill_number"),
        consumer=consumer,
        tariff=consumer.tariff,
        period_start=period_start,
        period_end=period_end,
        previous_reading=previous_value,
        current_reading=current_value,
        units_consumed=units,
        fixed_charge=fixed_charge,
        energy_charge=energy_charge,
        tax_amount=tax_amount,
        total_amount=total,
        bill_date=bill_date,
        due_date=bill_date + timedelta(days=due_days),
        status=BillStatus.ISSUED,
    )

    for row in rows:
        BillItem.objects.create(
            bill=bill,
            description=row["description"],
            from_unit=row["from_unit"],
            to_unit=row["to_unit"],
            units=row["units"],
            rate=row["rate"],
            amount=row["amount"],
        )
    BillItem.objects.create(
        bill=bill, description="Fixed charges", units=Decimal("0"),
        rate=fixed_charge, amount=fixed_charge,
    )
    BillItem.objects.create(
        bill=bill, description=f"Tax ({consumer.tariff.tax_percent}%)",
        units=Decimal("0"), rate=Decimal("0"), amount=tax_amount,
    )

    notify_consumer(
        consumer,
        title="New electricity bill generated",
        message=(
            f"Bill {bill.bill_number} for {bill.units_consumed} units was generated. "
            f"Total amount: ₹{bill.total_amount}. Due date: {bill.due_date}."
        ),
        notification_type="bill",
        link=f"/billing/{bill.pk}/",
    )
    return bill, True


def generate_bulk_bills(period_start: date, period_end: date,
                        consumers=None) -> dict:
    """Generate bills for many consumers, collecting per-consumer outcomes."""
    consumers = consumers or Consumer.objects.filter(
        account_status="active"
    ).select_related("tariff", "meter")
    created = 0
    skipped = 0
    errors = []
    for consumer in consumers:
        try:
            bill, was_created = generate_bill(consumer, period_start, period_end)
            if was_created:
                created += 1
            else:
                skipped += 1
        except BillingError as exc:
            errors.append(f"{consumer.consumer_number}: {exc}")
    return {"created": created, "skipped": skipped, "errors": errors}


@transaction.atomic
def record_payment(bill: Bill, amount=None, method: str = PaymentMethod.SIMULATED,
                   reference: str = "") -> Payment:
    """Record a simulated payment and update the bill status."""
    balance = bill.balance_due
    if balance <= 0:
        raise BillingError("This bill is already fully paid.")
    amount = Decimal(str(amount)) if amount is not None else balance
    if amount <= 0:
        raise BillingError("Payment amount must be greater than zero.")
    if amount > balance:
        raise BillingError(f"Payment amount exceeds the outstanding balance of ₹{balance}.")

    payment = Payment.objects.create(
        bill=bill,
        amount=amount.quantize(MONEY),
        method=method,
        status=PaymentStatus.COMPLETED,
        transaction_reference=reference or make_reference("PAY", Payment, "created_at"),
        paid_at=timezone.now(),
    )
    if bill.balance_due <= 0:
        bill.status = BillStatus.PAID
    bill.save(update_fields=["status", "updated_at"])

    notify_consumer(
        bill.consumer,
        title="Payment received",
        message=(
            f"Payment of ₹{payment.amount} received for bill {bill.bill_number}. "
            f"Outstanding balance: ₹{bill.balance_due}."
        ),
        notification_type="payment",
        link=f"/billing/{bill.pk}/",
    )
    return payment


def mark_overdue_bills() -> int:
    today = timezone.localdate()
    updated = Bill.objects.filter(
        due_date__lt=today, status=BillStatus.ISSUED
    ).update(status=BillStatus.OVERDUE)
    return updated
