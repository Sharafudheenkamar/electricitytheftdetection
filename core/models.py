"""Database models for the Electricity Theft Detection System.

Every model lives in this single module so the academic project keeps all
business data inside the one custom Django app (``core``).
"""
from decimal import Decimal

from django.contrib.auth.models import AbstractUser
from django.core.validators import MinValueValidator
from django.db import models
from django.utils import timezone


# ---------------------------------------------------------------------------
# Choices
# ---------------------------------------------------------------------------
class UserRole(models.TextChoices):
    ADMIN = "admin", "Administrator"
    CONSUMER = "consumer", "Consumer"


class AccountStatus(models.TextChoices):
    ACTIVE = "active", "Active"
    INACTIVE = "inactive", "Inactive"
    SUSPENDED = "suspended", "Suspended"


class ConnectionType(models.TextChoices):
    RESIDENTIAL = "residential", "Residential"
    COMMERCIAL = "commercial", "Commercial"
    INDUSTRIAL = "industrial", "Industrial"


class TransformerStatus(models.TextChoices):
    ACTIVE = "active", "Active"
    INACTIVE = "inactive", "Inactive"
    MAINTENANCE = "maintenance", "Under Maintenance"


class MeterStatus(models.TextChoices):
    ACTIVE = "active", "Active"
    OFFLINE = "offline", "Offline"
    INACTIVE = "inactive", "Inactive"


class SimulationScenario(models.TextChoices):
    NORMAL = "normal", "Normal consumption"
    HIGH = "high", "High consumption"
    SUDDEN_DROP = "sudden_drop", "Sudden consumption reduction"
    IRREGULAR = "irregular", "Irregular consumption"
    DISCONNECTION = "disconnection", "Meter disconnection"
    MISSING = "missing", "Missing reading"
    ABNORMAL = "abnormal", "Abnormal reading variation"


class ReadingStatus(models.TextChoices):
    VALID = "valid", "Valid"
    ABNORMAL = "abnormal", "Abnormal"
    MISSING = "missing", "Missing"
    ESTIMATED = "estimated", "Estimated"


class AlertType(models.TextChoices):
    ML_PREDICTION = "ml_prediction", "Suspicious ML prediction"
    TRANSFORMER_LOSS = "transformer_loss", "High transformer energy loss"
    ABNORMAL_READING = "abnormal_reading", "Unusual meter reading"
    METER_OFFLINE = "meter_offline", "Extended meter offline"
    MISSING_DATA = "missing_data", "Missing meter readings"


class AlertSeverity(models.TextChoices):
    LOW = "low", "Low"
    MEDIUM = "medium", "Medium"
    HIGH = "high", "High"
    CRITICAL = "critical", "Critical"


class AlertStatus(models.TextChoices):
    NEW = "new", "New"
    UNDER_INVESTIGATION = "under_investigation", "Under Investigation"
    RESOLVED = "resolved", "Resolved"
    FALSE_POSITIVE = "false_positive", "False Positive"


class BillStatus(models.TextChoices):
    DRAFT = "draft", "Draft"
    ISSUED = "issued", "Issued"
    PAID = "paid", "Paid"
    OVERDUE = "overdue", "Overdue"


class PaymentStatus(models.TextChoices):
    PENDING = "pending", "Pending"
    COMPLETED = "completed", "Completed"
    FAILED = "failed", "Failed"
    REFUNDED = "refunded", "Refunded"


class PaymentMethod(models.TextChoices):
    CASH = "cash", "Cash"
    UPI = "upi", "UPI"
    CARD = "card", "Card"
    NET_BANKING = "net_banking", "Net Banking"
    SIMULATED = "simulated", "Simulated"


class NotificationType(models.TextChoices):
    ALERT = "alert", "Theft Alert"
    METER = "meter", "Meter Status"
    BILL = "bill", "Billing"
    PAYMENT = "payment", "Payment"
    INVESTIGATION = "investigation", "Investigation"
    SYSTEM = "system", "System"


# ---------------------------------------------------------------------------
# User
# ---------------------------------------------------------------------------
class User(AbstractUser):
    """Custom user model with an explicit administrator/consumer role."""

    role = models.CharField(max_length=20, choices=UserRole.choices, default=UserRole.CONSUMER)
    phone = models.CharField(max_length=20, blank=True)

    class Meta:
        ordering = ["username"]

    def is_administrator(self) -> bool:
        return self.role == UserRole.ADMIN or self.is_superuser

    def is_consumer(self) -> bool:
        return self.role == UserRole.CONSUMER

    def __str__(self) -> str:
        return f"{self.username} ({self.get_role_display()})"


# ---------------------------------------------------------------------------
# Transformer
# ---------------------------------------------------------------------------
class Transformer(models.Model):
    transformer_id = models.CharField(max_length=30, unique=True)
    name = models.CharField(max_length=120)
    location = models.CharField(max_length=200)
    capacity_kva = models.DecimalField(
        max_digits=10, decimal_places=2, default=Decimal("100.00"),
        validators=[MinValueValidator(Decimal("0"))],
    )
    max_load_kw = models.DecimalField(
        max_digits=10, decimal_places=2, default=Decimal("80.00"),
        validators=[MinValueValidator(Decimal("0"))],
    )
    technical_loss_percent = models.DecimalField(
        max_digits=5, decimal_places=2, default=Decimal("3.00"),
        validators=[MinValueValidator(Decimal("0"))],
        help_text="Configured technical loss percentage used in energy analysis.",
    )
    status = models.CharField(
        max_length=20, choices=TransformerStatus.choices, default=TransformerStatus.ACTIVE
    )
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["transformer_id"]

    def __str__(self) -> str:
        return f"{self.transformer_id} - {self.name}"


# ---------------------------------------------------------------------------
# Tariff
# ---------------------------------------------------------------------------
class Tariff(models.Model):
    name = models.CharField(max_length=120)
    category = models.CharField(
        max_length=20, choices=ConnectionType.choices, default=ConnectionType.RESIDENTIAL
    )
    fixed_charge = models.DecimalField(
        max_digits=10, decimal_places=2, default=Decimal("50.00"),
        validators=[MinValueValidator(Decimal("0"))],
    )
    tax_percent = models.DecimalField(
        max_digits=5, decimal_places=2, default=Decimal("5.00"),
        validators=[MinValueValidator(Decimal("0"))],
    )
    effective_from = models.DateField(default=timezone.localdate)
    is_active = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["category", "name"]

    def __str__(self) -> str:
        return f"{self.name} ({self.get_category_display()})"

    def active_slabs(self):
        return self.slabs.order_by("from_unit")


class TariffSlab(models.Model):
    """Configurable tariff slab. ``to_unit`` empty means "and above"."""

    tariff = models.ForeignKey(Tariff, on_delete=models.CASCADE, related_name="slabs")
    from_unit = models.DecimalField(max_digits=10, decimal_places=2)
    to_unit = models.DecimalField(max_digits=10, decimal_places=2, null=True, blank=True)
    rate_per_unit = models.DecimalField(
        max_digits=8, decimal_places=2, validators=[MinValueValidator(Decimal("0"))]
    )
    order = models.PositiveIntegerField(default=0)

    class Meta:
        ordering = ["tariff", "order", "from_unit"]
        constraints = [
            models.UniqueConstraint(
                fields=["tariff", "from_unit"], name="unique_tariff_slab_start"
            )
        ]

    def __str__(self) -> str:
        upper = self.to_unit if self.to_unit is not None else "∞"
        return f"{self.from_unit}-{upper} @ {self.rate_per_unit}"


# ---------------------------------------------------------------------------
# Consumer
# ---------------------------------------------------------------------------
class Consumer(models.Model):
    consumer_number = models.CharField(max_length=30, unique=True)
    user = models.OneToOneField(
        User, on_delete=models.SET_NULL, null=True, blank=True, related_name="consumer_profile"
    )
    name = models.CharField(max_length=150)
    address = models.TextField()
    phone = models.CharField(max_length=20)
    connection_type = models.CharField(
        max_length=20, choices=ConnectionType.choices, default=ConnectionType.RESIDENTIAL
    )
    tariff = models.ForeignKey(
        Tariff, on_delete=models.PROTECT, related_name="consumers", null=True, blank=True
    )
    transformer = models.ForeignKey(
        Transformer, on_delete=models.SET_NULL, null=True, blank=True, related_name="consumers"
    )
    account_status = models.CharField(
        max_length=20, choices=AccountStatus.choices, default=AccountStatus.ACTIVE
    )
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["consumer_number"]
        indexes = [models.Index(fields=["transformer", "account_status"])]

    def __str__(self) -> str:
        return f"{self.consumer_number} - {self.name}"

    @property
    def active_meter(self):
        return getattr(self, "meter", None)

    @property
    def latest_reading(self):
        meter = self.active_meter
        if not meter:
            return None
        return meter.readings.order_by("-reading_time").first()

    def current_period_consumption(self, period_start=None, period_end=None):
        meter = self.active_meter
        if not meter:
            return Decimal("0")
        qs = meter.readings.filter(status__in=[ReadingStatus.VALID, ReadingStatus.ABNORMAL, ReadingStatus.ESTIMATED])
        if period_start:
            qs = qs.filter(reading_time__gte=period_start)
        if period_end:
            qs = qs.filter(reading_time__lte=period_end)
        return qs.aggregate(total=models.Sum("consumption"))["total"] or Decimal("0")


# ---------------------------------------------------------------------------
# Smart meter
# ---------------------------------------------------------------------------
class SmartMeter(models.Model):
    meter_number = models.CharField(max_length=30, unique=True)
    consumer = models.OneToOneField(
        Consumer, on_delete=models.CASCADE, related_name="meter"
    )
    transformer = models.ForeignKey(
        Transformer, on_delete=models.SET_NULL, null=True, blank=True, related_name="meters"
    )
    installation_date = models.DateField(default=timezone.localdate)
    status = models.CharField(
        max_length=20, choices=MeterStatus.choices, default=MeterStatus.ACTIVE
    )
    last_communication = models.DateTimeField(null=True, blank=True)
    initial_reading = models.DecimalField(
        max_digits=14, decimal_places=3, default=Decimal("0.000")
    )
    simulation_scenario = models.CharField(
        max_length=20, choices=SimulationScenario.choices, default=SimulationScenario.NORMAL
    )
    is_simulated = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["meter_number"]
        indexes = [models.Index(fields=["transformer", "status"])]

    def __str__(self) -> str:
        return f"{self.meter_number} ({self.consumer.name})"

    @property
    def latest_reading(self):
        return self.readings.order_by("-reading_time").first()

    @property
    def current_cumulative_reading(self):
        latest = self.latest_reading
        return latest.reading if latest else self.initial_reading

    def next_reading_value(self, consumption):
        """Return the next cumulative reading given an interval consumption."""
        return (self.current_cumulative_reading + Decimal(consumption)).quantize(Decimal("0.001"))


# ---------------------------------------------------------------------------
# Readings
# ---------------------------------------------------------------------------
class MeterReading(models.Model):
    meter = models.ForeignKey(SmartMeter, on_delete=models.CASCADE, related_name="readings")
    reading = models.DecimalField(max_digits=14, decimal_places=3)
    previous_reading = models.DecimalField(max_digits=14, decimal_places=3, default=Decimal("0.000"))
    consumption = models.DecimalField(max_digits=14, decimal_places=3, default=Decimal("0.000"))
    reading_time = models.DateTimeField(default=timezone.now)
    status = models.CharField(
        max_length=20, choices=ReadingStatus.choices, default=ReadingStatus.VALID
    )
    is_estimated = models.BooleanField(default=False)
    note = models.CharField(max_length=255, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-reading_time"]
        indexes = [
            models.Index(fields=["meter", "-reading_time"]),
            models.Index(fields=["reading_time"]),
        ]
        constraints = [
            models.UniqueConstraint(
                fields=["meter", "reading_time"], name="unique_meter_reading_time"
            )
        ]

    def __str__(self) -> str:
        return f"{self.meter.meter_number} @ {self.reading_time:%Y-%m-%d %H:%M}"

    def save(self, *args, **kwargs):
        # Derive the interval consumption from the cumulative readings so the
        # stored value can never diverge from the meter history.
        self.consumption = (self.reading - self.previous_reading).quantize(Decimal("0.001"))
        super().save(*args, **kwargs)


class TransformerReading(models.Model):
    transformer = models.ForeignKey(
        Transformer, on_delete=models.CASCADE, related_name="readings"
    )
    energy_supplied = models.DecimalField(
        max_digits=14, decimal_places=3,
        help_text="Energy supplied through the transformer during the interval (kWh).",
    )
    reading_time = models.DateTimeField(default=timezone.now)
    status = models.CharField(
        max_length=20, choices=ReadingStatus.choices, default=ReadingStatus.VALID
    )
    note = models.CharField(max_length=255, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-reading_time"]
        indexes = [
            models.Index(fields=["transformer", "-reading_time"]),
            models.Index(fields=["reading_time"]),
        ]

    def __str__(self) -> str:
        return f"{self.transformer.transformer_id} @ {self.reading_time:%Y-%m-%d %H:%M}"


# ---------------------------------------------------------------------------
# Energy analysis
# ---------------------------------------------------------------------------
class EnergyAnalysis(models.Model):
    transformer = models.ForeignKey(
        Transformer, on_delete=models.CASCADE, related_name="analyses"
    )
    period_start = models.DateTimeField()
    period_end = models.DateTimeField()
    energy_supplied = models.DecimalField(max_digits=14, decimal_places=3, default=Decimal("0"))
    energy_consumed = models.DecimalField(max_digits=14, decimal_places=3, default=Decimal("0"))
    technical_loss = models.DecimalField(max_digits=14, decimal_places=3, default=Decimal("0"))
    unexplained_energy = models.DecimalField(max_digits=14, decimal_places=3, default=Decimal("0"))
    loss_percentage = models.DecimalField(max_digits=7, decimal_places=2, default=Decimal("0"))
    total_meters = models.PositiveIntegerField(default=0)
    meters_with_readings = models.PositiveIntegerField(default=0)
    missing_readings = models.PositiveIntegerField(default=0)
    status = models.CharField(max_length=20, default="ok")
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]
        indexes = [models.Index(fields=["transformer", "-created_at"])]

    def __str__(self) -> str:
        return f"{self.transformer.transformer_id} {self.period_start:%Y-%m-%d} -> {self.period_end:%Y-%m-%d}"


# ---------------------------------------------------------------------------
# Billing
# ---------------------------------------------------------------------------
class Bill(models.Model):
    bill_number = models.CharField(max_length=40, unique=True)
    consumer = models.ForeignKey(Consumer, on_delete=models.CASCADE, related_name="bills")
    tariff = models.ForeignKey(Tariff, on_delete=models.PROTECT, related_name="bills", null=True, blank=True)
    period_start = models.DateField()
    period_end = models.DateField()
    previous_reading = models.DecimalField(max_digits=14, decimal_places=3, default=Decimal("0"))
    current_reading = models.DecimalField(max_digits=14, decimal_places=3, default=Decimal("0"))
    units_consumed = models.DecimalField(max_digits=14, decimal_places=3, default=Decimal("0"))
    fixed_charge = models.DecimalField(max_digits=12, decimal_places=2, default=Decimal("0"))
    energy_charge = models.DecimalField(max_digits=12, decimal_places=2, default=Decimal("0"))
    tax_amount = models.DecimalField(max_digits=12, decimal_places=2, default=Decimal("0"))
    total_amount = models.DecimalField(max_digits=12, decimal_places=2, default=Decimal("0"))
    status = models.CharField(max_length=20, choices=BillStatus.choices, default=BillStatus.ISSUED)
    bill_date = models.DateField(default=timezone.localdate)
    due_date = models.DateField()
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-bill_date", "-id"]
        constraints = [
            models.UniqueConstraint(
                fields=["consumer", "period_start", "period_end"],
                name="unique_consumer_billing_period",
            )
        ]
        indexes = [models.Index(fields=["consumer", "-bill_date"]), models.Index(fields=["status"])]

    def __str__(self) -> str:
        return f"{self.bill_number} - {self.consumer.name}"

    @property
    def balance_due(self):
        paid = self.payments.filter(status=PaymentStatus.COMPLETED).aggregate(
            total=models.Sum("amount")
        )["total"] or Decimal("0")
        return max(self.total_amount - paid, Decimal("0"))

    @property
    def is_paid(self):
        return self.status == BillStatus.PAID or self.balance_due <= Decimal("0")


class BillItem(models.Model):
    bill = models.ForeignKey(Bill, on_delete=models.CASCADE, related_name="items")
    description = models.CharField(max_length=200)
    from_unit = models.DecimalField(max_digits=10, decimal_places=2, default=Decimal("0"))
    to_unit = models.DecimalField(max_digits=10, decimal_places=2, default=Decimal("0"))
    units = models.DecimalField(max_digits=10, decimal_places=2, default=Decimal("0"))
    rate = models.DecimalField(max_digits=8, decimal_places=2, default=Decimal("0"))
    amount = models.DecimalField(max_digits=12, decimal_places=2, default=Decimal("0"))

    class Meta:
        ordering = ["id"]

    def __str__(self) -> str:
        return f"{self.description}: {self.units} x {self.rate}"


class Payment(models.Model):
    bill = models.ForeignKey(Bill, on_delete=models.CASCADE, related_name="payments")
    amount = models.DecimalField(max_digits=12, decimal_places=2)
    method = models.CharField(
        max_length=20, choices=PaymentMethod.choices, default=PaymentMethod.SIMULATED
    )
    status = models.CharField(
        max_length=20, choices=PaymentStatus.choices, default=PaymentStatus.COMPLETED
    )
    transaction_reference = models.CharField(max_length=60, blank=True)
    paid_at = models.DateTimeField(default=timezone.now)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-paid_at"]
        indexes = [models.Index(fields=["status", "-paid_at"])]

    def __str__(self) -> str:
        return f"{self.bill.bill_number} - {self.amount}"


# ---------------------------------------------------------------------------
# Theft prediction & alerts
# ---------------------------------------------------------------------------
class TheftPrediction(models.Model):
    consumer = models.ForeignKey(
        Consumer, on_delete=models.CASCADE, related_name="predictions"
    )
    meter = models.ForeignKey(
        SmartMeter, on_delete=models.CASCADE, related_name="predictions"
    )
    prediction = models.IntegerField(help_text="0 = normal, 1 = suspicious")
    prediction_label = models.CharField(max_length=20)
    suspicious_probability = models.DecimalField(max_digits=7, decimal_places=4)
    predicted_at = models.DateTimeField(default=timezone.now)
    model_version = models.CharField(max_length=60, blank=True)
    feature_snapshot = models.JSONField(default=dict)
    notes = models.CharField(max_length=255, blank=True)

    class Meta:
        ordering = ["-predicted_at"]
        indexes = [models.Index(fields=["consumer", "-predicted_at"]), models.Index(fields=["prediction"])]

    def __str__(self) -> str:
        return f"{self.consumer.consumer_number}: {self.prediction_label} ({self.suspicious_probability})"

    @property
    def is_suspicious(self) -> bool:
        return self.prediction == 1


class TheftAlert(models.Model):
    alert_number = models.CharField(max_length=40, unique=True)
    consumer = models.ForeignKey(
        Consumer, on_delete=models.SET_NULL, null=True, blank=True, related_name="alerts"
    )
    meter = models.ForeignKey(
        SmartMeter, on_delete=models.SET_NULL, null=True, blank=True, related_name="alerts"
    )
    transformer = models.ForeignKey(
        Transformer, on_delete=models.SET_NULL, null=True, blank=True, related_name="alerts"
    )
    prediction = models.ForeignKey(
        TheftPrediction, on_delete=models.SET_NULL, null=True, blank=True, related_name="alerts"
    )
    alert_type = models.CharField(max_length=30, choices=AlertType.choices)
    reason = models.TextField()
    severity = models.CharField(
        max_length=20, choices=AlertSeverity.choices, default=AlertSeverity.MEDIUM
    )
    ml_probability = models.DecimalField(
        max_digits=7, decimal_places=4, null=True, blank=True
    )
    status = models.CharField(max_length=30, choices=AlertStatus.choices, default=AlertStatus.NEW)
    remarks = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    resolved_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["-created_at"]
        indexes = [
            models.Index(fields=["status", "-created_at"]),
            models.Index(fields=["alert_type"]),
            models.Index(fields=["severity"]),
        ]

    def __str__(self) -> str:
        return f"{self.alert_number} - {self.get_alert_type_display()}"


class Notification(models.Model):
    recipient = models.ForeignKey(
        User, on_delete=models.CASCADE, related_name="notifications"
    )
    title = models.CharField(max_length=200)
    message = models.TextField()
    notification_type = models.CharField(
        max_length=20, choices=NotificationType.choices, default=NotificationType.SYSTEM
    )
    link = models.CharField(max_length=300, blank=True)
    is_read = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]
        indexes = [models.Index(fields=["recipient", "is_read", "-created_at"])]

    def __str__(self) -> str:
        return f"{self.title} -> {self.recipient.username}"


class SystemSetting(models.Model):
    key = models.CharField(max_length=100, unique=True)
    value = models.CharField(max_length=500)
    description = models.CharField(max_length=255, blank=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["key"]
        verbose_name = "System setting"
        verbose_name_plural = "System settings"

    def __str__(self) -> str:
        return f"{self.key} = {self.value}"

    # -- Convenience helpers -------------------------------------------------
    @classmethod
    def get(cls, key, default=None):
        obj = cls.objects.filter(key=key).first()
        return obj.value if obj else default

    @classmethod
    def get_decimal(cls, key, default="0"):
        from decimal import Decimal, InvalidOperation
        try:
            return Decimal(cls.get(key, default))
        except (InvalidOperation, TypeError):
            return Decimal(default)

    @classmethod
    def set(cls, key, value, description="") -> "SystemSetting":
        obj, _ = cls.objects.update_or_create(
            key=key, defaults={"value": str(value), "description": description or ""}
        )
        return obj
