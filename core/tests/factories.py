"""Small helpers used across the test suite."""
from decimal import Decimal

from django.utils import timezone

from core.models import (
    Consumer,
    MeterReading,
    Payment,
    ReadingStatus,
    SmartMeter,
    Tariff,
    TariffSlab,
    Transformer,
    User,
    UserRole,
)

DEFAULT_PASSWORD = "testpass123"


def make_user(username="user", role=UserRole.CONSUMER, password=DEFAULT_PASSWORD, **kwargs):
    user = User(username=username, role=role, **kwargs)
    if role == UserRole.ADMIN:
        user.is_staff = True
    user.set_password(password)
    user.save()
    return user


def make_admin(username="admin"):
    return make_user(username=username, role=UserRole.ADMIN, is_superuser=True)


def make_transformer(transformer_id="TR-TEST-1", technical_loss_percent="3.00", **kwargs):
    return Transformer.objects.create(
        transformer_id=transformer_id,
        name=kwargs.pop("name", "Test Transformer"),
        location=kwargs.pop("location", "Test Yard"),
        capacity_kva=kwargs.pop("capacity_kva", Decimal("250.00")),
        max_load_kw=kwargs.pop("max_load_kw", Decimal("200.00")),
        technical_loss_percent=Decimal(str(technical_loss_percent)),
        **kwargs,
    )


def make_tariff(name="Test Tariff", with_default_slabs=True, **kwargs):
    tariff = Tariff.objects.create(
        name=name,
        category=kwargs.pop("category", "residential"),
        fixed_charge=Decimal(str(kwargs.pop("fixed_charge", "50.00"))),
        tax_percent=Decimal(str(kwargs.pop("tax_percent", "5.00"))),
        **kwargs,
    )
    if with_default_slabs:
        set_default_slabs(tariff)
    return tariff


def set_default_slabs(tariff):
    """Illustrative progressive slabs: 3 / 4 / 5 / 6 per unit."""
    TariffSlab.objects.bulk_create([
        TariffSlab(tariff=tariff, from_unit=Decimal("0"), to_unit=Decimal("50"),
                   rate_per_unit=Decimal("3.00"), order=1),
        TariffSlab(tariff=tariff, from_unit=Decimal("50"), to_unit=Decimal("100"),
                   rate_per_unit=Decimal("4.00"), order=2),
        TariffSlab(tariff=tariff, from_unit=Decimal("100"), to_unit=Decimal("200"),
                   rate_per_unit=Decimal("5.00"), order=3),
        TariffSlab(tariff=tariff, from_unit=Decimal("200"), to_unit=None,
                   rate_per_unit=Decimal("6.00"), order=4),
    ])


def make_consumer(user, tariff=None, transformer=None, number="CN-TEST-1", **kwargs):
    return Consumer.objects.create(
        consumer_number=number,
        user=user,
        name=kwargs.pop("name", f"Consumer {number}"),
        address=kwargs.pop("address", "1 Test Street"),
        phone=kwargs.pop("phone", "9000000000"),
        connection_type=kwargs.pop("connection_type", "residential"),
        tariff=tariff,
        transformer=transformer,
        **kwargs,
    )


def make_meter(consumer, transformer=None, number="MTR-TEST-1", **kwargs):
    return SmartMeter.objects.create(
        meter_number=number,
        consumer=consumer,
        transformer=transformer or consumer.transformer,
        installation_date=kwargs.pop("installation_date", timezone.localdate()),
        status=kwargs.pop("status", "active"),
        initial_reading=kwargs.pop("initial_reading", Decimal("100.000")),
        simulation_scenario=kwargs.pop("simulation_scenario", "normal"),
        **kwargs,
    )


def make_reading(meter, reading, previous_reading, when, status=ReadingStatus.VALID, **kwargs):
    return MeterReading.objects.create(
        meter=meter,
        reading=Decimal(str(reading)),
        previous_reading=Decimal(str(previous_reading)),
        reading_time=when,
        status=status,
        **kwargs,
    )


def make_payment(bill, amount, status="completed", method="simulated"):
    return Payment.objects.create(
        bill=bill,
        amount=Decimal(str(amount)),
        status=status,
        method=method,
    )
