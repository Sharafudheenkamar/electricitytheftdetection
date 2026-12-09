"""Seed an idempotent classroom demonstration dataset.

Creates one transformer, one illustrative tariff and ten consumers with
simulated smart meters. This is an optional convenience command; the required
commands remain generate_dataset, train_theft_model and simulate_meters.
"""
from datetime import timedelta
from decimal import Decimal

from django.core.management.base import BaseCommand
from django.db import transaction
from django.utils import timezone

from core.models import (
    Consumer,
    SmartMeter,
    Tariff,
    TariffSlab,
    Transformer,
    User,
    UserRole,
)
from core.services.meter_simulator import simulate_cumulative_month

DEMO_PASSWORD = "consumer123"


class Command(BaseCommand):
    help = "Create a demo transformer, tariff, 10 consumers and optional readings."

    def add_arguments(self, parser):
        parser.add_argument("--consumers", type=int, default=10)
        parser.add_argument("--days", type=int, default=30,
                            help="Days of daily readings to generate (0 to skip).")
        parser.add_argument("--no-readings", action="store_true")
        parser.add_argument("--with-admin", action="store_true",
                            help="Also create/update a demo administrator login.")
        parser.add_argument("--admin-username", default="admin")
        parser.add_argument("--admin-password", default="admin123")

    @transaction.atomic
    def handle(self, *args, **options):
        count = max(1, options["consumers"])
        transformer, _ = Transformer.objects.get_or_create(
            transformer_id="TR-001",
            defaults={
                "name": "Demo Distribution Transformer",
                "location": "Campus Block A",
                "capacity_kva": Decimal("250.00"),
                "max_load_kw": Decimal("200.00"),
                "technical_loss_percent": Decimal("3.00"),
                "status": "active",
            },
        )

        tariff, created = Tariff.objects.get_or_create(
            name="Residential Demo Tariff",
            category="residential",
            defaults={
                "fixed_charge": Decimal("50.00"),
                "tax_percent": Decimal("5.00"),
                "is_active": True,
            },
        )
        if created or not tariff.slabs.exists():
            tariff.slabs.all().delete()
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

        created_consumers = 0
        readings = 0
        demo_scenarios = {
            3: "sudden_drop",
            7: "irregular",
            9: "abnormal",
            10: "missing",
        }
        for index in range(1, count + 1):
            username = f"consumer{index}"
            user, user_created = User.objects.get_or_create(
                username=username,
                defaults={"role": UserRole.CONSUMER, "phone": f"90000000{index:02d}"},
            )
            if user_created:
                user.set_password(DEMO_PASSWORD)
                user.role = UserRole.CONSUMER
                user.save()

            consumer, consumer_created = Consumer.objects.get_or_create(
                consumer_number=f"CN-{index:03d}",
                defaults={
                    "user": user,
                    "name": f"Demo Consumer {index}",
                    "address": f"{index} Demonstration Street, Campus Block A",
                    "phone": f"90000000{index:02d}",
                    "connection_type": "residential",
                    "tariff": tariff,
                    "transformer": transformer,
                    "account_status": "active",
                },
            )
            if consumer_created:
                created_consumers += 1
            elif consumer.user_id is None:
                consumer.user = user
                consumer.save(update_fields=["user"])

            meter, meter_created = SmartMeter.objects.get_or_create(
                meter_number=f"MTR-{index:03d}",
                defaults={
                    "consumer": consumer,
                    "transformer": transformer,
                    "installation_date": timezone.localdate() - timedelta(days=365),
                    "status": "active",
                    "simulation_scenario": demo_scenarios.get(index, "normal"),
                },
            )
            if meter_created:
                meter.initial_reading = Decimal("100.000")
                meter.save(update_fields=["initial_reading"])

            days = 0 if options["no_readings"] else max(0, options["days"])
            if days and not meter.readings.exists():
                generated = simulate_cumulative_month(
                    meter, days=days,
                    end_time=timezone.now(),
                    seed=index,
                )
                readings += len(generated)

        if options["with_admin"]:
            admin_user, _ = User.objects.get_or_create(
                username=options["admin_username"],
                defaults={"role": UserRole.ADMIN, "email": "admin@example.com"},
            )
            admin_user.role = UserRole.ADMIN
            admin_user.is_staff = True
            admin_user.is_superuser = True
            admin_user.set_password(options["admin_password"])
            admin_user.save()

        self.stdout.write(self.style.SUCCESS("Demo data ready."))
        self.stdout.write(f"  Transformer     : {transformer.transformer_id} - {transformer.name}")
        self.stdout.write(f"  Tariff          : {tariff.name} (fixed ₹{tariff.fixed_charge}, tax {tariff.tax_percent}%)")
        self.stdout.write(f"  Consumers added : {created_consumers} (total demo accounts: {count})")
        self.stdout.write(f"  Readings added  : {readings}")
        self.stdout.write(f"  Consumer logins : consumer1 ... consumer{count} / password '{DEMO_PASSWORD}'")
        if options["with_admin"]:
            self.stdout.write(
                f"  Admin login     : {options['admin_username']} / password "
                f"'{options['admin_password']}' (change for any non-demo use)"
            )
        self.stdout.write(self.style.WARNING(
            "Demo tariffs are academic illustration rates, not official tariffs."
        ))
