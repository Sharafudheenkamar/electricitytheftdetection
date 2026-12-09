"""Tariff, billing, duplicate prevention and payment tests."""
from __future__ import annotations

from datetime import timedelta
from decimal import Decimal

from django.test import TestCase
from django.urls import reverse
from django.utils import timezone

from core.models import (
    Bill,
    BillItem,
    BillStatus,
    Payment,
    PaymentMethod,
    PaymentStatus,
    SystemSetting,
    Tariff,
)
from core.services import billing_service
from core.services.billing_service import (
    BillingError,
    DuplicateBillError,
    calculate_slab_breakdown,
)

from .factories import (
    make_admin,
    make_consumer,
    make_meter,
    make_payment,
    make_reading,
    make_tariff,
    make_transformer,
    make_user,
)


class SlabTests(TestCase):
    def setUp(self):
        self.tariff = make_tariff(fixed_charge="50.00", tax_percent="5.00")

    def test_progressive_slab_breakdown(self):
        rows, total = calculate_slab_breakdown(250, self.tariff)
        self.assertEqual(len(rows), 4)
        self.assertEqual([row["units"] for row in rows], [
            Decimal("50"), Decimal("50"), Decimal("100"), Decimal("50")
        ])
        self.assertEqual(total, Decimal("1150.00"))

    def test_small_consumption_uses_first_slab_only(self):
        rows, total = calculate_slab_breakdown(10, self.tariff)
        self.assertEqual(len(rows), 1)
        self.assertEqual(total, Decimal("30.00"))

    def test_zero_units_has_no_charge(self):
        rows, total = calculate_slab_breakdown(0, self.tariff)
        self.assertEqual(rows, [])
        self.assertEqual(total, Decimal("0.00"))

    def test_negative_units_rejected(self):
        with self.assertRaises(BillingError):
            calculate_slab_breakdown(-1, self.tariff)

    def test_last_open_ended_slab_covers_overflow(self):
        rows, total = calculate_slab_breakdown(300, self.tariff)
        self.assertEqual(rows[-1]["units"], Decimal("100"))
        self.assertEqual(total, Decimal("1450.00"))

    def test_missing_slab_coverage_falls_back_to_last_rate(self):
        tariff = make_tariff("Gap Tariff", with_default_slabs=False)
        tariff.slabs.create(
            from_unit=Decimal("0"), to_unit=Decimal("10"),
            rate_per_unit=Decimal("2.00"), order=1,
        )
        rows, total = calculate_slab_breakdown(15, tariff)
        self.assertEqual(total, Decimal("30.00"))
        self.assertEqual(rows[-1]["units"], Decimal("5"))


class BillGenerationTests(TestCase):
    def setUp(self):
        self.transformer = make_transformer()
        self.tariff = make_tariff(fixed_charge="50.00", tax_percent="5.00")
        self.user = make_user("consumer1")
        self.consumer = make_consumer(self.user, self.tariff, self.transformer)
        self.meter = make_meter(self.consumer, initial_reading=Decimal("100.000"))
        self.today = timezone.localdate()
        self.start = self.today - timedelta(days=30)
        self.end = self.today
        make_reading(
            self.meter, "100.000", "0.000", timezone.now() - timedelta(days=40)
        )
        make_reading(
            self.meter, "330.000", "100.000", timezone.now() - timedelta(days=1)
        )

    def test_bill_calculates_units_charges_tax_and_items(self):
        bill, created = billing_service.generate_bill(
            self.consumer, self.start, self.end, due_days=10
        )
        self.assertTrue(created)
        self.assertEqual(bill.units_consumed, Decimal("230.000"))
        self.assertEqual(bill.previous_reading, Decimal("100.000"))
        self.assertEqual(bill.current_reading, Decimal("330.000"))
        # 50*3 + 50*4 + 100*5 + 30*6 = 1030; + 50 fixed = 1080; + 5% tax = 1134.
        self.assertEqual(bill.energy_charge, Decimal("1030.00"))
        self.assertEqual(bill.fixed_charge, Decimal("50.00"))
        self.assertEqual(bill.tax_amount, Decimal("54.00"))
        self.assertEqual(bill.total_amount, Decimal("1134.00"))
        self.assertEqual(bill.status, BillStatus.ISSUED)
        self.assertEqual(bill.due_date, bill.bill_date + timedelta(days=10))
        self.assertEqual(bill.items.count(), 6)
        self.assertTrue(bill.items.filter(description__startswith="Slab").exists())
        self.assertTrue(bill.items.filter(description="Fixed charges").exists())
        self.assertTrue(bill.items.filter(description__startswith="Tax").exists())
        self.assertTrue(
            self.user.notifications.filter(notification_type="bill").exists()
        )

    def test_duplicate_period_returns_existing_bill(self):
        first, created = billing_service.generate_bill(
            self.consumer, self.start, self.end
        )
        second, created_again = billing_service.generate_bill(
            self.consumer, self.start, self.end
        )
        self.assertTrue(created)
        self.assertFalse(created_again)
        self.assertEqual(first.pk, second.pk)
        self.assertEqual(Bill.objects.count(), 1)

    def test_duplicate_period_can_raise(self):
        billing_service.generate_bill(self.consumer, self.start, self.end)
        with self.assertRaises(DuplicateBillError):
            billing_service.generate_bill(
                self.consumer, self.start, self.end, raise_on_duplicate=True
            )

    def test_period_end_before_start_rejected(self):
        with self.assertRaises(BillingError):
            billing_service.generate_bill(self.consumer, self.end, self.start)

    def test_consumer_without_tariff_rejected(self):
        self.consumer.tariff = None
        self.consumer.save(update_fields=["tariff"])
        with self.assertRaises(BillingError):
            billing_service.generate_bill(self.consumer, self.start, self.end)

    def test_consumer_without_meter_rejected(self):
        self.meter.delete()
        with self.assertRaises(BillingError):
            billing_service.generate_bill(self.consumer, self.start, self.end)

    def test_no_readings_up_to_period_end_rejected(self):
        with self.assertRaises(BillingError):
            billing_service.generate_bill(
                self.consumer, self.end + timedelta(days=1), self.end + timedelta(days=2)
            )

    def test_zero_consumption_rejected(self):
        make_reading(
            self.meter, "330.000", "330.000", timezone.now() - timedelta(hours=1)
        )
        with self.assertRaises(BillingError) as ctx:
            billing_service.generate_bill(self.consumer, self.end, self.end)
        self.assertIn("No consumption", str(ctx.exception))

    def test_decreasing_reading_rejected(self):
        make_reading(self.meter, "90.000", "330.000", timezone.now())
        with self.assertRaises(BillingError) as ctx:
            billing_service.generate_bill(self.consumer, self.start, self.end)
        self.assertIn("inconsistent", str(ctx.exception))

    def test_bulk_billing_counts_created_skipped_and_errors(self):
        no_tariff_user = make_user("consumer2")
        no_tariff = make_consumer(
            no_tariff_user, None, self.transformer, number="CN-002"
        )
        make_meter(no_tariff, number="MTR-002")

        outcome = billing_service.generate_bulk_bills(self.start, self.end)
        self.assertEqual(outcome["created"], 1)
        self.assertEqual(outcome["skipped"], 0)
        self.assertEqual(len(outcome["errors"]), 1)

        outcome = billing_service.generate_bulk_bills(self.start, self.end)
        self.assertEqual(outcome["created"], 0)
        self.assertEqual(outcome["skipped"], 1)

    def test_monthly_period_uses_calendar_month(self):
        start, end = billing_service.monthly_period(2024, 2)
        self.assertEqual(start.isoformat(), "2024-02-01")
        self.assertEqual(end.isoformat(), "2024-02-29")


class PaymentTests(TestCase):
    def setUp(self):
        self.tariff = make_tariff()
        self.transformer = make_transformer()
        self.user = make_user("consumer1")
        self.consumer = make_consumer(self.user, self.tariff, self.transformer)
        self.meter = make_meter(self.consumer)
        today = timezone.localdate()
        make_reading(
            self.meter, "100.000", "0.000", timezone.now() - timedelta(days=40)
        )
        make_reading(
            self.meter, "200.000", "100.000", timezone.now() - timedelta(days=1)
        )
        self.bill, _ = billing_service.generate_bill(
            self.consumer, today - timedelta(days=30), today
        )

    def test_partial_payment_keeps_bill_issued(self):
        payment = billing_service.record_payment(
            self.bill, amount=Decimal("50.00"), method=PaymentMethod.UPI
        )
        self.bill.refresh_from_db()
        self.assertEqual(payment.amount, Decimal("50.00"))
        self.assertEqual(payment.status, PaymentStatus.COMPLETED)
        self.assertEqual(self.bill.status, BillStatus.ISSUED)
        self.assertEqual(self.bill.balance_due, self.bill.total_amount - Decimal("50.00"))

    def test_full_payment_marks_bill_paid(self):
        billing_service.record_payment(self.bill)
        self.bill.refresh_from_db()
        self.assertEqual(self.bill.balance_due, Decimal("0"))
        self.assertEqual(self.bill.status, BillStatus.PAID)

    def test_overpayment_rejected(self):
        with self.assertRaises(BillingError) as ctx:
            billing_service.record_payment(
                self.bill, amount=self.bill.total_amount + Decimal("1")
            )
        self.assertIn("exceeds", str(ctx.exception))

    def test_zero_payment_rejected(self):
        with self.assertRaises(BillingError):
            billing_service.record_payment(self.bill, amount=Decimal("0"))

    def test_already_paid_bill_rejected(self):
        billing_service.record_payment(self.bill)
        with self.assertRaises(BillingError) as ctx:
            billing_service.record_payment(self.bill)
        self.assertIn("already fully paid", str(ctx.exception))

    def test_payment_notification_is_sent(self):
        billing_service.record_payment(self.bill, amount=Decimal("10.00"))
        self.assertTrue(
            self.user.notifications.filter(notification_type="payment").exists()
        )

    def test_mark_overdue_bills(self):
        self.bill.due_date = timezone.localdate() - timedelta(days=1)
        self.bill.save(update_fields=["due_date"])
        self.assertEqual(billing_service.mark_overdue_bills(), 1)
        self.bill.refresh_from_db()
        self.assertEqual(self.bill.status, BillStatus.OVERDUE)


class BillingViewTests(TestCase):
    def setUp(self):
        self.admin = make_admin()
        self.tariff = make_tariff()
        self.transformer = make_transformer()
        self.user = make_user("consumer1")
        self.consumer = make_consumer(self.user, self.tariff, self.transformer)
        self.meter = make_meter(self.consumer)
        today = timezone.localdate()
        self.start = today - timedelta(days=30)
        self.end = today
        make_reading(
            self.meter, "100.000", "0.000", timezone.now() - timedelta(days=40)
        )
        make_reading(
            self.meter, "180.000", "100.000", timezone.now() - timedelta(days=1)
        )

    def test_generate_bill_post_creates_bill_and_duplicate_is_reported(self):
        self.client.force_login(self.admin)
        payload = {
            "consumer": self.consumer.pk,
            "period_start": self.start.isoformat(),
            "period_end": self.end.isoformat(),
            "due_days": 15,
        }
        response = self.client.post(reverse("core:generate_bills"), payload, follow=True)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Bill")
        self.assertEqual(Bill.objects.count(), 1)

        response = self.client.post(reverse("core:generate_bills"), payload, follow=True)
        self.assertContains(response, "already exists")
        self.assertEqual(Bill.objects.count(), 1)

    def test_admin_payment_post_updates_bill(self):
        self.client.force_login(self.admin)
        bill, _ = billing_service.generate_bill(self.consumer, self.start, self.end)
        response = self.client.post(
            reverse("core:bill_pay", args=[bill.pk]),
            {"method": PaymentMethod.SIMULATED},
            follow=True,
        )
        self.assertEqual(response.status_code, 200)
        bill.refresh_from_db()
        self.assertEqual(bill.status, BillStatus.PAID)

    def test_consumer_cannot_post_payment(self):
        self.client.force_login(self.user)
        bill, _ = billing_service.generate_bill(self.consumer, self.start, self.end)
        response = self.client.post(
            reverse("core:bill_pay", args=[bill.pk]),
            {"method": PaymentMethod.SIMULATED},
        )
        self.assertEqual(response.status_code, 302)
        bill.refresh_from_db()
        self.assertEqual(bill.status, BillStatus.ISSUED)

    def test_bill_print_and_pdf_available_to_owner(self):
        self.client.force_login(self.user)
        bill, _ = billing_service.generate_bill(self.consumer, self.start, self.end)
        print_response = self.client.get(reverse("core:bill_print", args=[bill.pk]))
        self.assertEqual(print_response.status_code, 200)
        pdf_response = self.client.get(reverse("core:bill_pdf", args=[bill.pk]))
        self.assertEqual(pdf_response.status_code, 200)
        self.assertEqual(pdf_response["Content-Type"], "application/pdf")
        self.assertTrue(pdf_response.content.startswith(b"%PDF"))
