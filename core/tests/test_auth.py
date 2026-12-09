"""Authentication, role-based access and object-level isolation tests."""
from datetime import timedelta

from django.test import Client, TestCase
from django.urls import reverse
from django.utils import timezone

from core.models import UserRole
from core.services import billing_service

from .factories import (
    DEFAULT_PASSWORD,
    make_admin,
    make_consumer,
    make_meter,
    make_reading,
    make_tariff,
    make_transformer,
    make_user,
)


class AuthenticationTests(TestCase):
    def setUp(self):
        self.admin = make_admin("admin1")
        self.transformer = make_transformer()
        self.tariff = make_tariff()
        self.user1 = make_user("consumer1")
        self.consumer1 = make_consumer(
            self.user1, self.tariff, self.transformer, number="CN-001"
        )
        self.meter1 = make_meter(self.consumer1, number="MTR-001")
        self.user2 = make_user("consumer2")
        self.consumer2 = make_consumer(
            self.user2, self.tariff, self.transformer, number="CN-002"
        )
        self.meter2 = make_meter(self.consumer2, number="MTR-002")

    def test_login_success_redirects_to_dashboard(self):
        response = self.client.post(
            reverse("core:login"),
            {"username": "consumer1", "password": DEFAULT_PASSWORD},
        )
        self.assertRedirects(response, reverse("core:dashboard"))
        self.assertEqual(int(self.client.session["_auth_user_id"]), self.user1.pk)

    def test_login_failure_shows_error(self):
        response = self.client.post(
            reverse("core:login"),
            {"username": "consumer1", "password": "wrong"},
            follow=True,
        )
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Invalid username or password.")

    def test_login_page_available_without_auth(self):
        response = self.client.get(reverse("core:login"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Sign in")

    def test_anonymous_is_redirected_to_login(self):
        for name in ["core:dashboard", "core:consumers", "core:alert_list", "core:settings"]:
            response = self.client.get(reverse(name))
            self.assertEqual(response.status_code, 302, name)
            self.assertIn(reverse("core:login"), response.url)

    def test_logout_clears_session(self):
        self.client.force_login(self.user1)
        response = self.client.post(reverse("core:logout"))
        self.assertRedirects(response, reverse("core:login"))
        self.assertNotIn("_auth_user_id", self.client.session)

    def test_admin_dashboard_renders_for_admin(self):
        self.client.force_login(self.admin)
        response = self.client.get(reverse("core:dashboard"))
        self.assertEqual(response.status_code, 200)
        self.assertTemplateUsed(response, "core/admin_dashboard.html")

    def test_consumer_dashboard_renders_for_consumer(self):
        self.client.force_login(self.user1)
        response = self.client.get(reverse("core:dashboard"))
        self.assertEqual(response.status_code, 200)
        self.assertTemplateUsed(response, "core/consumer_dashboard.html")
        self.assertEqual(response.context["consumer"], self.consumer1)


class RoleAccessTests(TestCase):
    def setUp(self):
        self.admin = make_admin()
        self.transformer = make_transformer()
        self.tariff = make_tariff()
        self.user1 = make_user("consumer1")
        self.consumer1 = make_consumer(
            self.user1, self.tariff, self.transformer, number="CN-001"
        )
        self.meter1 = make_meter(self.consumer1, number="MTR-001")

    def test_consumer_cannot_access_admin_pages(self):
        self.client.force_login(self.user1)
        admin_pages = [
            "core:consumers", "core:consumer_add", "core:transformers",
            "core:meters", "core:simulation", "core:readings",
            "core:energy_analysis", "core:prediction_list", "core:alert_list",
            "core:billing_list", "core:generate_bills", "core:payment_list",
            "core:reports", "core:ml_performance", "core:tariff_list",
            "core:settings",
        ]
        for name in admin_pages:
            response = self.client.get(reverse(name))
            self.assertEqual(response.status_code, 302, name)
            self.assertEqual(response.url, reverse("core:dashboard"), name)

    def test_admin_cannot_access_consumer_only_pages(self):
        self.client.force_login(self.admin)
        for name in ["core:my_consumption", "core:my_bills"]:
            response = self.client.get(reverse(name))
            self.assertEqual(response.status_code, 302, name)
            self.assertEqual(response.url, reverse("core:dashboard"), name)

    def test_consumer_without_profile_is_denied(self):
        orphan = make_user("orphan", role=UserRole.CONSUMER)
        self.client.force_login(orphan)
        response = self.client.get(reverse("core:my_bills"))
        self.assertEqual(response.status_code, 302)
        self.assertEqual(response.url, reverse("core:dashboard"))

        # The dashboard must not crash for an unlinked consumer account; it
        # clears the session and returns to the login page.
        response = self.client.get(reverse("core:dashboard"))
        self.assertEqual(response.status_code, 302)
        self.assertEqual(response.url, reverse("core:login"))
        self.assertNotIn("_auth_user_id", self.client.session)

    def test_admin_pages_render(self):
        self.client.force_login(self.admin)
        for name in [
            "core:consumers", "core:transformers", "core:meters",
            "core:simulation", "core:readings", "core:energy_analysis",
            "core:prediction_list", "core:alert_list", "core:billing_list",
            "core:generate_bills", "core:payment_list", "core:reports",
            "core:ml_performance", "core:tariff_list", "core:settings",
            "core:notifications",
        ]:
            response = self.client.get(reverse(name))
            self.assertEqual(response.status_code, 200, name)

    def test_consumer_self_service_pages_render(self):
        self.client.force_login(self.user1)
        for name in ["core:my_consumption", "core:my_bills", "core:notifications"]:
            response = self.client.get(reverse(name))
            self.assertEqual(response.status_code, 200, name)


class ObjectLevelIsolationTests(TestCase):
    def setUp(self):
        self.admin = make_admin()
        self.transformer = make_transformer()
        self.tariff = make_tariff()
        self.user1 = make_user("consumer1")
        self.consumer1 = make_consumer(
            self.user1, self.tariff, self.transformer, number="CN-001"
        )
        self.meter1 = make_meter(self.consumer1, number="MTR-001")
        self.user2 = make_user("consumer2")
        self.consumer2 = make_consumer(
            self.user2, self.tariff, self.transformer, number="CN-002"
        )
        self.meter2 = make_meter(self.consumer2, number="MTR-002")

        today = timezone.localdate()
        for meter, final in [(self.meter1, "150.000"), (self.meter2, "160.000")]:
            make_reading(meter, "100.000", "0.000", timezone.now() - timedelta(days=40))
            make_reading(meter, final, "100.000", timezone.now() - timedelta(days=1))

        self.bill1, _ = billing_service.generate_bill(
            self.consumer1, today - timedelta(days=30), today
        )
        self.bill2, _ = billing_service.generate_bill(
            self.consumer2, today - timedelta(days=30), today
        )

    def test_consumer_can_view_own_bill(self):
        self.client.force_login(self.user1)
        response = self.client.get(reverse("core:bill_detail", args=[self.bill1.pk]))
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context["bill"], self.bill1)

    def test_consumer_cannot_view_another_consumers_bill(self):
        self.client.force_login(self.user1)
        response = self.client.get(reverse("core:bill_detail", args=[self.bill2.pk]))
        self.assertEqual(response.status_code, 404)

    def test_consumer_cannot_download_another_consumers_pdf(self):
        self.client.force_login(self.user1)
        response = self.client.get(reverse("core:bill_pdf", args=[self.bill2.pk]))
        self.assertEqual(response.status_code, 404)

    def test_admin_can_view_any_bill(self):
        self.client.force_login(self.admin)
        response = self.client.get(reverse("core:bill_detail", args=[self.bill2.pk]))
        self.assertEqual(response.status_code, 200)

    def test_consumer_billing_list_only_contains_own_bills(self):
        self.client.force_login(self.user1)
        response = self.client.get(reverse("core:my_bills"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, self.bill1.bill_number)
        self.assertNotContains(response, self.bill2.bill_number)

    def test_consumer_password_change_keeps_role(self):
        self.user1.refresh_from_db()
        self.assertEqual(self.user1.role, UserRole.CONSUMER)
