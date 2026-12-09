"""Forms for authentication, management, simulation and reporting."""
from __future__ import annotations

from datetime import timedelta
from decimal import Decimal

from django import forms
from django.contrib.auth.forms import AuthenticationForm
from django.db.models import Q
from django.forms import inlineformset_factory
from django.utils import timezone

from .models import (
    AlertStatus,
    Bill,
    Consumer,
    PaymentMethod,
    SimulationScenario,
    SmartMeter,
    SystemSetting,
    Tariff,
    TariffSlab,
    TheftAlert,
    Transformer,
    User,
    UserRole,
)


def apply_bootstrap(form):
    for field in form.fields.values():
        widget = field.widget
        if isinstance(widget, (forms.CheckboxInput, forms.CheckboxSelectMultiple)):
            widget.attrs.setdefault("class", "form-check-input")
        elif isinstance(widget, forms.Select):
            widget.attrs.setdefault("class", "form-select")
        else:
            widget.attrs.setdefault("class", "form-control")
    return form


class LoginForm(AuthenticationForm):
    username = forms.CharField(
        widget=forms.TextInput(attrs={"autofocus": True, "placeholder": "Username"})
    )
    password = forms.CharField(
        widget=forms.PasswordInput(attrs={"placeholder": "Password"})
    )
    remember_me = forms.BooleanField(required=False, initial=False, label="Remember me")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        apply_bootstrap(self)


class ConsumerForm(forms.ModelForm):
    username = forms.CharField(required=False, help_text="Login username for the consumer.")
    email = forms.EmailField(required=False)
    password = forms.CharField(
        required=False, widget=forms.PasswordInput(render_value=False),
        help_text="Leave blank to keep the existing password.",
    )

    class Meta:
        model = Consumer
        fields = [
            "consumer_number", "name", "address", "phone", "connection_type",
            "tariff", "transformer", "account_status",
        ]
        widgets = {"address": forms.Textarea(attrs={"rows": 3})}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.instance and self.instance.pk and self.instance.user:
            self.fields["username"].initial = self.instance.user.username
            self.fields["email"].initial = self.instance.user.email
            self.fields["password"].help_text = "Leave blank to keep the existing password."
        apply_bootstrap(self)
        for name in ("tariff", "transformer"):
            self.fields[name].empty_label = f"Select {name}"

    def clean_username(self):
        username = (self.cleaned_data.get("username") or "").strip()
        if not username:
            if self.instance.pk and self.instance.user:
                return username
            raise forms.ValidationError("A login username is required for a new consumer.")
        qs = User.objects.filter(username=username)
        if self.instance.pk and self.instance.user_id:
            qs = qs.exclude(pk=self.instance.user_id)
        if qs.exists():
            raise forms.ValidationError("This username is already taken.")
        return username

    def clean(self):
        cleaned = super().clean()
        if not self.instance.pk and not cleaned.get("password"):
            self.add_error("password", "A password is required for a new consumer account.")
        return cleaned

    def save(self, commit=True):
        consumer = super().save(commit=False)
        username = (self.cleaned_data.get("username") or "").strip()
        email = self.cleaned_data.get("email") or ""
        password = self.cleaned_data.get("password") or ""

        user = consumer.user if consumer.user_id else None
        if user is None and username:
            user = User(username=username, role=UserRole.CONSUMER)
        if user is not None:
            user.username = username or user.username
            user.email = email
            user.role = UserRole.CONSUMER
            user.phone = consumer.phone
            if password:
                user.set_password(password)
            elif not user.pk:
                user.set_unusable_password()
            user.save()
            consumer.user = user

        if commit:
            consumer.save()
        return consumer


class TransformerForm(forms.ModelForm):
    class Meta:
        model = Transformer
        fields = [
            "transformer_id", "name", "location", "capacity_kva", "max_load_kw",
            "technical_loss_percent", "status",
        ]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        apply_bootstrap(self)


class SmartMeterForm(forms.ModelForm):
    class Meta:
        model = SmartMeter
        fields = [
            "meter_number", "consumer", "transformer", "installation_date",
            "status", "initial_reading", "simulation_scenario", "is_simulated",
        ]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        qs = Consumer.objects.select_related("meter").all()
        if self.instance.pk:
            qs = qs.filter(Q(meter__isnull=True) | Q(pk=self.instance.consumer_id))
        else:
            qs = qs.filter(meter__isnull=True)
        self.fields["consumer"].queryset = qs
        apply_bootstrap(self)

    def clean(self):
        cleaned = super().clean()
        consumer = cleaned.get("consumer")
        if consumer and not cleaned.get("transformer"):
            cleaned["transformer"] = consumer.transformer
        return cleaned


# Tariff + inline slabs ------------------------------------------------------
class TariffForm(forms.ModelForm):
    class Meta:
        model = Tariff
        fields = ["name", "category", "fixed_charge", "tax_percent", "effective_from", "is_active"]
        widgets = {"effective_from": forms.DateInput(attrs={"type": "date"})}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        apply_bootstrap(self)


TariffSlabFormSet = inlineformset_factory(
    Tariff,
    TariffSlab,
    fields=["from_unit", "to_unit", "rate_per_unit", "order"],
    extra=4,
    can_delete=True,
)


class SimulationForm(forms.Form):
    meter = forms.ModelChoiceField(
        queryset=SmartMeter.objects.select_related("consumer").all(),
        required=False,
        empty_label="All active meters",
    )
    scenario = forms.ChoiceField(
        choices=[("", "Use each meter's configured scenario")] + list(SimulationScenario.choices),
        required=False,
    )
    interval_hours = forms.FloatField(
        initial=24.0, min_value=0.01, max_value=744,
        help_text="Simulated hours represented by each reading interval.",
    )
    cycles = forms.IntegerField(
        initial=30, min_value=1, max_value=100,
        help_text="Number of intervals to generate now (kept finite for safety).",
    )
    extra_loss_percent = forms.FloatField(
        required=False, min_value=0, max_value=100,
        help_text="Optional extra transformer loss percentage (demonstration only).",
    )
    run_detection = forms.BooleanField(
        required=False, initial=True, help_text="Run predictions and alerts after simulation."
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        apply_bootstrap(self)


class TransformerAnalysisForm(forms.Form):
    transformer = forms.ModelChoiceField(queryset=Transformer.objects.all())
    period_start = forms.DateTimeField(
        widget=forms.DateTimeInput(attrs={"type": "datetime-local"}, format="%Y-%m-%dT%H:%M")
    )
    period_end = forms.DateTimeField(
        widget=forms.DateTimeInput(attrs={"type": "datetime-local"}, format="%Y-%m-%dT%H:%M")
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        now = timezone.localtime()
        if not self.is_bound:
            self.fields["period_start"].initial = (now - timedelta(days=1)).strftime("%Y-%m-%dT%H:%M")
            self.fields["period_end"].initial = now.strftime("%Y-%m-%dT%H:%M")
        apply_bootstrap(self)

    def clean(self):
        cleaned = super().clean()
        start, end = cleaned.get("period_start"), cleaned.get("period_end")
        if start and end and end <= start:
            raise forms.ValidationError("The period end must be after the period start.")
        return cleaned


class AlertInvestigationForm(forms.ModelForm):
    class Meta:
        model = TheftAlert
        fields = ["status", "remarks"]
        widgets = {"remarks": forms.Textarea(attrs={"rows": 3})}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        apply_bootstrap(self)

    def clean(self):
        cleaned = super().clean()
        status = cleaned.get("status")
        remarks = (cleaned.get("remarks") or "").strip()
        if status in (AlertStatus.RESOLVED, AlertStatus.FALSE_POSITIVE) and not remarks:
            self.add_error("remarks", "Add investigation remarks before closing an alert.")
        return cleaned


class PaymentForm(forms.Form):
    amount = forms.DecimalField(
        required=False, min_value=Decimal("0.01"), max_digits=12, decimal_places=2,
        help_text="Leave blank to pay the full outstanding balance.",
    )
    method = forms.ChoiceField(choices=PaymentMethod.choices, initial=PaymentMethod.SIMULATED)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        apply_bootstrap(self)


class BillGenerationForm(forms.Form):
    consumer = forms.ModelChoiceField(
        queryset=Consumer.objects.filter(account_status="active").select_related("meter"),
        required=False, empty_label="All active consumers",
    )
    period_start = forms.DateField(widget=forms.DateInput(attrs={"type": "date"}))
    period_end = forms.DateField(widget=forms.DateInput(attrs={"type": "date"}))
    due_days = forms.IntegerField(initial=15, min_value=1, max_value=90)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        today = timezone.localdate()
        if not self.is_bound:
            first = today.replace(day=1)
            self.fields["period_start"].initial = first
            self.fields["period_end"].initial = today
        apply_bootstrap(self)

    def clean(self):
        cleaned = super().clean()
        start, end = cleaned.get("period_start"), cleaned.get("period_end")
        if start and end and end < start:
            raise forms.ValidationError("Billing period end must not precede the start.")
        return cleaned


class ReportFilterForm(forms.Form):
    REPORT_CHOICES = [
        ("consumption", "Consumer consumption report"),
        ("transformer", "Transformer energy analysis report"),
        ("energy_loss", "Unexplained energy loss report"),
        ("predictions", "Theft prediction report"),
        ("alerts", "Investigation alert report"),
        ("billing", "Monthly billing report"),
        ("payments", "Payment report"),
        ("ml_performance", "ML performance report"),
    ]
    report_type = forms.ChoiceField(choices=REPORT_CHOICES, initial="consumption")
    start = forms.DateField(required=False, widget=forms.DateInput(attrs={"type": "date"}))
    end = forms.DateField(required=False, widget=forms.DateInput(attrs={"type": "date"}))
    consumer = forms.ModelChoiceField(queryset=Consumer.objects.all(), required=False,
                                      empty_label="All consumers")
    transformer = forms.ModelChoiceField(queryset=Transformer.objects.all(), required=False,
                                         empty_label="All transformers")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        apply_bootstrap(self)

    def clean(self):
        cleaned = super().clean()
        start, end = cleaned.get("start"), cleaned.get("end")
        if start and end and end < start:
            raise forms.ValidationError("The end date must not precede the start date.")
        return cleaned


class SystemSettingsForm(forms.Form):
    system_name = forms.CharField(max_length=150)
    theft_probability_threshold = forms.FloatField(min_value=0.05, max_value=0.99)
    transformer_loss_alert_percent = forms.FloatField(min_value=0.1, max_value=100)
    meter_offline_alert_hours = forms.FloatField(min_value=0.5, max_value=720)
    alert_auto_create = forms.BooleanField(required=False)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not self.is_bound:
            self.fields["system_name"].initial = SystemSetting.get(
                "system_name", "Electricity Theft Detection System"
            )
            self.fields["theft_probability_threshold"].initial = float(
                SystemSetting.get_decimal("theft_probability_threshold", "0.60")
            )
            self.fields["transformer_loss_alert_percent"].initial = float(
                SystemSetting.get_decimal("transformer_loss_alert_percent", "10")
            )
            self.fields["meter_offline_alert_hours"].initial = float(
                SystemSetting.get_decimal("meter_offline_alert_hours", "6")
            )
            self.fields["alert_auto_create"].initial = (
                SystemSetting.get("alert_auto_create", "true") == "true"
            )
        apply_bootstrap(self)

    def save(self):
        SystemSetting.set("system_name", self.cleaned_data["system_name"],
                          "Application display name.")
        SystemSetting.set("theft_probability_threshold",
                          self.cleaned_data["theft_probability_threshold"],
                          "Suspicious probability needed to raise an ML alert.")
        SystemSetting.set("transformer_loss_alert_percent",
                          self.cleaned_data["transformer_loss_alert_percent"],
                          "Unexplained transformer loss percentage that raises an alert.")
        SystemSetting.set("meter_offline_alert_hours",
                          self.cleaned_data["meter_offline_alert_hours"],
                          "Hours offline before a meter alert is raised.")
        SystemSetting.set("alert_auto_create",
                          "true" if self.cleaned_data["alert_auto_create"] else "false",
                          "Automatically raise alerts during detection runs.")
