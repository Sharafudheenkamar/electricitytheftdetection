"""Admin registrations for the core app."""
from django.contrib import admin
from django.contrib.auth.admin import UserAdmin

from .models import (
    Bill,
    BillItem,
    Consumer,
    EnergyAnalysis,
    MeterReading,
    Notification,
    Payment,
    SmartMeter,
    SystemSetting,
    Tariff,
    TariffSlab,
    TheftAlert,
    TheftPrediction,
    Transformer,
    TransformerReading,
    User,
)


@admin.register(User)
class CoreUserAdmin(UserAdmin):
    list_display = ("username", "email", "role", "is_staff", "is_active")
    list_filter = ("role", "is_staff", "is_active")
    fieldsets = UserAdmin.fieldsets + (("Role", {"fields": ("role", "phone")}),)


@admin.register(Transformer)
class TransformerAdmin(admin.ModelAdmin):
    list_display = ("transformer_id", "name", "location", "capacity_kva", "technical_loss_percent", "status")
    search_fields = ("transformer_id", "name", "location")
    list_filter = ("status",)


@admin.register(Tariff)
class TariffAdmin(admin.ModelAdmin):
    list_display = ("name", "category", "fixed_charge", "tax_percent", "is_active")
    list_filter = ("category", "is_active")


@admin.register(TariffSlab)
class TariffSlabAdmin(admin.ModelAdmin):
    list_display = ("tariff", "from_unit", "to_unit", "rate_per_unit", "order")


@admin.register(Consumer)
class ConsumerAdmin(admin.ModelAdmin):
    list_display = ("consumer_number", "name", "connection_type", "transformer", "tariff", "account_status")
    search_fields = ("consumer_number", "name", "phone")
    list_filter = ("account_status", "connection_type", "transformer")


@admin.register(SmartMeter)
class SmartMeterAdmin(admin.ModelAdmin):
    list_display = ("meter_number", "consumer", "status", "simulation_scenario", "last_communication")
    list_filter = ("status", "simulation_scenario")
    search_fields = ("meter_number", "consumer__name")


@admin.register(MeterReading)
class MeterReadingAdmin(admin.ModelAdmin):
    list_display = ("meter", "reading", "consumption", "reading_time", "status")
    list_filter = ("status",)
    search_fields = ("meter__meter_number",)
    date_hierarchy = "reading_time"


@admin.register(TransformerReading)
class TransformerReadingAdmin(admin.ModelAdmin):
    list_display = ("transformer", "energy_supplied", "reading_time", "status")
    list_filter = ("status",)
    date_hierarchy = "reading_time"


@admin.register(EnergyAnalysis)
class EnergyAnalysisAdmin(admin.ModelAdmin):
    list_display = ("transformer", "period_start", "period_end", "energy_supplied", "energy_consumed", "unexplained_energy", "loss_percentage", "status")


@admin.register(Bill)
class BillAdmin(admin.ModelAdmin):
    list_display = ("bill_number", "consumer", "period_start", "period_end", "units_consumed", "total_amount", "status")
    list_filter = ("status",)
    search_fields = ("bill_number", "consumer__name", "consumer__consumer_number")


admin.site.register(BillItem)
admin.site.register(Payment)


@admin.register(TheftPrediction)
class TheftPredictionAdmin(admin.ModelAdmin):
    list_display = ("consumer", "prediction_label", "suspicious_probability", "predicted_at", "model_version")
    list_filter = ("prediction",)
    search_fields = ("consumer__name",)


@admin.register(TheftAlert)
class TheftAlertAdmin(admin.ModelAdmin):
    list_display = ("alert_number", "alert_type", "consumer", "transformer", "severity", "status", "created_at")
    list_filter = ("alert_type", "severity", "status")
    search_fields = ("alert_number", "consumer__name", "reason")


@admin.register(Notification)
class NotificationAdmin(admin.ModelAdmin):
    list_display = ("recipient", "title", "notification_type", "is_read", "created_at")
    list_filter = ("notification_type", "is_read")


@admin.register(SystemSetting)
class SystemSettingAdmin(admin.ModelAdmin):
    list_display = ("key", "value", "description", "updated_at")
    search_fields = ("key",)
