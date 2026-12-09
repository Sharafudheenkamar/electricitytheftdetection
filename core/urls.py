"""URL routes for the core application."""
from django.urls import path

from . import views

app_name = "core"

urlpatterns = [
    # Authentication
    path("", views.dashboard, name="dashboard"),
    path("login/", views.login_view, name="login"),
    path("logout/", views.logout_view, name="logout"),

    # Consumer management
    path("consumers/", views.consumer_list, name="consumers"),
    path("consumers/add/", views.consumer_create, name="consumer_add"),
    path("consumers/<int:pk>/", views.consumer_detail, name="consumer_detail"),
    path("consumers/<int:pk>/edit/", views.consumer_edit, name="consumer_edit"),
    path("consumers/<int:pk>/toggle/", views.consumer_toggle, name="consumer_toggle"),

    # Transformers
    path("transformers/", views.transformer_list, name="transformers"),
    path("transformers/add/", views.transformer_create, name="transformer_add"),
    path("transformers/<int:pk>/", views.transformer_detail, name="transformer_detail"),
    path("transformers/<int:pk>/edit/", views.transformer_edit, name="transformer_edit"),

    # Meters and simulation
    path("meters/", views.meter_list, name="meters"),
    path("meters/add/", views.meter_create, name="meter_add"),
    path("meters/<int:pk>/", views.meter_detail, name="meter_detail"),
    path("meters/<int:pk>/edit/", views.meter_edit, name="meter_edit"),
    path("meters/<int:pk>/generate/", views.meter_generate, name="meter_generate"),
    path("simulation/", views.simulation, name="simulation"),
    path("readings/", views.readings, name="readings"),

    # Energy analysis
    path("analysis/", views.energy_analysis_view, name="energy_analysis"),

    # Predictions and alerts
    path("predictions/", views.prediction_list, name="prediction_list"),
    path("predictions/run/", views.run_predictions, name="run_predictions"),
    path("alerts/", views.alert_list, name="alert_list"),
    path("alerts/<int:pk>/", views.alert_detail, name="alert_detail"),

    # Billing and payments
    path("billing/", views.billing_list, name="billing_list"),
    path("billing/generate/", views.generate_bills, name="generate_bills"),
    path("billing/<int:pk>/", views.bill_detail, name="bill_detail"),
    path("billing/<int:pk>/pay/", views.bill_pay, name="bill_pay"),
    path("billing/<int:pk>/pdf/", views.bill_pdf, name="bill_pdf"),
    path("billing/<int:pk>/print/", views.bill_print, name="bill_print"),
    path("payments/", views.payment_list, name="payment_list"),

    # Consumer self-service
    path("my/consumption/", views.my_consumption, name="my_consumption"),
    path("my/bills/", views.my_bills, name="my_bills"),

    # Reports
    path("reports/", views.reports_view, name="reports"),
    path("reports/export/<str:fmt>/", views.export_report, name="export_report"),

    # Machine learning
    path("ml/", views.ml_performance, name="ml_performance"),
    path("ml/generate-dataset/", views.ml_generate_dataset, name="ml_generate_dataset"),
    path("ml/train/", views.ml_train_model, name="ml_train_model"),

    # Tariffs and settings
    path("tariffs/", views.tariff_list, name="tariff_list"),
    path("tariffs/add/", views.tariff_create, name="tariff_add"),
    path("tariffs/<int:pk>/edit/", views.tariff_edit, name="tariff_edit"),
    path("tariffs/<int:pk>/delete/", views.tariff_delete, name="tariff_delete"),
    path("settings/", views.settings_view, name="settings"),

    # Notifications
    path("notifications/", views.notifications_view, name="notifications"),
    path("notifications/<int:pk>/read/", views.notification_mark_read, name="notification_read"),
    path("notifications/read-all/", views.notifications_mark_all_read, name="notifications_read_all"),
]
