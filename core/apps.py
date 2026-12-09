from django.apps import AppConfig


class CoreConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "core"
    verbose_name = "Electricity Theft Detection"

    def ready(self):
        # Import signals so they are registered with Django.
        from . import signals  # noqa: F401
