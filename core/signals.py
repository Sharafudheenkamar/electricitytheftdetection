"""Signal handlers.

Kept intentionally small: superusers are always treated as administrators and
default system settings are seeded once the database is ready.
"""
from django.db.models.signals import post_save
from django.dispatch import receiver

from .models import SystemSetting, User, UserRole

DEFAULT_SETTINGS = {
    "theft_probability_threshold": ("0.60", "Suspicious probability needed to raise an ML alert."),
    "transformer_loss_alert_percent": ("10", "Unexplained transformer loss percentage that raises an alert."),
    "meter_offline_alert_hours": ("6", "Hours offline before a meter alert is raised."),
    "alert_auto_create": ("true", "Automatically raise alerts during detection runs."),
    "system_name": ("Electricity Theft Detection System", "Application display name."),
}


@receiver(post_save, sender=User)
def ensure_superuser_role(sender, instance, created, **kwargs):
    if instance.is_superuser and instance.role != UserRole.ADMIN:
        User.objects.filter(pk=instance.pk).update(role=UserRole.ADMIN)


@receiver(post_save, sender=User)
def seed_default_settings(sender, instance, created, **kwargs):
    # Seed lazily only when settings have never been created.
    if created and not SystemSetting.objects.exists():
        for key, (value, description) in DEFAULT_SETTINGS.items():
            SystemSetting.objects.get_or_create(
                key=key, defaults={"value": value, "description": description}
            )
