"""Template context shared across every page."""
from django.utils import timezone

from core.models import Notification, SystemSetting


def global_context(request):
    user = getattr(request, "user", None)
    unread = 0
    if user and user.is_authenticated:
        unread = Notification.objects.filter(recipient=user, is_read=False).count()
    return {
        "app_name": SystemSetting.get("system_name", "Electricity Theft Detection System"),
        "unread_notifications": unread,
        "is_admin_user": bool(user and user.is_authenticated and user.is_administrator()),
        "is_consumer_user": bool(user and user.is_authenticated and user.is_consumer()),
        "current_date": timezone.localdate(),
    }
