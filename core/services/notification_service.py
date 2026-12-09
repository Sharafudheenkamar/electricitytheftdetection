"""Role-aware notification helpers."""
from __future__ import annotations

from django.db.models import Q

from core.models import Consumer, Notification, NotificationType, User, UserRole


def notify_user(user, title: str, message: str, notification_type: str = NotificationType.SYSTEM,
                link: str = "") -> Notification | None:
    if user is None or not user.is_active:
        return None
    return Notification.objects.create(
        recipient=user,
        title=title,
        message=message,
        notification_type=notification_type,
        link=link,
    )


def notify_admins(title: str, message: str, notification_type: str = NotificationType.SYSTEM,
                  link: str = "") -> list[Notification]:
    admins = User.objects.filter(
        Q(role=UserRole.ADMIN) | Q(is_superuser=True), is_active=True
    ).distinct()
    return [
        notify_user(admin, title, message, notification_type, link) for admin in admins
    ]


def notify_consumer(consumer: Consumer, title: str, message: str,
                    notification_type: str = NotificationType.SYSTEM, link: str = ""):
    if consumer is None:
        return None
    return notify_user(consumer.user, title, message, notification_type, link)


def notify_alert(alert) -> None:
    """Create notifications for a theft/investigation alert."""
    link = f"/alerts/{alert.pk}/"
    consumer_scope = alert.consumer
    if consumer_scope is not None:
        notify_consumer(
            consumer_scope,
            title=f"New {alert.get_alert_type_display()} alert",
            message=(
                f"An investigation alert ({alert.alert_number}) was created for your "
                f"connection. Predicted suspicious activity requires manual review and "
                f"does not by itself confirm theft."
            ),
            notification_type=NotificationType.ALERT,
            link=link,
        )
    else:
        notify_admins(
            title=f"New {alert.get_alert_type_display()} alert",
            message=f"Alert {alert.alert_number}: {alert.reason}",
            notification_type=NotificationType.ALERT,
            link=link,
        )


def unread_count(user) -> int:
    if not user or not user.is_authenticated:
        return 0
    return Notification.objects.filter(recipient=user, is_read=False).count()


def mark_all_read(user) -> int:
    return Notification.objects.filter(recipient=user, is_read=False).update(is_read=True)
