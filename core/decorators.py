"""Role-based access-control decorators."""
from functools import wraps

from django.contrib import messages
from django.shortcuts import redirect


def _deny(request, message="You do not have permission to access this page."):
    messages.error(request, message)
    if request.user.is_authenticated:
        return redirect("core:dashboard")
    return redirect("core:login")


def admin_required(view_func):
    """Allow only authenticated administrators (staff/superusers included)."""

    @wraps(view_func)
    def wrapper(request, *args, **kwargs):
        if not request.user.is_authenticated:
            return redirect("core:login")
        if not request.user.is_administrator():
            return _deny(request, "Administrator access is required for this page.")
        return view_func(request, *args, **kwargs)

    return wrapper


def consumer_required(view_func):
    """Allow only authenticated consumer accounts."""

    @wraps(view_func)
    def wrapper(request, *args, **kwargs):
        if not request.user.is_authenticated:
            return redirect("core:login")
        if not request.user.is_consumer():
            return _deny(request, "This page is only available to consumers.")
        if not hasattr(request.user, "consumer_profile"):
            return _deny(request, "No consumer profile is linked to this account.")
        return view_func(request, *args, **kwargs)

    return wrapper
