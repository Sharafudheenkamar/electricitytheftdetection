"""Small shared helpers used across services."""
from __future__ import annotations

import random
from datetime import timedelta
from decimal import Decimal

from django.utils import timezone


def make_reference(prefix: str, model, field: str = "created_at") -> str:
    """Create a short unique-ish human readable reference.

    Example: ``ALT-20261209-4F3A1C``.
    """
    stamp = timezone.localtime().strftime("%Y%m%d")
    suffix = f"{random.randint(0, 0xFFFFFF):06X}"
    candidate = f"{prefix}-{stamp}-{suffix}"
    # Extremely unlikely, but guard against collisions.
    while model.objects.filter(**{f"{field.split('__')[0]}__startswith": candidate}).exists():
        suffix = f"{random.randint(0, 0xFFFFFF):06X}"
        candidate = f"{prefix}-{stamp}-{suffix}"
    return candidate


def decimal_or_zero(value) -> Decimal:
    if value is None:
        return Decimal("0")
    return Decimal(str(value))


def safe_percentage(numerator, denominator) -> Decimal:
    numerator = decimal_or_zero(numerator)
    denominator = decimal_or_zero(denominator)
    if denominator == 0:
        return Decimal("0")
    return (numerator / denominator * Decimal("100")).quantize(Decimal("0.01"))


def last_n_days(days: int):
    end = timezone.now()
    return end - timedelta(days=days), end
