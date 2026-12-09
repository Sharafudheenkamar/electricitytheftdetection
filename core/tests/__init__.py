"""Test package for the ``core`` app.

Tests create many temporary users and authenticate them repeatedly. Switching
to a fast password hasher only inside the test process keeps the suite quick
without affecting development or production settings.
"""
from django.conf import settings

settings.PASSWORD_HASHERS = ["django.contrib.auth.hashers.MD5PasswordHasher"]
