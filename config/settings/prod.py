"""Production settings (skeleton — hardened in the deployment phase).

Left intentionally minimal: the brief scopes deployment as future work. Documented
here so the split is visible and the hardening checklist is explicit.
"""
from .base import *  # noqa: F401,F403

DEBUG = False

# TODO(prod hardening): SECURE_SSL_REDIRECT, SESSION_COOKIE_SECURE, CSRF_COOKIE_SECURE,
# SECURE_HSTS_SECONDS, WhiteNoise/S3 static serving, structured JSON logging, a real
# SECRET_KEY from a secrets manager, and DATABASE connection pooling.
