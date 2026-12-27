"""Webhook notifier adapter for generic JSON, Slack and Discord webhooks."""

from __future__ import annotations

from struaxis.adapters.notify.webhook import (
    NotificationResult,
    WebhookConfig,
    WebhookConfigError,
    WebhookDeliveryError,
    WebhookError,
    WebhookNotifier,
)

__all__ = [
    "NotificationResult",
    "WebhookConfig",
    "WebhookConfigError",
    "WebhookDeliveryError",
    "WebhookError",
    "WebhookNotifier",
]
