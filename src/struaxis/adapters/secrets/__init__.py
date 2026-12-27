"""Secret backends with a common get/maybe_get/has interface."""

from __future__ import annotations

from struaxis.adapters.secrets.base import (
    BaseSecrets,
    SecretBackend,
    SecretError,
    SecretNotFoundError,
    SecretProvider,
    SecretProviderError,
)
from struaxis.adapters.secrets.chain import ChainedSecrets
from struaxis.adapters.secrets.command import CommandSecrets
from struaxis.adapters.secrets.env import EnvSecrets
from struaxis.adapters.secrets.file import FileSecrets

__all__ = [
    "BaseSecrets",
    "ChainedSecrets",
    "CommandSecrets",
    "EnvSecrets",
    "FileSecrets",
    "SecretBackend",
    "SecretError",
    "SecretNotFoundError",
    "SecretProvider",
    "SecretProviderError",
]
