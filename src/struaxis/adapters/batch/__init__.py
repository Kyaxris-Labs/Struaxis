"""Offline-friendly batch API adapters for OpenAI, Anthropic and Google Gemini."""

from __future__ import annotations

from struaxis.adapters.batch.anthropic import AnthropicBatchProvider
from struaxis.adapters.batch.base import (
    TERMINAL_STATUSES,
    BatchAPIError,
    BatchConfigError,
    BatchError,
    BatchJob,
    BatchProvider,
    BatchRequest,
    BatchResult,
    BatchTimeoutError,
    BatchValidationError,
    is_terminal_status,
    normalize_status,
)
from struaxis.adapters.batch.executor import BatchExecutor
from struaxis.adapters.batch.gemini import GeminiBatchProvider
from struaxis.adapters.batch.openai import OpenAIBatchProvider

__all__ = [
    "TERMINAL_STATUSES",
    "AnthropicBatchProvider",
    "BatchAPIError",
    "BatchConfigError",
    "BatchError",
    "BatchExecutor",
    "BatchJob",
    "BatchProvider",
    "BatchRequest",
    "BatchResult",
    "BatchTimeoutError",
    "BatchValidationError",
    "GeminiBatchProvider",
    "OpenAIBatchProvider",
    "is_terminal_status",
    "normalize_status",
]
