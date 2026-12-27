"""Async teacher model adapters."""

from __future__ import annotations

from struaxis.adapters.teacher.anthropic import AnthropicTeacher
from struaxis.adapters.teacher.budget import (
    TeacherBudgetDecision,
    TeacherBudgetError,
    TeacherBudgetGuard,
    TeacherBudgetPolicy,
)
from struaxis.adapters.teacher.gemini import GeminiTeacher
from struaxis.adapters.teacher.openai_compatible import (
    OpenAICompatibleTeacher,
    TeacherConfig,
    TeacherConfigError,
    TeacherError,
    TeacherHTTPError,
    TeacherRequest,
    TeacherResponse,
    TeacherResponseError,
    request_hash,
)

__all__ = [
    "AnthropicTeacher",
    "GeminiTeacher",
    "OpenAICompatibleTeacher",
    "TeacherBudgetDecision",
    "TeacherBudgetError",
    "TeacherBudgetGuard",
    "TeacherBudgetPolicy",
    "TeacherConfig",
    "TeacherConfigError",
    "TeacherError",
    "TeacherHTTPError",
    "TeacherRequest",
    "TeacherResponse",
    "TeacherResponseError",
    "request_hash",
]
