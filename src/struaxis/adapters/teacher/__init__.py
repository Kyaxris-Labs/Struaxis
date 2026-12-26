"""Async teacher model adapters."""

from __future__ import annotations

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
    "OpenAICompatibleTeacher",
    "TeacherConfig",
    "TeacherConfigError",
    "TeacherError",
    "TeacherHTTPError",
    "TeacherRequest",
    "TeacherResponse",
    "TeacherResponseError",
    "request_hash",
]
